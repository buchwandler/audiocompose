"""Materialize verified shared RenderPlan contracts as generic AudioCompose jobs."""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
from renderplan import AudioItem, PauseItem, RenderManifest, RenderPlan, SpeechItem

from .._version import __version__
from ..errors import HandoffValidationError, MediaResolutionError
from ..job import validate_clip_geometry
from ..model import AudioClip, AudioJob, OutputPolicy, Silence
from ..operations import Gain
from ..sources import AudioBufferSource, AudioSource, RenderedAudioBuffer
from ..speech_boundaries import (
    SPEECH_BOUNDARY_POLICY_ID,
    TERMINAL_PADDING_POLICY_IDS,
    TerminalPaddingPolicy,
    condition_speech_tail,
)
from ..wav import read_wav, sha256_file, wav_info
from .media import (
    LocalWavResolver,
    MediaResolver,
    ResolvedMedia,
    apply_renderplan_media_options,
    renderplan_media_request,
)
from .renderplan_metadata import (
    AUDIOCOMPOSE_MATERIALIZER,
    AUDIOCOMPOSE_MEDIA_IDENTITY,
    AUDIOCOMPOSE_MEDIA_METADATA,
    AUDIOCOMPOSE_PAUSE_APPLIED_TAIL_CREDIT_SECONDS,
    AUDIOCOMPOSE_PAUSE_CREDITED_FRAMES,
    AUDIOCOMPOSE_PAUSE_ESTIMATED_PRECEDING_TAIL_SECONDS,
    AUDIOCOMPOSE_PAUSE_EXCESS_FRAMES,
    AUDIOCOMPOSE_PAUSE_GENERATED_FRAMES,
    AUDIOCOMPOSE_PAUSE_GENERATED_SECONDS,
    AUDIOCOMPOSE_PAUSE_OUTPUT_SAMPLE_RATE,
    AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_EVIDENCE,
    AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_POLICY,
    AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_POLICY_SOURCE,
    AUDIOCOMPOSE_PAUSE_TARGET_FRAMES,
    AUDIOCOMPOSE_PAUSE_TARGET_SECONDS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_APPLIED_FLOOR_MARGIN_DB,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_APPLIED_KEEP_SECONDS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_CANDIDATES_TRIED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_ESTIMATED_TAIL_FRAMES,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_ESTIMATED_TAIL_SECONDS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_INPUT_FRAMES,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_OUTPUT_FRAMES,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_POLICY,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_FRAMES,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_SECONDS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_CHECKED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_END_RMS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_EVIDENCE_STATUS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_HEAD_RMS,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_VERIFIED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_SEARCH_EXHAUSTED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_TAIL_ESTIMATE_CONFIRMED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_TAIL_ESTIMATE_START_SAMPLE,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_CONFIRMED,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_END_SAMPLE,
    AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_SILENCE_START_SAMPLE,
    AUDIOCOMPOSE_TERMINAL_PADDING_ALL_ZERO,
    AUDIOCOMPOSE_TERMINAL_PADDING_CREDITABLE_FRAMES,
    AUDIOCOMPOSE_TERMINAL_PADDING_EVIDENCE_STATUS,
    AUDIOCOMPOSE_TERMINAL_PADDING_POLICY,
    AUDIOCOMPOSE_TERMINAL_PADDING_REMOVED,
    AUDIOCOMPOSE_TERMINAL_PADDING_REMOVED_FRAMES,
    AUDIOCOMPOSE_TERMINAL_PADDING_RETAINED_FRAMES,
    AUDIOCOMPOSE_TERMINAL_PADDING_SUFFIX_FRAMES,
    AUDIOCOMPOSE_TERMINAL_PADDING_SUFFIX_START_SAMPLE,
    MANIFEST_CHANNELS,
    MANIFEST_FRAMES,
    MANIFEST_ID,
    MANIFEST_SAMPLE_RATE,
    MANIFEST_WAV,
    MANIFEST_WAV_SHA256,
    RENDERPLAN_AUDIO_ID,
    RENDERPLAN_AUDIO_OPTIONS,
    RENDERPLAN_AUDIO_SOURCE,
    RENDERPLAN_EMPHASIS,
    RENDERPLAN_PAUSE_ID,
    RENDERPLAN_PAUSE_REASON,
    RENDERPLAN_PAUSE_SOURCE,
    RENDERPLAN_PLAN_ID,
    RENDERPLAN_PROFILE_ID,
    RENDERPLAN_SEGMENT_ID,
    RENDERPLAN_SEGMENT_NUMBER,
    RENDERPLAN_SOURCE,
    RENDERPLAN_SOURCE_PLAN_ID,
    VOICERENDER_DEFERRED_CAPABILITIES,
    VOICERENDER_DIAGNOSTICS_SCHEMA,
    VOICERENDER_DIAGNOSTICS_SHA256,
    VOICERENDER_EMPHASIS_POLICY,
    VOICERENDER_REALIZED_CONTROLS,
)

MANIFEST_FILENAME = "render-manifest.toml"

PAUSE_TAIL_CREDIT_POLICY_ID = "audiocompose.pause-tail-credit.v3"


@dataclass(frozen=True, slots=True)
class _ValidatedControlOwnership:
    """Validated evidence of producer ownership for this handoff, not acoustic semantic verification."""

    producer: str
    plan_id: str
    realized_controls: frozenset[str]
    diagnostics_sha256: str
    diagnostics_schema: str
    emphasis_policy: str
    deferred_capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _VerifiedSpeechArtifact:
    artifact: Any
    path: Path
    sha256: str
    audio: np.ndarray
    sample_rate: int


@dataclass(frozen=True, slots=True)
class _PauseCreditEvidence:
    occurrence_id: tuple[int, str]
    sample_rate: int
    frames: int
    status: Literal["eligible", "ineligible"]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "speech_occurrence": {
                "segment_number": self.occurrence_id[0],
                "segment_id": self.occurrence_id[1],
            },
            "sample_rate": self.sample_rate,
            "frames": self.frames,
            "status": self.status,
            "reason": self.reason,
        }


def _validate_contract(plan: RenderPlan, manifest: RenderManifest | None = None) -> str:
    if not isinstance(plan, RenderPlan):
        raise HandoffValidationError("plan must be a renderplan.RenderPlan")
    if manifest is not None and not isinstance(manifest, RenderManifest):
        raise HandoffValidationError("manifest must be a renderplan.RenderManifest")

    plan_id = plan.computed_id()
    if plan.plan_id is not None and plan.plan_id != plan_id:
        raise HandoffValidationError("RenderPlan plan_id does not match its content")
    if manifest is None:
        return plan_id
    manifest_id = manifest.computed_id()
    if manifest.manifest_id is not None and manifest.manifest_id != manifest_id:
        raise HandoffValidationError("RenderManifest manifest_id does not match its content")
    if manifest.complete is not True:
        raise HandoffValidationError(
            "RenderManifest is incomplete; final composition requires complete=true"
        )
    try:
        manifest.validate_against(plan)
    except Exception as exc:
        raise HandoffValidationError(f"RenderManifest does not match RenderPlan: {exc}") from exc
    return plan_id


def _safe_directory(path: str | Path, *, label: str) -> Path:
    raw = Path(path).expanduser()
    try:
        absolute = Path(os.path.abspath(raw))
        current = Path(absolute.anchor)
        for part in absolute.parts[1:]:
            current = current / part
            info = current.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise HandoffValidationError(f"{label} contains a symlink: {current}")
            if not stat.S_ISDIR(info.st_mode):
                raise HandoffValidationError(f"{label} is not a directory: {current}")
        resolved = absolute.resolve(strict=True)
    except HandoffValidationError:
        raise
    except OSError as exc:
        raise HandoffValidationError(f"{label} is unavailable: {exc}") from exc
    if not resolved.is_dir():
        raise HandoffValidationError(f"{label} is not a directory: {resolved}")
    return resolved


def _resolve_render_wav(render_root: Path, wav: str) -> Path:
    if not isinstance(wav, str) or not wav or "\\" in wav or "\x00" in wav:
        raise HandoffValidationError("RenderManifest WAV name must be a safe relative POSIX path")
    relative = PurePosixPath(wav)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise HandoffValidationError("RenderManifest WAV path must not escape render_dir")
    candidate = render_root
    try:
        for part in relative.parts:
            candidate = candidate / part
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise HandoffValidationError(f"Render WAV path contains a symlink: {wav}")
        resolved = candidate.resolve(strict=True)
        info = candidate.stat()
    except HandoffValidationError:
        raise
    except OSError as exc:
        raise HandoffValidationError(f"Render WAV is unavailable: {wav}: {exc}") from exc
    if not resolved.is_relative_to(render_root) or not stat.S_ISREG(info.st_mode):
        raise HandoffValidationError(f"Render WAV is not a regular file beneath render_dir: {wav}")
    return resolved


def _verify_speech_artifacts(
    plan: RenderPlan, manifest: RenderManifest, render_root: Path
) -> dict[int, _VerifiedSpeechArtifact]:
    artifacts = {artifact.segment_number: artifact for artifact in manifest.speech}
    if len(artifacts) != len(manifest.speech):
        raise HandoffValidationError("RenderManifest contains duplicate speech segment numbers")
    speeches = {item.number: item for item in plan.flow if isinstance(item, SpeechItem)}
    if set(artifacts) != set(speeches):
        missing = sorted(set(speeches).difference(artifacts))
        extra = sorted(set(artifacts).difference(speeches))
        raise HandoffValidationError(
            f"RenderManifest speech occurrences differ from RenderPlan (missing={missing}, extra={extra})"
        )

    verified: dict[int, _VerifiedSpeechArtifact] = {}

    for number, item in speeches.items():
        artifact = artifacts[number]
        expected_segment_id = item.segment_id or item.computed_id()
        if artifact.segment_id != expected_segment_id:
            raise HandoffValidationError(
                f"speech {number}: manifest segment_id does not match RenderPlan"
            )
        if artifact.wav != item.wav:
            raise HandoffValidationError(
                f"speech {number}: manifest WAV name does not match RenderPlan"
            )
        path = _resolve_render_wav(render_root, artifact.wav)
        try:
            actual_sha256 = sha256_file(path)
            if artifact.sha256 != f"sha256:{actual_sha256}":
                raise HandoffValidationError(f"speech {number}: WAV SHA-256 mismatch")
            info = wav_info(path)
            audio, sample_rate = read_wav(path, expected_channels=None)
        except HandoffValidationError:
            raise
        except Exception as exc:
            raise HandoffValidationError(f"speech {number}: invalid supported WAV: {exc}") from exc
        if info.channels != artifact.channels:
            raise HandoffValidationError(
                f"speech {number}: WAV channel mismatch (manifest {artifact.channels}, file {info.channels})"
            )
        if info.sample_rate != artifact.sample_rate or sample_rate != artifact.sample_rate:
            raise HandoffValidationError(
                f"speech {number}: WAV sample-rate mismatch "
                f"(manifest {artifact.sample_rate}, file {info.sample_rate})"
            )
        if info.frames != artifact.frames or audio.size != artifact.frames:
            raise HandoffValidationError(
                f"speech {number}: WAV frame mismatch (manifest {artifact.frames}, file {info.frames})"
            )
        if info.channels != 1:
            raise HandoffValidationError(
                f"speech {number}: AudioCompose supports mono WAV artifacts only"
            )
        verified[number] = _VerifiedSpeechArtifact(
            artifact=artifact,
            path=path,
            sha256=actual_sha256,
            audio=audio,
            sample_rate=sample_rate,
        )
    return verified


def _source_metadata(item: SpeechItem) -> list[dict[str, Any]]:
    return [span.to_dict() for span in item.source]


def _validate_word_timing_starts(
    item: SpeechItem,
    timings: tuple[Mapping[str, Any], ...],
    *,
    sample_rate: int,
    trim_end_sample: int,
) -> None:
    for timing in timings:
        if "start_sample" in timing:
            start_sample = timing["start_sample"]
            if isinstance(start_sample, bool) or not isinstance(start_sample, Integral):
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_sample must be a non-negative integer"
                )
            start_sample = int(start_sample)
            if start_sample < 0:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_sample must be a non-negative integer"
                )
            if start_sample > trim_end_sample:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_sample {start_sample} exceeds "
                    f"conditioned endpoint {trim_end_sample}"
                )
        if "start_seconds" in timing:
            start_seconds = timing["start_seconds"]
            if isinstance(start_seconds, bool) or not isinstance(start_seconds, Real):
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_seconds must be a finite non-negative number"
                )
            start_seconds = float(start_seconds)
            if not math.isfinite(start_seconds) or start_seconds < 0:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_seconds must be a finite non-negative number"
                )
            if start_seconds * sample_rate > trim_end_sample:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing start_seconds {start_seconds} exceeds "
                    f"conditioned endpoint {trim_end_sample} at {sample_rate} Hz"
                )


def _validate_word_timing_ends(
    item: SpeechItem,
    timings: tuple[Mapping[str, Any], ...],
    *,
    sample_rate: int,
    input_frames: int,
    trim_end_sample: int,
) -> bool:
    for timing in timings:
        if "end_sample" in timing:
            end_sample = timing["end_sample"]
            if isinstance(end_sample, bool) or not isinstance(end_sample, Integral):
                return False
            end_sample = int(end_sample)
            if end_sample < 0 or end_sample > input_frames:
                return False
            if end_sample > trim_end_sample:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing end_sample {end_sample} exceeds "
                    f"conditioned endpoint {trim_end_sample}"
                )
            start_sample = timing.get("start_sample")
            if start_sample is not None and int(start_sample) > end_sample:
                return False
        if "end_seconds" in timing:
            end_seconds = timing["end_seconds"]
            if isinstance(end_seconds, bool) or not isinstance(end_seconds, Real):
                return False
            end_seconds = float(end_seconds)
            if not math.isfinite(end_seconds) or end_seconds < 0:
                return False
            if end_seconds * sample_rate > input_frames:
                return False
            if end_seconds * sample_rate > trim_end_sample:
                raise HandoffValidationError(
                    f"speech {item.number}: word timing end_seconds {end_seconds} exceeds "
                    f"conditioned endpoint {trim_end_sample} at {sample_rate} Hz"
                )
    return True


_EMPHASIS_GAIN_DB = {"reduced": 0.75, "moderate": 1.5, "strong": 2.5}
_AUDIOCOMPOSE_OWNED_SPEECH_CONTROLS = frozenset({"emphasis"})


def _is_upstream_owned_control(
    name: object,
    *,
    rendered_in_memory: bool,
    control_ownership: _ValidatedControlOwnership | None,
) -> bool:
    if not isinstance(name, str) or not name:
        return False
    if name in _AUDIOCOMPOSE_OWNED_SPEECH_CONTROLS:
        return False
    if rendered_in_memory:
        return True
    return control_ownership is not None and name in control_ownership.realized_controls


def _speech_emphasis(
    item: SpeechItem,
    policy: Literal["segment_fallback", "strict"],
    *,
    control_ownership: _ValidatedControlOwnership | None = None,
    rendered_in_memory: bool = False,
) -> tuple[Gain | None, dict[str, Any] | None]:
    """Validate controls and return the bounded AudioCompose emphasis effect."""
    if policy not in ("segment_fallback", "strict"):
        raise HandoffValidationError("emphasis_policy must be 'segment_fallback' or 'strict'")

    controls = item.controls
    if not isinstance(controls, (tuple, list)):
        raise HandoffValidationError(
            f"speech {item.number} control range [unknown]: controls must be a sequence"
        )
    if not controls:
        return None, None

    normalized: list[dict[str, Any]] = []
    for control in controls:
        start = getattr(control, "start", None)
        end = getattr(control, "end", None)
        range_label = f"[{start!r}, {end!r})"
        context = f"speech {item.number} control range {range_label}"
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(item.text)
        ):
            raise HandoffValidationError(
                f"{context}: expected character offsets satisfying 0 <= start < end <= {len(item.text)}"
            )
        name = getattr(control, "name", None)
        if not isinstance(name, str) or not name:
            raise HandoffValidationError(f"{context}: control name must be a non-empty string")
        if _is_upstream_owned_control(
            name,
            rendered_in_memory=rendered_in_memory,
            control_ownership=control_ownership,
        ):
            continue
        if name != "emphasis":
            raise HandoffValidationError(
                f"{context}: unsupported speech control {name!r}; AudioCompose supports 'emphasis' only"
            )
        params = getattr(control, "params", None)
        if not isinstance(params, Mapping):
            raise HandoffValidationError(f"{context}: emphasis params must be a mapping")
        unknown = sorted(set(params).difference({"level"}))
        if unknown:
            raise HandoffValidationError(
                f"{context}: unsupported emphasis parameter(s): {', '.join(map(str, unknown))}"
            )
        level = params.get("level", "moderate")
        if not isinstance(level, str) or level not in _EMPHASIS_GAIN_DB:
            raise HandoffValidationError(
                f"{context}: unsupported emphasis level {level!r}; choose reduced, moderate, or strong"
            )
        normalized.append(
            {
                "name": name,
                "start": start,
                "end": end,
                "params": dict(params),
                "level": level,
            }
        )

    if not normalized:
        return None, None
    partial = [
        control
        for control in normalized
        if (control["start"], control["end"]) != (0, len(item.text))
    ]
    if partial and policy == "strict":
        ranges = ", ".join(f"[{c['start']}, {c['end']})" for c in partial)
        raise HandoffValidationError(
            f"speech {item.number} emphasis range(s) {ranges}: partial-span emphasis has no trusted sample alignment; "
            "use segment_fallback or split the speech upstream"
        )

    selected = max(normalized, key=lambda control: _EMPHASIS_GAIN_DB[control["level"]])
    scope = "segment_fallback" if partial else "full_span"
    gain_db = _EMPHASIS_GAIN_DB[selected["level"]]
    report = {
        "policy_version": 1,
        "policy": policy,
        "scope": scope,
        "approximation": bool(partial),
        "controls": normalized,
        "partial_ranges": [[control["start"], control["end"]] for control in partial],
        "selected_level": selected["level"],
        "gain_db": gain_db,
    }
    return Gain(gain_db), report


def _materialize_speech(
    item: SpeechItem,
    plan_id: str,
    *,
    manifest_id: str | None,
    verified_speech: _VerifiedSpeechArtifact | None,
    rendered_audio: RenderedAudioBuffer | None,
    emphasis_policy: Literal["segment_fallback", "strict"],
    terminal_padding_policy: TerminalPaddingPolicy = "retain_exact_zero_suffix",
    output_sample_rate: int,
    control_ownership: _ValidatedControlOwnership | None = None,
) -> tuple[AudioClip, _PauseCreditEvidence]:
    if (verified_speech is None) == (rendered_audio is None):
        raise HandoffValidationError(
            "speech materialization requires exactly one persisted or in-memory source"
        )
    segment_id = item.segment_id or item.computed_id()
    gain, emphasis_report = _speech_emphasis(
        item,
        emphasis_policy,
        control_ownership=control_ownership,
        rendered_in_memory=rendered_audio is not None,
    )
    metadata: dict[str, Any] = {
        "kind": "speech",
        RENDERPLAN_PLAN_ID: plan_id,
        RENDERPLAN_SEGMENT_NUMBER: item.number,
        RENDERPLAN_SEGMENT_ID: segment_id,
        RENDERPLAN_SOURCE: _source_metadata(item),
    }
    if verified_speech is not None:
        artifact = verified_speech.artifact
        if manifest_id is None:
            raise HandoffValidationError(
                "persisted speech materialization requires a manifest identity"
            )
        metadata.update(
            {
                MANIFEST_ID: manifest_id,
                MANIFEST_WAV_SHA256: artifact.sha256,
                MANIFEST_WAV: artifact.wav,
                MANIFEST_SAMPLE_RATE: artifact.sample_rate,
                MANIFEST_CHANNELS: artifact.channels,
                MANIFEST_FRAMES: artifact.frames,
            }
        )
        raw_audio = verified_speech.audio
        sample_rate = verified_speech.sample_rate
    else:
        assert rendered_audio is not None
        raw_audio = rendered_audio.audio
        sample_rate = rendered_audio.sample_rate
        metadata["renderplan.word_timings"] = [
            dict(timing) for timing in rendered_audio.word_timings
        ]
        metadata["renderplan.rendered_metadata"] = dict(rendered_audio.metadata)

    try:
        conditioned, boundary = condition_speech_tail(
            raw_audio,
            sample_rate=sample_rate,
            terminal_padding_policy=terminal_padding_policy,
            terminal_padding_evidence=(
                rendered_audio.terminal_padding_evidence if rendered_audio is not None else None
            ),
        )
    except Exception as exc:
        raise HandoffValidationError(
            f"speech {item.number}: cannot condition AudioCompose speech audio: {exc}"
        ) from exc
    timing_ends_valid = True
    if rendered_audio is not None:
        _validate_word_timing_starts(
            item,
            rendered_audio.word_timings,
            sample_rate=sample_rate,
            trim_end_sample=boundary.trim_end_sample,
        )
        timing_ends_valid = _validate_word_timing_ends(
            item,
            rendered_audio.word_timings,
            sample_rate=sample_rate,
            input_frames=boundary.input_frames,
            trim_end_sample=boundary.trim_end_sample,
        )
    metadata.update(
        {
            AUDIOCOMPOSE_SPEECH_BOUNDARY_POLICY: boundary.policy,
            AUDIOCOMPOSE_TERMINAL_PADDING_POLICY: boundary.padding_policy_id,
            AUDIOCOMPOSE_TERMINAL_PADDING_SUFFIX_START_SAMPLE: (
                boundary.padding_suffix_start_sample
            ),
            AUDIOCOMPOSE_TERMINAL_PADDING_SUFFIX_FRAMES: boundary.padding_suffix_frames,
            AUDIOCOMPOSE_TERMINAL_PADDING_ALL_ZERO: boundary.padding_all_zero,
            AUDIOCOMPOSE_TERMINAL_PADDING_REMOVED: boundary.padding_removed,
            AUDIOCOMPOSE_TERMINAL_PADDING_REMOVED_FRAMES: boundary.padding_removed_frames,
            AUDIOCOMPOSE_TERMINAL_PADDING_RETAINED_FRAMES: boundary.padding_retained_frames,
            AUDIOCOMPOSE_TERMINAL_PADDING_CREDITABLE_FRAMES: boundary.padding_creditable_frames,
            AUDIOCOMPOSE_TERMINAL_PADDING_EVIDENCE_STATUS: boundary.padding_evidence_status,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_INPUT_FRAMES: boundary.input_frames,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_OUTPUT_FRAMES: boundary.output_frames,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_FRAMES: boundary.removed_frames,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_SECONDS: boundary.removed_seconds,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_CONFIRMED: boundary.trim_confirmed,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_SILENCE_START_SAMPLE: (
                boundary.trim_silence_start_sample
            ),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_TAIL_ESTIMATE_CONFIRMED: (
                boundary.tail_estimate_confirmed
            ),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_TAIL_ESTIMATE_START_SAMPLE: (
                boundary.tail_estimate_start_sample
            ),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_ESTIMATED_TAIL_FRAMES: (boundary.estimated_tail_frames),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_ESTIMATED_TAIL_SECONDS: (boundary.estimated_tail_seconds),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_CHECKED: boundary.removed_tail_checked,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_VERIFIED: boundary.removed_tail_verified,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_EVIDENCE_STATUS: (
                boundary.removed_tail_evidence_status
            ),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_HEAD_RMS: boundary.removed_tail_head_rms,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_REMOVED_TAIL_END_RMS: boundary.removed_tail_end_rms,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_CANDIDATES_TRIED: boundary.candidates_tried,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_APPLIED_KEEP_SECONDS: boundary.applied_keep_seconds,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_APPLIED_FLOOR_MARGIN_DB: (
                boundary.applied_floor_margin_db
            ),
            AUDIOCOMPOSE_SPEECH_BOUNDARY_SEARCH_EXHAUSTED: boundary.search_exhausted,
            AUDIOCOMPOSE_SPEECH_BOUNDARY_TRIM_END_SAMPLE: boundary.trim_end_sample,
        }
    )
    source: AudioSource = AudioBufferSource(conditioned, sample_rate)
    upstream_controls = []
    for control in item.controls:
        if not _is_upstream_owned_control(
            getattr(control, "name", None),
            rendered_in_memory=rendered_audio is not None,
            control_ownership=control_ownership,
        ):
            continue
        provenance = {
            "name": control.name,
            "start": control.start,
            "end": control.end,
        }
        if rendered_audio is not None:
            provenance.update({"owner": "upstream-producer", "handoff": "in-memory"})
        upstream_controls.append(provenance)
    if upstream_controls:
        metadata["renderplan.upstream_realized_controls"] = upstream_controls
    operations = (gain,) if gain is not None else ()
    if emphasis_report is not None:
        metadata[RENDERPLAN_EMPHASIS] = emphasis_report
    reason = "eligible"
    if boundary.padding_evidence_status != "verified":
        reason = "input_zero_provenance_unverified"
    elif boundary.padding_all_zero is True:
        reason = "all_zero_clip"
    elif boundary.padding_creditable_frames <= 0:
        reason = "no_retained_verified_suffix"
    elif not timing_ends_valid:
        reason = "invalid_word_timing_end"
    elif rendered_audio is not None and rendered_audio.word_timings:
        reason = "producer_word_timings_untrusted"
    elif operations:
        reason = "clip_operations_present"
    elif sample_rate != output_sample_rate:
        reason = "output_sample_rate_mismatch"
    eligible = reason == "eligible"
    credit_evidence = _PauseCreditEvidence(
        occurrence_id=(item.number, segment_id),
        sample_rate=sample_rate,
        frames=boundary.padding_creditable_frames if eligible else 0,
        status="eligible" if eligible else "ineligible",
        reason=reason,
    )
    clip = AudioClip(
        id=f"speech:{item.number:06d}",
        source=source,
        operations=operations,
        metadata=metadata,
    )
    return clip, credit_evidence


def _pause_frame_accounting(
    target_seconds: float,
    output_sample_rate: int,
    evidence: _PauseCreditEvidence | None,
) -> tuple[int, int, int, int]:
    target_frames = round(target_seconds * output_sample_rate)
    credit_frames = 0
    excess_frames = 0
    if evidence is not None and evidence.status == "eligible":
        if evidence.sample_rate == output_sample_rate:
            credit_frames = min(target_frames, evidence.frames)
            excess_frames = max(0, evidence.frames - target_frames)
    generated_frames = target_frames - credit_frames
    return target_frames, credit_frames, generated_frames, excess_frames


def _materialize_pause(
    item: PauseItem,
    plan_id: str,
    flow_index: int,
    *,
    preceding_tail_seconds: float,
    preceding_credit_evidence: _PauseCreditEvidence | None,
    ineligible_reason: str,
    output_sample_rate: int,
) -> Silence:
    pause_id = item.pause_id or item.computed_id()
    target_seconds = item.duration_ms / 1000.0
    target_frames, credit_frames, generated_frames, excess_frames = _pause_frame_accounting(
        target_seconds, output_sample_rate, preceding_credit_evidence
    )
    applied_credit_seconds = credit_frames / output_sample_rate
    generated_seconds = generated_frames / output_sample_rate
    if preceding_credit_evidence is not None:
        credit_evidence = preceding_credit_evidence.to_dict()
    else:
        credit_evidence = {
            "speech_occurrence": None,
            "sample_rate": None,
            "frames": 0,
            "status": "ineligible",
            "reason": ineligible_reason,
        }
    if credit_evidence["status"] == "eligible" and preceding_credit_evidence is not None:
        if preceding_credit_evidence.sample_rate != output_sample_rate:
            credit_evidence.update(
                {
                    "frames": 0,
                    "status": "ineligible",
                    "reason": "output_sample_rate_mismatch",
                }
            )
    credit_evidence.update(
        {
            "target_frames": target_frames,
            "applied_frames": credit_frames,
            "generated_frames": generated_frames,
            "excess_frames": excess_frames,
        }
    )
    metadata: dict[str, Any] = {
        "kind": "pause",
        RENDERPLAN_PLAN_ID: plan_id,
        RENDERPLAN_PAUSE_ID: pause_id,
        RENDERPLAN_PAUSE_REASON: item.reason,
        AUDIOCOMPOSE_PAUSE_TARGET_SECONDS: target_seconds,
        AUDIOCOMPOSE_PAUSE_TARGET_FRAMES: target_frames,
        AUDIOCOMPOSE_PAUSE_OUTPUT_SAMPLE_RATE: output_sample_rate,
        AUDIOCOMPOSE_PAUSE_ESTIMATED_PRECEDING_TAIL_SECONDS: preceding_tail_seconds,
        AUDIOCOMPOSE_PAUSE_APPLIED_TAIL_CREDIT_SECONDS: applied_credit_seconds,
        AUDIOCOMPOSE_PAUSE_CREDITED_FRAMES: credit_frames,
        AUDIOCOMPOSE_PAUSE_GENERATED_SECONDS: generated_seconds,
        AUDIOCOMPOSE_PAUSE_GENERATED_FRAMES: generated_frames,
        AUDIOCOMPOSE_PAUSE_EXCESS_FRAMES: excess_frames,
        AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_POLICY: PAUSE_TAIL_CREDIT_POLICY_ID,
        AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_EVIDENCE: credit_evidence,
    }
    if item.source:
        metadata[RENDERPLAN_PAUSE_SOURCE] = [span.to_dict() for span in item.source]
    return Silence(
        id=f"pause:{flow_index + 1:06d}:{pause_id}",
        seconds=generated_seconds,
        metadata=metadata,
    )


def _resolve_audio_items(
    flow: tuple[Any, ...],
    *,
    media_root: Path | None,
    media_resolver: MediaResolver | None,
) -> dict[int, tuple[Any, Any, ResolvedMedia]]:
    resolver = media_resolver if media_resolver is not None else LocalWavResolver()
    resolved_items: dict[int, tuple[Any, Any, ResolvedMedia]] = {}
    for flow_index, item in enumerate(flow):
        if not isinstance(item, AudioItem):
            continue
        audio_id = item.audio_id or item.computed_id()
        locator = f"renderplan.audio:{audio_id}"
        request = renderplan_media_request(
            item.src,
            item.options,
            source_locator=locator,
            media_root=media_root,
        )
        try:
            resolved = resolver.resolve(request)
        except MediaResolutionError:
            raise
        except Exception as exc:
            raise MediaResolutionError(f"{locator}: media resolver failed: {exc}") from exc
        if not isinstance(resolved, ResolvedMedia):
            raise MediaResolutionError("MediaResolver must return ResolvedMedia")
        try:
            resolved = apply_renderplan_media_options(resolved, request)
        except MediaResolutionError:
            raise
        except Exception as exc:
            raise MediaResolutionError(f"{locator}: cannot apply media options: {exc}") from exc
        resolved_items[flow_index] = (item, request, resolved)
    return resolved_items


def _materialize_audio(
    item: AudioItem, flow_index: int, plan_id: str, record: tuple[Any, Any, ResolvedMedia]
) -> AudioClip:
    _, _, resolved = record
    audio_id = item.audio_id or item.computed_id()
    metadata = {
        "kind": "external_audio",
        RENDERPLAN_PLAN_ID: plan_id,
        RENDERPLAN_AUDIO_ID: audio_id,
        RENDERPLAN_SOURCE: [span.to_dict() for span in item.source],
        RENDERPLAN_AUDIO_SOURCE: item.src,
        RENDERPLAN_AUDIO_OPTIONS: dict(item.options),
        AUDIOCOMPOSE_MEDIA_METADATA: resolved.metadata,
        AUDIOCOMPOSE_MEDIA_IDENTITY: resolved.identity,
    }
    return AudioClip(
        id=f"media:{flow_index + 1:06d}",
        source=resolved.source,
        operations=resolved.operations,
        metadata=metadata,
    )


def materialize_renderplan_job(
    plan: RenderPlan,
    manifest: RenderManifest | None = None,
    *,
    render_dir: str | Path | None = None,
    rendered_speech: Mapping[tuple[int, str], RenderedAudioBuffer] | None = None,
    output_policy: OutputPolicy | None = None,
    media_resolver: MediaResolver | None = None,
    media_root: str | Path | None = None,
    emphasis_policy: Literal["segment_fallback", "strict"] = "strict",
    terminal_padding_policy: TerminalPaddingPolicy = "retain_exact_zero_suffix",
    _control_ownership: _ValidatedControlOwnership | None = None,
) -> AudioJob:
    """Materialize a persisted or in-memory RenderPlan as a generic AudioJob.

    Persisted speech requires a matching RenderManifest and render directory.
    In-memory speech is keyed by stable ``(segment_number, segment_id)`` identity;
    it never reads or writes renderer artifacts.
    """
    if emphasis_policy not in ("segment_fallback", "strict"):
        raise HandoffValidationError("emphasis_policy must be 'segment_fallback' or 'strict'")
    if terminal_padding_policy not in (
        "preserve",
        "remove_exact_zero_suffix",
        "retain_exact_zero_suffix",
    ):
        raise HandoffValidationError(
            "terminal_padding_policy must be 'preserve', 'remove_exact_zero_suffix', or "
            "'retain_exact_zero_suffix'"
        )
    plan_id = _validate_contract(plan, manifest)
    if _control_ownership is not None:
        if not isinstance(_control_ownership, _ValidatedControlOwnership):
            raise HandoffValidationError(
                "control ownership must be validated by a supported producer bridge"
            )
        if _control_ownership.producer != "voicerender" or _control_ownership.plan_id != plan_id:
            raise HandoffValidationError(
                "validated control ownership does not match this RenderPlan handoff"
            )
    if rendered_speech is None:
        if manifest is None:
            raise HandoffValidationError("persisted composition requires a RenderManifest")
        if render_dir is None:
            raise HandoffValidationError("persisted composition requires a render directory")
        render_root = _safe_directory(render_dir, label="render_dir")
        verified = _verify_speech_artifacts(plan, manifest, render_root)
        manifest_id: str | None = manifest.manifest_id or manifest.computed_id()
    else:
        if manifest is not None or render_dir is not None:
            raise HandoffValidationError(
                "in-memory composition must not receive a manifest or render directory"
            )
        if not isinstance(rendered_speech, Mapping):
            raise HandoffValidationError("rendered_speech must be a mapping")
        expected = {
            (item.number, item.segment_id or item.computed_id())
            for item in plan.flow
            if isinstance(item, SpeechItem)
        }
        actual = set(rendered_speech)
        if actual != expected:
            missing = sorted(expected.difference(actual), key=repr)
            extra = sorted(actual.difference(expected), key=repr)
            raise HandoffValidationError(
                f"in-memory speech occurrences differ from RenderPlan (missing={missing}, extra={extra})"
            )
        if any(not isinstance(value, RenderedAudioBuffer) for value in rendered_speech.values()):
            raise HandoffValidationError(
                "rendered_speech values must be RenderedAudioBuffer objects"
            )
        render_root = None
        verified = {}
        manifest_id = None
    if output_policy is not None and not isinstance(output_policy, OutputPolicy):
        raise HandoffValidationError("output_policy must be an AudioCompose OutputPolicy")
    resolved_media_root = (
        _safe_directory(media_root, label="media_root") if media_root is not None else None
    )
    resolved_audio = _resolve_audio_items(
        plan.flow,
        media_root=resolved_media_root,
        media_resolver=media_resolver,
    )

    output_sample_rate = (
        output_policy.sample_rate if output_policy is not None else OutputPolicy().sample_rate
    )
    items: list[AudioClip | Silence] = []
    previous_speech_tail_seconds = 0.0
    previous_pause_credit: _PauseCreditEvidence | None = None
    previous_credit_reason = "no_preceding_speech"
    for flow_index, item in enumerate(plan.flow):
        if isinstance(item, SpeechItem):
            occurrence = (item.number, item.segment_id or item.computed_id())
            clip, previous_pause_credit = _materialize_speech(
                item,
                plan_id,
                manifest_id=manifest_id,
                verified_speech=(verified[item.number] if rendered_speech is None else None),
                rendered_audio=(
                    rendered_speech[occurrence] if rendered_speech is not None else None
                ),
                emphasis_policy=emphasis_policy,
                terminal_padding_policy=terminal_padding_policy,
                output_sample_rate=output_sample_rate,
                control_ownership=_control_ownership,
            )
            items.append(clip)
            previous_speech_tail_seconds = float(
                clip.metadata[AUDIOCOMPOSE_SPEECH_BOUNDARY_ESTIMATED_TAIL_SECONDS]
            )
        elif isinstance(item, PauseItem):
            items.append(
                _materialize_pause(
                    item,
                    plan_id,
                    flow_index,
                    preceding_tail_seconds=previous_speech_tail_seconds,
                    preceding_credit_evidence=previous_pause_credit,
                    ineligible_reason=previous_credit_reason,
                    output_sample_rate=output_sample_rate,
                )
            )
            previous_speech_tail_seconds = 0.0
            previous_pause_credit = None
            previous_credit_reason = "pause_boundary"
        elif isinstance(item, AudioItem):
            items.append(_materialize_audio(item, flow_index, plan_id, resolved_audio[flow_index]))
            previous_speech_tail_seconds = 0.0
            previous_pause_credit = None
            previous_credit_reason = "intervening_audio_item"
        else:  # RenderPlan validation should make this unreachable.
            raise HandoffValidationError(f"Unsupported RenderPlan flow item: {type(item).__name__}")
    source_metadata: dict[str, Any] = {
        RENDERPLAN_PLAN_ID: plan_id,
        RENDERPLAN_SOURCE_PLAN_ID: plan.source_plan_id,
        RENDERPLAN_PROFILE_ID: plan.render_profile_id,
        AUDIOCOMPOSE_MATERIALIZER: "renderplan.v4",
        AUDIOCOMPOSE_SPEECH_BOUNDARY_POLICY: SPEECH_BOUNDARY_POLICY_ID,
        AUDIOCOMPOSE_TERMINAL_PADDING_POLICY: TERMINAL_PADDING_POLICY_IDS[terminal_padding_policy],
        AUDIOCOMPOSE_PAUSE_TAIL_CREDIT_POLICY_SOURCE: PAUSE_TAIL_CREDIT_POLICY_ID,
    }
    if manifest_id is not None:
        source_metadata[MANIFEST_ID] = manifest_id
    if _control_ownership is not None:
        source_metadata.update(
            {
                VOICERENDER_DIAGNOSTICS_SCHEMA: _control_ownership.diagnostics_schema,
                VOICERENDER_DIAGNOSTICS_SHA256: _control_ownership.diagnostics_sha256,
                VOICERENDER_EMPHASIS_POLICY: _control_ownership.emphasis_policy,
                VOICERENDER_DEFERRED_CAPABILITIES: list(_control_ownership.deferred_capabilities),
                VOICERENDER_REALIZED_CONTROLS: sorted(_control_ownership.realized_controls),
            }
        )
    job = AudioJob(
        items=tuple(items),
        output=output_policy if output_policy is not None else OutputPolicy(),
        producer={"name": "audiocompose.renderplan-materializer", "version": __version__},
        source=source_metadata,
    )
    try:
        job.validate(verify_sources=False)
        for flow_index, flow_item in enumerate(plan.flow):
            if isinstance(flow_item, AudioItem):
                materialized_item = job.items[flow_index]
                if not isinstance(materialized_item, AudioClip):
                    raise HandoffValidationError(
                        "external RenderPlan media did not materialize as an AudioClip"
                    )
                audio, _ = materialized_item.source.load()
                validate_clip_geometry(materialized_item, audio)
    except Exception as exc:
        raise HandoffValidationError(f"Materialized AudioJob failed validation: {exc}") from exc
    return job


def load_and_materialize_renderplan_job(
    plan_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    render_dir: str | Path,
    output_policy: OutputPolicy | None = None,
    media_resolver: MediaResolver | None = None,
    media_root: str | Path | None = None,
    emphasis_policy: Literal["segment_fallback", "strict"] = "strict",
    terminal_padding_policy: TerminalPaddingPolicy = "retain_exact_zero_suffix",
) -> AudioJob:
    """Load shared-contract TOML files and materialize them as an AudioJob."""
    from renderplan import load_manifest, load_plan

    plan_location = Path(plan_path).expanduser()
    manifest_location = (
        Path(manifest_path).expanduser()
        if manifest_path is not None
        else Path(render_dir).expanduser() / MANIFEST_FILENAME
    )
    if manifest_location.is_symlink():
        raise HandoffValidationError(f"RenderManifest must not be a symlink: {manifest_location}")
    try:
        plan = load_plan(plan_location)
        manifest = load_manifest(manifest_location)
    except Exception as exc:
        raise HandoffValidationError(f"Cannot load RenderPlan handoff: {exc}") from exc
    return materialize_renderplan_job(
        plan,
        manifest,
        render_dir=render_dir,
        output_policy=output_policy,
        media_resolver=media_resolver,
        media_root=media_root,
        emphasis_policy=emphasis_policy,
        terminal_padding_policy=terminal_padding_policy,
    )


__all__ = [
    "MANIFEST_FILENAME",
    "load_and_materialize_renderplan_job",
    "materialize_renderplan_job",
]
