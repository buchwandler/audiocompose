"""AudioCompose policy for conditioning synthesized-speech boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .errors import AudioValidationError
from .wav import _as_finite_mono_float32

SPEECH_BOUNDARY_POLICY_ID = "audiocompose.trailing-silence.v7"

TerminalPaddingPolicy = Literal["preserve", "remove_exact_zero_suffix", "retain_exact_zero_suffix"]
TERMINAL_PADDING_POLICY_IDS: dict[TerminalPaddingPolicy, str] = {
    "preserve": "audiocompose.terminal-padding.preserve.v1",
    "remove_exact_zero_suffix": "audiocompose.terminal-padding.exact-zero-suffix.v1",
    "retain_exact_zero_suffix": "audiocompose.terminal-padding.retain-exact-zero-suffix.v1",
}


@dataclass(frozen=True, slots=True)
class TerminalPaddingEvidence:
    frame_count: int
    suffix_frames: int
    all_zero: bool | None
    status: Literal["verified", "inconclusive"]


def _terminal_padding_evidence(audio: np.ndarray) -> TerminalPaddingEvidence | None:
    try:
        values = np.asarray(audio)
    except (TypeError, ValueError):
        return None
    if values.ndim != 1:
        return None
    if values.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return TerminalPaddingEvidence(len(values), 0, None, "inconclusive")
    if not np.isfinite(values).all():
        return TerminalPaddingEvidence(len(values), 0, None, "inconclusive")
    suffix_start = len(values)
    while suffix_start > 0 and values[suffix_start - 1] == 0:
        suffix_start -= 1
    suffix_frames = len(values) - suffix_start
    return TerminalPaddingEvidence(
        frame_count=len(values),
        suffix_frames=suffix_frames,
        all_zero=suffix_start == 0,
        status="verified",
    )


@dataclass(frozen=True, slots=True)
class SpeechBoundaryConditioning:
    policy: str
    input_frames: int
    output_frames: int
    removed_frames: int
    removed_seconds: float
    trim_end_sample: int
    trim_confirmed: bool
    trim_silence_start_sample: int | None
    tail_estimate_confirmed: bool
    tail_estimate_start_sample: int | None
    estimated_tail_frames: int
    estimated_tail_seconds: float
    removed_tail_evidence_status: Literal["not_checked", "inconclusive", "verified"]
    removed_tail_checked: bool
    removed_tail_verified: bool
    removed_tail_head_rms: float
    removed_tail_end_rms: float
    candidates_tried: int
    applied_keep_seconds: float
    applied_floor_margin_db: float
    search_exhausted: bool
    padding_policy_id: str
    padding_suffix_start_sample: int | None
    padding_suffix_frames: int
    padding_all_zero: bool | None
    padding_removed: bool
    padding_removed_frames: int = 0
    padding_retained_frames: int = 0
    padding_creditable_frames: int = 0
    padding_evidence_status: Literal["not_checked", "inconclusive", "verified"] = "not_checked"


def condition_speech_tail(
    audio: np.ndarray,
    *,
    sample_rate: int,
    terminal_padding_policy: TerminalPaddingPolicy = "retain_exact_zero_suffix",
    terminal_padding_evidence: TerminalPaddingEvidence | None = None,
) -> tuple[np.ndarray, SpeechBoundaryConditioning]:
    """Preserve by default; optionally remove or retain an exact-zero suffix."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError("sample_rate must be a positive integer")
    if terminal_padding_policy not in (
        "preserve",
        "remove_exact_zero_suffix",
        "retain_exact_zero_suffix",
    ):
        raise AudioValidationError(
            "terminal_padding_policy must be 'preserve', 'remove_exact_zero_suffix', "
            "or 'retain_exact_zero_suffix'"
        )
    source = _as_finite_mono_float32(audio, name="speech audio")
    raw_audio = np.asarray(audio)
    if source.size == 0:
        raise AudioValidationError("speech audio must contain at least one frame")

    input_frames = int(source.size)
    padding_policy_id = TERMINAL_PADDING_POLICY_IDS[terminal_padding_policy]
    padding_suffix_start_sample = None
    padding_suffix_frames = 0
    padding_all_zero = None
    padding_removed_frames = 0
    padding_retained_frames = 0
    padding_creditable_frames = 0
    padding_evidence_status: Literal["not_checked", "inconclusive", "verified"] = "not_checked"
    output_frames = input_frames

    if terminal_padding_policy == "remove_exact_zero_suffix":
        try:
            from audiosig import analyze_terminal_padding
        except ImportError as exc:
            raise AudioValidationError(
                "remove_exact_zero_suffix requires an AudioSig release with "
                "analyze_terminal_padding"
            ) from exc
        analysis_audio = (
            raw_audio if raw_audio.dtype in (np.dtype(np.float32), np.dtype(np.float64)) else source
        )
        analysis = analyze_terminal_padding(analysis_audio)
        padding_suffix_start_sample = analysis.suffix_start_sample
        padding_suffix_frames = analysis.suffix_samples
        padding_all_zero = analysis.all_zero
        source_evidence = _terminal_padding_evidence(raw_audio)
        padding_evidence_status = (
            "verified"
            if source_evidence is not None and source_evidence.status == "verified"
            else "inconclusive"
        )
        if analysis.suffix_samples and not analysis.all_zero:
            output_frames = analysis.suffix_start_sample
        padding_removed_frames = input_frames - output_frames
        if analysis.all_zero:
            padding_retained_frames = analysis.suffix_samples

    elif terminal_padding_policy == "retain_exact_zero_suffix":
        evidence = terminal_padding_evidence
        if evidence is None:
            evidence = _terminal_padding_evidence(raw_audio)
        evidence_is_valid = (
            evidence is not None
            and evidence.status == "verified"
            and evidence.frame_count == input_frames
            and 0 <= evidence.suffix_frames <= input_frames
            and evidence.all_zero is (evidence.suffix_frames == input_frames)
            and raw_audio.dtype in (np.dtype(np.float32), np.dtype(np.float64))
            and (evidence.suffix_frames == 0 or np.all(raw_audio[-evidence.suffix_frames :] == 0))
        )
        if evidence_is_valid:
            assert evidence is not None and evidence.all_zero is not None
            padding_evidence_status = "verified"
            padding_suffix_frames = evidence.suffix_frames
            padding_suffix_start_sample = input_frames - evidence.suffix_frames
            padding_all_zero = evidence.all_zero
            keep_limit = (150 * sample_rate) // 1000
            padding_retained_frames = (
                evidence.suffix_frames
                if evidence.all_zero
                else min(evidence.suffix_frames, keep_limit)
            )
            padding_creditable_frames = 0 if evidence.all_zero else padding_retained_frames
            padding_removed_frames = evidence.suffix_frames - padding_retained_frames
            output_frames = input_frames - padding_removed_frames
        else:
            padding_evidence_status = "inconclusive"

    conditioned = np.array(source[:output_frames], copy=True, order="C")
    removed_frames = input_frames - output_frames
    return conditioned, SpeechBoundaryConditioning(
        policy=SPEECH_BOUNDARY_POLICY_ID,
        input_frames=input_frames,
        output_frames=output_frames,
        removed_frames=removed_frames,
        removed_seconds=removed_frames / sample_rate,
        trim_end_sample=output_frames,
        trim_confirmed=False,
        trim_silence_start_sample=None,
        tail_estimate_confirmed=False,
        tail_estimate_start_sample=None,
        estimated_tail_frames=0,
        estimated_tail_seconds=0.0,
        removed_tail_evidence_status="not_checked",
        removed_tail_checked=False,
        removed_tail_verified=False,
        removed_tail_head_rms=0.0,
        removed_tail_end_rms=0.0,
        candidates_tried=0,
        applied_keep_seconds=0.0,
        applied_floor_margin_db=0.0,
        search_exhausted=False,
        padding_policy_id=padding_policy_id,
        padding_suffix_start_sample=padding_suffix_start_sample,
        padding_suffix_frames=padding_suffix_frames,
        padding_all_zero=padding_all_zero,
        padding_removed=padding_removed_frames > 0,
        padding_removed_frames=padding_removed_frames,
        padding_retained_frames=padding_retained_frames,
        padding_creditable_frames=padding_creditable_frames,
        padding_evidence_status=padding_evidence_status,
    )
