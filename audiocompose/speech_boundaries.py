"""AudioCompose policy for conditioning synthesized-speech boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import audiosig
import numpy as np

from .errors import AudioValidationError
from .wav import _as_finite_mono_float32

SPEECH_BOUNDARY_POLICY_ID = "audiocompose.trailing-silence.v4"

_SPEECH_TRIM_KEEP_SECONDS = 0.150
_SPEECH_TRIM_FRAME_SECONDS = 0.005
_SPEECH_TRIM_TAIL_REFERENCE_SECONDS = 0.080
_SPEECH_TRIM_MIN_SILENCE_SECONDS = 0.150
_SPEECH_TRIM_FLOOR_MARGIN_DB = 4.0
_SPEECH_TRIM_MIN_SEPARATION_DB = 18.0
_SPEECH_TRIM_TRANSITION_MARGIN_DB = 6.0

_SPEECH_TRIM_REMOVED_CHECK_SECONDS = 0.020
_SPEECH_TRIM_REMOVED_MAX_RISE_DB = 6.0

_PAUSE_CREDIT_MIN_SILENCE_SECONDS = 0.020
_PAUSE_CREDIT_MAX_SECONDS = 0.150


@dataclass(frozen=True, slots=True)
class _TrimCandidate:
    """One step of the conservative threshold ladder."""

    keep_seconds: float
    floor_margin_db: float


_TRIM_LADDER: tuple[_TrimCandidate, ...] = (
    _TrimCandidate(_SPEECH_TRIM_KEEP_SECONDS, _SPEECH_TRIM_FLOOR_MARGIN_DB),
    _TrimCandidate(0.200, _SPEECH_TRIM_FLOOR_MARGIN_DB),
    _TrimCandidate(0.250, _SPEECH_TRIM_FLOOR_MARGIN_DB),
    _TrimCandidate(0.300, _SPEECH_TRIM_FLOOR_MARGIN_DB),
    _TrimCandidate(0.300, 3.0),
    _TrimCandidate(0.300, 2.0),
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
    removed_tail_checked: bool
    removed_tail_verified: bool
    removed_tail_head_rms: float
    removed_tail_end_rms: float
    candidates_tried: int
    applied_keep_seconds: float
    applied_floor_margin_db: float
    search_exhausted: bool


def _removed_tail_levels(removed: np.ndarray, *, sample_rate: int) -> tuple[float, float]:
    """Return RMS levels at the head and end of the removed terminal region."""
    window = max(1, int(round(_SPEECH_TRIM_REMOVED_CHECK_SECONDS * sample_rate)))
    if removed.size >= 2 * window:
        head = removed[:window]
        tail = removed[-window:]
    else:
        half = max(1, removed.size // 2)
        head = removed[:half]
        tail = removed[-half:]
    head_rms = float(np.sqrt(np.mean(np.square(head.astype(np.float64, copy=False)))))
    tail_rms = float(np.sqrt(np.mean(np.square(tail.astype(np.float64, copy=False)))))
    return head_rms, tail_rms


def _removed_tail_is_floor_like(head_rms: float, tail_rms: float) -> bool:
    """A clean removal is silence at both ends: no level rise from end to head."""
    allowed_rms = tail_rms * 10.0 ** (_SPEECH_TRIM_REMOVED_MAX_RISE_DB / 20.0)
    return head_rms <= allowed_rms


def condition_speech_tail(
    audio: np.ndarray,
    *,
    sample_rate: int,
) -> tuple[np.ndarray, SpeechBoundaryConditioning]:
    """Trim terminal padding and estimate the retained speech tail.

    Candidate trims walk a conservative threshold ladder. Each candidate's
    removed region is verified before the candidate is applied: it must be
    silence-like at both ends (head RMS not above end RMS by more than
    ``_SPEECH_TRIM_REMOVED_MAX_RISE_DB``). The first passing candidate is
    applied; a confirmed trim whose removed region starts louder than it ends
    moves the search to the next, more conservative candidate. An unconfirmed
    candidate ends the search with the full source preserved (later candidates
    confirm at most as often). When no candidate passes, the full source is
    preserved and the tail estimate fails closed to zero.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError("sample_rate must be a positive integer")
    source = _as_finite_mono_float32(audio, name="speech audio")
    if source.size == 0:
        raise AudioValidationError("speech audio must contain at least one frame")

    input_frames = int(source.size)
    removed_tail_checked = False
    removed_tail_verified = False
    removed_tail_head_rms = 0.0
    removed_tail_end_rms = 0.0
    candidates_tried = 0
    check_failed = False

    applied: _TrimCandidate | None = None
    conditioned = np.array(source, copy=True, order="C")
    trim_end_sample = input_frames
    trim_confirmed = False
    trim_silence_start_sample: int | None = None
    search_exhausted = False

    for candidate in _TRIM_LADDER:
        candidates_tried += 1
        candidate_audio, trim_analysis = audiosig.trim_terminal_silence(
            source,
            sample_rate=sample_rate,
            keep_seconds=candidate.keep_seconds,
            frame_seconds=_SPEECH_TRIM_FRAME_SECONDS,
            tail_reference_seconds=_SPEECH_TRIM_TAIL_REFERENCE_SECONDS,
            min_silence_seconds=_SPEECH_TRIM_MIN_SILENCE_SECONDS,
            floor_margin_db=candidate.floor_margin_db,
            min_separation_db=_SPEECH_TRIM_MIN_SEPARATION_DB,
            transition_margin_db=_SPEECH_TRIM_TRANSITION_MARGIN_DB,
        )
        if not trim_analysis.confirmed:
            break
        candidate_audio = np.ascontiguousarray(candidate_audio, dtype=np.float32)
        removed_source = source[trim_analysis.trim_end_sample :]
        if removed_source.size == 0:
            applied = candidate
            conditioned = candidate_audio
            trim_end_sample = int(trim_analysis.trim_end_sample)
            trim_confirmed = True
            trim_silence_start_sample = trim_analysis.silence_start_sample
            break
        head_rms, tail_rms = _removed_tail_levels(removed_source, sample_rate=sample_rate)
        removed_tail_checked = True
        removed_tail_head_rms = head_rms
        removed_tail_end_rms = tail_rms
        removed_tail_verified = _removed_tail_is_floor_like(head_rms, tail_rms)
        if not removed_tail_verified:
            check_failed = True
            continue
        applied = candidate
        conditioned = candidate_audio
        trim_end_sample = int(trim_analysis.trim_end_sample)
        trim_confirmed = True
        trim_silence_start_sample = trim_analysis.silence_start_sample
        break
    else:
        search_exhausted = True

    if applied is not None:
        credit_floor_margin_db = applied.floor_margin_db
    else:
        credit_floor_margin_db = _SPEECH_TRIM_FLOOR_MARGIN_DB
    credit_analysis = audiosig.analyze_terminal_silence(
        source,
        sample_rate=sample_rate,
        frame_seconds=_SPEECH_TRIM_FRAME_SECONDS,
        tail_reference_seconds=_SPEECH_TRIM_TAIL_REFERENCE_SECONDS,
        min_silence_seconds=_PAUSE_CREDIT_MIN_SILENCE_SECONDS,
        floor_margin_db=credit_floor_margin_db,
        min_separation_db=_SPEECH_TRIM_MIN_SEPARATION_DB,
        transition_margin_db=_SPEECH_TRIM_TRANSITION_MARGIN_DB,
    )
    tail_estimate_confirmed = bool(credit_analysis.confirmed)
    tail_estimate_start_sample = credit_analysis.silence_start_sample
    estimated_tail_frames = 0
    if applied is None and (check_failed or search_exhausted):
        # The boundary detector proved unreliable; fail closed with no credit.
        tail_estimate_confirmed = False
    elif credit_analysis.confirmed and credit_analysis.silence_start_sample is not None:
        estimated_tail_frames = max(
            0,
            trim_end_sample - credit_analysis.silence_start_sample,
        )
        estimated_tail_frames = min(
            estimated_tail_frames,
            round(_PAUSE_CREDIT_MAX_SECONDS * sample_rate),
            trim_end_sample,
        )

    output_frames = int(conditioned.size)
    removed_frames = input_frames - output_frames
    return conditioned, SpeechBoundaryConditioning(
        policy=SPEECH_BOUNDARY_POLICY_ID,
        input_frames=input_frames,
        output_frames=output_frames,
        removed_frames=removed_frames,
        removed_seconds=removed_frames / sample_rate,
        trim_end_sample=trim_end_sample,
        trim_confirmed=trim_confirmed,
        trim_silence_start_sample=trim_silence_start_sample,
        tail_estimate_confirmed=tail_estimate_confirmed,
        tail_estimate_start_sample=tail_estimate_start_sample,
        estimated_tail_frames=estimated_tail_frames,
        estimated_tail_seconds=estimated_tail_frames / sample_rate,
        removed_tail_checked=removed_tail_checked,
        removed_tail_verified=removed_tail_verified,
        removed_tail_head_rms=removed_tail_head_rms,
        removed_tail_end_rms=removed_tail_end_rms,
        candidates_tried=candidates_tried,
        applied_keep_seconds=applied.keep_seconds if applied is not None else 0.0,
        applied_floor_margin_db=applied.floor_margin_db if applied is not None else 0.0,
        search_exhausted=search_exhausted,
    )
