"""AudioCompose policy for conditioning synthesized-speech boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .errors import AudioValidationError
from .wav import _as_finite_mono_float32

SPEECH_BOUNDARY_POLICY_ID = "audiocompose.trailing-silence.v6"

TerminalPaddingPolicy = Literal["preserve", "remove_exact_zero_suffix"]
TERMINAL_PADDING_POLICY_IDS: dict[TerminalPaddingPolicy, str] = {
    "preserve": "audiocompose.terminal-padding.preserve.v1",
    "remove_exact_zero_suffix": "audiocompose.terminal-padding.exact-zero-suffix.v1",
}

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


def condition_speech_tail(
    audio: np.ndarray,
    *,
    sample_rate: int,
    terminal_padding_policy: TerminalPaddingPolicy = "preserve",
) -> tuple[np.ndarray, SpeechBoundaryConditioning]:
    """Preserve by default; optionally remove an exact-zero terminal suffix.

    Detector confidence, amplitude ratios, and endpoint levels do not establish
    that a terminal region contains no speech. Until a separately evaluated and
    explicit silence contract is available, neither trimming nor pause credit is
    inferred from the source audio.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError("sample_rate must be a positive integer")
    if terminal_padding_policy not in ("preserve", "remove_exact_zero_suffix"):
        raise AudioValidationError(
            "terminal_padding_policy must be 'preserve' or 'remove_exact_zero_suffix'"
        )
    source = _as_finite_mono_float32(audio, name="speech audio")
    if source.size == 0:
        raise AudioValidationError("speech audio must contain at least one frame")

    input_frames = int(source.size)
    padding_policy_id = TERMINAL_PADDING_POLICY_IDS[terminal_padding_policy]
    padding_suffix_start_sample = None
    padding_suffix_frames = 0
    padding_all_zero = None
    output_frames = input_frames
    if terminal_padding_policy == "remove_exact_zero_suffix":
        try:
            from audiosig import analyze_terminal_padding
        except ImportError as exc:
            raise AudioValidationError(
                "remove_exact_zero_suffix requires an AudioSig release with "
                "analyze_terminal_padding"
            ) from exc
        raw_audio = np.asarray(audio)
        analysis_audio = (
            raw_audio
            if raw_audio.dtype in (np.dtype(np.float32), np.dtype(np.float64))
            else source
        )
        analysis = analyze_terminal_padding(analysis_audio)
        padding_suffix_start_sample = analysis.suffix_start_sample
        padding_suffix_frames = analysis.suffix_samples
        padding_all_zero = analysis.all_zero
        if analysis.suffix_samples and not analysis.all_zero:
            output_frames = analysis.suffix_start_sample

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
        padding_removed=removed_frames > 0,
    )
