"""AudioCompose policy for conditioning synthesized-speech boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .errors import AudioValidationError
from .wav import _as_finite_mono_float32

SPEECH_BOUNDARY_POLICY_ID = "audiocompose.trailing-silence.v5"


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


def condition_speech_tail(
    audio: np.ndarray,
    *,
    sample_rate: int,
) -> tuple[np.ndarray, SpeechBoundaryConditioning]:
    """Preserve the complete source when no reliable silence evidence exists.

    Detector confidence, amplitude ratios, and endpoint levels do not establish
    that a terminal region contains no speech. Until a separately evaluated and
    explicit silence contract is available, neither trimming nor pause credit is
    inferred from the source audio.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError("sample_rate must be a positive integer")
    source = _as_finite_mono_float32(audio, name="speech audio")
    if source.size == 0:
        raise AudioValidationError("speech audio must contain at least one frame")

    input_frames = int(source.size)
    preserved = np.array(source, copy=True, order="C")
    return preserved, SpeechBoundaryConditioning(
        policy=SPEECH_BOUNDARY_POLICY_ID,
        input_frames=input_frames,
        output_frames=input_frames,
        removed_frames=0,
        removed_seconds=0.0,
        trim_end_sample=input_frames,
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
    )
