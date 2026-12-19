from __future__ import annotations

from dataclasses import replace

import audiosig
import numpy as np
import pytest

from audiocompose.errors import AudioValidationError
from audiocompose.speech_boundaries import (
    condition_speech_tail,
)


def test_clean_looking_terminal_padding_is_preserved_without_explicit_contract() -> None:
    sample_rate = 1_000
    audio = np.concatenate(
        (
            np.zeros(200, dtype=np.float32),
            np.full(300, 0.5, dtype=np.float32),
            np.zeros(400, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.input_frames == len(audio)
    assert result.output_frames == len(audio)
    assert result.trim_end_sample == len(audio)
    assert result.trim_confirmed is False
    assert result.removed_frames == 0
    assert result.tail_estimate_confirmed is False
    assert result.estimated_tail_frames == 0


def test_low_level_flat_tail_is_preserved_without_pause_credit() -> None:
    audio = np.concatenate(
        (
            np.full(300, 0.5, dtype=np.float32),
            np.full(100, 0.0001, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_confirmed is False
    assert result.removed_frames == 0
    assert result.tail_estimate_confirmed is False
    assert result.estimated_tail_frames == 0


def test_long_flat_tail_is_preserved_without_capped_pause_credit() -> None:
    audio = np.concatenate(
        (
            np.full(300, 0.5, dtype=np.float32),
            np.full(400, 0.0001, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_confirmed is False
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.estimated_tail_frames == 0
    assert result.estimated_tail_seconds == 0


def test_no_confirmed_activity_preserves_silence_and_uncertain_audio() -> None:
    sample_rate = 1_000
    for audio in (
        np.zeros(1_000, dtype=np.float32),
        np.full(1_000, 1e-4, dtype=np.float32),
    ):
        conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

        np.testing.assert_array_equal(conditioned, audio)
        assert result.output_frames == len(audio)
        assert result.removed_frames == 0
        assert result.trim_end_sample == len(audio)
        assert result.estimated_tail_frames == 0
        assert result.estimated_tail_seconds == 0
        assert conditioned.flags.c_contiguous


def test_detector_confirmation_alone_does_not_authorize_pause_credit(monkeypatch) -> None:
    analyze = audiosig.analyze_terminal_silence

    def falsely_confirmed(*args, **kwargs):
        return replace(
            analyze(*args, **kwargs),
            confirmed=True,
            silence_start_sample=300,
        )

    monkeypatch.setattr(audiosig, "analyze_terminal_silence", falsely_confirmed)
    audio = np.concatenate(
        (np.full(300, 0.5, dtype=np.float32), np.full(400, 0.0001, dtype=np.float32))
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_confirmed is False
    assert result.removed_frames == 0
    assert result.estimated_tail_frames == 0
    assert result.estimated_tail_seconds == 0


def test_audio_active_through_eof_is_not_trimmed() -> None:
    audio = np.full(1_000, 0.5, dtype=np.float32)

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.removed_frames == 0
    assert result.trim_end_sample == len(audio)
    assert result.estimated_tail_frames == 0
    assert result.estimated_tail_seconds == 0


def test_short_resumed_speech_after_internal_pause_is_preserved() -> None:
    sample_rate = 1_000
    audio = np.concatenate(
        (
            np.full(200, 0.5, dtype=np.float32),
            np.zeros(150, dtype=np.float32),
            np.full(60, 0.25, dtype=np.float32),
            np.zeros(300, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.estimated_tail_frames == 0


def test_noncontiguous_input_returns_contiguous_buffer() -> None:
    audio = np.zeros(2_000, dtype=np.float32)[::2]
    assert not audio.flags.c_contiguous

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    assert conditioned.flags.c_contiguous
    np.testing.assert_array_equal(conditioned, audio)
    assert result.input_frames == len(audio)


@pytest.mark.parametrize("sample_rate", [0, -1, True])
def test_rejects_invalid_sample_rate(sample_rate: int) -> None:
    with pytest.raises(AudioValidationError, match="sample_rate must be a positive integer"):
        condition_speech_tail(np.ones(10, dtype=np.float32), sample_rate=sample_rate)


@pytest.mark.parametrize(
    "audio",
    [
        np.ones((2, 10), dtype=np.float32),
        np.array([0.0, np.nan], dtype=np.float32),
        np.array([], dtype=np.float32),
    ],
)
def test_rejects_invalid_speech_audio(audio: np.ndarray) -> None:
    with pytest.raises(AudioValidationError):
        condition_speech_tail(audio, sample_rate=1_000)


def test_decaying_speech_like_tail_is_preserved_without_silence_evidence() -> None:
    sample_rate = 1_000
    audio = np.concatenate(
        (
            np.full(400, 0.5, dtype=np.float32),
            np.full(250, 0.02, dtype=np.float32),
            np.full(40, 0.001, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    # Synthetic levels are a regression fixture, not a claim about real speech.
    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_confirmed is False
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.estimated_tail_frames == 0
    assert result.estimated_tail_seconds == 0


def test_matching_removed_tail_levels_do_not_verify_silence() -> None:
    sample_rate = 1_000
    audio = np.concatenate(
        (
            np.full(400, 0.5, dtype=np.float32),
            np.full(400, 0.001, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_confirmed is False
    assert result.removed_frames == 0
    assert result.removed_tail_verified is False
    assert result.estimated_tail_frames == 0


def test_speech_like_decay_preserves_full_audio_when_no_silence_is_proven() -> None:
    sample_rate = 1_000
    audio = np.concatenate(
        (
            np.full(400, 0.5, dtype=np.float32),
            np.full(300, 0.02, dtype=np.float32),
            np.linspace(0.02, 0.001, 30, dtype=np.float32),
        )
    )

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    np.testing.assert_array_equal(conditioned, audio)
    assert conditioned.flags.c_contiguous
    assert result.trim_confirmed is False
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.removed_tail_verified is False
    assert result.tail_estimate_confirmed is False
    assert result.estimated_tail_frames == 0


@pytest.mark.parametrize("sample_rate", [1_000, 8_000])
@pytest.mark.parametrize("tail_kind", ["flat", "noisy_floor"])
def test_ambiguous_flat_or_noisy_tail_is_preserved(sample_rate: int, tail_kind: str) -> None:
    tail_frames = round(0.3 * sample_rate)
    if tail_kind == "flat":
        tail = np.full(tail_frames, 0.02, dtype=np.float32)
    else:
        rng = np.random.default_rng(42)
        tail = rng.normal(0, 0.002, tail_frames).astype(np.float32)
    audio = np.concatenate((np.full(round(0.3 * sample_rate), 0.5, dtype=np.float32), tail))

    conditioned, result = condition_speech_tail(audio, sample_rate=sample_rate)

    # Synthetic levels/noise exercise ambiguity; they are not labeled recordings.
    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.estimated_tail_frames == 0
    assert result.estimated_tail_seconds == 0


def test_equal_endpoint_levels_cannot_hide_speech_in_removed_region(monkeypatch) -> None:
    from types import SimpleNamespace

    def propose_trim(audio, **kwargs):
        return audio[:900], SimpleNamespace(
            confirmed=True,
            trim_end_sample=900,
            silence_start_sample=300,
        )

    monkeypatch.setattr(audiosig, "trim_terminal_silence", propose_trim)
    audio = np.full(1_200, 0.001, dtype=np.float32)
    audio[:300] = 0.5
    audio[1_000:1_040] = 0.02  # Synthetic speech-like energy inside the proposed removal.

    conditioned, result = condition_speech_tail(audio, sample_rate=1_000)

    np.testing.assert_array_equal(conditioned, audio)
    assert result.trim_end_sample == len(audio)
    assert result.removed_frames == 0
    assert result.removed_tail_verified is False
    assert result.estimated_tail_frames == 0



def test_exact_zero_suffix_policy_removes_suffix_and_records_metadata(
    exact_zero_padding_api,
) -> None:
    audio = np.array([0.5, 0.25, 0.0, -0.0, 0.0], dtype=np.float32)

    conditioned, result = condition_speech_tail(
        audio,
        sample_rate=1_000,
        terminal_padding_policy="remove_exact_zero_suffix",
    )

    np.testing.assert_array_equal(conditioned, audio[:2])
    assert result.input_frames == 5
    assert result.output_frames == 2
    assert result.removed_frames == 3
    assert result.removed_seconds == 0.003
    assert result.padding_suffix_start_sample == 2
    assert result.padding_suffix_frames == 3
    assert result.padding_all_zero is False
    assert result.padding_removed is True
    assert result.trim_confirmed is False
    assert result.estimated_tail_frames == 0


def test_exact_zero_suffix_policy_keeps_all_zero_clip(exact_zero_padding_api) -> None:
    audio = np.zeros(5, dtype=np.float32)

    conditioned, result = condition_speech_tail(
        audio,
        sample_rate=1_000,
        terminal_padding_policy="remove_exact_zero_suffix",
    )

    np.testing.assert_array_equal(conditioned, audio)
    assert result.output_frames == 5
    assert result.removed_frames == 0
    assert result.padding_suffix_start_sample == 0
    assert result.padding_suffix_frames == 5
    assert result.padding_all_zero is True
    assert result.padding_removed is False


def test_exact_zero_suffix_policy_preserves_float64_subnormal_sample(
    exact_zero_padding_api,
) -> None:
    subnormal = np.nextafter(np.float64(0), np.float64(1))
    audio = np.array([0.5, subnormal, 0.0], dtype=np.float64)

    conditioned, result = condition_speech_tail(
        audio,
        sample_rate=1_000,
        terminal_padding_policy="remove_exact_zero_suffix",
    )

    assert len(conditioned) == 2
    assert result.padding_suffix_start_sample == 2
    assert result.padding_suffix_frames == 1
    assert result.padding_all_zero is False
    assert result.removed_frames == 1
