from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def exact_zero_padding_api(monkeypatch):
    import audiosig

    def analyze_terminal_padding(audio: np.ndarray, *, axis: int = -1):
        values = np.asarray(audio)
        if axis not in (-1, 0) or values.ndim != 1:
            raise ValueError("test analyzer supports mono audio only")
        suffix_start = len(values)
        while suffix_start > 0 and values[suffix_start - 1] == 0:
            suffix_start -= 1
        return SimpleNamespace(
            suffix_start_sample=suffix_start,
            suffix_samples=len(values) - suffix_start,
            all_zero=bool(np.all(values == 0)),
        )

    if not hasattr(audiosig, "analyze_terminal_padding"):
        monkeypatch.setattr(
            audiosig, "analyze_terminal_padding", analyze_terminal_padding, raising=False
        )
