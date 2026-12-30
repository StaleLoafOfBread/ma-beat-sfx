"""Unit tests for reusable pure-NumPy audio analysis helpers."""

from __future__ import annotations

import numpy as np
import pytest

from beat_sfx.audio_analysis import (
    detect_onset_anchor,
    detect_peak_anchor,
    find_rms_peak_sample,
    sliding_rms,
    to_mono,
)

SAMPLE_RATE = 1000


def test_to_mono_passthrough_and_stereo_average() -> None:
    """1-D input converts to float64 and 2-D stereo input averages channels."""
    mono_in = np.array([0.25, -0.5, 1.0], dtype=np.float32)
    mono_out = to_mono(mono_in)
    assert mono_out.dtype == np.float64
    assert mono_out.shape == (3,)
    np.testing.assert_allclose(mono_out, [0.25, -0.5, 1.0])

    stereo_in = np.array([[0.2, 0.8], [-0.4, 0.4]], dtype=np.float32)
    stereo_out = to_mono(stereo_in)
    assert stereo_out.dtype == np.float64
    np.testing.assert_allclose(stereo_out, [0.5, 0.0])


def test_sliding_rms_empty_and_constant_signal() -> None:
    """Empty inputs return empty arrays and constant signals match their amplitude."""
    empty = np.zeros(0, dtype=np.float32)
    assert sliding_rms(empty, SAMPLE_RATE, 10.0).size == 0
    assert sliding_rms(np.ones(100, dtype=np.float32), 0, 10.0).size == 0

    const_sig = np.full(100, 0.5, dtype=np.float32)
    rms = sliding_rms(const_sig, SAMPLE_RATE, 10.0)
    assert rms.shape == (100,)
    np.testing.assert_allclose(rms[10:90], 0.5, atol=1e-6)


def test_find_rms_peak_sample_locates_burst_and_ignores_silence() -> None:
    """Peak search finds the burst center inside a sub-window and returns None on silence."""
    silence = np.zeros(200, dtype=np.float32)
    assert find_rms_peak_sample(silence, SAMPLE_RATE, window_ms=10.0) is None

    sig = np.zeros(200, dtype=np.float32)
    sig[120:130] = 0.8
    peak = find_rms_peak_sample(
        sig,
        SAMPLE_RATE,
        window_ms=10.0,
        start_sample=100,
        end_sample=160,
    )
    assert peak is not None
    assert abs(peak - 125) <= 2


def test_detect_peak_anchor_mono_stereo_and_silence_fallback() -> None:
    """Peak anchor tracks shifted bursts for mono/stereo and falls back on silence."""
    silence = np.zeros(200, dtype=np.float32)
    assert detect_peak_anchor(silence, SAMPLE_RATE, nominal_anchor=80) == 80

    mono_sig = np.zeros(200, dtype=np.float32)
    mono_sig[95:105] = 0.9
    mono_anchor = detect_peak_anchor(
        mono_sig,
        SAMPLE_RATE,
        nominal_anchor=80,
        rms_window_ms=10.0,
        search_before_ms=10.0,
        search_after_ms=35.0,
    )
    assert abs(mono_anchor - 100) <= 2

    stereo_sig = np.zeros((200, 2), dtype=np.float32)
    stereo_sig[95:105, 0] = 0.9
    stereo_anchor = detect_peak_anchor(
        stereo_sig,
        SAMPLE_RATE,
        nominal_anchor=80,
        rms_window_ms=10.0,
        search_before_ms=10.0,
        search_after_ms=35.0,
    )
    assert abs(stereo_anchor - 100) <= 2


def test_detect_onset_anchor_finds_rising_edge_and_handles_silence() -> None:
    """Onset anchor steps back to the threshold crossing before the opening RMS peak."""
    silence = np.zeros(200, dtype=np.float32)
    assert detect_onset_anchor(silence, SAMPLE_RATE) == 0

    sig = np.zeros(200, dtype=np.float32)
    sig[20:40] = np.linspace(0.0, 1.0, 20, dtype=np.float32)
    sig[40:70] = 1.0
    anchor = detect_onset_anchor(
        sig,
        SAMPLE_RATE,
        search_window_ms=120.0,
        rms_window_ms=6.0,
        threshold_ratio=0.5,
    )
    assert 20 <= anchor <= 35
    assert anchor == pytest.approx(30, abs=4)
