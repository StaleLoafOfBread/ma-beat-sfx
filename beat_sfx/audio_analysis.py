"""Reusable pure-NumPy audio analysis helpers for onset and peak detection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .const import (
    AUDIO_ANALYSIS_MIN_RMS,
    DEFAULT_PEAK_RMS_WINDOW_MS,
    DEFAULT_PEAK_SEARCH_AFTER_MS,
    DEFAULT_PEAK_SEARCH_BEFORE_MS,
    MS_PER_SECOND,
    SAMPLE_AUTO_ANCHOR_RMS_MS,
    SAMPLE_AUTO_ANCHOR_THRESHOLD_RATIO,
    SAMPLE_AUTO_ANCHOR_WINDOW_MS,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def to_mono(samples: NDArray[np.float32]) -> NDArray[np.float64]:
    """
    Collapse 1-D or 2-D ``(frames, channels)`` audio to mono ``float64``.

    :param samples: Input PCM samples as a 1-D mono or 2-D multi-channel array.
    """
    if samples.ndim > 1:
        return np.asarray(np.mean(samples, axis=1, dtype=np.float64), dtype=np.float64)
    return samples.astype(np.float64)


def sliding_rms(
    samples: NDArray[np.float32],
    sample_rate: int,
    window_ms: float,
) -> NDArray[np.float64]:
    """
    Compute the centered sliding-window RMS envelope of an audio buffer.

    :param samples: Input 1-D mono or 2-D multi-channel float32 audio.
    :param sample_rate: Sample rate in Hz.
    :param window_ms: RMS averaging window length in milliseconds.
    """
    if samples.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float64)
    mono = to_mono(samples)
    window_samples = min(mono.size, max(1, round(window_ms * sample_rate / MS_PER_SECOND)))
    kernel = np.ones(window_samples, dtype=np.float64) / float(window_samples)
    return np.asarray(np.sqrt(np.convolve(mono * mono, kernel, mode="same")), dtype=np.float64)


def find_rms_peak_sample(  # noqa: PLR0913
    samples: NDArray[np.float32],
    sample_rate: int,
    *,
    window_ms: float,
    start_sample: int = 0,
    end_sample: int | None = None,
    min_rms: float = AUDIO_ANALYSIS_MIN_RMS,
) -> int | None:
    """
    Locate the sample index of the peak sliding RMS within a bounded window.

    :param samples: Input 1-D mono or 2-D multi-channel float32 audio.
    :param sample_rate: Sample rate in Hz.
    :param window_ms: RMS averaging window length in milliseconds.
    :param start_sample: Inclusive start index of the search slice.
    :param end_sample: Exclusive end index of the search slice (defaults to buffer end).
    :param min_rms: Minimum RMS threshold required to return a peak.
    """
    rms = sliding_rms(samples, sample_rate, window_ms)
    if rms.size == 0:
        return None
    lo = max(0, start_sample)
    hi = rms.size if end_sample is None else min(rms.size, end_sample)
    if hi <= lo:
        return None
    rel_peak = int(np.argmax(rms[lo:hi]))
    peak_idx = lo + rel_peak
    if float(rms[peak_idx]) <= min_rms:
        return None
    return peak_idx


def detect_peak_anchor(  # noqa: PLR0913
    samples: NDArray[np.float32],
    sample_rate: int,
    nominal_anchor: int,
    *,
    rms_window_ms: float = DEFAULT_PEAK_RMS_WINDOW_MS,
    search_before_ms: float = DEFAULT_PEAK_SEARCH_BEFORE_MS,
    search_after_ms: float = DEFAULT_PEAK_SEARCH_AFTER_MS,
) -> int:
    """
    Refine ``nominal_anchor`` to the nearest measured sliding-RMS peak.

    Falls back to ``nominal_anchor`` when the search slice is empty or silent.

    :param samples: Input 1-D mono or 2-D multi-channel float32 audio.
    :param sample_rate: Sample rate in Hz.
    :param nominal_anchor: Expected anchor sample index.
    :param rms_window_ms: RMS averaging window length in milliseconds.
    :param search_before_ms: Maximum offset to search before ``nominal_anchor``.
    :param search_after_ms: Maximum offset to search after ``nominal_anchor``.
    """
    if samples.size == 0 or sample_rate <= 0:
        return nominal_anchor
    before = max(0, round(search_before_ms * sample_rate / MS_PER_SECOND))
    after = max(0, round(search_after_ms * sample_rate / MS_PER_SECOND))
    num_frames = samples.shape[0]
    lo = max(1, nominal_anchor - before)
    hi = min(num_frames, nominal_anchor + after + 1)
    peak_idx = find_rms_peak_sample(
        samples,
        sample_rate,
        window_ms=rms_window_ms,
        start_sample=lo,
        end_sample=hi,
    )
    return nominal_anchor if peak_idx is None else peak_idx


def detect_onset_anchor(
    samples: NDArray[np.float32],
    sample_rate: int,
    *,
    search_window_ms: float = SAMPLE_AUTO_ANCHOR_WINDOW_MS,
    rms_window_ms: float = SAMPLE_AUTO_ANCHOR_RMS_MS,
    threshold_ratio: float = SAMPLE_AUTO_ANCHOR_THRESHOLD_RATIO,
) -> int:
    """
    Locate the perceptual onset anchor in the opening window of an audio buffer.

    Walks backward from the opening sliding-RMS peak until energy drops below
    ``threshold_ratio`` times the peak value.

    :param samples: Input 1-D mono or 2-D multi-channel float32 audio.
    :param sample_rate: Sample rate in Hz.
    :param search_window_ms: Opening duration to analyze in milliseconds.
    :param rms_window_ms: RMS averaging window length in milliseconds.
    :param threshold_ratio: Fraction of peak RMS defining the onset edge.
    """
    if samples.size == 0 or sample_rate <= 0:
        return 0
    num_frames = samples.shape[0]
    window_len = min(num_frames, max(1, round(search_window_ms * sample_rate / MS_PER_SECOND)))
    rms = sliding_rms(samples[:window_len], sample_rate, rms_window_ms)
    if rms.size == 0:
        return 0
    peak_idx = int(np.argmax(rms))
    peak_val = float(rms[peak_idx])
    if peak_val <= AUDIO_ANALYSIS_MIN_RMS:
        return 0
    threshold = threshold_ratio * peak_val
    anchor = peak_idx
    while anchor > 0 and float(rms[anchor - 1]) >= threshold:
        anchor -= 1
    return anchor
