"""Musical-intelligence dynamics, vocal ducking, density, and tone-matching helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .const import (
    BREAKDOWN_LOW_BAND_THRESHOLD,
    BREAKDOWN_MIN_GAIN,
    BREAKDOWN_RMS_CEILING,
    CENTROID_BRIGHT_HZ,
    CENTROID_DARK_HZ,
    DEFAULT_ENABLE_ADAPTIVE_DENSITY,
    DEFAULT_ENABLE_DYNAMIC_VOLUME,
    DEFAULT_ENABLE_HUMANIZATION,
    DEFAULT_ENABLE_TONE_MATCH,
    DEFAULT_ENABLE_VOCAL_DUCKING,
    DENSITY_FULL_THRESHOLD,
    DENSITY_OFFBEAT_ACCENT_CUTOFF,
    DENSITY_SPARSE_THRESHOLD,
    DYNAMICS_MAX_GAIN,
    DYNAMICS_MIN_GAIN,
    DYNAMICS_RMS_GAMMA,
    HIGH_BAND_MASK_MAX_REDUCTION,
    HIGH_BAND_MASK_START,
    LUFS_COMPENSATION_SLOPE,
    LUFS_MAX_GAIN,
    LUFS_MIN_GAIN,
    LUFS_REFERENCE,
    SILENCE_GATE_HIGH_RMS,
    SILENCE_GATE_LOW_RMS,
    TONE_MIN_ALPHA,
    VOCAL_DUCK_MAX_REDUCTION,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .models import TrackDynamics


@dataclass(frozen=True)
class DynamicsConfig:
    """Feature flags toggling each musical-intelligence stage."""

    enable_dynamic_volume: bool = DEFAULT_ENABLE_DYNAMIC_VOLUME
    enable_vocal_ducking: bool = DEFAULT_ENABLE_VOCAL_DUCKING
    enable_adaptive_density: bool = DEFAULT_ENABLE_ADAPTIVE_DENSITY
    enable_tone_match: bool = DEFAULT_ENABLE_TONE_MATCH
    enable_humanization: bool = DEFAULT_ENABLE_HUMANIZATION


@dataclass(frozen=True)
class DynamicFrame:
    """Evaluated dynamics parameters at a single point in a track."""

    gain: float = 1.0
    density_level: float = 1.0
    tone_alpha: float = 1.0
    is_gated: bool = False


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Return a smooth C1 interpolation in ``[0.0, 1.0]`` between two edges."""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sample_curve(
    curve: tuple[float, ...], time_sec: float, duration_sec: float | None
) -> float | None:
    """Linearly interpolate a fixed-bin analysis curve at ``time_sec``."""
    if not curve or duration_sec is None or not math.isfinite(duration_sec) or duration_sec <= 0.0:
        return None
    if len(curve) == 1:
        val = curve[0]
        return float(val) if math.isfinite(val) else None
    ratio = _clamp(time_sec / duration_sec, 0.0, 1.0)
    pos = ratio * (len(curve) - 1)
    idx = int(pos)
    if idx >= len(curve) - 1:
        val = curve[-1]
        return float(val) if math.isfinite(val) else None
    frac = pos - idx
    a = curve[idx]
    b = curve[idx + 1]
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return float(a + (b - a) * frac)


def lufs_gain_scale(loudness_lufs: float | None) -> float:
    """Compute a gentle baseline overlay gain scale from track integrated LUFS."""
    if loudness_lufs is None or not math.isfinite(loudness_lufs):
        return 1.0
    # Slope < 1.0 keeps both quiet acoustic and heavily mastered rock tracks natural.
    db_delta = (loudness_lufs - LUFS_REFERENCE) * LUFS_COMPENSATION_SLOPE
    return _clamp(10.0 ** (db_delta / 20.0), LUFS_MIN_GAIN, LUFS_MAX_GAIN)


def _compute_volume_and_gate(
    rms: float | None,
    low_band: float | None,
    loudness_lufs: float | None,
) -> tuple[float, bool]:
    """Return ``(volume_gain, is_gated)`` from LUFS, RMS curve, and breakdown detection."""
    gain = lufs_gain_scale(loudness_lufs)
    if rms is None:
        return gain, False

    clamped_rms = _clamp(rms, 0.0, 1.0)
    env_gain = DYNAMICS_MIN_GAIN + (DYNAMICS_MAX_GAIN - DYNAMICS_MIN_GAIN) * (
        clamped_rms**DYNAMICS_RMS_GAMMA
    )
    gate_factor = _smoothstep(SILENCE_GATE_LOW_RMS, SILENCE_GATE_HIGH_RMS, clamped_rms)
    is_gated = clamped_rms < SILENCE_GATE_LOW_RMS
    gain *= env_gain * gate_factor

    # Soften gently during breakdowns where drums/bass drop out on a quiet passage.
    if (
        low_band is not None
        and low_band < BREAKDOWN_LOW_BAND_THRESHOLD
        and clamped_rms < BREAKDOWN_RMS_CEILING
    ):
        bass_ratio = _clamp(low_band / BREAKDOWN_LOW_BAND_THRESHOLD, 0.0, 1.0)
        gain *= BREAKDOWN_MIN_GAIN + (1.0 - BREAKDOWN_MIN_GAIN) * bass_ratio
    return gain, is_gated


def _compute_density_level(rms: float | None, low_band: float | None) -> float:
    """Estimate normalized groove energy in ``[0.0, 1.0]`` for adaptive rhythm density."""
    if rms is None and low_band is None:
        return 1.0
    if rms is None:
        assert low_band is not None
        energy = _clamp(low_band, 0.0, 1.0)
    elif low_band is None:
        energy = _clamp(rms, 0.0, 1.0)
    else:
        energy = 0.65 * _clamp(rms, 0.0, 1.0) + 0.35 * _clamp(low_band, 0.0, 1.0)
    return _smoothstep(DENSITY_SPARSE_THRESHOLD, DENSITY_FULL_THRESHOLD, energy)


def estimate_track_density(dynamics: TrackDynamics | None, time_sec: float) -> float | None:
    """Estimate normalized groove energy in ``[0.0, 1.0]`` regardless of adaptive density config."""
    if dynamics is None:
        return None
    dur = dynamics.duration_sec
    rms = sample_curve(dynamics.rms_energy, time_sec, dur)
    low_band = sample_curve(dynamics.band_rms_low, time_sec, dur)
    if rms is None and low_band is None:
        return None
    return _compute_density_level(rms, low_band)


def _compute_tone_alpha(centroid_hz: float | None) -> float:
    """Map track spectral centroid to a one-pole low-pass coefficient in ``[TONE_MIN_ALPHA, 1]``."""
    if centroid_hz is None or not math.isfinite(centroid_hz):
        return 1.0
    brightness = _smoothstep(CENTROID_DARK_HZ, CENTROID_BRIGHT_HZ, centroid_hz)
    return TONE_MIN_ALPHA + (1.0 - TONE_MIN_ALPHA) * brightness


def evaluate_dynamics(
    dynamics: TrackDynamics | None,
    time_sec: float,
    config: DynamicsConfig,
) -> DynamicFrame:
    """Evaluate dynamic gain, silence gate, groove density, and tone filter at ``time_sec``."""
    if dynamics is None:
        return DynamicFrame()

    dur = dynamics.duration_sec
    rms = sample_curve(dynamics.rms_energy, time_sec, dur)
    low_band = sample_curve(dynamics.band_rms_low, time_sec, dur)
    high_band = sample_curve(dynamics.band_rms_high, time_sec, dur)
    vocal = sample_curve(dynamics.vocal_activity, time_sec, dur)
    centroid = sample_curve(dynamics.spectral_centroid, time_sec, dur)

    gain = 1.0
    is_gated = False
    if config.enable_dynamic_volume:
        vol_gain, is_gated = _compute_volume_and_gate(rms, low_band, dynamics.loudness_lufs)
        gain *= vol_gain

    if config.enable_vocal_ducking and vocal is not None:
        clamped_vocal = _clamp(vocal, 0.0, 1.0)
        gain *= 1.0 - VOCAL_DUCK_MAX_REDUCTION * clamped_vocal

    tone_alpha = 1.0
    if config.enable_tone_match:
        tone_alpha = _compute_tone_alpha(centroid)
        if high_band is not None and high_band > HIGH_BAND_MASK_START:
            mask_t = _smoothstep(HIGH_BAND_MASK_START, 1.0, high_band)
            gain *= 1.0 - HIGH_BAND_MASK_MAX_REDUCTION * mask_t

    density_level = _compute_density_level(rms, low_band) if config.enable_adaptive_density else 1.0
    return DynamicFrame(
        gain=gain,
        density_level=density_level,
        tone_alpha=tone_alpha,
        is_gated=is_gated,
    )


def compute_density_scale(density_level: float, accent: float, *, is_on_beat: bool) -> float:
    """Scale hit velocity by section energy, thinning weak off-beats in quiet passages."""
    if is_on_beat:
        return 0.72 + 0.28 * _clamp(density_level, 0.0, 1.0)
    if accent >= DENSITY_OFFBEAT_ACCENT_CUTOFF:
        return 0.55 + 0.45 * _clamp(density_level, 0.0, 1.0)
    # Weak off-beat hits drop out cleanly during quiet verses and swell into choruses.
    return _smoothstep(0.18, 0.75, _clamp(density_level, 0.0, 1.0))


class OnePoleToneFilter:
    """Lightweight stateful stereo one-pole low-pass filter for spectral tone matching."""

    def __init__(self) -> None:
        """Initialize stereo filter state."""
        self._state_l = 0.0
        self._state_r = 0.0

    def reset(self) -> None:
        """Clear filter state on seeks, track changes, or silence."""
        self._state_l = 0.0
        self._state_r = 0.0

    def apply(self, mix: NDArray[np.float32], alpha: float) -> None:
        """Filter ``mix`` (shape ``(N, 2)``) in place when ``alpha < 0.995``."""
        if mix.shape[0] == 0:
            return
        a = _clamp(alpha, 0.05, 1.0)
        if a >= 0.995:
            self._state_l = float(mix[-1, 0])
            self._state_r = float(mix[-1, 1])
            return
        one_minus_a = 1.0 - a
        sl = self._state_l
        sr = self._state_r
        left = mix[:, 0].astype(np.float64, copy=False)
        right = mix[:, 1].astype(np.float64, copy=False)
        out_l = np.empty_like(left)
        out_r = np.empty_like(right)
        for i in range(mix.shape[0]):
            sl = a * left[i] + one_minus_a * sl
            sr = a * right[i] + one_minus_a * sr
            out_l[i] = sl
            out_r[i] = sr
        mix[:, 0] = out_l.astype(np.float32)
        mix[:, 1] = out_r.astype(np.float32)
        self._state_l = sl
        self._state_r = sr
