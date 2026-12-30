"""Pure-NumPy DSP synthesis engines for Beat SFX."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from .audio_analysis import detect_peak_anchor
from .const import (
    COWBELL_DECAY_MS,
    COWBELL_FREQ_HIGH_HZ,
    COWBELL_FREQ_LOW_HZ,
    COWBELL_NOISE_MIX,
    COWBELL_PITCH_ENV_MS,
    COWBELL_PITCH_ENV_PCT,
    COWBELL_SHELL_MODES,
    COWBELL_STICK_CLICK_HZ,
    COWBELL_STICK_DECAY_MS,
    COWBELL_STICK_MIX,
    DEFAULT_FM_DECAY_MS,
    DEFAULT_FM_FREQ_HZ,
    DEFAULT_FM_MOD_DECAY_MS,
    DEFAULT_FM_MOD_INDEX,
    DEFAULT_FM_RATIO,
    DEFAULT_MAX_TEMPO_SCALE,
    DEFAULT_MIN_TEMPO_SCALE,
    DEFAULT_OSC_ATTACK_MS,
    DEFAULT_OSC_DECAY_MS,
    DEFAULT_OSC_FREQ_HZ,
    DEFAULT_OSC_HOLD_MS,
    DEFAULT_OSC_RELEASE_MS,
    DEFAULT_OSC_SUSTAIN,
    DEFAULT_RAIN_PULSE_DURATION_MS,
    DEFAULT_RAMP_FLOOR,
    DEFAULT_RAMP_POWER,
    DEFAULT_REED_DURATION_MS,
    DEFAULT_REED_FORMANTS,
    DEFAULT_REED_FREQ_HZ,
    DEFAULT_SLEIGH_BRIGHTNESS,
    DEFAULT_SLEIGH_POOL_SIZE,
    DEFAULT_SLEIGH_PRE_SHAKE_MS,
    DEFAULT_SLEIGH_SHAKE_MS,
    DEFAULT_SLEIGH_TAIL_MS,
    DEFAULT_TAIL_FADE_MS,
    DEFAULT_TEMPO_REFERENCE_BPM,
    DEFAULT_THUNDER_CRACK_MS,
    DEFAULT_THUNDER_DURATION_MS,
    DRUM_CLAP_BURST_DECAY_MS,
    DRUM_CLAP_BURST_OFFSETS_MS,
    DRUM_CLAP_TAIL_DECAY_MS,
    DRUM_KICK_AMP_DECAY_MS,
    DRUM_KICK_END_HZ,
    DRUM_KICK_PITCH_DECAY_MS,
    DRUM_KICK_START_HZ,
    DRUM_SHAKER_DURATION_MS,
    MAX_ACCENT,
    MIN_ACCENT,
    MS_PER_SECOND,
    NORMALIZATION_CEILING,
    PHISEM_COLLISION_SCALE,
    PHISEM_REF_SAMPLE_RATE,
    REED_KEY_SYNC_MAX_HZ,
    REED_KEY_SYNC_MIN_HZ,
    SLEIGH_PHISEM_FREQUENCIES_HZ,
    SLEIGH_PHISEM_GAINS,
    SLEIGH_PHISEM_NUM_BELLS_MAX,
    SLEIGH_PHISEM_NUM_BELLS_MIN,
    SLEIGH_PHISEM_RADIUS_44K,
    SLEIGH_PHISEM_SOUND_DECAY_44K,
    SLEIGH_PHISEM_VARY_FACTOR,
    SLEIGH_WARM_FAST_DECAY_SEC,
    SLEIGH_WARM_FAST_WEIGHT,
    SLEIGH_WARM_FREQUENCIES_HZ,
    SLEIGH_WARM_GAINS,
    SLEIGH_WARM_NUM_BELLS_MAX,
    SLEIGH_WARM_NUM_BELLS_MIN,
    SLEIGH_WARM_RADIUS_44K,
    SLEIGH_WARM_SOUND_DECAY_44K,
    SLEIGH_WARM_TAIL_DECAY_SEC,
    SLEIGH_WARM_TAIL_WEIGHT,
    SLEIGH_WARM_VARY_FACTOR,
    WOODBLOCK_DECAY_MS,
    WOODBLOCK_DEFAULT_FREQ_HZ,
)
from .models import RenderBuffer

_TWO_PI = 2.0 * math.pi
_MIN_EPS = 1e-6


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp a float to the inclusive interval ``[low, high]``."""
    return max(low, min(high, value))


def _ms_to_samples(ms: float, sample_rate: int) -> int:
    """Convert milliseconds to a non-negative integer sample count."""
    return max(0, round(ms * sample_rate / MS_PER_SECOND))


def _normalize(samples: NDArray[np.float32], target_peak: float) -> NDArray[np.float32]:
    """Normalize finite audio to ``target_peak`` without amplifying near-silence."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= _MIN_EPS:
        return np.zeros_like(samples, dtype=np.float32)
    scale = target_peak / peak
    return np.asarray(samples * scale, dtype=np.float32)


def _highpass_diff(samples: NDArray[np.float32], mix: float = 1.0) -> NDArray[np.float32]:
    """Apply a lightweight first-order high-pass filter using finite differences."""
    if samples.size == 0:
        return samples
    diff = np.empty_like(samples)
    diff[0] = samples[0]
    diff[1:] = samples[1:] - samples[:-1]
    return np.asarray((1.0 - mix) * samples + mix * diff, dtype=np.float32)


def _bandpass_noise(
    num_samples: int,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Generate FFT-shaped band-pass white noise."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    raw = rng.standard_normal(num_samples).astype(np.float64)
    spectrum = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
    # Smooth cosine-tapered passband avoids harsh ringing from brick-wall cuts.
    nyquist = sample_rate * 0.5
    low = max(20.0, min(low_hz, nyquist * 0.95))
    high = max(low + 20.0, min(high_hz, nyquist))
    mask = np.zeros_like(freqs)
    inside = (freqs >= low) & (freqs <= high)
    if np.any(inside):
        width = max(high - low, 1.0)
        norm = (freqs[inside] - low) / width
        mask[inside] = np.sin(np.pi * norm) ** 0.5
    shaped = np.fft.irfft(spectrum * mask, n=num_samples)
    return _normalize(shaped.astype(np.float32), 1.0)


@dataclass(frozen=True)
class PhisemPreset:
    """Acoustic parameters for a Perry Cook PhISEM parallel resonator preset."""

    frequencies_hz: tuple[float, ...]
    gains: tuple[float, ...]
    radius_44k: float
    sound_decay_44k: float
    vary_factor: float
    num_objects_min: float
    num_objects_max: float
    skip_eq: bool = False


_SLEIGH_CLASSIC_PRESET = PhisemPreset(
    frequencies_hz=SLEIGH_PHISEM_FREQUENCIES_HZ,
    gains=SLEIGH_PHISEM_GAINS,
    radius_44k=SLEIGH_PHISEM_RADIUS_44K,
    sound_decay_44k=SLEIGH_PHISEM_SOUND_DECAY_44K,
    vary_factor=SLEIGH_PHISEM_VARY_FACTOR,
    num_objects_min=SLEIGH_PHISEM_NUM_BELLS_MIN,
    num_objects_max=SLEIGH_PHISEM_NUM_BELLS_MAX,
    skip_eq=False,
)
_SLEIGH_WARM_PRESET = PhisemPreset(
    frequencies_hz=SLEIGH_WARM_FREQUENCIES_HZ,
    gains=SLEIGH_WARM_GAINS,
    radius_44k=SLEIGH_WARM_RADIUS_44K,
    sound_decay_44k=SLEIGH_WARM_SOUND_DECAY_44K,
    vary_factor=SLEIGH_WARM_VARY_FACTOR,
    num_objects_min=SLEIGH_WARM_NUM_BELLS_MIN,
    num_objects_max=SLEIGH_WARM_NUM_BELLS_MAX,
    skip_eq=True,
)


def compute_tempo_scale(
    bpm: float | None,
    *,
    reference_bpm: float = DEFAULT_TEMPO_REFERENCE_BPM,
    min_scale: float = DEFAULT_MIN_TEMPO_SCALE,
    max_scale: float = DEFAULT_MAX_TEMPO_SCALE,
) -> float:
    """
    Scale transient window lengths inversely with tempo so fast songs stay articulate.

    :param bpm: Track tempo in BPM, or ``None`` to use neutral scaling (``1.0``).
    :param reference_bpm: Tempo at which scaling equals ``1.0``.
    :param min_scale: Lower bound for the returned multiplier.
    :param max_scale: Upper bound for the returned multiplier.
    """
    if bpm is None or bpm <= 0.0 or not math.isfinite(bpm):
        return 1.0
    return _clamp(reference_bpm / bpm, min_scale, max_scale)


def build_ramp_decay_envelope(  # noqa: PLR0913
    pre_samples: int,
    post_samples: int,
    sample_rate: int,
    *,
    decay_stages: tuple[tuple[float, float], ...],
    ramp_floor: float = DEFAULT_RAMP_FLOOR,
    ramp_power: float = DEFAULT_RAMP_POWER,
) -> NDArray[np.float64]:
    """
    Build a pre-anchor ramp leading into a multi-stage exponential decay envelope.

    :param pre_samples: Number of samples before the anchor peak.
    :param post_samples: Number of samples at and after the anchor peak.
    :param sample_rate: Sample rate in Hz.
    :param decay_stages: Pairs of ``(weight, decay_sec)`` summed for the decay segment.
    :param ramp_floor: Starting amplitude of the pre-anchor ramp.
    :param ramp_power: Exponent controlling pre-anchor ramp curvature.
    """
    pre = max(0, pre_samples)
    post = max(0, post_samples)
    energy = np.zeros(pre + post, dtype=np.float64)
    if pre > 0:
        ramp_x = np.linspace(0.0, 1.0, pre, endpoint=False, dtype=np.float64)
        energy[:pre] = ramp_floor + (1.0 - ramp_floor) * (ramp_x**ramp_power)
    if post > 0 and sample_rate > 0:
        post_t = np.arange(post, dtype=np.float64) / float(sample_rate)
        tail = np.zeros(post, dtype=np.float64)
        for weight, decay_sec in decay_stages:
            tail += weight * np.exp(-post_t / max(_MIN_EPS, decay_sec))
        energy[pre:] = tail
    return energy


def _optional_bpm(cfg: dict[str, Any]) -> float | None:
    """Return a float BPM value from ``cfg`` when present and not ``None``."""
    raw = cfg.get("bpm")
    return float(raw) if raw is not None else None


def apply_tail_fade(
    samples: NDArray[np.float32],
    sample_rate: int,
    fade_ms: float = DEFAULT_TAIL_FADE_MS,
) -> NDArray[np.float32]:
    """
    Apply a linear fade-out to the tail of a buffer to prevent truncation clicks.

    Supports both 1-D mono ``(frames,)`` and 2-D multi-channel ``(frames, channels)``
    buffers without mutating the input array.

    :param samples: Float32 audio buffer to fade.
    :param sample_rate: Sample rate in Hz.
    :param fade_ms: Target fade-out duration in milliseconds.
    """
    if samples.size == 0 or sample_rate <= 0 or fade_ms <= 0.0:
        return samples
    num_frames = samples.shape[0]
    fade_len = min(num_frames // 4, max(16, _ms_to_samples(fade_ms, sample_rate)))
    if fade_len <= 0:
        return samples
    out = samples.copy()
    ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    if out.ndim > 1:
        out[-fade_len:] *= ramp[:, np.newaxis]
    else:
        out[-fade_len:] *= ramp
    return out


def render_buffer_pool(
    renderer: Callable[[np.random.Generator], RenderBuffer],
    count: int,
    rng: np.random.Generator | None = None,
) -> list[RenderBuffer]:
    """
    Pre-render a round-robin pool of varied buffers using ``renderer``.

    :param renderer: Callable accepting a NumPy generator and returning one hit buffer.
    :param count: Number of distinct buffers to render (minimum ``1``).
    :param rng: Optional NumPy random generator for deterministic output.
    """
    gen = rng if rng is not None else np.random.default_rng()
    pool_size = max(1, count)
    return [renderer(gen) for _ in range(pool_size)]


def render_phisem_shaker(  # noqa: PLR0913, PLR0917
    energy: NDArray[np.float64],
    sample_rate: int,
    anchor_idx: int,
    num_objects: float,
    brightness: float,
    preset: PhisemPreset,
    *,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """
    Run Perry Cook's PhISEM parallel resonator bank over an excitation energy curve.

    :param energy: Per-sample excitation energy envelope.
    :param sample_rate: Target sample rate in Hz.
    :param anchor_idx: Sample index forced to trigger a collision at the beat anchor.
    :param num_objects: Effective colliding object count controlling hit density.
    :param brightness: Normalized spectral brightness in ``[0.0, 1.0]``.
    :param preset: Resonator bank acoustic preset.
    :param rng: NumPy random generator for stochastic collisions and pitch jitter.
    """
    total_samples = energy.size
    rate_scale = PHISEM_REF_SAMPLE_RATE / float(sample_rate)
    radius = preset.radius_44k**rate_scale
    sound_decay = preset.sound_decay_44k**rate_scale
    base_prob = min(0.95, max(0.0, num_objects / PHISEM_COLLISION_SCALE))
    hit_prob = 1.0 - (1.0 - base_prob) ** rate_scale

    nyquist_limit = sample_rate * 0.46
    bright_shift = 0.94 + 0.12 * brightness if preset.skip_eq else 0.88 + 0.24 * brightness
    base_freqs = [min(nyquist_limit, freq * bright_shift) for freq in preset.frequencies_hz]
    gains = list(preset.gains)
    two_pi_over_sr = _TWO_PI / float(sample_rate)
    a2 = radius * radius
    a1 = [-2.0 * radius * math.cos(two_pi_over_sr * freq) for freq in base_freqs]
    y1 = [0.0] * len(base_freqs)
    y2 = [0.0] * len(base_freqs)

    # Pre-draw stochastic collision mask and jitter so the inner loop stays lightweight.
    hits = rng.random(total_samples) < hit_prob
    hits[0] = True
    if 0 <= anchor_idx < total_samples:
        hits[anchor_idx] = True
    jitters = rng.uniform(-1.0, 1.0, size=(total_samples, len(base_freqs)))

    raw = np.empty(total_samples, dtype=np.float64)
    snd_level = 0.0
    n_modes = len(base_freqs)
    for n in range(total_samples):
        e = float(energy[n])
        if hits[n]:
            snd_level += e
            for m in range(n_modes):
                f = min(
                    nyquist_limit,
                    base_freqs[m] * (1.0 + preset.vary_factor * float(jitters[n, m])),
                )
                a1[m] = -2.0 * radius * math.cos(two_pi_over_sr * f)
        exc = snd_level
        snd_level *= sound_decay
        acc = 0.0
        for m in range(n_modes):
            out = gains[m] * exc - a1[m] * y1[m] - a2 * y2[m]
            y2[m] = y1[m]
            y1[m] = out
            acc += out
        raw[n] = acc

    if preset.skip_eq:
        # Remove DC/low-frequency bias while preserving the 2.5 kHz body and 10 kHz sparkle.
        dc_removed = raw - np.mean(raw)
        return _highpass_diff(dc_removed.astype(np.float32), mix=1.0)

    # Two-zero FIR equalizer (y[n] = x[n] - x[n-2]) clears low mud and Nyquist fizz.
    eq = np.empty_like(raw)
    eq[0] = raw[0]
    if total_samples > 1:
        eq[1] = raw[1]
    if total_samples > 2:
        eq[2:] = raw[2:] - raw[:-2]
    return eq.astype(np.float32)


def render_sleigh_bells(
    sample_rate: int,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize an organic sleigh-bell shake using Perry Cook's PhISEM model.

    Produces a pre-shake ramp-in leading up to ``anchor_offset_samples`` so the
    scheduler aligns the perceptual peak squarely on the beat timestamp.

    :param sample_rate: Target sample rate in Hz.
    :param accent: Hit intensity from ``0.0`` (soft) to ``1.0`` (strong accent).
    :param params: Optional dictionary supporting ``shake_ms``, ``pre_shake_ms``,
        ``tail_ms``, ``brightness``, ``preset``, and ``bpm``.
    :param rng: Optional NumPy random generator for deterministic output.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    scale = compute_tempo_scale(_optional_bpm(cfg))

    shake_ms = float(cfg.get("shake_ms", DEFAULT_SLEIGH_SHAKE_MS)) * scale
    pre_shake_ms = min(
        float(cfg.get("pre_shake_ms", DEFAULT_SLEIGH_PRE_SHAKE_MS)) * scale,
        shake_ms * 0.65,
    )
    tail_ms = float(cfg.get("tail_ms", DEFAULT_SLEIGH_TAIL_MS)) * max(0.7, scale)
    brightness = _clamp(
        float(cfg.get("brightness", DEFAULT_SLEIGH_BRIGHTNESS)) * (0.78 + 0.25 * level),
        0.1,
        1.0,
    )

    pre_samples = max(1, _ms_to_samples(pre_shake_ms, sample_rate))
    shake_samples = max(pre_samples + 1, _ms_to_samples(shake_ms, sample_rate))
    tail_samples = max(1, _ms_to_samples(tail_ms, sample_rate))
    total_samples = shake_samples + tail_samples
    post_samples = total_samples - pre_samples

    is_warm = str(cfg.get("preset", "")).lower() == "warm"
    preset = _SLEIGH_WARM_PRESET if is_warm else _SLEIGH_CLASSIC_PRESET
    if is_warm:
        # Two-stage decay: sharp initial drop into an airy shimmer tail, scaled down at fast BPM.
        decay_scale = min(1.0, scale)
        decay_stages: tuple[tuple[float, float], ...] = (
            (SLEIGH_WARM_FAST_WEIGHT, SLEIGH_WARM_FAST_DECAY_SEC * decay_scale),
            (SLEIGH_WARM_TAIL_WEIGHT, SLEIGH_WARM_TAIL_DECAY_SEC * decay_scale),
        )
    else:
        decay_sec = max(0.025, (tail_ms * 0.34) / MS_PER_SECOND)
        decay_stages = ((1.0, decay_sec),)

    energy = build_ramp_decay_envelope(
        pre_samples,
        post_samples,
        sample_rate,
        decay_stages=decay_stages,
    )
    num_bells = preset.num_objects_min + (preset.num_objects_max - preset.num_objects_min) * level
    rendered = render_phisem_shaker(
        energy,
        sample_rate,
        pre_samples,
        num_bells,
        brightness,
        preset,
        rng=gen,
    )
    faded = apply_tail_fade(rendered, sample_rate)
    target_peak = NORMALIZATION_CEILING * (0.42 + 0.58 * level)
    normalized = _normalize(faded, target_peak)
    anchor_offset = detect_peak_anchor(normalized, sample_rate, pre_samples)
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=anchor_offset,
    )


def render_sleigh_bell_pool(
    sample_rate: int,
    count: int = DEFAULT_SLEIGH_POOL_SIZE,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> list[RenderBuffer]:
    """
    Pre-render a round-robin pool of unique sleigh-bell hits for organic playback.

    :param sample_rate: Target sample rate in Hz.
    :param count: Number of distinct hits to generate.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional parameters forwarded to :func:`render_sleigh_bells`.
    :param rng: Optional NumPy random generator for deterministic pools.
    """
    return render_buffer_pool(
        lambda gen: render_sleigh_bells(sample_rate, accent=accent, params=params, rng=gen),
        count,
        rng=rng,
    )


def render_fm_bell(
    sample_rate: int,
    freq_hz: float = DEFAULT_FM_FREQ_HZ,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize 2-operator FM bells, chimes, cowbells, or woodblock clicks.

    :param sample_rate: Target sample rate in Hz.
    :param freq_hz: Carrier frequency in Hz (ignored for fixed-pitch ``cowbell`` preset).
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict supporting ``preset`` (``"cowbell"``, ``"woodblock"``),
        ``ratio``, ``mod_index``, ``mod_decay_ms``, and ``decay_ms``.
    :param rng: Optional NumPy random generator.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    preset = str(cfg.get("preset", "")).lower()

    if preset == "cowbell":
        return _render_cowbell(sample_rate, level, cfg, gen)
    if preset == "woodblock":
        return _render_woodblock(sample_rate, freq_hz, level, cfg, gen)

    ratio = float(cfg.get("ratio", DEFAULT_FM_RATIO)) * float(gen.uniform(0.992, 1.008))
    mod_index = (
        float(cfg.get("mod_index", DEFAULT_FM_MOD_INDEX))
        * (0.7 + 0.4 * level)
        * float(gen.uniform(0.88, 1.12))
    )
    mod_decay_ms = float(cfg.get("mod_decay_ms", DEFAULT_FM_MOD_DECAY_MS)) * float(
        gen.uniform(0.88, 1.12)
    )
    decay_ms = float(cfg.get("decay_ms", DEFAULT_FM_DECAY_MS)) * float(gen.uniform(0.90, 1.10))

    duration_ms = max(40.0, decay_ms * 1.4)
    num_samples = max(1, _ms_to_samples(duration_ms, sample_rate))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    carrier_freq = max(30.0, float(freq_hz) * float(gen.uniform(0.996, 1.004)))
    mod_freq = carrier_freq * ratio
    mod_env = mod_index * np.exp(-t / max(0.005, mod_decay_ms / MS_PER_SECOND))
    phase = _TWO_PI * carrier_freq * t + mod_env * np.sin(_TWO_PI * mod_freq * t)
    signal = np.sin(phase)

    # Brief 2 ms attack avoids a hard step click at the chime onset.
    attack_samples = min(num_samples, max(1, _ms_to_samples(2.0, sample_rate)))
    amp_env = np.exp(-t / max(0.01, decay_ms / MS_PER_SECOND))
    amp_env[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples, endpoint=False)

    target_peak = NORMALIZATION_CEILING * (0.35 + 0.65 * level)
    return RenderBuffer(
        samples=_normalize((signal * amp_env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
    )


def _render_cowbell(
    sample_rate: int,
    level: float,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """Render an acoustic steel cowbell using modal synthesis and a stick transient."""
    gen = rng if rng is not None else np.random.default_rng()
    decay_ms = float(cfg.get("decay_ms", COWBELL_DECAY_MS)) * float(gen.uniform(0.90, 1.10))
    decay_sec = max(0.025, decay_ms / MS_PER_SECOND)
    num_samples = max(1, _ms_to_samples(decay_ms * 2.2, sample_rate))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    low_hz = float(cfg.get("freq_low_hz", COWBELL_FREQ_LOW_HZ)) * float(gen.uniform(0.992, 1.008))
    high_hz = float(cfg.get("freq_high_hz", COWBELL_FREQ_HIGH_HZ)) * float(
        gen.uniform(0.992, 1.008)
    )
    nyquist_limit = sample_rate * 0.45

    # Subtle initial pitch bend simulates the shell snapping slightly sharp under stick impact.
    pitch_tau = max(0.002, COWBELL_PITCH_ENV_MS / MS_PER_SECOND)
    pitch_pct = COWBELL_PITCH_ENV_PCT * float(gen.uniform(0.75, 1.25))
    pitch_env = 1.0 + pitch_pct * np.exp(-t / pitch_tau)
    phase_scale = np.cumsum(pitch_env) / float(sample_rate)

    body = np.zeros(num_samples, dtype=np.float64)
    # Primary hollow-body fundamental + slight beating twin from shell asymmetry.
    for freq, amp, d_scale in (
        (low_hz, 0.95, 1.00),
        (high_hz, 0.28, 0.85),
    ):
        if freq < nyquist_limit:
            f_jitter = freq * float(gen.uniform(0.996, 1.004))
            body += (
                amp
                * float(gen.uniform(0.92, 1.08))
                * np.exp(-t / (decay_sec * d_scale))
                * np.sin(_TWO_PI * f_jitter * phase_scale)
            )

    # Measured inharmonic steel shell modes (1.5 kHz, 2.86 kHz clang, 4.4-4.6 kHz split pair).
    for ratio, amp, d_scale in COWBELL_SHELL_MODES[1:]:
        freq = low_hz * ratio * float(gen.uniform(0.994, 1.006))
        if freq < nyquist_limit:
            mode_tau = max(0.008, decay_sec * d_scale)
            body += (
                amp
                * float(gen.uniform(0.88, 1.12))
                * np.exp(-t / mode_tau)
                * np.sin(_TWO_PI * freq * phase_scale)
            )

    # Subtle steel nonlinearity without smearing into the empty 700-1500 Hz notch.
    body = np.tanh(body * 0.95)

    # Wooden drumstick transient: sharp mid-high noise burst + resonant wood crack.
    stick_tau = max(0.002, COWBELL_STICK_DECAY_MS / MS_PER_SECOND)
    stick_env = np.exp(-t / stick_tau)
    stick_hz = COWBELL_STICK_CLICK_HZ * float(gen.uniform(0.96, 1.04))
    stick_click = np.sin(_TWO_PI * stick_hz * t) * stick_env
    noise_low = 2000.0 * float(gen.uniform(0.92, 1.08))
    noise_high = 8200.0 * float(gen.uniform(0.92, 1.08))
    noise_burst = _bandpass_noise(num_samples, sample_rate, noise_low, noise_high, gen) * np.exp(
        -t / (stick_tau * 1.8)
    )
    stick_mix = COWBELL_STICK_MIX * float(gen.uniform(0.80, 1.20))
    noise_mix = COWBELL_NOISE_MIX * float(gen.uniform(0.75, 1.25))
    combined = body + stick_mix * stick_click + noise_mix * noise_burst

    # Crisp 0.8 ms attack and smooth 10 ms tail fade prevent step clicks.
    attack_len = min(num_samples, max(1, _ms_to_samples(0.8, sample_rate)))
    combined[:attack_len] *= np.linspace(0.0, 1.0, attack_len, endpoint=False)
    faded = apply_tail_fade(combined.astype(np.float32), sample_rate)

    target_peak = NORMALIZATION_CEILING * (0.42 + 0.58 * level)
    return RenderBuffer(
        samples=_normalize(faded, target_peak),
        sample_rate=sample_rate,
    )


def _render_woodblock(
    sample_rate: int,
    freq_hz: float,
    level: float,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """Render a crisp resonant woodblock click suitable for metronomes."""
    gen = rng if rng is not None else np.random.default_rng()
    decay_ms = float(cfg.get("decay_ms", WOODBLOCK_DECAY_MS)) * float(gen.uniform(0.88, 1.12))
    num_samples = max(1, _ms_to_samples(decay_ms * 2.2, sample_rate))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    base_hz = max(
        120.0,
        float(cfg.get("freq_hz", freq_hz or WOODBLOCK_DEFAULT_FREQ_HZ))
        * float(gen.uniform(0.985, 1.015)),
    )
    overtone_ratio = 1.48 * float(gen.uniform(0.985, 1.015))
    body = np.sin(_TWO_PI * base_hz * t) + 0.35 * np.sin(_TWO_PI * base_hz * overtone_ratio * t)
    env = np.exp(-t / max(0.008, decay_ms / MS_PER_SECOND))
    attack_len = min(num_samples, max(1, _ms_to_samples(1.2, sample_rate)))
    env[:attack_len] *= np.linspace(0.0, 1.0, attack_len, endpoint=False)
    target_peak = NORMALIZATION_CEILING * (0.4 + 0.6 * level)
    return RenderBuffer(
        samples=_normalize((body * env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
    )


def render_drum_808(
    sample_rate: int,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize 808-style kick, clap/snare, or shaker/hat percussion hits.

    :param sample_rate: Target sample rate in Hz.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict with ``mode`` (``"kick"``, ``"clap"``, ``"snare"``,
        ``"shaker"``, or ``"hat"``) and mode-specific decay/filter overrides.
    :param rng: Optional NumPy random generator.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    mode = str(cfg.get("mode", "clap")).lower()

    if mode == "kick":
        return _render_808_kick(sample_rate, level, cfg, gen)
    if mode in ("clap", "snare"):
        return _render_808_clap(sample_rate, level, cfg, gen, include_tone=mode == "snare")
    if mode in ("shaker", "hat"):
        return _render_808_shaker(sample_rate, level, cfg, gen, is_hat=mode == "hat")
    raise ValueError(f"Unsupported drum_808 mode: {mode!r}")


def _render_808_kick(
    sample_rate: int,
    level: float,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """Render a pitch-swept sine kick drum with subtle organic variance."""
    gen = rng if rng is not None else np.random.default_rng()
    start_hz = float(cfg.get("start_hz", DRUM_KICK_START_HZ)) * float(gen.uniform(0.96, 1.04))
    end_hz = float(cfg.get("end_hz", DRUM_KICK_END_HZ)) * float(gen.uniform(0.98, 1.02))
    pitch_decay_ms = float(cfg.get("pitch_decay_ms", DRUM_KICK_PITCH_DECAY_MS)) * float(
        gen.uniform(0.90, 1.10)
    )
    amp_decay_ms = float(cfg.get("decay_ms", DRUM_KICK_AMP_DECAY_MS)) * float(
        gen.uniform(0.92, 1.08)
    )

    num_samples = max(1, _ms_to_samples(amp_decay_ms * 1.8, sample_rate))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    freq_t = end_hz + (start_hz - end_hz) * np.exp(-t / max(0.004, pitch_decay_ms / MS_PER_SECOND))
    phase = np.cumsum(_TWO_PI * freq_t / sample_rate)
    amp_env = np.exp(-t / max(0.02, amp_decay_ms / MS_PER_SECOND))
    target_peak = NORMALIZATION_CEILING * (0.45 + 0.55 * level)
    return RenderBuffer(
        samples=_normalize((np.sin(phase) * amp_env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
    )


def _render_808_clap(
    sample_rate: int,
    level: float,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    *,
    include_tone: bool,
) -> RenderBuffer:
    """Render a multi-burst staggered handclap or snare hit."""
    tail_decay_ms = float(cfg.get("decay_ms", DRUM_CLAP_TAIL_DECAY_MS)) * float(
        rng.uniform(0.90, 1.10)
    )
    last_offset_ms = DRUM_CLAP_BURST_OFFSETS_MS[-1]
    num_samples = max(1, _ms_to_samples(last_offset_ms + tail_decay_ms * 2.4 + 4.0, sample_rate))
    low_hz = 900.0 * float(rng.uniform(0.92, 1.08))
    high_hz = 4200.0 * float(rng.uniform(0.92, 1.08))
    noise = _bandpass_noise(num_samples, sample_rate, low_hz, high_hz, rng).astype(np.float64)

    env = np.zeros(num_samples, dtype=np.float64)
    for idx, offset_ms in enumerate(DRUM_CLAP_BURST_OFFSETS_MS):
        jitter_ms = float(rng.uniform(-2.0, 2.0)) if idx > 0 else 0.0
        start = _ms_to_samples(max(0.0, offset_ms + jitter_ms), sample_rate)
        if start >= num_samples:
            continue
        t_local = np.arange(num_samples - start, dtype=np.float64) / sample_rate
        is_tail = idx == len(DRUM_CLAP_BURST_OFFSETS_MS) - 1
        decay_ms = (
            tail_decay_ms if is_tail else DRUM_CLAP_BURST_DECAY_MS * float(rng.uniform(0.85, 1.15))
        )
        env[start:] += np.exp(-t_local / max(0.004, decay_ms / MS_PER_SECOND))

    out = noise * env
    if include_tone:
        t = np.arange(num_samples, dtype=np.float64) / sample_rate
        body = np.sin(_TWO_PI * 190.0 * t) * np.exp(-t / 0.085)
        out += 0.45 * body

    target_peak = NORMALIZATION_CEILING * (0.4 + 0.6 * level)
    normalized = _normalize(out.astype(np.float32), target_peak)
    nominal_anchor = _ms_to_samples(DRUM_CLAP_BURST_OFFSETS_MS[-1], sample_rate)
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=detect_peak_anchor(normalized, sample_rate, nominal_anchor),
    )


def _render_808_shaker(
    sample_rate: int,
    level: float,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    *,
    is_hat: bool,
) -> RenderBuffer:
    """Render a high-frequency shaker or closed hi-hat noise burst."""
    scale = compute_tempo_scale(_optional_bpm(cfg))
    duration_ms = (
        float(cfg.get("duration_ms", DRUM_SHAKER_DURATION_MS))
        * scale
        * float(rng.uniform(0.90, 1.10))
    )
    num_samples = max(1, _ms_to_samples(duration_ms, sample_rate))
    low_hz = (6200.0 if is_hat else 3600.0) * float(rng.uniform(0.94, 1.06))
    high_hz = (13500.0 if is_hat else 10500.0) * float(rng.uniform(0.94, 1.06))
    noise = _bandpass_noise(num_samples, sample_rate, low_hz, high_hz, rng).astype(np.float64)

    attack_ms = (2.0 if is_hat else max(8.0, duration_ms * 0.28)) * float(rng.uniform(0.85, 1.15))
    attack_len = min(num_samples, max(1, _ms_to_samples(attack_ms, sample_rate)))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    decay_sec = max(0.012, (duration_ms * 0.42) / MS_PER_SECOND)
    env = np.exp(-t / decay_sec)
    env[:attack_len] *= np.linspace(0.0, 1.0, attack_len, endpoint=False)

    target_peak = NORMALIZATION_CEILING * (0.3 + 0.7 * level)
    normalized = _normalize((noise * env).astype(np.float32), target_peak)
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=detect_peak_anchor(normalized, sample_rate, attack_len),
    )


def render_osc_adsr(
    sample_rate: int,
    freq_hz: float = DEFAULT_OSC_FREQ_HZ,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize a basic oscillator waveform shaped by an ADSR envelope.

    :param sample_rate: Target sample rate in Hz.
    :param freq_hz: Oscillator frequency in Hz.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict supporting ``waveform`` (``"sine"``, ``"triangle"``,
        ``"square"``, ``"saw"``, ``"theremin"``), ``attack_ms``, ``decay_ms``, ``sustain``,
        ``hold_ms``, ``release_ms``, ``vibrato_hz``, and ``vibrato_depth``.
    :param rng: Optional NumPy random generator for subtle pitch and envelope variance.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    waveform = str(cfg.get("waveform", "sine")).lower()
    freq = max(20.0, float(freq_hz) * float(gen.uniform(0.9965, 1.0035)))

    attack_n = _ms_to_samples(
        float(cfg.get("attack_ms", DEFAULT_OSC_ATTACK_MS)) * float(gen.uniform(0.90, 1.10)),
        sample_rate,
    )
    decay_n = _ms_to_samples(
        float(cfg.get("decay_ms", DEFAULT_OSC_DECAY_MS)) * float(gen.uniform(0.90, 1.10)),
        sample_rate,
    )
    hold_n = _ms_to_samples(float(cfg.get("hold_ms", DEFAULT_OSC_HOLD_MS)), sample_rate)
    release_n = _ms_to_samples(float(cfg.get("release_ms", DEFAULT_OSC_RELEASE_MS)), sample_rate)
    sustain = _clamp(float(cfg.get("sustain", DEFAULT_OSC_SUSTAIN)), 0.0, 1.0)
    total_n = max(1, attack_n + decay_n + hold_n + release_n)

    t = np.arange(total_n, dtype=np.float64) / sample_rate
    phase = (freq * t) % 1.0
    if waveform == "sine":
        osc = np.sin(_TWO_PI * phase)
    elif waveform == "triangle":
        osc = 4.0 * np.abs(phase - 0.5) - 1.0
    elif waveform == "square":
        osc = np.where(phase < 0.5, 1.0, -1.0)
    elif waveform == "saw":
        osc = 2.0 * phase - 1.0
    elif waveform == "theremin":
        # Gliding contour ratios derived from a classic spooky theremin phrase + vibrato.
        frac = np.linspace(0.0, 1.0, total_n, dtype=np.float64)
        knots_t = (0.0, 0.10, 0.22, 0.35, 0.48, 0.62, 0.78, 0.90, 1.0)
        knots_r = (0.72, 1.18, 0.76, 1.06, 1.09, 0.85, 1.24, 1.06, 0.75)
        contour = np.interp(frac, knots_t, knots_r)
        vib_rate = float(cfg.get("vibrato_hz", 5.6))
        vib_depth = float(cfg.get("vibrato_depth", 0.028))
        vib_env = np.clip(t / 0.15, 0.0, 1.0)
        vibrato = 1.0 + vib_depth * vib_env * np.sin(_TWO_PI * vib_rate * t)
        inst_phase = np.cumsum((freq * contour * vibrato) / float(sample_rate))
        raw = (
            0.82 * np.sin(_TWO_PI * inst_phase)
            + 0.14 * np.sin(_TWO_PI * 2.0 * inst_phase)
            + 0.04 * np.sin(_TWO_PI * 3.0 * inst_phase)
        )
        osc = np.tanh(raw * 1.15)
    else:
        raise ValueError(f"Unsupported osc_adsr waveform: {waveform!r}")

    env = _build_adsr_envelope(total_n, (attack_n, decay_n, hold_n, release_n), sustain)
    target_peak = NORMALIZATION_CEILING * (0.35 + 0.65 * level)
    return RenderBuffer(
        samples=_normalize((osc * env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
    )


def _build_adsr_envelope(
    total_n: int,
    stage_lengths: tuple[int, int, int, int],
    sustain: float,
) -> NDArray[np.float64]:
    """Construct a piecewise-linear ADSR amplitude envelope."""
    attack_n, decay_n, hold_n, release_n = stage_lengths
    env = np.zeros(total_n, dtype=np.float64)
    cursor = 0
    if attack_n > 0:
        end = min(total_n, cursor + attack_n)
        env[cursor:end] = np.linspace(0.0, 1.0, end - cursor, endpoint=False)
        cursor = end
    if decay_n > 0 and cursor < total_n:
        end = min(total_n, cursor + decay_n)
        env[cursor:end] = np.linspace(1.0, sustain, end - cursor, endpoint=False)
        cursor = end
    if hold_n > 0 and cursor < total_n:
        end = min(total_n, cursor + hold_n)
        env[cursor:end] = sustain
        cursor = end
    if release_n > 0 and cursor < total_n:
        end = min(total_n, cursor + release_n)
        start_val = sustain if (decay_n > 0 or hold_n > 0) else 1.0
        env[cursor:end] = np.linspace(start_val, 0.0, end - cursor, endpoint=True)
    return env


class NoiseBedGenerator:
    """Continuous stateful pink/brown noise and optional vinyl crackle generator."""

    def __init__(
        self,
        sample_rate: int,
        color: str = "pink",
        crackle: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        """
        Initialize the continuous noise bed generator.

        :param sample_rate: Output sample rate in Hz.
        :param color: Noise color, either ``"pink"`` or ``"brown"``.
        :param crackle: Vinyl crackle density from ``0.0`` (off) to ``1.0``.
        :param rng: Optional NumPy random generator for deterministic output.
        """
        self._sample_rate = sample_rate
        self._color = color.lower()
        self._crackle = _clamp(crackle, 0.0, 1.0)
        self._rng = rng if rng is not None else np.random.default_rng()
        # Filter state preserved across render_frames calls for seamless output.
        self._pink_b = np.zeros(7, dtype=np.float64)
        self._brown_state = 0.0

    def render_frames(self, num_frames: int) -> NDArray[np.float32]:
        """
        Render the next contiguous block of mono noise-bed samples.

        :param num_frames: Number of audio samples to produce.
        """
        if num_frames <= 0:
            return np.zeros(0, dtype=np.float32)

        white = self._rng.standard_normal(num_frames).astype(np.float64)
        out = self._step_brown(white) if self._color == "brown" else self._step_pink(white)

        if self._crackle > 0.0:
            # Sparse impulses (~3-18 pops/sec depending on crackle setting).
            prob = (3.0 + 15.0 * self._crackle) / self._sample_rate
            hits = self._rng.random(num_frames) < prob
            if np.any(hits):
                pop_amps = self._rng.uniform(0.18, 0.65, size=int(np.sum(hits)))
                pop_signs = self._rng.choice([-1.0, 1.0], size=int(np.sum(hits)))
                out[hits] += pop_amps * pop_signs

        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _step_pink(self, white: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply Paul Kellet's stateful pink-noise filter bank."""
        out = np.empty_like(white)
        b0, b1, b2, b3, b4, b5, b6 = (float(x) for x in self._pink_b)
        for i in range(white.size):
            w = float(white[i])
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.055
            b6 = w * 0.115926
        self._pink_b[:] = (b0, b1, b2, b3, b4, b5, b6)
        return out

    def _step_brown(self, white: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply a leaky integrator for warm, drift-free brown noise."""
        out = np.empty_like(white)
        state = self._brown_state
        for i in range(white.size):
            state = (state + 0.02 * float(white[i])) / 1.02
            out[i] = state * 2.2
        self._brown_state = state
        return out


def _pan_add(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    start: int,
    burst: NDArray[np.float64],
    pan: float,
) -> None:
    """Mix a mono burst into stereo channels at ``start`` using equal-power pan."""
    angle = (pan + 1.0) * (math.pi * 0.25)
    end = start + burst.size
    left[start:end] += burst * math.cos(angle)
    right[start:end] += burst * math.sin(angle)


def _add_rain_textures(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    sample_rate: int,
    drop_weight: NDArray[np.float64],
    *,
    rng: np.random.Generator,
) -> None:
    """Layer crisp, midrange-clean raindrops, crystal pings, and water blips."""
    num_samples = left.size
    sr_f = float(sample_rate)
    # Bias droplet offsets slightly toward the beat onset so each hit snaps rhythmically.
    onset_span = max(1, int(num_samples * 0.72))

    # 1. Sparkling high-end raindrops (6-14 drops, 2.8-8.8 kHz, 1.2-4.0 ms).
    for _ in range(int(rng.integers(6, 15))):
        drop_len = min(
            num_samples, max(8, _ms_to_samples(float(rng.uniform(1.2, 4.0)), sample_rate))
        )
        max_start = max(1, min(onset_span, num_samples - drop_len + 1))
        start = int(rng.integers(0, max_start))
        drop_lo = float(rng.uniform(2800.0, 5600.0))
        drop_hi = float(rng.uniform(drop_lo + 1000.0, min(8800.0, sr_f * 0.46)))
        drop_noise = _bandpass_noise(drop_len, sample_rate, drop_lo, drop_hi, rng).astype(
            np.float64
        )
        t = np.arange(drop_len, dtype=np.float64) / sr_f
        env = np.exp(-t / max(0.0004, (drop_len / sr_f) * 0.36))
        burst = (
            drop_noise
            * env
            * drop_weight[start : start + drop_len]
            * float(rng.uniform(0.18, 0.56))
        )
        _pan_add(left, right, start, burst, float(rng.uniform(-0.85, 0.85)))

    # 2. Delicate crystal/tin raindrop pings (2-4 crisp tones at 2200-4800 Hz, 10-22 ms).
    for _ in range(int(rng.integers(2, 5))):
        ping_ms = float(rng.uniform(10.0, 22.0))
        ping_len = min(num_samples, max(16, _ms_to_samples(ping_ms, sample_rate)))
        max_start = max(1, min(onset_span, num_samples - ping_len + 1))
        start = int(rng.integers(0, max_start))
        t = np.arange(ping_len, dtype=np.float64) / sr_f
        f0 = float(rng.uniform(2200.0, 4800.0))
        tone = np.sin(_TWO_PI * f0 * t) + 0.30 * np.sin(_TWO_PI * f0 * 1.47 * t)
        env = np.exp(-t / max(0.0025, (ping_ms * 0.30) / MS_PER_SECOND))
        env[: min(ping_len, 8)] *= np.linspace(0.0, 1.0, min(ping_len, 8), endpoint=False)
        burst = tone * env * drop_weight[start : start + ping_len] * float(rng.uniform(0.14, 0.32))
        _pan_add(left, right, start, burst, float(rng.uniform(-0.85, 0.85)))

    # 3. Clean bright water droplet blips (1-2 rising Minnaert plops, 900-1600 Hz -> 1.75x).
    for _ in range(int(rng.integers(1, 3))):
        plop_ms = float(rng.uniform(12.0, 22.0))
        plop_len = min(num_samples, max(20, _ms_to_samples(plop_ms, sample_rate)))
        max_start = max(1, min(onset_span, num_samples - plop_len + 1))
        start = int(rng.integers(0, max_start))
        t = np.arange(plop_len, dtype=np.float64) / sr_f
        f0 = float(rng.uniform(900.0, 1600.0))
        freq_curve = np.linspace(f0, f0 * 1.75, plop_len, dtype=np.float64)
        phase = np.cumsum(freq_curve / sr_f)
        plop = np.sin(_TWO_PI * phase) * np.exp(-t / max(0.003, (plop_ms * 0.34) / MS_PER_SECOND))
        plop[: min(plop_len, 8)] *= np.linspace(0.0, 1.0, min(plop_len, 8), endpoint=False)
        burst = plop * drop_weight[start : start + plop_len] * float(rng.uniform(0.12, 0.26))
        _pan_add(left, right, start, burst, float(rng.uniform(-0.85, 0.85)))


def render_rain_pulse(
    sample_rate: int,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize a crisp, midrange-clean beat-synced raindrop sparkle burst.

    :param sample_rate: Target sample rate in Hz.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict supporting ``duration_ms``, ``low_hz``, and ``high_hz``.
    :param rng: Optional NumPy random generator for deterministic output.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    scale = compute_tempo_scale(_optional_bpm(cfg))
    duration_ms = (
        float(cfg.get("duration_ms", DEFAULT_RAIN_PULSE_DURATION_MS))
        * scale
        * float(gen.uniform(0.88, 1.12))
    )
    low_hz = float(cfg.get("low_hz", 2600.0)) * float(gen.uniform(0.90, 1.10))
    high_hz = float(cfg.get("high_hz", 9500.0)) * float(gen.uniform(0.92, 1.08))
    num_samples = max(1, _ms_to_samples(duration_ms, sample_rate))

    # Light high-passed air shimmer with a sharp transient onset and tight decay.
    noise_l = _bandpass_noise(num_samples, sample_rate, low_hz, high_hz, gen).astype(np.float64)
    noise_r = _bandpass_noise(num_samples, sample_rate, low_hz, high_hz, gen).astype(np.float64)
    attack_len = min(num_samples, max(1, _ms_to_samples(12.0, sample_rate)))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    decay_sec = max(0.015, (duration_ms * 0.34) / MS_PER_SECOND)
    env = np.exp(-t / decay_sec)
    env[:attack_len] *= np.linspace(0.0, 1.0, attack_len, endpoint=False)
    left = noise_l * env * 0.18
    right = noise_r * env * 0.18

    _add_rain_textures(left, right, sample_rate, 0.35 + 0.65 * env, rng=gen)

    stereo = apply_tail_fade(
        np.stack((left, right), axis=1).astype(np.float32),
        sample_rate,
        fade_ms=8.0,
    )
    target_peak = NORMALIZATION_CEILING * (0.34 + 0.56 * level)
    normalized = _normalize(stereo, target_peak)
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=detect_peak_anchor(normalized, sample_rate, attack_len),
    )


def _add_thunder_segment(  # noqa: PLR0913
    out: NDArray[np.float64],
    sample_rate: int,
    timing: tuple[float, float, float, float],
    band_hz: tuple[float, float],
    gain: float,
    *,
    rng: np.random.Generator,
) -> None:
    """Add one filtered noise burst/swell into a mono thunder channel."""
    start_sec, dur_sec, attack_sec, decay_sec = timing
    total_n = out.size
    start_i = max(0, round(start_sec * sample_rate))
    seg_n = min(total_n - start_i, max(16, round(dur_sec * sample_rate)))
    if seg_n <= 0 or start_i >= total_n:
        return
    lo_hz, hi_hz = band_hz
    noise = _bandpass_noise(seg_n, sample_rate, lo_hz, hi_hz, rng).astype(np.float64)
    t = np.arange(seg_n, dtype=np.float64) / float(sample_rate)
    atk_n = min(seg_n, max(1, round(attack_sec * sample_rate)))
    env = np.exp(-t / max(0.005, decay_sec))
    env[:atk_n] *= np.linspace(0.0, 1.0, atk_n, endpoint=False)
    fade_n = min(seg_n // 3, max(16, _ms_to_samples(35.0, sample_rate)))
    env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, endpoint=True)
    out[start_i : start_i + seg_n] += noise * env * gain


def _render_thunder_layers(  # noqa: PLR0913
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    sample_rate: int,
    duration_sec: float,
    crack_sec: float,
    *,
    rng: np.random.Generator,
) -> None:
    """Populate stereo thunder channels with jagged cracks, boom, and rolling echoes."""
    # Stage 1: jagged multi-burst lightning crack (0-380 ms) with wide L/R offset.
    num_cracks = int(rng.integers(3, 6))
    crack_offsets = [0.0, float(rng.uniform(0.030, 0.065)), float(rng.uniform(0.085, 0.150))]
    crack_offsets.extend(
        float(rng.uniform(0.160 + (i - 3) * 0.045, 0.260 + (i - 3) * 0.055))
        for i in range(3, num_cracks)
    )
    for idx, base_off in enumerate(crack_offsets[:num_cracks]):
        lr_shift = float(rng.uniform(0.003, 0.010)) * (1.0 if idx % 2 == 0 else -1.0)
        burst_gain = 0.55 if idx == 0 else float(rng.uniform(0.28, 0.48))
        burst_dur = min(0.38, crack_sec * float(rng.uniform(0.8, 1.35)))
        burst_decay = max(0.025, burst_dur * 0.42)
        _add_thunder_segment(
            left,
            sample_rate,
            (max(0.0, base_off + min(0.0, lr_shift)), burst_dur, 0.003, burst_decay),
            (1400.0, 6500.0),
            burst_gain,
            rng=rng,
        )
        _add_thunder_segment(
            right,
            sample_rate,
            (max(0.0, base_off + max(0.0, lr_shift)), burst_dur, 0.003, burst_decay),
            (1400.0, 6500.0),
            burst_gain * float(rng.uniform(0.88, 1.12)),
            rng=rng,
        )

    # Stage 2a: mono-centered sub-bass drop impact (68 -> 30 Hz) for chest punch.
    sub_start = max(0, round(0.008 * sample_rate))
    sub_len = min(left.size - sub_start, max(32, round(0.90 * sample_rate)))
    if sub_len > 0:
        sr_f = float(sample_rate)
        sub_t = np.arange(sub_len, dtype=np.float64) / sr_f
        freq_env = 30.0 + 38.0 * np.exp(-sub_t / 0.22)
        sub_phase = np.cumsum(freq_env / sr_f)
        sub_env = np.exp(-sub_t / 0.38)
        sub_atk = min(sub_len, max(1, round(0.022 * sample_rate)))
        sub_env[:sub_atk] *= np.linspace(0.0, 1.0, sub_atk, endpoint=False)
        sub_hit = np.sin(_TWO_PI * sub_phase) * sub_env * 0.45
        left[sub_start : sub_start + sub_len] += sub_hit
        right[sub_start : sub_start + sub_len] += sub_hit

    # Stage 2b: deepened shockwave boom (24-110 Hz) + sustained sub-floor bed (20-65 Hz).
    _add_thunder_segment(
        left, sample_rate, (0.010, 1.65, 0.045, 0.62), (24.0, 110.0), 1.25, rng=rng
    )
    _add_thunder_segment(
        right, sample_rate, (0.018, 1.65, 0.045, 0.62), (24.0, 110.0), 1.25, rng=rng
    )
    floor_dur = max(1.0, duration_sec * 0.85)
    floor_decay = max(0.4, duration_sec * 0.42)
    _add_thunder_segment(
        left, sample_rate, (0.04, floor_dur, 0.12, floor_decay), (20.0, 65.0), 0.45, rng=rng
    )
    _add_thunder_segment(
        right, sample_rate, (0.055, floor_dur, 0.12, floor_decay), (20.0, 65.0), 0.45, rng=rng
    )

    # Stage 3: organic rolling distance echoes with progressively lower cutoffs.
    num_echoes = int(rng.integers(5, 9))
    echo_times = np.sort(rng.uniform(0.35, max(0.45, duration_sec * 0.75), size=num_echoes))
    for i, start_sec in enumerate(echo_times):
        prog = float(i) / max(1.0, float(num_echoes - 1))
        band = (22.0, 130.0) if prog < 0.34 else ((22.0, 95.0) if prog < 0.68 else (20.0, 75.0))
        echo_dur = float(rng.uniform(0.75, 1.45))
        echo_atk = float(rng.uniform(0.09, 0.22))
        echo_gain = (0.78 - 0.38 * prog) * float(rng.uniform(0.78, 1.15))
        _add_thunder_segment(
            left,
            sample_rate,
            (float(start_sec) + float(rng.uniform(0.0, 0.09)), echo_dur, echo_atk, echo_dur * 0.48),
            band,
            echo_gain,
            rng=rng,
        )
        _add_thunder_segment(
            right,
            sample_rate,
            (float(start_sec) + float(rng.uniform(0.0, 0.09)), echo_dur, echo_atk, echo_dur * 0.48),
            band,
            echo_gain,
            rng=rng,
        )


def render_thunder(
    sample_rate: int,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize a wide stereo thunderclap using a 3-stage physical model.

    Stages: jagged multi-burst lightning crack, punchy shockwave boom, and organic
    rolling distance echoes with progressively lower cutoffs.

    :param sample_rate: Target sample rate in Hz.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict supporting ``duration_ms`` and ``crack_ms``.
    :param rng: Optional NumPy random generator for deterministic output.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    duration_ms = float(cfg.get("duration_ms", DEFAULT_THUNDER_DURATION_MS)) * float(
        gen.uniform(0.94, 1.10)
    )
    crack_ms = float(cfg.get("crack_ms", DEFAULT_THUNDER_CRACK_MS)) * float(gen.uniform(0.85, 1.15))
    num_samples = max(1, _ms_to_samples(duration_ms, sample_rate))

    left = np.zeros(num_samples, dtype=np.float64)
    right = np.zeros(num_samples, dtype=np.float64)
    _render_thunder_layers(
        left,
        right,
        sample_rate,
        max(1.0, duration_ms / MS_PER_SECOND),
        max(0.04, crack_ms / MS_PER_SECOND),
        rng=gen,
    )

    stereo = apply_tail_fade(
        np.tanh(np.stack((left, right), axis=1) * 1.35).astype(np.float32),
        sample_rate,
        fade_ms=150.0,
    )

    target_peak = NORMALIZATION_CEILING * (0.45 + 0.55 * level)
    normalized = _normalize(stereo, target_peak)
    nominal_anchor = max(1, _ms_to_samples(4.0, sample_rate))
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=detect_peak_anchor(normalized, sample_rate, nominal_anchor),
    )


@dataclass(frozen=True)
class _ReedSpec:
    """Parameterized physical-modeling profile for a lip-reed and formant cavity voice."""

    duration_ms: float
    anchor_frac: float
    base_hz: float
    pitch_t: tuple[float, ...]
    pitch_ratio: tuple[float, ...]
    env_t: tuple[float, ...]
    env_amp: tuple[float, ...]
    formants: tuple[tuple[float, float, float], ...]
    low_hz: float
    high_hz: float
    sharpness: float
    asymmetry: float
    jitter: float
    jitter_hz: float
    flutter_hz: float
    flutter: float
    air_noise: float
    air_low_hz: float
    air_high_hz: float
    splutter: float
    reverb: float
    tail_ms: float
    drive: float


def _parse_breakpoints(
    raw: Any, default: tuple[tuple[float, float], ...]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Parse ``[[t, value], ...]`` breakpoints into sorted parallel tuples."""
    if not isinstance(raw, list) or len(raw) < 2:
        return tuple(p[0] for p in default), tuple(p[1] for p in default)
    pairs: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            t_val = _clamp(float(item[0]), 0.0, 1.0)
            pairs.append((t_val, float(item[1])))
    if len(pairs) < 2:
        return tuple(p[0] for p in default), tuple(p[1] for p in default)
    pairs.sort(key=lambda pair: pair[0])
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def _parse_formants(raw: Any) -> tuple[tuple[float, float, float], ...]:
    """Parse ``[[freq_hz, bw_hz, gain], ...]`` formant definitions with defaults."""
    if not isinstance(raw, list) or not raw:
        return DEFAULT_REED_FORMANTS
    parsed: list[tuple[float, float, float]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            freq_hz = max(30.0, float(item[0]))
            bw_hz = max(20.0, float(item[1]))
            gain = max(0.0, float(item[2]))
            parsed.append((freq_hz, bw_hz, gain))
    return tuple(parsed) if parsed else DEFAULT_REED_FORMANTS


def _parse_reed_spec(cfg: dict[str, Any]) -> _ReedSpec:
    """Build a bounded :class:`_ReedSpec` from user-provided synth parameters."""
    base_hz = max(25.0, float(cfg.get("freq_hz", DEFAULT_REED_FREQ_HZ)))
    if "pitch_contour" in cfg:
        pitch_t, pitch_ratio = _parse_breakpoints(cfg["pitch_contour"], ((0.0, 1.0), (1.0, 0.92)))
    elif "end_hz" in cfg:
        end_ratio = _clamp(float(cfg["end_hz"]) / base_hz, 0.2, 4.0)
        pitch_t, pitch_ratio = (0.0, 1.0), (1.0, end_ratio)
    else:
        pitch_t, pitch_ratio = (0.0, 1.0), (1.0, 0.92)

    default_env = ((0.0, 0.0), (0.08, 1.0), (0.75, 0.75), (1.0, 0.0))
    env_t, env_amp = _parse_breakpoints(cfg.get("amp_envelope"), default_env)
    reverb = _clamp(float(cfg.get("reverb", 0.0)), 0.0, 1.0)
    raw_tail = cfg.get("tail_ms")
    tail_ms = max(0.0, float(raw_tail)) if raw_tail is not None else 1400.0 * reverb

    air_low_hz = max(80.0, float(cfg.get("air_low_hz", 1000.0)))
    air_high_hz = max(air_low_hz + 100.0, float(cfg.get("air_high_hz", 3600.0)))
    low_hz = max(40.0, float(cfg.get("low_hz", 140.0)))
    high_hz = max(low_hz + 100.0, float(cfg.get("high_hz", 3600.0)))

    return _ReedSpec(
        duration_ms=max(20.0, float(cfg.get("duration_ms", DEFAULT_REED_DURATION_MS))),
        anchor_frac=_clamp(float(cfg.get("anchor_frac", 0.06)), 0.0, 0.95),
        base_hz=base_hz,
        pitch_t=pitch_t,
        pitch_ratio=pitch_ratio,
        env_t=env_t,
        env_amp=tuple(_clamp(a, 0.0, 1.5) for a in env_amp),
        formants=_parse_formants(cfg.get("formants")),
        low_hz=low_hz,
        high_hz=high_hz,
        sharpness=_clamp(float(cfg.get("sharpness", 14.0)), 1.0, 40.0),
        asymmetry=_clamp(float(cfg.get("asymmetry", 0.24)), 0.15, 0.70),
        jitter=_clamp(float(cfg.get("jitter", 0.06)), 0.0, 0.50),
        jitter_hz=_clamp(float(cfg.get("jitter_hz", 32.0)), 5.0, 80.0),
        flutter_hz=_clamp(float(cfg.get("flutter_hz", 16.0)), 2.0, 60.0),
        flutter=_clamp(float(cfg.get("flutter", 0.20)), 0.0, 0.85),
        air_noise=_clamp(float(cfg.get("air_noise", 0.20)), 0.0, 3.0),
        air_low_hz=air_low_hz,
        air_high_hz=air_high_hz,
        splutter=_clamp(float(cfg.get("splutter", 0.0)), 0.0, 1.0),
        reverb=reverb,
        tail_ms=tail_ms,
        drive=_clamp(float(cfg.get("drive", 1.8)), 0.5, 4.0),
    )


def _smooth_random_curve(
    num_samples: int,
    sample_rate: int,
    cutoff_hz: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Generate a smooth unit-std random modulation curve band-limited to ``cutoff_hz``."""
    raw = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / float(sample_rate))
    rolloff = 1.0 / (1.0 + (freqs / max(1.0, cutoff_hz)) ** 4)
    curve = np.fft.irfft(spectrum * rolloff, n=num_samples)
    std = float(np.std(curve))
    return curve / std if std > _MIN_EPS else np.zeros(num_samples, dtype=np.float64)


def _fold_reed_freq(freq_hz: float, target_min: float, target_max: float) -> float:
    """Fold a key-synced frequency into the natural reed register by octaves."""
    hz = max(20.0, float(freq_hz))
    for _ in range(8):
        if hz < target_min:
            hz *= 2.0
        elif hz > target_max:
            hz *= 0.5
        else:
            break
    return hz


def _build_reed_contour(
    num_samples: int,
    sample_rate: int,
    spec: _ReedSpec,
    effective_base_hz: float,
    *,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return instantaneous frequency (Hz) and amplitude envelope arrays for a reed voice."""
    frac = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    f0_base = np.interp(frac, spec.pitch_t, spec.pitch_ratio) * effective_base_hz
    jitter = _smooth_random_curve(num_samples, sample_rate, spec.jitter_hz, rng)
    f0 = np.clip(f0_base * (1.0 + spec.jitter * jitter), 32.0, 520.0)

    amp_env = np.interp(frac, spec.env_t, spec.env_amp)
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    flutter_hz = spec.flutter_hz * float(rng.uniform(0.84, 1.16))
    flutter_jitter = _smooth_random_curve(num_samples, sample_rate, 14.0, rng)
    flutter_phase = _TWO_PI * flutter_hz * t + 0.55 * flutter_jitter
    flutter_mod = 1.0 - spec.flutter * (0.5 + 0.5 * np.sin(flutter_phase))
    shimmer = np.clip(
        1.0 + 0.22 * _smooth_random_curve(num_samples, sample_rate, 28.0, rng), 0.3, 1.5
    )
    return f0, amp_env * flutter_mod * shimmer


def _lip_reed_excitation(
    f0: NDArray[np.float64],
    sample_rate: int,
    spec: _ReedSpec,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate asymmetric lip-reed pulse train and normalized opening gate."""
    phase = np.cumsum(f0 / float(sample_rate)) % 1.0
    # Skew phase so each cycle opens rapidly and closes abruptly.
    skew = _clamp(spec.asymmetry * float(rng.uniform(0.90, 1.10)), 0.15, 0.70)
    warped = np.where(phase < skew, 0.5 * phase / skew, 0.5 + 0.5 * (phase - skew) / (1.0 - skew))
    # Sharp impulse spike + closing-edge derivative preserves rich upper-mid harmonics.
    gate = np.exp(-spec.sharpness * (1.0 - np.cos(_TWO_PI * warped)))
    snap = np.empty_like(gate)
    snap[0] = 0.0
    snap[1:] = gate[1:] - gate[:-1]
    saw_edge = 2.0 * warped - 1.0
    pulse = 0.55 * (gate - float(np.mean(gate))) + 1.45 * snap + 0.18 * saw_edge
    pulse_peak = float(np.max(np.abs(pulse)))
    if pulse_peak > _MIN_EPS:
        pulse = pulse / pulse_peak
    # Soft sub-harmonic modulation adds organic rough texture.
    sub_phase = (0.5 * np.cumsum(f0 / float(sample_rate))) % 1.0
    sub_mod = 0.85 + 0.30 * np.sin(_TWO_PI * sub_phase)
    return pulse * sub_mod, gate


def _apply_formant_cavity(
    signal: NDArray[np.float64],
    sample_rate: int,
    spec: _ReedSpec,
    brightness: float,
) -> NDArray[np.float64]:
    """Filter excitation through parallel cavity formants and high/low-pass bounds."""
    n = signal.size
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    freq_shift = 0.86 + 0.28 * _clamp(brightness, 0.0, 1.0)

    transfer = np.zeros_like(freqs)
    for fc_hz, bw_hz, gain in spec.formants:
        fc = min(sample_rate * 0.45, fc_hz * freq_shift)
        bw = max(30.0, bw_hz)
        # Complex-magnitude Lorentzian resonance matching a 2-pole acoustic cavity mode.
        denom = np.sqrt(1.0 + ((freqs - fc) / (0.5 * bw)) ** 2)
        transfer += gain / denom

    hp_mask = (freqs**4) / (freqs**4 + spec.low_hz**4)
    lp_hz = min(sample_rate * 0.46, spec.high_hz * (0.75 + 0.50 * _clamp(brightness, 0.0, 1.0)))
    lp_mask = 1.0 / (1.0 + (freqs / max(200.0, lp_hz)) ** 4)
    return np.fft.irfft(spectrum * transfer * hp_mask * lp_mask, n=n)


def _add_reed_turbulence(
    arrays: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    sample_rate: int,
    spec: _ReedSpec,
    *,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Layer pulse-gated turbulent airflow noise and optional droplet/spray transients."""
    body, gate, env = arrays
    n = body.size
    sr_f = float(sample_rate)
    out = body.copy()

    # Pulse-gated airflow noise breathes directly with each reed opening cycle.
    air = _bandpass_noise(n, sample_rate, spec.air_low_hz, spec.air_high_hz, rng).astype(np.float64)
    air_amount = spec.air_noise * (0.75 + 0.55 * spec.splutter)
    out += air * (0.28 + 0.72 * gate) * env * air_amount

    if spec.splutter <= 0.01:
        return out

    # Micro-bubble chirps clustered inside the active envelope.
    num_chirps = min(36, max(1, round((2.0 + 18.0 * spec.splutter) * (n / (0.35 * sr_f)))))
    for _ in range(num_chirps):
        pop_ms = float(rng.uniform(3.0, 11.5))
        pop_n = min(n, max(12, _ms_to_samples(pop_ms, sample_rate)))
        if pop_n >= n:
            continue
        start = int(rng.integers(0, n - pop_n))
        t_pop = np.arange(pop_n, dtype=np.float64) / sr_f
        f_start = float(rng.uniform(420.0, 1650.0))
        f_end = f_start * float(rng.uniform(1.6, 2.8))
        pop_phase = np.cumsum(np.linspace(f_start, f_end, pop_n) / sr_f)
        pop_env = np.exp(-t_pop / max(0.0008, (pop_ms * 0.30) / MS_PER_SECOND))
        local_w = float(env[start + pop_n // 2])
        out[start : start + pop_n] += (
            np.sin(_TWO_PI * pop_phase)
            * pop_env
            * local_w
            * spec.splutter
            * float(rng.uniform(0.16, 0.42))
        )

    # Short high-frequency burst transients for textured spray/crackle.
    num_bursts = min(64, max(2, round((4.0 + 36.0 * spec.splutter) * (n / (0.35 * sr_f)))))
    for _ in range(num_bursts):
        sp_ms = float(rng.uniform(1.5, 9.0))
        sp_n = min(n, max(10, _ms_to_samples(sp_ms, sample_rate)))
        if sp_n >= n:
            continue
        start = int(rng.integers(0, n - sp_n))
        lo = float(rng.uniform(2200.0, 4400.0))
        hi = float(rng.uniform(lo + 1000.0, min(8600.0, sr_f * 0.46)))
        spray = _bandpass_noise(sp_n, sample_rate, lo, hi, rng).astype(np.float64)
        t_sp = np.arange(sp_n, dtype=np.float64) / sr_f
        sp_env = np.exp(-t_sp / max(0.0005, (sp_ms * 0.34) / MS_PER_SECOND))
        local_w = float(env[start + sp_n // 2])
        out[start : start + sp_n] += (
            spray * sp_env * local_w * spec.splutter * float(rng.uniform(0.35, 0.90))
        )

    return out


def _apply_room_reverb(
    dry: NDArray[np.float64],
    sample_rate: int,
    wet_mix: float,
    tail_ms: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Convolve mono audio with a synthetic damped hall impulse response via FFT."""
    if wet_mix <= 0.01 or tail_ms <= 20.0:
        return dry
    tail_n = max(64, _ms_to_samples(tail_ms, sample_rate))
    ir_t = np.arange(tail_n, dtype=np.float64) / float(sample_rate)
    decay_sec = max(0.18, (tail_ms * 0.28) / MS_PER_SECOND)
    ir = rng.standard_normal(tail_n) * np.exp(-ir_t / decay_sec)
    # Early reflections shape a natural hall slap.
    for delay_ms, gain in ((19.0, 0.55), (37.0, 0.42), (61.0, 0.30), (93.0, 0.22)):
        idx = _ms_to_samples(delay_ms, sample_rate)
        if idx < tail_n:
            ir[idx] += gain * float(rng.choice([-1.0, 1.0]))
    ir_spec = np.fft.rfft(ir)
    ir_freqs = np.fft.rfftfreq(tail_n, d=1.0 / float(sample_rate))
    ir_lp = 1.0 / (1.0 + (ir_freqs / 1650.0) ** 3)
    ir_hp = (ir_freqs**2) / (ir_freqs**2 + 95.0**2)
    ir = np.fft.irfft(ir_spec * ir_lp * ir_hp, n=tail_n)
    ir_rms = float(np.sqrt(np.mean(ir * ir)))
    if ir_rms > _MIN_EPS:
        ir = ir / (ir_rms * 8.0)

    total_n = dry.size + tail_n
    nfft = 1 << (total_n - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(dry, n=nfft) * np.fft.rfft(ir, n=nfft), n=nfft)[:total_n]
    padded = np.zeros(total_n, dtype=np.float64)
    padded[: dry.size] = dry
    return np.asarray(padded * (1.0 - 0.35 * wet_mix) + wet * wet_mix, dtype=np.float64)


def render_formant_reed(
    sample_rate: int,
    freq_hz: float | None = None,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize organic lip-reed, brass, vocal, and textured cavity sounds.

    Models an asymmetric vibrating reed with pitch/amplitude jitter, parallel Lorentzian
    formant filters, pulse-gated airflow turbulence, optional bubble/spray transients,
    and optional FFT hall reverb.

    :param sample_rate: Target sample rate in Hz.
    :param freq_hz: Optional target fundamental in Hz (used when ``key_sync`` is enabled);
        folded into ``[REED_KEY_SYNC_MIN_HZ, REED_KEY_SYNC_MAX_HZ]`` by octaves.
    :param accent: Hit intensity from ``0.0`` (soft) to ``1.0`` (strong accent).
    :param params: Optional dict configuring ``freq_hz``, ``end_hz``, ``duration_ms``,
        ``anchor_frac``, ``pitch_contour`` (``[[t, ratio], ...]``), ``amp_envelope``
        (``[[t, amp], ...]``), ``formants`` (``[[hz, bw, gain], ...]``), ``low_hz``,
        ``high_hz``, ``brightness``, ``sharpness``, ``asymmetry``, ``jitter``,
        ``jitter_hz``, ``flutter_hz``, ``flutter``, ``air_noise``, ``air_low_hz``,
        ``air_high_hz``, ``splutter``, ``reverb``, ``tail_ms``, and ``drive``.
    :param rng: Optional NumPy random generator for deterministic output.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    spec = _parse_reed_spec(cfg)

    if freq_hz is not None and freq_hz > 0.0:
        effective_base_hz = _fold_reed_freq(freq_hz, REED_KEY_SYNC_MIN_HZ, REED_KEY_SYNC_MAX_HZ)
    else:
        effective_base_hz = spec.base_hz * float(gen.uniform(0.92, 1.08))

    duration_ms = spec.duration_ms * float(gen.uniform(0.92, 1.08))
    num_samples = max(64, _ms_to_samples(duration_ms, sample_rate))
    brightness = _clamp(float(cfg.get("brightness", 0.5)) * (0.85 + 0.30 * level), 0.1, 1.0)

    f0, env = _build_reed_contour(num_samples, sample_rate, spec, effective_base_hz, rng=gen)
    pulse, gate = _lip_reed_excitation(f0, sample_rate, spec, gen)
    cavity = _apply_formant_cavity(pulse, sample_rate, spec, brightness)
    body_peak = float(np.max(np.abs(cavity)))
    if body_peak > _MIN_EPS:
        cavity = cavity / body_peak
    shaped = np.tanh(cavity * env * spec.drive)
    combined = _add_reed_turbulence((shaped, gate, env), sample_rate, spec, rng=gen)

    # Smooth micro-fades at body edges prevent clicks before reverb tailing.
    fade_in = min(num_samples // 6, max(16, _ms_to_samples(4.0, sample_rate)))
    combined[:fade_in] *= np.linspace(0.0, 1.0, fade_in, endpoint=False)
    combined = apply_tail_fade(combined.astype(np.float32), sample_rate, fade_ms=14.0).astype(
        np.float64
    )

    output = _apply_room_reverb(combined, sample_rate, spec.reverb, spec.tail_ms, gen)
    output_f32 = output.astype(np.float32)
    if spec.reverb > 0.01:
        output_f32 = apply_tail_fade(output_f32, sample_rate, fade_ms=80.0)

    anchor_samples = min(max(0, round(num_samples * spec.anchor_frac)), output_f32.size - 1)
    target_peak = NORMALIZATION_CEILING * (0.42 + 0.58 * level)
    normalized = _normalize(output_f32, target_peak)
    return RenderBuffer(
        samples=normalized,
        sample_rate=sample_rate,
        anchor_offset_samples=detect_peak_anchor(normalized, sample_rate, anchor_samples),
    )
