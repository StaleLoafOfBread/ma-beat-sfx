"""Pure-NumPy DSP synthesis engines for Beat SFX."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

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
    DEFAULT_OSC_ATTACK_MS,
    DEFAULT_OSC_DECAY_MS,
    DEFAULT_OSC_FREQ_HZ,
    DEFAULT_OSC_HOLD_MS,
    DEFAULT_OSC_RELEASE_MS,
    DEFAULT_OSC_SUSTAIN,
    DEFAULT_SLEIGH_BRIGHTNESS,
    DEFAULT_SLEIGH_POOL_SIZE,
    DEFAULT_SLEIGH_PRE_SHAKE_MS,
    DEFAULT_SLEIGH_SHAKE_MS,
    DEFAULT_SLEIGH_TAIL_MS,
    DRUM_CLAP_BURST_DECAY_MS,
    DRUM_CLAP_BURST_OFFSETS_MS,
    DRUM_CLAP_TAIL_DECAY_MS,
    DRUM_KICK_AMP_DECAY_MS,
    DRUM_KICK_END_HZ,
    DRUM_KICK_PITCH_DECAY_MS,
    DRUM_KICK_START_HZ,
    DRUM_SHAKER_DURATION_MS,
    HO_BASE_F0_HZ,
    HO_DEFAULT_BASS_BOOST,
    HO_DEFAULT_LOWPASS_HZ,
    HO_FORMANT_BWS_HZ,
    HO_SUB_OCTAVE_MIX,
    MAX_ACCENT,
    MIN_ACCENT,
    MS_PER_SECOND,
    NORMALIZATION_CEILING,
    SLEIGH_WARM_FREQUENCIES_HZ,
    SLEIGH_WARM_GAINS,
    SLEIGH_WARM_NUM_BELLS_MAX,
    SLEIGH_WARM_NUM_BELLS_MIN,
    SLEIGH_WARM_RADIUS_44K,
    SLEIGH_WARM_SOUND_DECAY_44K,
    SLEIGH_WARM_VARY_FACTOR,
    SLEIGH_MAX_TEMPO_SCALE,
    SLEIGH_MIN_TEMPO_SCALE,
    SLEIGH_PHISEM_COLLISION_SCALE,
    SLEIGH_PHISEM_FREQUENCIES_HZ,
    SLEIGH_PHISEM_GAINS,
    SLEIGH_PHISEM_NUM_BELLS_MAX,
    SLEIGH_PHISEM_NUM_BELLS_MIN,
    SLEIGH_PHISEM_RADIUS_44K,
    SLEIGH_PHISEM_REF_SAMPLE_RATE,
    SLEIGH_PHISEM_SOUND_DECAY_44K,
    SLEIGH_PHISEM_VARY_FACTOR,
    SLEIGH_REFERENCE_BPM,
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


def _tempo_scale(bpm: float | None) -> float:
    """Scale shake window length inversely with tempo so fast songs stay crisp."""
    if bpm is None or bpm <= 0.0 or not math.isfinite(bpm):
        return 1.0
    return _clamp(
        SLEIGH_REFERENCE_BPM / bpm,
        SLEIGH_MIN_TEMPO_SCALE,
        SLEIGH_MAX_TEMPO_SCALE,
    )


def _phisem_resonate(  # noqa: PLR0913
    energy: NDArray[np.float64],
    sample_rate: int,
    anchor_idx: int,
    num_bells: float,
    brightness: float,
    rng: np.random.Generator,
    *,
    preset_freqs: tuple[float, ...] = SLEIGH_PHISEM_FREQUENCIES_HZ,
    preset_gains: tuple[float, ...] = SLEIGH_PHISEM_GAINS,
    radius_44k: float = SLEIGH_PHISEM_RADIUS_44K,
    sound_decay_44k: float = SLEIGH_PHISEM_SOUND_DECAY_44K,
    vary_factor: float = SLEIGH_PHISEM_VARY_FACTOR,
    skip_eq: bool = False,
) -> NDArray[np.float32]:
    """Run Perry Cook's PhISEM parallel resonator bank over a shake energy curve."""
    total_samples = energy.size
    rate_scale = SLEIGH_PHISEM_REF_SAMPLE_RATE / float(sample_rate)
    radius = radius_44k**rate_scale
    sound_decay = sound_decay_44k**rate_scale
    base_prob = min(0.95, max(0.0, num_bells / SLEIGH_PHISEM_COLLISION_SCALE))
    hit_prob = 1.0 - (1.0 - base_prob) ** rate_scale

    nyquist_limit = sample_rate * 0.46
    bright_shift = 0.94 + 0.12 * brightness if skip_eq else 0.88 + 0.24 * brightness
    base_freqs = [min(nyquist_limit, freq * bright_shift) for freq in preset_freqs]
    gains = list(preset_gains)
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
                    base_freqs[m] * (1.0 + vary_factor * float(jitters[n, m])),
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

    if skip_eq:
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
        ``tail_ms``, ``brightness``, and ``bpm``.
    :param rng: Optional NumPy random generator for deterministic output.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    scale = _tempo_scale(float(cfg["bpm"]) if "bpm" in cfg and cfg["bpm"] is not None else None)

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

    # Macro shake energy: pre-shake acceleration ramp, sharp snap on beat, fast settle tail.
    energy = np.empty(total_samples, dtype=np.float64)
    ramp_x = np.linspace(0.0, 1.0, pre_samples, endpoint=False, dtype=np.float64)
    energy[:pre_samples] = 0.06 + 0.94 * (ramp_x**2.0)
    post_len = total_samples - pre_samples
    post_t = np.arange(post_len, dtype=np.float64) / float(sample_rate)
    is_warm = str(cfg.get("preset", "")).lower() == "warm"
    if is_warm:
        # Two-stage decay: sharp initial drop (-6 dB in ~25 ms) into a long airy shimmer tail.
        energy[pre_samples:] = 0.58 * np.exp(-post_t / 0.028) + 0.42 * np.exp(-post_t / 0.145)
        num_bells = SLEIGH_WARM_NUM_BELLS_MIN + (
            SLEIGH_WARM_NUM_BELLS_MAX - SLEIGH_WARM_NUM_BELLS_MIN
        ) * level
        rendered = _phisem_resonate(
            energy,
            sample_rate,
            pre_samples,
            num_bells,
            brightness,
            gen,
            preset_freqs=SLEIGH_WARM_FREQUENCIES_HZ,
            preset_gains=SLEIGH_WARM_GAINS,
            radius_44k=SLEIGH_WARM_RADIUS_44K,
            sound_decay_44k=SLEIGH_WARM_SOUND_DECAY_44K,
            vary_factor=SLEIGH_WARM_VARY_FACTOR,
            skip_eq=True,
        )
    else:
        decay_sec = max(0.025, (tail_ms * 0.34) / MS_PER_SECOND)
        energy[pre_samples:] = np.exp(-post_t / decay_sec)
        num_bells = SLEIGH_PHISEM_NUM_BELLS_MIN + (
            SLEIGH_PHISEM_NUM_BELLS_MAX - SLEIGH_PHISEM_NUM_BELLS_MIN
        ) * level
        rendered = _phisem_resonate(energy, sample_rate, pre_samples, num_bells, brightness, gen)

    # Apply a smooth tail fade-out over the last 10 ms to avoid truncation clicks.
    fade_len = min(total_samples // 4, max(16, _ms_to_samples(10.0, sample_rate)))
    rendered[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    target_peak = NORMALIZATION_CEILING * (0.42 + 0.58 * level)
    return RenderBuffer(
        samples=_normalize(rendered, target_peak),
        sample_rate=sample_rate,
        anchor_offset_samples=pre_samples,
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
    gen = rng if rng is not None else np.random.default_rng()
    pool_size = max(1, count)
    return [
        render_sleigh_bells(sample_rate, accent=accent, params=params, rng=gen)
        for _ in range(pool_size)
    ]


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
    high_hz = float(cfg.get("freq_high_hz", COWBELL_FREQ_HIGH_HZ)) * float(gen.uniform(0.992, 1.008))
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
    fade_len = min(num_samples // 4, max(8, _ms_to_samples(10.0, sample_rate)))
    combined[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    target_peak = NORMALIZATION_CEILING * (0.42 + 0.58 * level)
    return RenderBuffer(
        samples=_normalize(combined.astype(np.float32), target_peak),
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
    return RenderBuffer(
        samples=_normalize(out.astype(np.float32), target_peak),
        sample_rate=sample_rate,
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
    duration_ms = float(cfg.get("duration_ms", DRUM_SHAKER_DURATION_MS)) * float(
        rng.uniform(0.90, 1.10)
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
    return RenderBuffer(
        samples=_normalize((noise * env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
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
        ``"square"``, ``"saw"``), ``attack_ms``, ``decay_ms``, ``sustain``,
        ``hold_ms``, and ``release_ms``.
    :param rng: Unused; accepted for uniform engine signature.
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
    else:
        raise ValueError(f"Unsupported osc_adsr waveform: {waveform!r}")

    env = _build_adsr_envelope(total_n, (attack_n, decay_n, hold_n, release_n), sustain)
    target_peak = NORMALIZATION_CEILING * (0.35 + 0.65 * level)
    return RenderBuffer(
        samples=_normalize((osc * env).astype(np.float32), target_peak),
        sample_rate=sample_rate,
    )


def _formant_filter(
    signal: NDArray[np.float64],
    sample_rate: int,
    f_start_hz: float,
    f_end_hz: float,
    bandwidth_hz: float,
) -> NDArray[np.float64]:
    """Filter ``signal`` through a time-varying second-order vocal formant resonator."""
    n = signal.size
    if n == 0:
        return signal
    radius = math.exp(-math.pi * bandwidth_hz / float(sample_rate))
    a2 = radius * radius
    freqs = np.linspace(f_start_hz, f_end_hz, n, dtype=np.float64)
    a1 = -2.0 * radius * np.cos(_TWO_PI * freqs / float(sample_rate))
    gain = 1.0 - radius
    out = np.empty(n, dtype=np.float64)
    y1 = 0.0
    y2 = 0.0
    for i in range(n):
        val = gain * signal[i] - a1[i] * y1 - a2 * y2
        y2 = y1
        y1 = val
        out[i] = val
    return out


def _lowpass_one_pole(
    signal: NDArray[np.float64],
    cutoff_hz: float,
    sample_rate: int,
) -> NDArray[np.float64]:
    """Apply a smooth one-pole low-pass filter to warm high frequencies."""
    if signal.size == 0:
        return signal
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (_TWO_PI * max(20.0, cutoff_hz))
    alpha = dt / (rc + dt)
    out = np.empty_like(signal)
    state = 0.0
    for i in range(signal.size):
        state += alpha * (signal[i] - state)
        out[i] = state
    return out


def _render_ho_syllable(
    sample_rate: int,
    duration_ms: float,
    pitch_knots_hz: tuple[float, float, float],
    formants_start_hz: tuple[float, float, float, float],
    formants_end_hz: tuple[float, float, float, float],
    breath_ms: float,
    tremolo_depth: float,
    formant_shift: float,
    bass_boost: float,
    lowpass_hz: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Synthesize a single warm, bass-boosted 'Ho!' syllable using cascade formants."""
    total_n = max(1, _ms_to_samples(duration_ms, sample_rate))
    breath_n = min(total_n // 2, max(1, _ms_to_samples(breath_ms, sample_rate)))
    t = np.arange(total_n, dtype=np.float64) / float(sample_rate)
    frac = np.linspace(0.0, 1.0, total_n, dtype=np.float64)

    # Three-point pitch arc: quick upward scoop on onset, peak around 12%, then warm downward glide.
    f_onset, f_peak, f_end = pitch_knots_hz
    pitch_curve = np.interp(frac, (0.0, 0.12, 1.0), (f_onset, f_peak, f_end))
    vibrato = 1.0 + 0.011 * np.sin(_TWO_PI * 5.6 * t)
    jitter = 1.0 + rng.normal(0.0, 0.002, size=total_n)
    phase = np.cumsum((pitch_curve * vibrato * jitter) / float(sample_rate)) % 1.0

    # Rosenberg-style glottal pulse train with lip-radiation differentiation.
    open_q = 0.52
    close_q = 0.12
    glottal = np.zeros(total_n, dtype=np.float64)
    m1 = phase < open_q
    m2 = (phase >= open_q) & (phase < open_q + close_q)
    glottal[m1] = 0.5 * (1.0 - np.cos(math.pi * phase[m1] / open_q))
    glottal[m2] = np.cos(0.5 * math.pi * (phase[m2] - open_q) / close_q)
    glottal = np.diff(glottal, prepend=glottal[0])

    # Voicing envelope: fast rounded rise after the /h/ breath, long belly-laugh tail.
    voice_env = np.ones(total_n, dtype=np.float64)
    v_attack = min(total_n, max(1, _ms_to_samples(52.0, sample_rate)))
    voice_start = max(0, breath_n - v_attack // 2)
    voice_env[:voice_start] = 0.0
    ramp_end = min(total_n, voice_start + v_attack)
    if ramp_end > voice_start:
        voice_env[voice_start:ramp_end] = np.linspace(0.0, 1.0, ramp_end - voice_start) ** 1.15
    elapsed_v = np.maximum(0.0, t - (voice_start / float(sample_rate)))
    decay_tau = max(0.14, (duration_ms * 0.58) / MS_PER_SECOND)
    voice_env *= np.exp(-elapsed_v / decay_tau)
    if tremolo_depth > 0.0:
        voice_env *= 1.0 + tremolo_depth * np.sin(_TWO_PI * 5.8 * elapsed_v)
    tail_fade = min(total_n // 3, max(24, _ms_to_samples(55.0, sample_rate)))
    voice_env[-tail_fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, tail_fade)))

    # Soft aspirated /h/ onset breath plus faint continuous vocal breathiness.
    breath_env = np.zeros(total_n, dtype=np.float64)
    breath_env[:breath_n] = np.hanning(max(2, breath_n * 2))[:breath_n]
    noise = rng.standard_normal(total_n) * (0.24 * breath_env + 0.025 * voice_env)

    excitation = glottal * voice_env * 3.2 + noise

    # Cascade F1 -> F2 -> F3 -> F4 reproduces the booming H2 dominance at F1.
    vocal = excitation
    for f0, f1, bw in zip(formants_start_hz, formants_end_hz, HO_FORMANT_BWS_HZ, strict=True):
        vocal = _formant_filter(
            vocal,
            sample_rate,
            f0 * formant_shift,
            f1 * formant_shift,
            bw,
        )

    # Restrained parallel F3/F4 blend keeps intelligibility without exposing synthetic edge.
    f3_ring = _formant_filter(
        excitation,
        sample_rate,
        formants_start_hz[2] * formant_shift,
        formants_end_hz[2] * formant_shift,
        HO_FORMANT_BWS_HZ[2] * 1.1,
    )
    f4_ring = _formant_filter(
        excitation,
        sample_rate,
        formants_start_hz[3] * formant_shift,
        formants_end_hz[3] * formant_shift,
        HO_FORMANT_BWS_HZ[3] * 1.2,
    )
    peak = float(np.max(np.abs(vocal))) + 1e-9
    f3_peak = float(np.max(np.abs(f3_ring))) + 1e-9
    f4_peak = float(np.max(np.abs(f4_ring))) + 1e-9
    shaped = (
        (vocal / peak) * voice_env
        + 0.08 * (f3_ring / f3_peak) * voice_env
        + 0.04 * (f4_ring / f4_peak) * voice_env
    )

    # Warm two-stage low-pass hides upper synthesis artifacts.
    warm = _lowpass_one_pole(
        _lowpass_one_pole(shaped, lowpass_hz, sample_rate),
        lowpass_hz * 1.15,
        sample_rate,
    )

    # Sub-octave chest sine + low-shelf bass boost anchor the laugh as a warm bass element.
    boost = _clamp(bass_boost, 0.0, 1.5)
    if boost > 0.0:
        sub_phase = np.cumsum((0.5 * pitch_curve * vibrato) / float(sample_rate)) % 1.0
        sub_osc = np.sin(_TWO_PI * sub_phase) * voice_env
        low_shelf = _lowpass_one_pole(warm, 260.0, sample_rate)
        warm = warm + boost * (HO_SUB_OCTAVE_MIX * sub_osc + 1.15 * low_shelf)

    return np.tanh(warm * 1.25)


def render_ho_ho_ho(
    sample_rate: int,
    accent: float = 1.0,
    params: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> RenderBuffer:
    """
    Synthesize a jolly, bass-boosted three-syllable 'Ho Ho Ho!' using cascade formants.

    :param sample_rate: Target sample rate in Hz.
    :param accent: Hit intensity from ``0.0`` to ``1.0``.
    :param params: Optional dict supporting ``base_f0_hz``, ``bass_boost``, and ``lowpass_hz``.
    :param rng: Optional NumPy random generator for organic per-render variance.
    """
    cfg = params or {}
    gen = rng if rng is not None else np.random.default_rng()
    level = _clamp(accent, MIN_ACCENT, MAX_ACCENT)
    base_f0 = float(cfg.get("base_f0_hz", HO_BASE_F0_HZ)) * float(gen.uniform(0.96, 1.04))
    bass_boost = float(cfg.get("bass_boost", HO_DEFAULT_BASS_BOOST))
    lowpass_hz = float(cfg.get("lowpass_hz", HO_DEFAULT_LOWPASS_HZ))
    formant_shift = float(gen.uniform(0.96, 1.04))

    # (offset_ms, dur_ms, pitch_knots, f_start, f_end, breath_ms, tremolo, gain)
    syllables = [
        (
            0.0,
            390.0,
            (base_f0 * 1.15, base_f0 * 1.25, base_f0 * 0.99),
            (585.0, 920.0, 2580.0, 3080.0),
            (515.0, 850.0, 2595.0, 3115.0),
            48.0,
            0.04,
            0.78,
        ),
        (
            480.0,
            410.0,
            (base_f0 * 0.97, base_f0 * 1.05, base_f0 * 0.88),
            (485.0, 750.0, 2460.0, 3020.0),
            (425.0, 645.0, 2460.0, 3000.0),
            52.0,
            0.05,
            1.00,
        ),
        (
            980.0,
            920.0,
            (base_f0 * 0.78, base_f0 * 0.92, base_f0 * 0.51),
            (430.0, 795.0, 2450.0, 2790.0),
            (370.0, 615.0, 2405.0, 2690.0),
            62.0,
            0.14,
            0.90,
        ),
    ]
    total_ms = 2120.0
    total_n = max(1, _ms_to_samples(total_ms, sample_rate))
    out = np.zeros(total_n, dtype=np.float64)
    for offset_ms, dur_ms, p_knots, f_start, f_end, breath_ms, trem, gain in syllables:
        jitter_ms = float(gen.uniform(-12.0, 12.0)) if offset_ms > 0.0 else 0.0
        start_i = max(0, _ms_to_samples(offset_ms + jitter_ms, sample_rate))
        p_jit = float(gen.uniform(0.98, 1.02))
        syl = _render_ho_syllable(
            sample_rate,
            dur_ms * float(gen.uniform(0.95, 1.05)),
            (p_knots[0] * p_jit, p_knots[1] * p_jit, p_knots[2] * p_jit),
            f_start,
            f_end,
            breath_ms * float(gen.uniform(0.90, 1.12)),
            trem,
            formant_shift,
            bass_boost,
            lowpass_hz,
            gen,
        )
        end_i = min(total_n, start_i + syl.size)
        out[start_i:end_i] += syl[: end_i - start_i] * gain

    target_peak = NORMALIZATION_CEILING * (0.45 + 0.55 * level)
    return RenderBuffer(
        samples=_normalize(out.astype(np.float32), target_peak),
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
