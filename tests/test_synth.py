"""Unit tests for pure-NumPy synthesis engines."""

from __future__ import annotations

import numpy as np
import pytest

from beat_sfx.synth import (
    NoiseBedGenerator,
    apply_tail_fade,
    build_ramp_decay_envelope,
    compute_tempo_scale,
    render_buffer_pool,
    render_drum_808,
    render_fm_bell,
    render_formant_reed,
    render_osc_adsr,
    render_rain_pulse,
    render_sleigh_bell_pool,
    render_sleigh_bells,
    render_thunder,
)

SAMPLE_RATE = 48000


def test_all_engines_return_finite_float32_under_unit_peak() -> None:
    """Every synth engine emits finite float32 samples normalized below 1.0."""
    rng = np.random.default_rng(123)
    buffers = [
        render_sleigh_bells(SAMPLE_RATE, accent=1.0, rng=rng),
        render_fm_bell(SAMPLE_RATE, freq_hz=523.25, accent=0.9, rng=rng),
        render_fm_bell(SAMPLE_RATE, accent=0.8, params={"preset": "cowbell"}, rng=rng),
        render_fm_bell(
            SAMPLE_RATE, freq_hz=1100.0, accent=0.9, params={"preset": "woodblock"}, rng=rng
        ),
        render_drum_808(SAMPLE_RATE, accent=1.0, params={"mode": "kick"}, rng=rng),
        render_drum_808(SAMPLE_RATE, accent=0.9, params={"mode": "clap"}, rng=rng),
        render_drum_808(SAMPLE_RATE, accent=0.9, params={"mode": "snare"}, rng=rng),
        render_drum_808(SAMPLE_RATE, accent=0.8, params={"mode": "shaker"}, rng=rng),
        render_drum_808(SAMPLE_RATE, accent=0.8, params={"mode": "hat"}, rng=rng),
        render_osc_adsr(
            SAMPLE_RATE, freq_hz=440.0, accent=0.8, params={"waveform": "saw"}, rng=rng
        ),
        render_osc_adsr(
            SAMPLE_RATE, freq_hz=110.0, accent=0.8, params={"waveform": "theremin"}, rng=rng
        ),
    ]
    for buf in buffers:
        assert buf.samples.dtype == np.float32
        assert buf.samples.ndim == 1
        assert buf.samples.size > 0
        assert buf.sample_rate == SAMPLE_RATE
        assert np.all(np.isfinite(buf.samples))
        assert float(np.max(np.abs(buf.samples))) <= 1.0


def test_sleigh_bells_pre_shake_and_shimmer_spectrum() -> None:
    """Sleigh bells ramp up before anchor_offset_samples and shimmer in 2.5-10 kHz."""
    rng = np.random.default_rng(7)
    buf = render_sleigh_bells(SAMPLE_RATE, accent=1.0, params={"bpm": 120}, rng=rng)
    assert buf.anchor_offset_samples > 0
    assert buf.anchor_offset_samples < buf.samples.size

    pre_shake = buf.samples[: buf.anchor_offset_samples]
    first_half_rms = float(np.sqrt(np.mean(pre_shake[: pre_shake.size // 2] ** 2)))
    second_half_rms = float(np.sqrt(np.mean(pre_shake[pre_shake.size // 2 :] ** 2)))
    assert second_half_rms > first_half_rms

    spectrum = np.abs(np.fft.rfft(buf.samples.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(buf.samples.size, d=1.0 / SAMPLE_RATE)
    total_energy = float(np.sum(spectrum))
    shimmer_mask = (freqs >= 2500.0) & (freqs <= 10000.0)
    shimmer_ratio = float(np.sum(spectrum[shimmer_mask])) / total_energy
    assert shimmer_ratio > 0.55


def test_sleigh_bell_pool_varies_stochastically() -> None:
    """Consecutive hits in a sleigh-bell pool are distinct randomized renders."""
    rng = np.random.default_rng(99)
    pool = render_sleigh_bell_pool(SAMPLE_RATE, count=4, accent=0.9, rng=rng)
    assert len(pool) == 4
    assert not np.allclose(pool[0].samples, pool[1].samples)
    assert not np.allclose(pool[1].samples, pool[2].samples)


def test_noise_bed_generator_continuity() -> None:
    """Stateful noise bed renders contiguous finite blocks without errors."""
    rng = np.random.default_rng(5)
    bed = NoiseBedGenerator(SAMPLE_RATE, color="pink", crackle=0.3, rng=rng)
    block_a = bed.render_frames(4800)
    block_b = bed.render_frames(4800)
    assert block_a.dtype == np.float32
    assert block_a.shape == (4800,)
    assert block_b.shape == (4800,)
    assert np.all(np.isfinite(block_a))
    assert np.all(np.isfinite(block_b))
    assert float(np.max(np.abs(block_a))) > 0.0
    assert not np.allclose(block_a, block_b)


def test_rain_pulse_and_thunder_render_stereo_finite() -> None:
    """Weather synthesis engines render finite stereo float32 buffers within unit peak."""
    rng = np.random.default_rng(17)
    rain = render_rain_pulse(SAMPLE_RATE, accent=0.9, rng=rng)
    thunder = render_thunder(
        SAMPLE_RATE, accent=1.0, params={"duration_ms": 1200, "crack_ms": 120}, rng=rng
    )
    for buf in (rain, thunder):
        assert buf.samples.dtype == np.float32
        assert buf.samples.ndim == 2
        assert buf.samples.shape[1] == 2
        assert buf.samples.shape[0] > 0
        assert buf.sample_rate == SAMPLE_RATE
        assert np.all(np.isfinite(buf.samples))
        assert float(np.max(np.abs(buf.samples))) <= 1.0
        assert float(np.max(np.abs(buf.samples))) > 0.05


def test_formant_reed_engine_and_parameter_shaping() -> None:
    """Generic formant_reed engine supports contours, formants, splutter, reverb, and key sync."""
    rng = np.random.default_rng(31)
    default_buf = render_formant_reed(SAMPLE_RATE, accent=0.95, rng=rng)
    assert default_buf.samples.dtype == np.float32
    assert default_buf.samples.ndim == 1
    assert default_buf.samples.size > 0
    assert default_buf.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(default_buf.samples))
    assert 0.1 < float(np.max(np.abs(default_buf.samples))) <= 1.0

    reverbed = render_formant_reed(
        SAMPLE_RATE,
        accent=0.95,
        params={"duration_ms": 220, "reverb": 0.8, "tail_ms": 1200},
        rng=rng,
    )
    assert reverbed.samples.size > default_buf.samples.size * 3

    dry_buf = render_formant_reed(
        SAMPLE_RATE,
        accent=0.95,
        params={
            "freq_hz": 168,
            "formants": [[350, 115, 1.3], [660, 180, 0.9]],
            "low_hz": 165,
            "high_hz": 3000,
            "air_noise": 0.15,
            "splutter": 0.0,
        },
        rng=rng,
    )
    splutter_buf = render_formant_reed(
        SAMPLE_RATE,
        accent=0.95,
        params={
            "freq_hz": 62,
            "pitch_contour": [[0.0, 1.48], [0.5, 0.97], [1.0, 0.84]],
            "amp_envelope": [[0.0, 0.0], [0.2, 0.9], [0.8, 1.0], [1.0, 0.0]],
            "formants": [[180, 85, 0.7], [2400, 1200, 1.6], [4200, 1800, 1.3]],
            "low_hz": 165,
            "high_hz": 8600,
            "air_noise": 2.0,
            "air_low_hz": 1500,
            "air_high_hz": 5400,
            "splutter": 1.0,
        },
        rng=rng,
    )

    def _hf_ratio(samples: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(samples.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / SAMPLE_RATE)
        return float(np.sum(spec[freqs >= 2000.0])) / (float(np.sum(spec)) + 1e-12)

    assert _hf_ratio(splutter_buf.samples) > _hf_ratio(dry_buf.samples) * 3.0

    keyed = render_formant_reed(
        SAMPLE_RATE,
        freq_hz=98.0,
        accent=0.85,
        params={"end_hz": 78.0},
        rng=rng,
    )
    assert np.all(np.isfinite(keyed.samples))
    assert float(np.max(np.abs(keyed.samples))) <= 1.0


def test_sleigh_bells_warm_decay_tightens_at_faster_tempo() -> None:
    """Warm sleigh bells decay faster at higher BPM so rapid shakes stay articulate."""
    base_params = {
        "preset": "warm",
        "shake_ms": 95,
        "pre_shake_ms": 46,
        "tail_ms": 340,
        "brightness": 0.62,
    }
    buf_120 = render_sleigh_bells(
        SAMPLE_RATE,
        accent=1.0,
        params={**base_params, "bpm": 120.0},
        rng=np.random.default_rng(42),
    )
    buf_160 = render_sleigh_bells(
        SAMPLE_RATE,
        accent=1.0,
        params={**base_params, "bpm": 160.0},
        rng=np.random.default_rng(42),
    )

    def _tail_ratio(buf_samples: np.ndarray, anchor: int) -> float:
        half_win = round(0.010 * SAMPLE_RATE)
        peak_seg = buf_samples[max(0, anchor - half_win) : anchor + half_win].astype(np.float64)
        tail_start = anchor + round(0.100 * SAMPLE_RATE)
        tail_end = anchor + round(0.220 * SAMPLE_RATE)
        tail_seg = buf_samples[tail_start:tail_end].astype(np.float64)
        peak_rms = float(np.sqrt(np.mean(peak_seg**2)))
        tail_rms = float(np.sqrt(np.mean(tail_seg**2)))
        return tail_rms / (peak_rms + 1e-12)

    assert _tail_ratio(buf_160.samples, buf_160.anchor_offset_samples) < _tail_ratio(
        buf_120.samples, buf_120.anchor_offset_samples
    )


def test_sleigh_bells_anchor_tracks_true_rms_peak() -> None:
    """Every warm sleigh-bell hit anchors within 2 ms of its measured 10 ms RMS peak."""
    params = {
        "preset": "warm",
        "shake_ms": 95,
        "pre_shake_ms": 46,
        "tail_ms": 340,
        "brightness": 0.62,
        "bpm": 120.0,
    }
    pool = render_sleigh_bell_pool(
        SAMPLE_RATE, count=20, accent=1.0, params=params, rng=np.random.default_rng(7)
    )
    win = round(0.010 * SAMPLE_RATE)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    before = round(0.010 * SAMPLE_RATE)
    after = round(0.035 * SAMPLE_RATE)
    for buf in pool:
        sq = buf.samples.astype(np.float64) ** 2
        rms = np.sqrt(np.convolve(sq, kernel, mode="same"))
        lo = max(1, buf.anchor_offset_samples - before)
        hi = min(buf.samples.size, buf.anchor_offset_samples + after + 1)
        peak_idx = lo + int(np.argmax(rms[lo:hi]))
        lag_ms = abs(peak_idx - buf.anchor_offset_samples) / SAMPLE_RATE * 1000.0
        assert lag_ms <= 2.0


def test_compute_tempo_scale_handles_defaults_and_bounds() -> None:
    """Tempo scaling returns neutral 1.0 for invalid BPM and clamps to configured bounds."""
    assert compute_tempo_scale(None) == 1.0
    assert compute_tempo_scale(0.0) == 1.0
    assert compute_tempo_scale(float("nan")) == 1.0
    assert compute_tempo_scale(120.0, reference_bpm=120.0) == pytest.approx(1.0)
    assert compute_tempo_scale(300.0, reference_bpm=120.0, min_scale=0.55) == pytest.approx(0.55)
    assert compute_tempo_scale(60.0, reference_bpm=120.0, max_scale=1.25) == pytest.approx(1.25)


def test_build_ramp_decay_envelope_shape_and_stages() -> None:
    """Ramp-decay envelope rises to unity at anchor and sums weighted exponential stages."""
    env = build_ramp_decay_envelope(
        10,
        20,
        1000,
        decay_stages=((0.6, 0.01), (0.4, 0.05)),
        ramp_floor=0.1,
        ramp_power=2.0,
    )
    assert env.shape == (30,)
    assert env[0] == pytest.approx(0.1)
    assert env[9] > env[0]
    assert env[10] == pytest.approx(1.0)
    assert env[-1] < env[10]


def test_render_buffer_pool_enforces_min_count_and_passes_rng() -> None:
    """Generic pool helper clamps count to at least 1 and yields distinct seeded renders."""
    calls = 0

    def _fake_render(gen: np.random.Generator) -> object:
        nonlocal calls
        calls += 1
        return render_drum_808(SAMPLE_RATE, accent=1.0, params={"mode": "kick"}, rng=gen)

    pool_min = render_buffer_pool(_fake_render, 0, rng=np.random.default_rng(1))  # type: ignore[arg-type]
    assert len(pool_min) == 1
    assert calls == 1

    pool = render_buffer_pool(_fake_render, 3, rng=np.random.default_rng(2))  # type: ignore[arg-type]
    assert len(pool) == 3
    assert calls == 4


def test_apply_tail_fade_supports_mono_and_stereo_without_mutating() -> None:
    """Tail fade attenuates both 1-D mono and 2-D stereo tails to zero safely."""
    mono = np.ones(4000, dtype=np.float32)
    faded_mono = apply_tail_fade(mono, SAMPLE_RATE, fade_ms=10.0)
    assert faded_mono.shape == mono.shape
    assert float(faded_mono[0]) == pytest.approx(1.0)
    assert float(faded_mono[-1]) == pytest.approx(0.0)
    assert float(mono[-1]) == pytest.approx(1.0)

    stereo = np.ones((4000, 2), dtype=np.float32)
    faded_stereo = apply_tail_fade(stereo, SAMPLE_RATE, fade_ms=10.0)
    assert faded_stereo.shape == stereo.shape
    np.testing.assert_allclose(faded_stereo[0], [1.0, 1.0])
    np.testing.assert_allclose(faded_stereo[-1], [0.0, 0.0])
    np.testing.assert_allclose(stereo[-1], [1.0, 1.0])


def test_rain_pulse_and_shaker_scale_with_bpm_and_anchor_in_bounds() -> None:
    """Tempo-scaled rain pulses and shakers tighten at higher BPM with valid peak anchors."""
    rain_120 = render_rain_pulse(
        SAMPLE_RATE,
        accent=1.0,
        params={"duration_ms": 95, "bpm": 120.0},
        rng=np.random.default_rng(5),
    )
    rain_160 = render_rain_pulse(
        SAMPLE_RATE,
        accent=1.0,
        params={"duration_ms": 95, "bpm": 160.0},
        rng=np.random.default_rng(5),
    )
    assert rain_160.samples.shape[0] < rain_120.samples.shape[0]
    assert 0 <= rain_120.anchor_offset_samples < rain_120.samples.shape[0]
    assert 0 <= rain_160.anchor_offset_samples < rain_160.samples.shape[0]

    shaker_120 = render_drum_808(
        SAMPLE_RATE,
        accent=1.0,
        params={"mode": "shaker", "duration_ms": 75, "bpm": 120.0},
        rng=np.random.default_rng(9),
    )
    shaker_160 = render_drum_808(
        SAMPLE_RATE,
        accent=1.0,
        params={"mode": "shaker", "duration_ms": 75, "bpm": 160.0},
        rng=np.random.default_rng(9),
    )
    assert shaker_160.samples.shape[0] < shaker_120.samples.shape[0]
    assert 0 <= shaker_120.anchor_offset_samples < shaker_120.samples.shape[0]
    assert 0 <= shaker_160.anchor_offset_samples < shaker_160.samples.shape[0]
