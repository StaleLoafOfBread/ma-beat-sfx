"""Unit tests for pure-NumPy synthesis engines."""

from __future__ import annotations

import numpy as np

from beat_sfx.synth import (
    NoiseBedGenerator,
    render_drum_808,
    render_fm_bell,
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
