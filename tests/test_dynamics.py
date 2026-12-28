"""Unit tests for musical-intelligence dynamics, ducking, density, tone, and humanization."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from beat_sfx.const import (
    DEFAULT_SAMPLE_RATE,
    LUFS_MAX_GAIN,
    LUFS_MIN_GAIN,
    TONE_MIN_ALPHA,
)
from beat_sfx.dynamics import (
    DynamicsConfig,
    OnePoleToneFilter,
    compute_density_scale,
    evaluate_dynamics,
    lufs_gain_scale,
    sample_curve,
)
from beat_sfx.models import BpmBounds, LayerDef, PackDefinition, TrackDynamics, TrackTiming
from beat_sfx.scheduler import PackScheduler, SchedulerConfig


def test_sample_curve_interpolates_and_clamps() -> None:
    """Linear interpolation handles midpoint, boundaries, and missing durations."""
    curve = (0.0, 0.5, 1.0)
    assert sample_curve(curve, -5.0, 10.0) == 0.0
    assert math.isclose(sample_curve(curve, 2.5, 10.0) or 0.0, 0.25, rel_tol=1e-6)
    assert math.isclose(sample_curve(curve, 5.0, 10.0) or 0.0, 0.5, rel_tol=1e-6)
    assert sample_curve(curve, 99.0, 10.0) == 1.0
    assert sample_curve((), 1.0, 10.0) is None
    assert sample_curve(curve, 1.0, None) is None


def test_lufs_gain_scale_bounds() -> None:
    """LUFS baseline compensation stays gentle and clamped."""
    assert lufs_gain_scale(None) == 1.0
    assert math.isclose(lufs_gain_scale(-14.0), 1.0, rel_tol=1e-6)
    assert lufs_gain_scale(-20.0) < 1.0
    assert lufs_gain_scale(-7.0) > 1.0
    assert lufs_gain_scale(-60.0) == LUFS_MIN_GAIN
    assert lufs_gain_scale(10.0) == LUFS_MAX_GAIN


def test_evaluate_dynamics_neutral_without_data() -> None:
    """Missing TrackDynamics leaves playback completely untouched."""
    frame = evaluate_dynamics(None, 5.0, DynamicsConfig())
    assert frame.gain == 1.0
    assert frame.density_level == 1.0
    assert frame.tone_alpha == 1.0
    assert frame.is_gated is False


def test_evaluate_dynamics_silence_gate_and_breakdown() -> None:
    """Quiet intros gate cleanly and low-band dropouts soften breakdowns."""
    cfg = DynamicsConfig()
    quiet = TrackDynamics(duration_sec=10.0, rms_energy=(0.02, 0.02))
    q_frame = evaluate_dynamics(quiet, 2.0, cfg)
    assert q_frame.is_gated is True
    assert q_frame.gain == 0.0

    full = TrackDynamics(duration_sec=10.0, rms_energy=(0.20, 0.20), band_rms_low=(0.50, 0.50))
    breakdown = TrackDynamics(duration_sec=10.0, rms_energy=(0.20, 0.20), band_rms_low=(0.01, 0.01))
    assert evaluate_dynamics(breakdown, 2.0, cfg).gain < evaluate_dynamics(full, 2.0, cfg).gain


def test_evaluate_dynamics_vocal_ducking_and_tone_match() -> None:
    """Vocals duck overlay level; dark centroid warms bells; high band trims overlap."""
    cfg = DynamicsConfig()
    instrumental = TrackDynamics(
        duration_sec=10.0,
        rms_energy=(0.7, 0.7),
        vocal_activity=(0.0, 0.0),
        spectral_centroid=(4600.0, 4600.0),
        band_rms_high=(0.2, 0.2),
    )
    vocal_busy = TrackDynamics(
        duration_sec=10.0,
        rms_energy=(0.7, 0.7),
        vocal_activity=(1.0, 1.0),
        spectral_centroid=(900.0, 900.0),
        band_rms_high=(0.95, 0.95),
    )
    inst_frame = evaluate_dynamics(instrumental, 5.0, cfg)
    vox_frame = evaluate_dynamics(vocal_busy, 5.0, cfg)
    assert vox_frame.gain < inst_frame.gain * 0.6
    assert math.isclose(inst_frame.tone_alpha, 1.0, rel_tol=1e-6)
    assert math.isclose(vox_frame.tone_alpha, TONE_MIN_ALPHA, rel_tol=1e-6)


def test_compute_density_scale_preserves_on_beats() -> None:
    """On-beats remain audible in quiet verses while weak off-beats thin out."""
    assert compute_density_scale(0.0, 0.4, is_on_beat=False) == 0.0
    assert compute_density_scale(1.0, 0.4, is_on_beat=False) == 1.0
    assert compute_density_scale(0.0, 1.0, is_on_beat=True) >= 0.7


def test_one_pole_tone_filter_attenuates_highs() -> None:
    """Lower alpha attenuates high-frequency energy cleanly."""
    t = np.arange(2048, dtype=np.float32) / DEFAULT_SAMPLE_RATE
    high = np.sin(2.0 * math.pi * 10000.0 * t).astype(np.float32)
    stereo = np.column_stack([high, high])
    raw_rms = float(np.sqrt(np.mean(stereo**2)))
    filt = OnePoleToneFilter()
    filt.apply(stereo, 0.35)
    filtered_rms = float(np.sqrt(np.mean(stereo**2)))
    assert filtered_rms < raw_rms * 0.7


def _test_pack() -> PackDefinition:
    return PackDefinition(
        pack_id="dyn_test",
        name="Dyn Test",
        description="",
        bpm_bounds=BpmBounds(min_bpm=80.0, max_bpm=160.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="sleigh_bells",
                subdivision=2,
                pattern=(1.0, 0.45, 0.85, 0.45),
                gain=0.9,
                params={"shake_ms": 60, "pre_shake_ms": 18, "tail_ms": 120},
            ),
        ),
        source_dir=Path(),
    )


def test_scheduler_respects_silence_gate_and_energy_scaling() -> None:
    """PackScheduler stays silent when gated and plays louder on high-energy sections."""
    pack = _test_pack()
    cfg = SchedulerConfig(sample_rate=DEFAULT_SAMPLE_RATE, master_gain=0.8)
    frames = DEFAULT_SAMPLE_RATE // 2

    sched_silent = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    quiet_dyn = TrackDynamics(duration_sec=20.0, rms_energy=(0.01, 0.01))
    out_silent = sched_silent.render_chunk_float32(
        frames,
        TrackTiming(
            track_key="t1", bpm=120.0, elapsed_sec=1.0, is_playing=True, dynamics=quiet_dyn
        ),
    )
    assert float(np.max(np.abs(out_silent))) == 0.0

    sched_verse = PackScheduler(pack, cfg, rng=np.random.default_rng(2))
    verse_dyn = TrackDynamics(duration_sec=20.0, rms_energy=(0.25, 0.25))
    out_verse = sched_verse.render_chunk_float32(
        frames,
        TrackTiming(
            track_key="t2", bpm=120.0, elapsed_sec=1.0, is_playing=True, dynamics=verse_dyn
        ),
    )

    sched_chorus = PackScheduler(pack, cfg, rng=np.random.default_rng(2))
    chorus_dyn = TrackDynamics(duration_sec=20.0, rms_energy=(0.95, 0.95))
    out_chorus = sched_chorus.render_chunk_float32(
        frames,
        TrackTiming(
            track_key="t2", bpm=120.0, elapsed_sec=1.0, is_playing=True, dynamics=chorus_dyn
        ),
    )
    verse_rms = float(np.sqrt(np.mean(out_verse**2)))
    chorus_rms = float(np.sqrt(np.mean(out_chorus**2)))
    assert chorus_rms > verse_rms * 1.4
