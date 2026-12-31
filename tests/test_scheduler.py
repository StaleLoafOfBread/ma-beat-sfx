"""Unit tests for dual-mode beat grid scheduling, phase sync, and WAV streaming."""

from __future__ import annotations

import asyncio
import logging
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beat_sfx import scheduler as sched_mod
from beat_sfx import stream as stream_mod
from beat_sfx.const import (
    DEFAULT_SAMPLE_RATE,
    SILENCEREMOVE_WINDOW_MS,
    UNTRACKED_DEFAULT_BPM,
    UNTRACKED_SILENT,
    WAV_STREAM_UNKNOWN_SIZE,
)
from beat_sfx.models import BpmBounds, LayerDef, PackDefinition, TrackDynamics, TrackTiming
from beat_sfx.packs import load_packs
from beat_sfx.scheduler import (
    BeatGrid,
    GridEvent,
    PackScheduler,
    SchedulerConfig,
    build_voice_bank,
    fold_bpm,
    pattern_step_index,
)
from beat_sfx.stream import (
    OverlayStreamSession,
    build_silenceremove_gate_pcm,
    build_streaming_wav_header,
)

SAMPLE_RATE = DEFAULT_SAMPLE_RATE


def test_fold_bpm() -> None:
    """BPM folding keeps tempi inside pack bounds and rejects invalid values."""
    bounds = BpmBounds(min_bpm=75.0, max_bpm=145.0)
    assert fold_bpm(170.0, bounds) == 85.0
    assert fold_bpm(50.0, bounds) == 100.0
    assert fold_bpm(120.0, bounds) == 120.0
    assert fold_bpm(148.0, bounds) == 74.0
    assert fold_bpm(146.0, bounds) == 146.0
    assert fold_bpm(0.0, bounds) is None
    assert fold_bpm(-90.0, bounds) is None
    assert fold_bpm(float("nan"), bounds) is None
    assert fold_bpm(None, bounds) is None

    octave_bounds = BpmBounds(min_bpm=65.0, max_bpm=130.0)
    assert fold_bpm(135.0, octave_bounds) == 67.5
    assert fold_bpm(148.0, octave_bounds) == 74.0
    assert fold_bpm(170.0, octave_bounds) == 85.0
    assert fold_bpm(60.0, octave_bounds) == 120.0
    assert fold_bpm(130.0, octave_bounds) == 130.0
    assert fold_bpm(65.0, octave_bounds) == 65.0


def test_beat_grid_four_four_and_three_four_downbeat_reset() -> None:
    """Analyzed downbeats reset step indices cleanly for 3/4 waltz timing."""
    beats = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    downbeats = (0.0, 1.5)
    timing = TrackTiming(track_key="waltz", bpm=120.0, beats=beats, downbeats=downbeats)
    grid, eff_bpm = BeatGrid.from_timing(
        timing,
        BpmBounds(min_bpm=80.0, max_bpm=160.0),
        untracked_behavior=UNTRACKED_SILENT,
        default_bpm=120.0,
    )
    assert grid is not None
    assert eff_bpm == 120.0
    events = grid.events_in_window(0.0, 2.6, subdivision=1)
    assert [(round(e.time_sec, 3), e.step_in_bar) for e in events] == [
        (0.0, 0),
        (0.5, 1),
        (1.0, 2),
        (1.5, 0),
        (2.0, 1),
        (2.5, 2),
    ]


def test_sleigh_bell_peak_aligns_within_one_ms_of_beat() -> None:
    """Pre-shake anchor placement aligns the hit start precisely to the beat timestamp."""
    pack = PackDefinition(
        pack_id="test_bell",
        name="Test Bell",
        description="",
        bpm_bounds=BpmBounds(min_bpm=80.0, max_bpm=160.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="sleigh_bells",
                subdivision=1,
                pattern=(1.0, 0.0, 0.0, 0.0),
                gain=1.0,
                params={"shake_ms": 80, "pre_shake_ms": 28, "tail_ms": 180},
            ),
        ),
        source_dir=Path(),
    )
    cfg = SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0, phase_offset_ms=0.0)
    scheduler = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    bank = build_voice_bank(pack, SAMPLE_RATE, 120.0, None, (True, np.random.default_rng(1)))
    scheduler.swap_voice_bank(bank, ("t1", 120.0, None, True))
    anchor_samples = bank.layers[0].accent_pool[0].anchor_offset_samples

    # Render 1.0 s in 100 ms chunks advancing elapsed_sec just like live playback.
    frames_per_chunk = SAMPLE_RATE // 10
    chunks = [
        scheduler.render_chunk_float32(
            frames_per_chunk,
            TrackTiming(
                track_key="t1",
                bpm=120.0,
                beats=(0.5, 1.0, 1.5, 2.0),
                elapsed_sec=idx * 0.1,
                is_playing=True,
            ),
        )
        for idx in range(10)
    ]
    full = np.concatenate(chunks, axis=0)
    mono_abs = np.abs(full[:, 0])
    # Pre-shake must start before t = 0.5 s (28 ms = 1344 samples before frame 24000).
    assert float(np.max(mono_abs[:22000])) == 0.0
    assert float(np.max(mono_abs[22500:24000])) > 0.0
    first_nonzero = int(np.argmax(mono_abs > 1e-4))
    hit_samples = bank.layers[0].accent_pool[0].samples
    buf_onset = int(np.argmax(np.abs(hit_samples) > 1e-4))
    expected_start = round(0.5 * SAMPLE_RATE) - anchor_samples + buf_onset
    tolerance_samples = SAMPLE_RATE // 1000  # 1 ms
    assert abs(first_nonzero - expected_start) <= tolerance_samples


def test_phase_offset_shifts_hit_positions() -> None:
    """Positive phase offset shifts hits earlier; negative delays them."""
    pack = PackDefinition(
        pack_id="test_sharp",
        name="Test Sharp",
        description="Inline sharp-onset pack for phase-offset verification.",
        bpm_bounds=BpmBounds(min_bpm=75.0, max_bpm=145.0),
        humanize_ms=0.0,
        source_dir=Path(),
        layers=(
            LayerDef(
                layer_type="synth",
                engine="fm_bell",
                subdivision=1,
                pattern=(1.0,),
                params={"preset": "cowbell"},
            ),
        ),
    )
    timing = TrackTiming(
        track_key="t1",
        bpm=120.0,
        beats=(0.5, 1.0, 1.5, 2.0),
        elapsed_sec=0.2,
        is_playing=True,
    )
    num_frames = SAMPLE_RATE  # 1.0 s window

    sched_zero = PackScheduler(
        pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0, phase_offset_ms=0.0),
        rng=np.random.default_rng(1),
    )
    sched_pos = PackScheduler(
        pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0, phase_offset_ms=100.0),
        rng=np.random.default_rng(1),
    )
    sched_neg = PackScheduler(
        pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0, phase_offset_ms=-100.0),
        rng=np.random.default_rng(1),
    )

    out_zero = sched_zero.render_chunk_float32(num_frames, timing)[:, 0]
    out_pos = sched_pos.render_chunk_float32(num_frames, timing)[:, 0]
    out_neg = sched_neg.render_chunk_float32(num_frames, timing)[:, 0]

    first_zero = int(np.argmax(np.abs(out_zero) > 1e-3))
    first_pos = int(np.argmax(np.abs(out_pos) > 1e-3))
    first_neg = int(np.argmax(np.abs(out_neg) > 1e-3))
    assert (first_zero - first_pos) / SAMPLE_RATE > 0.09
    assert (first_neg - first_zero) / SAMPLE_RATE > 0.09


def test_pause_fades_to_silence_and_seek_resyncs() -> None:
    """Pausing fades output to exact silence; seek jumps re-anchor cleanly."""
    pack = load_packs()["sleigh_bells"]
    cfg = SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=0.8)
    scheduler = PackScheduler(pack, cfg, rng=np.random.default_rng(2))

    playing = TrackTiming(track_key="t1", bpm=120.0, elapsed_sec=0.0, is_playing=True)
    active_chunk = scheduler.render_chunk_float32(4800, playing)
    assert float(np.max(np.abs(active_chunk))) > 0.0

    paused = TrackTiming(track_key="t1", bpm=120.0, elapsed_sec=0.1, is_playing=False)
    fade_chunk = scheduler.render_chunk_float32(4800, paused)
    assert float(np.max(np.abs(fade_chunk[-100:]))) == 0.0

    silent_chunk = scheduler.render_chunk_float32(4800, paused)
    assert float(np.max(np.abs(silent_chunk))) == 0.0

    # Seek jump > 120 ms re-anchors immediately to the new position.
    jumped = TrackTiming(track_key="t1", bpm=120.0, elapsed_sec=5.0, is_playing=True)
    after_seek = scheduler.render_chunk_float32(4800, jumped)
    assert float(np.max(np.abs(after_seek))) > 0.0


def test_unanalyzed_track_silent_vs_default_bpm() -> None:
    """Unanalyzed tracks honor ``silent`` vs ``default_bpm`` fallback."""
    pack = load_packs()["sleigh_bells"]
    unanalyzed = TrackTiming(track_key="unknown", bpm=None, elapsed_sec=0.0, is_playing=True)

    silent_sched = PackScheduler(
        pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, untracked_behavior=UNTRACKED_SILENT),
        rng=np.random.default_rng(3),
    )
    assert float(np.max(np.abs(silent_sched.render_chunk_float32(4800, unanalyzed)))) == 0.0

    fallback_sched = PackScheduler(
        pack,
        SchedulerConfig(
            sample_rate=SAMPLE_RATE,
            untracked_behavior=UNTRACKED_DEFAULT_BPM,
            default_bpm=120.0,
        ),
        rng=np.random.default_rng(3),
    )
    assert float(np.max(np.abs(fallback_sched.render_chunk_float32(4800, unanalyzed)))) > 0.0


def test_heavy_concurrent_voices_soft_clip_without_wraparound() -> None:
    """Stacked high-gain layers soft-clip smoothly inside signed 16-bit bounds."""
    loud_pack = PackDefinition(
        pack_id="loud",
        name="Loud",
        description="",
        bpm_bounds=BpmBounds(min_bpm=60.0, max_bpm=180.0),
        humanize_ms=0.0,
        layers=tuple(
            LayerDef(
                layer_type="synth",
                engine="fm_bell",
                subdivision=1,
                pattern=(1.0,),
                gain=2.0,
                params={"preset": "cowbell"},
            )
            for _ in range(8)
        ),
        source_dir=Path(),
    )
    scheduler = PackScheduler(
        loud_pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0),
        rng=np.random.default_rng(4),
    )
    timing = TrackTiming(track_key="loud", bpm=120.0, elapsed_sec=0.0, is_playing=True)
    pcm = scheduler.render_chunk_pcm16(4800, timing)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert samples.size == 9600
    assert int(np.max(np.abs(samples))) <= 32767
    assert int(np.max(np.abs(samples))) > 20000


def test_streaming_wav_header_gate_and_session() -> None:
    """Live WAV stream emits a streaming header, silenceremove gate pulse, and PCM chunks."""
    header = build_streaming_wav_header(SAMPLE_RATE, channels=2, bit_depth=16)
    assert len(header) == 44
    assert header[:4] == b"RIFF"
    assert header[8:12] == b"WAVE"
    riff_size, data_size = (
        struct.unpack_from("<I", header, 4)[0],
        struct.unpack_from("<I", header, 40)[0],
    )
    assert riff_size == WAV_STREAM_UNKNOWN_SIZE
    assert data_size == WAV_STREAM_UNKNOWN_SIZE

    gate = build_silenceremove_gate_pcm(SAMPLE_RATE, channels=2)
    gate_samples = np.frombuffer(gate, dtype="<i2")
    peak_norm = float(np.max(np.abs(gate_samples))) / 32768.0
    # Must exceed FFmpeg's -40 dB (0.01) silenceremove threshold on both peak and 20 ms RMS.
    assert peak_norm > 0.012
    ch0 = gate_samples.reshape(-1, 2)[:, 0].astype(np.float64) / 32768.0
    window_frames = round(SILENCEREMOVE_WINDOW_MS * SAMPLE_RATE / 1000.0)
    rms_20ms = float(np.sqrt(np.sum(ch0**2) / max(window_frames, ch0.size)))
    assert rms_20ms > 0.015
    assert abs(float(ch0[0])) < 1e-4
    assert abs(float(ch0[-1])) < 1e-4

    pack = load_packs()["sleigh_bells"]
    timing = TrackTiming(track_key="t1", bpm=120.0, elapsed_sec=0.0, is_playing=True)
    session = OverlayStreamSession(
        pack=pack,
        config_provider=lambda: SchedulerConfig(sample_rate=SAMPLE_RATE),
        timing_provider=lambda: timing,
        pace_realtime=False,
        chunk_duration_ms=50,
    )
    initially_active = session.has_been_active
    assert not initially_active

    async def _collect_three() -> list[bytes]:
        gen = session.iter_wav_chunks()
        chunks = [await anext(gen) for _ in range(3)]
        await gen.aclose()
        return chunks

    emitted = asyncio.run(_collect_three())
    assert session.has_been_active
    assert emitted[0] == header
    assert emitted[1] == gate
    expected_pcm_bytes = round(0.05 * SAMPLE_RATE) * 2 * 2
    assert len(emitted[2]) == expected_pcm_bytes


def test_pattern_step_index_multi_bar_and_single_bar() -> None:
    """Multi-bar patterns advance bar by bar; shorter patterns wrap inside each bar."""
    ev_bar2_beat1 = GridEvent(time_sec=4.5, step_in_bar=1, bar_index=2)
    assert pattern_step_index(ev_bar2_beat1, pattern_len=16, steps_per_bar=4) == 9
    assert pattern_step_index(ev_bar2_beat1, pattern_len=4, steps_per_bar=4) == 1
    assert pattern_step_index(ev_bar2_beat1, pattern_len=2, steps_per_bar=4) == 1


def test_uniform_events_wrap_step_in_bar() -> None:
    """BPM-only grid wraps ``step_in_bar`` modulo steps per bar and increments ``bar_index``."""
    grid = BeatGrid(effective_bpm=120.0, beats_per_bar=4)
    events = grid.events_in_window(0.0, 2.6, subdivision=1)
    assert [(round(e.time_sec, 3), e.step_in_bar, e.bar_index) for e in events] == [
        (0.0, 0, 0),
        (0.5, 1, 0),
        (1.0, 2, 0),
        (1.5, 3, 0),
        (2.0, 0, 1),
        (2.5, 1, 1),
    ]


def test_tracked_events_extrapolate_negative_pre_intro_bars() -> None:
    """Pre-``beats[0]`` intro extrapolation assigns negative bar indices cleanly."""
    grid = BeatGrid(effective_bpm=120.0, beats=(2.0, 2.5, 3.0), downbeats=(2.0,), beats_per_bar=4)
    events = grid.events_in_window(0.0, 2.1, subdivision=1)
    assert [(round(e.time_sec, 3), e.step_in_bar, e.bar_index) for e in events] == [
        (0.0, 0, -1),
        (0.5, 1, -1),
        (1.0, 2, -1),
        (1.5, 3, -1),
        (2.0, 0, 0),
    ]


def test_big_moment_and_cooldown_ignore_disabled_adaptive_density() -> None:
    """Quiet tracks do not fire ``big_moment`` hits when ``enable_adaptive_density`` is off."""
    pack = PackDefinition(
        pack_id="big_moment_test",
        name="Big Moment Test",
        description="",
        bpm_bounds=BpmBounds(min_bpm=60.0, max_bpm=180.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="drum_808",
                subdivision=1,
                pattern=(1.0, 0.0, 0.0, 0.0),
                trigger="big_moment",
                cooldown_bars=2,
                params={"mode": "kick"},
            ),
        ),
        source_dir=Path(),
    )
    cfg = SchedulerConfig(
        sample_rate=SAMPLE_RATE,
        master_gain=1.0,
        enable_adaptive_density=False,
        enable_dynamic_volume=False,
        enable_humanization=False,
    )

    quiet_dyn = TrackDynamics(
        duration_sec=10.0,
        rms_energy=(0.15, 0.15),
        band_rms_low=(0.10, 0.10),
    )
    quiet_sched = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    quiet_out = quiet_sched.render_chunk_float32(
        SAMPLE_RATE * 2,
        TrackTiming(track_key="q", bpm=120.0, elapsed_sec=0.0, is_playing=True, dynamics=quiet_dyn),
    )
    assert float(np.max(np.abs(quiet_out))) == 0.0

    loud_dyn = TrackDynamics(
        duration_sec=10.0,
        rms_energy=(0.90, 0.90),
        band_rms_low=(0.85, 0.85),
    )
    loud_sched = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    # Bar 0 fires (t=0.0); bar 1 (t=2.0) is suppressed by cooldown_bars=2; bar 2 (t=4.0) fires.
    bar0 = loud_sched.render_chunk_float32(
        SAMPLE_RATE * 2,
        TrackTiming(track_key="l", bpm=120.0, elapsed_sec=0.0, is_playing=True, dynamics=loud_dyn),
    )
    bar1 = loud_sched.render_chunk_float32(
        SAMPLE_RATE * 2,
        TrackTiming(track_key="l", bpm=120.0, elapsed_sec=2.0, is_playing=True, dynamics=loud_dyn),
    )
    bar2 = loud_sched.render_chunk_float32(
        SAMPLE_RATE * 2,
        TrackTiming(track_key="l", bpm=120.0, elapsed_sec=4.0, is_playing=True, dynamics=loud_dyn),
    )
    assert float(np.max(np.abs(bar0))) > 0.1
    assert float(np.max(np.abs(bar1[100:]))) == 0.0
    assert float(np.max(np.abs(bar2))) > 0.1


def test_playback_speed_scales_scheduled_hit_timing() -> None:
    """At 2x playback speed, a downbeat 1.0 s into the track plays at 0.5 s of output."""
    pack = PackDefinition(
        pack_id="speed_test",
        name="Speed Test",
        description="",
        bpm_bounds=BpmBounds(min_bpm=60.0, max_bpm=180.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="fm_bell",
                subdivision=1,
                pattern=(1.0, 0.0, 0.0, 0.0),
                params={"preset": "cowbell"},
            ),
        ),
        source_dir=Path(),
    )
    scheduler = PackScheduler(
        pack,
        SchedulerConfig(sample_rate=SAMPLE_RATE, master_gain=1.0, enable_humanization=False),
        rng=np.random.default_rng(1),
    )
    timing = TrackTiming(
        track_key="spd",
        bpm=120.0,
        beats=(1.0, 1.5, 2.0),
        downbeats=(1.0,),
        elapsed_sec=0.0,
        is_playing=True,
        playback_speed=2.0,
    )
    out = scheduler.render_chunk_float32(SAMPLE_RATE, timing)[:, 0]
    first_hit_sec = int(np.argmax(np.abs(out) > 1e-3)) / SAMPLE_RATE
    assert abs(first_hit_sec - 0.5) < 0.02


def test_tracked_events_wrap_outro_step_in_bar() -> None:
    """Post-``beats[-1]`` outro extrapolation wraps ``step_in_bar`` modulo steps per bar."""
    grid = BeatGrid(
        effective_bpm=120.0, beats=(0.0, 0.5, 1.0, 1.5), downbeats=(0.0,), beats_per_bar=4
    )
    events = grid.events_in_window(1.5, 3.6, subdivision=1)
    assert [(round(e.time_sec, 3), e.step_in_bar, e.bar_index) for e in events] == [
        (1.5, 3, 0),
        (2.0, 0, 1),
        (2.5, 1, 1),
        (3.0, 2, 1),
        (3.5, 3, 1),
    ]


def test_drum_808_scales_with_pattern_accent_and_adaptive_density() -> None:
    """Pooled drum_808 hits respect pattern accent levels rather than ignoring them."""
    pack = PackDefinition(
        pack_id="drum_accent_test",
        name="Drum Accent Test",
        description="",
        bpm_bounds=BpmBounds(min_bpm=60.0, max_bpm=180.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="drum_808",
                subdivision=1,
                pattern=(1.0, 0.25),
                params={"mode": "kick"},
            ),
        ),
        source_dir=Path(),
    )
    cfg = SchedulerConfig(
        sample_rate=SAMPLE_RATE,
        master_gain=1.0,
        enable_humanization=False,
        enable_adaptive_density=False,
    )
    scheduler = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    strong = scheduler.render_chunk_float32(
        SAMPLE_RATE // 2,
        TrackTiming(track_key="t", bpm=120.0, elapsed_sec=0.0, is_playing=True),
    )
    # Use a fresh scheduler starting on beat 1 (accent=0.25) so beat 0 tail does not overlap.
    weak_sched = PackScheduler(pack, cfg, rng=np.random.default_rng(1))
    weak = weak_sched.render_chunk_float32(
        SAMPLE_RATE // 2,
        TrackTiming(track_key="t", bpm=120.0, elapsed_sec=0.5, is_playing=True),
    )
    assert float(np.max(np.abs(strong))) > float(np.max(np.abs(weak))) * 2.5


def test_stream_session_avoids_duplicate_voice_bank_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OverlayStreamSession builds the initial bank once and swaps ready banks before rebuilding."""
    calls: list[tuple[float | None, str]] = []
    real_build = sched_mod.build_voice_bank

    def _counting_scheduler_build(*args: Any, **kwargs: Any) -> sched_mod.VoiceBank:
        calls.append((args[2], "sync"))
        return real_build(*args, **kwargs)

    def _counting_stream_build(*args: Any, **kwargs: Any) -> sched_mod.VoiceBank:
        calls.append((args[2], "async"))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(sched_mod, "build_voice_bank", _counting_scheduler_build)
    monkeypatch.setattr(stream_mod, "build_voice_bank", _counting_stream_build)

    pack = load_packs()["sleigh_bells"]
    state = {"bpm": 120.0}
    session = OverlayStreamSession(
        pack=pack,
        config_provider=lambda: SchedulerConfig(sample_rate=SAMPLE_RATE),
        timing_provider=lambda: TrackTiming(
            track_key="t1", bpm=state["bpm"], elapsed_sec=0.0, is_playing=True
        ),
        pace_realtime=False,
        chunk_duration_ms=50,
    )

    async def _run() -> None:
        gen = session.iter_wav_chunks()
        # header, gate, first PCM chunk -> only 1 sync build
        for _ in range(3):
            await anext(gen)
        assert calls == [(120.0, "sync")]

        # Change BPM -> triggers 1 background build
        state["bpm"] = 100.0
        await anext(gen)
        if session._bank_task is not None:  # noqa: SLF001
            await session._bank_task  # noqa: SLF001
        # Next chunk swaps ready bank BEFORE checking whether a rebuild is needed
        await anext(gen)
        await anext(gen)
        await gen.aclose()

    asyncio.run(_run())
    assert calls == [(120.0, "sync"), (100.0, "async")]


def test_all_key_synced_pack_warns_when_key_sync_disabled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Building a voice bank with zero playable layers logs a warning."""
    pack = PackDefinition(
        pack_id="key_only",
        name="Key Only",
        description="",
        bpm_bounds=BpmBounds(min_bpm=60.0, max_bpm=180.0),
        humanize_ms=0.0,
        layers=(
            LayerDef(
                layer_type="synth",
                engine="osc_adsr",
                key_sync=True,
                subdivision=1,
                pattern=(1.0,),
                notes=("1",),
            ),
        ),
        source_dir=Path(),
    )
    with caplog.at_level(logging.WARNING):
        build_voice_bank(pack, SAMPLE_RATE, 120.0, None, (False, np.random.default_rng(1)))
    assert any("no playable layers" in rec.message for rec in caplog.records)


def test_beat_grid_folds_fast_tracked_beats_preserving_downbeats() -> None:
    """Fast analyzed beats thin to match folded effective BPM across intro, body, and outro."""
    raw_step = 60.0 / 170.0
    # Include one pickup beat before the first downbeat.
    beats = tuple(round(0.5 + i * raw_step, 6) for i in range(25))
    downbeats = tuple(beats[i] for i in range(1, len(beats), 4))
    timing = TrackTiming(
        track_key="fast",
        bpm=170.0,
        beats=beats,
        downbeats=downbeats,
        is_playing=True,
    )
    grid, eff_bpm = BeatGrid.from_timing(
        timing,
        BpmBounds(min_bpm=65.0, max_bpm=130.0),
        untracked_behavior=UNTRACKED_SILENT,
        default_bpm=120.0,
    )
    assert grid is not None
    assert eff_bpm == pytest.approx(85.0, abs=0.05)

    expected_eighth_sec = 60.0 / 85.0 / 2.0
    intro = grid.events_in_window(0.0, beats[1], subdivision=2)
    body = grid.events_in_window(beats[1], beats[-1], subdivision=2)
    outro = grid.events_in_window(beats[-1], beats[-1] + 4.0, subdivision=2)

    body_dt = float(np.median(np.diff([e.time_sec for e in body])))
    intro_dt = float(np.median(np.diff([e.time_sec for e in intro])))
    outro_dt = float(np.median(np.diff([e.time_sec for e in outro])))
    assert abs(body_dt - expected_eighth_sec) < 0.005
    assert abs(intro_dt - body_dt) < 0.005
    assert abs(outro_dt - body_dt) < 0.005

    for db in downbeats:
        matches = [e for e in body if abs(e.time_sec - db) < 0.002]
        assert len(matches) == 1
        assert matches[0].step_in_bar == 0


def test_beat_grid_folds_double_time_beats_despite_half_time_bpm_tag() -> None:
    """Double-time beat timestamps fold based on actual spacing even when BPM tag is half."""
    raw_step = 60.0 / 170.0
    beats = tuple(round(0.5 + i * raw_step, 6) for i in range(24))
    downbeats = tuple(beats[::4])
    timing = TrackTiming(
        track_key="dt",
        bpm=85.0,
        beats=beats,
        downbeats=downbeats,
        is_playing=True,
    )
    grid, eff_bpm = BeatGrid.from_timing(
        timing,
        BpmBounds(min_bpm=65.0, max_bpm=130.0),
        untracked_behavior=UNTRACKED_SILENT,
        default_bpm=120.0,
    )
    assert grid is not None
    assert eff_bpm == pytest.approx(85.0, abs=0.05)
    body = grid.events_in_window(beats[0], beats[-1], subdivision=2)
    body_dt = float(np.median(np.diff([e.time_sec for e in body])))
    assert abs(body_dt - (60.0 / 85.0 / 2.0)) < 0.005


def test_beat_grid_subdivides_slow_tracked_beats() -> None:
    """Slow tracked beats subdivide evenly to match folded double-time effective BPM."""
    beats = (0.5, 1.5, 2.5, 3.5, 4.5)
    downbeats = (0.5, 4.5)
    timing = TrackTiming(
        track_key="slow",
        bpm=60.0,
        beats=beats,
        downbeats=downbeats,
        is_playing=True,
    )
    grid, eff_bpm = BeatGrid.from_timing(
        timing,
        BpmBounds(min_bpm=65.0, max_bpm=130.0),
        untracked_behavior=UNTRACKED_SILENT,
        default_bpm=120.0,
    )
    assert grid is not None
    assert eff_bpm == pytest.approx(120.0, abs=0.05)

    body = grid.events_in_window(0.5, 4.6, subdivision=1)
    assert [round(e.time_sec, 3) for e in body] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    intro = grid.events_in_window(0.0, 0.5, subdivision=1)
    outro = grid.events_in_window(4.5, 6.0, subdivision=1)
    assert abs(float(np.median(np.diff([e.time_sec for e in intro + body]))) - 0.5) < 0.005
    assert abs(float(np.median(np.diff([e.time_sec for e in outro]))) - 0.5) < 0.005


def test_beat_grid_thins_fast_three_four_without_cramped_interval() -> None:
    """Thinning odd-meter fast beats preserves downbeats without short hiccup intervals."""
    raw_step = 1.0 / 3.0  # 180 BPM
    beats = tuple(round(i * raw_step, 6) for i in range(19))
    downbeats = tuple(beats[::3])
    timing = TrackTiming(
        track_key="waltz_fast",
        bpm=180.0,
        beats=beats,
        downbeats=downbeats,
        beats_per_bar=3,
        is_playing=True,
    )
    grid, eff_bpm = BeatGrid.from_timing(
        timing,
        BpmBounds(min_bpm=65.0, max_bpm=130.0),
        untracked_behavior=UNTRACKED_SILENT,
        default_bpm=120.0,
    )
    assert grid is not None
    assert eff_bpm == pytest.approx(90.0, abs=0.05)

    events = grid.events_in_window(0.0, beats[-1] + 0.01, subdivision=1)
    for db in downbeats:
        matches = [e for e in events if abs(e.time_sec - db) < 0.002]
        assert len(matches) == 1
        assert matches[0].step_in_bar == 0

    intervals = np.diff([e.time_sec for e in events])
    assert float(np.min(intervals)) >= 0.9 * (2.0 / 3.0)


def test_sleigh_bells_pack_bounds_cover_full_octave() -> None:
    """Built-in sleigh_bells pack spans a full octave with a restrained eighth-note ceiling."""
    pack = load_packs()["sleigh_bells"]
    assert pack.bpm_bounds.max_bpm >= pack.bpm_bounds.min_bpm * 2.0
    assert pack.bpm_bounds.max_bpm <= 130.0


def test_live_pcm_session_preserves_leading_silence_without_header_or_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live PCM stream emits raw S16LE chunks from sample 0 with no WAV header or gate pulse."""
    pack = load_packs()["sleigh_bells"]
    seen_times: list[float] = []
    sleep_calls: list[float] = []

    async def _record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _record_sleep)

    def _timing(stream_time_sec: float) -> TrackTiming:
        seen_times.append(stream_time_sec)
        return TrackTiming(track_key="untracked", is_playing=True)

    session = OverlayStreamSession(
        pack=pack,
        config_provider=lambda: SchedulerConfig(
            sample_rate=SAMPLE_RATE, untracked_behavior=UNTRACKED_SILENT
        ),
        timing_provider=_timing,
        pace_realtime=False,
        chunk_duration_ms=50,
        queue_id="room_1",
    )
    assert session.queue_id == "room_1"

    async def _collect_three() -> list[bytes]:
        gen = session.iter_pcm_chunks()
        chunks = [await anext(gen) for _ in range(3)]
        await gen.aclose()
        return chunks

    emitted = asyncio.run(_collect_three())
    expected_pcm_bytes = round(0.05 * SAMPLE_RATE) * 2 * 2
    assert len(emitted) == 3
    for chunk in emitted:
        assert len(chunk) == expected_pcm_bytes
        assert not chunk.startswith(b"RIFF")
        assert chunk == bytes(expected_pcm_bytes)
    assert seen_times == pytest.approx([0.0, 0.05, 0.10], abs=1e-6)
    assert sleep_calls == []
    assert session._closed  # noqa: SLF001


def test_async_initial_bank_emits_silent_keepalive_while_building(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow initial voice-bank builds yield a silent keepalive chunk before rendering audio."""
    import threading  # noqa: PLC0415

    release = threading.Event()
    real_build = stream_mod.build_voice_bank

    def _slow_build(*args: Any, **kwargs: Any) -> sched_mod.VoiceBank:
        release.wait(timeout=2.0)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(stream_mod, "build_voice_bank", _slow_build)
    monkeypatch.setattr(stream_mod, "INITIAL_BANK_WAIT_SEC", 0.02)

    pack = load_packs()["sleigh_bells"]
    session = OverlayStreamSession(
        pack=pack,
        config_provider=lambda: SchedulerConfig(sample_rate=SAMPLE_RATE),
        timing_provider=lambda: TrackTiming(
            track_key="t1", bpm=120.0, elapsed_sec=0.0, is_playing=True
        ),
        pace_realtime=False,
        chunk_duration_ms=50,
        async_initial_bank=True,
    )

    async def _run() -> tuple[bytes, bytes]:
        gen = session.iter_pcm_chunks()
        keepalive = await anext(gen)
        release.set()
        if session._bank_task is not None:  # noqa: SLF001
            await session._bank_task  # noqa: SLF001
        first_audio = await anext(gen)
        await gen.aclose()
        return keepalive, first_audio

    keepalive, first_audio = asyncio.run(_run())
    expected_pcm_bytes = round(0.05 * SAMPLE_RATE) * 2 * 2
    assert keepalive == bytes(expected_pcm_bytes)
    assert len(first_audio) == expected_pcm_bytes
