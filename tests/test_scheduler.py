"""Unit tests for dual-mode beat grid scheduling, phase sync, and WAV streaming."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path

import numpy as np

from beat_sfx.const import (
    DEFAULT_SAMPLE_RATE,
    UNTRACKED_DEFAULT_BPM,
    UNTRACKED_SILENT,
    WAV_STREAM_UNKNOWN_SIZE,
)
from beat_sfx.models import BpmBounds, LayerDef, PackDefinition, TrackTiming
from beat_sfx.packs import load_packs
from beat_sfx.scheduler import (
    BeatGrid,
    PackScheduler,
    SchedulerConfig,
    build_voice_bank,
    fold_bpm,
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
    assert fold_bpm(0.0, bounds) is None
    assert fold_bpm(-90.0, bounds) is None
    assert fold_bpm(float("nan"), bounds) is None
    assert fold_bpm(None, bounds) is None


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
    anchor_samples = bank.layers[0].max_anchor_offset_samples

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
        source_dir=Path("."),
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
    # Must exceed FFmpeg's -40 dB (0.01) silenceremove threshold.
    assert peak_norm > 0.012

    pack = load_packs()["sleigh_bells"]
    timing = TrackTiming(track_key="t1", bpm=120.0, elapsed_sec=0.0, is_playing=True)
    session = OverlayStreamSession(
        pack=pack,
        config_provider=lambda: SchedulerConfig(sample_rate=SAMPLE_RATE),
        timing_provider=lambda: timing,
        pace_realtime=False,
        chunk_duration_ms=50,
    )

    async def _collect_three() -> list[bytes]:
        gen = session.iter_wav_chunks()
        chunks = [await anext(gen) for _ in range(3)]
        await gen.aclose()
        return chunks

    emitted = asyncio.run(_collect_three())
    assert emitted[0] == header
    assert emitted[1] == gate
    expected_pcm_bytes = round(0.05 * SAMPLE_RATE) * 2 * 2
    assert len(emitted[2]) == expected_pcm_bytes
