"""Dual-mode beat/downbeat grid scheduler and soft-clip stereo PCM mixer."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .const import (
    ACCENT_THRESHOLD,
    DEFAULT_BEATS_PER_BAR,
    DEFAULT_BPM,
    DEFAULT_DRUM_POOL_SIZE,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SLEIGH_POOL_SIZE,
    DOWNBEAT_TOLERANCE_SEC,
    DRIFT_RESYNC_THRESHOLD_SEC,
    ENGINE_DRUM_808,
    ENGINE_FM_BELL,
    ENGINE_NOISE_BED,
    ENGINE_OSC_ADSR,
    ENGINE_SLEIGH_BELLS,
    FADE_RAMP_MS,
    LAYER_TYPE_SAMPLE,
    MAX_ACTIVE_VOICES,
    MAX_BPM_FOLD_ITERATIONS,
    MAX_VALID_BPM,
    MAX_VOICES_PER_LAYER,
    MIN_VALID_BPM,
    MS_PER_SECOND,
    SECONDS_PER_MINUTE,
    UNTRACKED_DEFAULT_BPM,
    UNTRACKED_SILENT,
    VOICE_STEAL_FADE_MS,
)
from .music_theory import degree_to_hz
from .packs import load_wav_sample
from .synth import (
    NoiseBedGenerator,
    render_drum_808,
    render_fm_bell,
    render_osc_adsr,
    render_sleigh_bell_pool,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .models import BpmBounds, LayerDef, MusicalKey, PackDefinition, RenderBuffer
    from .models import TrackTiming as TrackTimingModel

VoiceBankKey = tuple[str, float | None, "MusicalKey | None", bool]


@dataclass(frozen=True)
class SchedulerConfig:
    """Runtime configuration parameters controlling the overlay scheduler."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    master_gain: float = 0.7
    phase_offset_ms: float = 0.0
    enable_key_sync: bool = True
    untracked_behavior: str = UNTRACKED_SILENT
    default_bpm: float = float(DEFAULT_BPM)


@dataclass(frozen=True)
class GridEvent:
    """Single rhythmic subdivision trigger on a track's beat grid."""

    time_sec: float
    step_in_bar: int


@dataclass(frozen=True)
class LayerBank:
    """Pre-rendered sample pool for one pack layer."""

    accent_pool: tuple[RenderBuffer, ...] = ()
    normal_pool: tuple[RenderBuffer, ...] = ()
    # Keyed by pattern step index for pitched or key-synced layers.
    step_buffers: dict[int, RenderBuffer] = field(default_factory=dict)
    max_anchor_offset_samples: int = 0


@dataclass(frozen=True)
class VoiceBank:
    """Pre-rendered collection of layer audio buffers for one tempo/key combination."""

    layers: tuple[LayerBank, ...]
    sample_rate: int
    effective_bpm: float | None


@dataclass
class _ActiveVoice:
    """Playback cursor for one currently sounding hit."""

    samples: NDArray[np.float32]
    cursor: int
    delay_samples: int
    gain_l: float
    gain_r: float
    layer_idx: int = 0
    fade_out_remaining: int = 0
    fade_out_total: int = 0


def fold_bpm(raw_bpm: float | None, bounds: BpmBounds) -> float | None:
    """
    Fold ``raw_bpm`` by powers of two until it falls within ``bounds``.

    Returns ``None`` for missing, non-finite, or implausible tempo values.

    :param raw_bpm: Raw BPM reported by audio analysis or config.
    :param bounds: Preferred minimum and maximum tempo bounds for the pack.
    """
    if raw_bpm is None or not math.isfinite(raw_bpm):
        return None
    if not (MIN_VALID_BPM <= raw_bpm <= MAX_VALID_BPM):
        return None

    bpm = raw_bpm
    for _ in range(MAX_BPM_FOLD_ITERATIONS):
        if bpm < bounds.min_bpm:
            bpm *= 2.0
        elif bpm > bounds.max_bpm:
            bpm *= 0.5
        else:
            break
    return bpm


def _pan_gains(pan: float) -> tuple[float, float]:
    """Compute equal-power stereo panning gains for ``pan`` in ``[-1.0, 1.0]``."""
    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
    return math.cos(angle), math.sin(angle)


def _is_monotonic_beats(beats: tuple[float, ...]) -> bool:
    """Return ``True`` when ``beats`` contains valid, strictly increasing timestamps."""
    if not beats:
        return False
    prev = -math.inf
    for ts in beats:
        if not math.isfinite(ts) or ts <= prev:
            return False
        prev = ts
    return True


def _is_near_downbeat(beat_sec: float, downbeats: tuple[float, ...]) -> bool:
    """Return ``True`` if ``beat_sec`` falls within tolerance of any downbeat timestamp."""
    if not downbeats:
        return False
    idx = bisect_right(downbeats, beat_sec)
    if idx > 0 and abs(beat_sec - downbeats[idx - 1]) <= DOWNBEAT_TOLERANCE_SEC:
        return True
    return idx < len(downbeats) and abs(downbeats[idx] - beat_sec) <= DOWNBEAT_TOLERANCE_SEC


class BeatGrid:
    """Dual-mode beat and downbeat timeline supporting beat-grid and BPM-only modes."""

    def __init__(
        self,
        *,
        effective_bpm: float,
        beats: tuple[float, ...] = (),
        downbeats: tuple[float, ...] = (),
        beats_per_bar: int = DEFAULT_BEATS_PER_BAR,
    ) -> None:
        """
        Initialize a beat grid.

        :param effective_bpm: Folded tempo used for extrapolation and BPM-only mode.
        :param beats: Monotonically increasing beat timestamps in seconds.
        :param downbeats: Optional bar-start timestamps in seconds.
        :param beats_per_bar: Fallback beats per bar when downbeats are absent.
        """
        self.effective_bpm = effective_bpm
        self._beat_sec = SECONDS_PER_MINUTE / effective_bpm
        self._beats = beats
        self._beats_per_bar = max(1, beats_per_bar)
        self._beat_in_bar = self._compute_beat_indices(beats, downbeats)

    @classmethod
    def from_timing(
        cls,
        timing: TrackTimingModel,
        bounds: BpmBounds,
        *,
        untracked_behavior: str,
        default_bpm: float,
    ) -> tuple[BeatGrid | None, float | None]:
        """
        Construct a :class:`BeatGrid` and folded BPM from track analysis timing.

        :param timing: Current track timing snapshot.
        :param bounds: Preferred BPM bounds of the active sound pack.
        :param untracked_behavior: Either ``"silent"`` or ``"default_bpm"``.
        :param default_bpm: Fallback BPM used when unanalyzed and fallback is enabled.
        """
        has_beats = _is_monotonic_beats(timing.beats)
        raw_bpm = timing.bpm
        if (raw_bpm is None or not math.isfinite(raw_bpm) or raw_bpm <= 0.0) and has_beats:
            raw_bpm = _estimate_bpm_from_beats(timing.beats)

        effective_bpm = fold_bpm(raw_bpm, bounds)
        beats_per_bar = timing.beats_per_bar or DEFAULT_BEATS_PER_BAR

        if effective_bpm is not None and has_beats:
            downbeats = tuple(sorted(d for d in timing.downbeats if math.isfinite(d)))
            return (
                cls(
                    effective_bpm=effective_bpm,
                    beats=timing.beats,
                    downbeats=downbeats,
                    beats_per_bar=beats_per_bar,
                ),
                effective_bpm,
            )

        if effective_bpm is not None:
            return cls(effective_bpm=effective_bpm, beats_per_bar=beats_per_bar), effective_bpm

        if untracked_behavior == UNTRACKED_DEFAULT_BPM:
            fallback_bpm = fold_bpm(default_bpm, bounds)
            if fallback_bpm is not None:
                return cls(effective_bpm=fallback_bpm, beats_per_bar=beats_per_bar), fallback_bpm

        return None, None

    def _compute_beat_indices(
        self, beats: tuple[float, ...], downbeats: tuple[float, ...]
    ) -> tuple[int, ...]:
        """Assign each analyzed beat a zero-based index within its bar."""
        if not beats:
            return ()
        indices: list[int] = []
        beat_in_bar = 0
        for pos, beat_sec in enumerate(beats):
            if _is_near_downbeat(beat_sec, downbeats):
                beat_in_bar = 0
            elif pos > 0:
                beat_in_bar += 1
            indices.append(beat_in_bar)
        return tuple(indices)

    def events_in_window(
        self, start_sec: float, end_sec: float, subdivision: int
    ) -> list[GridEvent]:
        """
        Return all subdivision events with ``start_sec <= time_sec < end_sec``.

        :param start_sec: Inclusive window start in track seconds.
        :param end_sec: Exclusive window end in track seconds.
        :param subdivision: Number of steps per beat (``1..8``).
        """
        if end_sec <= start_sec or subdivision < 1:
            return []
        if not self._beats:
            return self._uniform_events(start_sec, end_sec, subdivision)
        return self._tracked_events(start_sec, end_sec, subdivision)

    def _uniform_events(
        self, start_sec: float, end_sec: float, subdivision: int
    ) -> list[GridEvent]:
        """Generate events from a steady BPM-only grid anchored at ``t = 0``."""
        step_sec = self._beat_sec / subdivision
        first_step = max(0, math.ceil((start_sec - 1e-9) / step_sec))
        events: list[GridEvent] = []
        step_idx = first_step
        while True:
            t = step_idx * step_sec
            if t >= end_sec:
                break
            events.append(GridEvent(time_sec=t, step_in_bar=step_idx))
            step_idx += 1
        return events

    def _tracked_events(
        self, start_sec: float, end_sec: float, subdivision: int
    ) -> list[GridEvent]:
        """Interpolate subdivisions across analyzed beats and extrapolate at edges."""
        events: list[GridEvent] = []
        beats = self._beats
        beat_step_sec = self._beat_sec

        # Extrapolate before beats[0] using effective_bpm so intros stay in groove.
        if start_sec < beats[0]:
            first_pre = math.floor((start_sec - beats[0]) / beat_step_sec) - 1
            for rel_beat in range(first_pre, 0):
                t0 = beats[0] + rel_beat * beat_step_sec
                t1 = t0 + beat_step_sec
                base_bar_beat = (self._beat_in_bar[0] + rel_beat) % self._beats_per_bar
                self._append_interval(
                    events, (t0, t1), base_bar_beat, subdivision, start_sec, end_sec
                )

        # Analyzed beat intervals, resetting step index at every downbeat.
        first_idx = max(0, bisect_right(beats, start_sec) - 1)
        last_beat_idx = len(beats) - 1
        for i in range(first_idx, last_beat_idx):
            t0 = beats[i]
            t1 = beats[i + 1]
            if t0 >= end_sec:
                break
            self._append_interval(
                events, (t0, t1), self._beat_in_bar[i], subdivision, start_sec, end_sec
            )

        # Extrapolate beyond beats[-1] using effective_bpm.
        if end_sec > beats[last_beat_idx]:
            rel_start = max(0, math.floor((start_sec - beats[last_beat_idx]) / beat_step_sec))
            rel_beat = rel_start
            while True:
                t0 = beats[last_beat_idx] + rel_beat * beat_step_sec
                if t0 >= end_sec:
                    break
                t1 = t0 + beat_step_sec
                base_bar_beat = self._beat_in_bar[last_beat_idx] + rel_beat
                self._append_interval(
                    events, (t0, t1), base_bar_beat, subdivision, start_sec, end_sec
                )
                rel_beat += 1

        return events

    def _append_interval(  # noqa: PLR0913, PLR0917
        self,
        events: list[GridEvent],
        interval: tuple[float, float],
        beat_in_bar: int,
        subdivision: int,
        start_sec: float,
        end_sec: float,
    ) -> None:
        """Append subdivision events falling inside ``[start_sec, end_sec)`` for one beat."""
        t0, t1 = interval
        span = t1 - t0
        if span <= 0.0:
            return
        for sub in range(subdivision):
            t = t0 + (span * sub) / subdivision
            if start_sec <= t < end_sec:
                events.append(GridEvent(time_sec=t, step_in_bar=beat_in_bar * subdivision + sub))


def _estimate_bpm_from_beats(beats: tuple[float, ...]) -> float | None:
    """Estimate BPM from median inter-beat interval when explicit BPM is absent."""
    if len(beats) < 2:
        return None
    intervals = [beats[i + 1] - beats[i] for i in range(len(beats) - 1) if beats[i + 1] > beats[i]]
    if not intervals:
        return None
    median_sec = float(np.median(np.asarray(intervals, dtype=np.float64)))
    if median_sec <= 0.0:
        return None
    return SECONDS_PER_MINUTE / median_sec


def build_voice_bank(
    pack: PackDefinition,
    sample_rate: int,
    effective_bpm: float | None,
    musical_key: MusicalKey | None,
    options: tuple[bool, np.random.Generator | None] = (True, None),
) -> VoiceBank:
    """
    Pre-render all synth pools and load WAV samples for a pack.

    Designed to run inside ``asyncio.to_thread`` so synthesis and disk I/O never
    block the Music Assistant event loop.

    :param pack: Validated sound pack definition.
    :param sample_rate: Target engine sample rate in Hz.
    :param effective_bpm: Folded track BPM used to scale transient lengths.
    :param musical_key: Parsed musical key, or ``None`` if unavailable.
    :param options: Tuple of ``(enable_key_sync, rng)``.
    """
    enable_key_sync, rng = options
    gen = rng if rng is not None else np.random.default_rng()
    layer_banks = tuple(
        _build_layer_bank(
            layer,
            sample_rate,
            effective_bpm,
            musical_key,
            enable_key_sync=enable_key_sync,
            rng=gen,
        )
        for layer in pack.layers
    )
    return VoiceBank(layers=layer_banks, sample_rate=sample_rate, effective_bpm=effective_bpm)


def _build_layer_bank(  # noqa: PLR0913
    layer: LayerDef,
    sample_rate: int,
    effective_bpm: float | None,
    musical_key: MusicalKey | None,
    *,
    enable_key_sync: bool,
    rng: np.random.Generator,
) -> LayerBank:
    """Build the pre-rendered buffer pool for one pack layer."""
    if layer.engine == ENGINE_NOISE_BED:
        return LayerBank()

    if layer.layer_type == LAYER_TYPE_SAMPLE:
        raw_anchor = layer.params.get("anchor_ms")
        anchor_ms = (
            float(raw_anchor)
            if isinstance(raw_anchor, (int, float)) and not isinstance(raw_anchor, bool)
            else None
        )
        accent_pool = tuple(
            load_wav_sample(p, sample_rate, anchor_ms=anchor_ms) for p in layer.accent_samples
        )
        normal_pool = tuple(
            load_wav_sample(p, sample_rate, anchor_ms=anchor_ms) for p in layer.normal_samples
        )
        max_anchor = max(
            (b.anchor_offset_samples for b in (*accent_pool, *normal_pool)),
            default=0,
        )
        return LayerBank(
            accent_pool=accent_pool,
            normal_pool=normal_pool,
            max_anchor_offset_samples=max_anchor,
        )

    if layer.engine == ENGINE_SLEIGH_BELLS:
        params = {**layer.params, "bpm": effective_bpm} if effective_bpm else dict(layer.params)
        pool = tuple(
            render_sleigh_bell_pool(
                sample_rate,
                count=DEFAULT_SLEIGH_POOL_SIZE,
                accent=1.0,
                params=params,
                rng=rng,
            )
        )
        max_anchor = max((b.anchor_offset_samples for b in pool), default=0)
        return LayerBank(
            accent_pool=pool,
            normal_pool=pool,
            max_anchor_offset_samples=max_anchor,
        )

    if layer.engine == ENGINE_DRUM_808:
        accent_pool = tuple(
            render_drum_808(sample_rate, accent=1.0, params=layer.params, rng=rng)
            for _ in range(DEFAULT_DRUM_POOL_SIZE)
        )
        normal_pool = tuple(
            render_drum_808(sample_rate, accent=0.65, params=layer.params, rng=rng)
            for _ in range(DEFAULT_DRUM_POOL_SIZE)
        )
        return LayerBank(accent_pool=accent_pool, normal_pool=normal_pool)

    return _build_pitched_layer_bank(
        layer,
        sample_rate,
        musical_key,
        enable_key_sync=enable_key_sync,
        rng=rng,
    )


def _build_pitched_layer_bank(
    layer: LayerDef,
    sample_rate: int,
    musical_key: MusicalKey | None,
    *,
    enable_key_sync: bool,
    rng: np.random.Generator,
) -> LayerBank:
    """Pre-render per-step buffers for ``fm_bell`` and ``osc_adsr`` layers."""
    step_buffers: dict[int, RenderBuffer] = {}
    for step_idx, accent in enumerate(layer.pattern):
        if accent <= 0.0:
            continue
        if layer.key_sync:
            if not enable_key_sync or musical_key is None:
                continue
            note = layer.notes[step_idx % len(layer.notes)] if layer.notes else "1"
            freq_hz = degree_to_hz(musical_key, note, octave=layer.octave)
            if freq_hz is None:
                continue
        else:
            freq_hz = float(layer.params.get("freq_hz", 523.25))

        if layer.engine == ENGINE_FM_BELL:
            step_buffers[step_idx] = render_fm_bell(
                sample_rate, freq_hz=freq_hz, accent=accent, params=layer.params, rng=rng
            )
        elif layer.engine == ENGINE_OSC_ADSR:
            step_buffers[step_idx] = render_osc_adsr(
                sample_rate, freq_hz=freq_hz, accent=accent, params=layer.params, rng=rng
            )
    return LayerBank(step_buffers=step_buffers)


class PackScheduler:
    """Per-stream real-time rhythmic scheduler and stereo soft-clipping mixer."""

    def __init__(
        self,
        pack: PackDefinition,
        config: SchedulerConfig,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """
        Initialize an isolated scheduler instance for one active stream.

        :param pack: Sound pack to schedule.
        :param config: Initial scheduler configuration.
        :param rng: Optional NumPy random generator for deterministic tests.
        """
        self._pack = pack
        self._config = config
        self._rng = rng if rng is not None else np.random.default_rng()
        self._voice_bank: VoiceBank | None = None
        self._bank_key: VoiceBankKey | None = None
        self._active_voices: list[_ActiveVoice] = []
        self._pool_cursors: list[int] = [0 for _ in pack.layers]
        self._last_triggered_sec: list[float] = [-math.inf for _ in pack.layers]
        self._noise_beds: dict[int, NoiseBedGenerator] = {
            idx: NoiseBedGenerator(
                sample_rate=config.sample_rate,
                color=str(layer.params.get("color", "pink")),
                crackle=float(layer.params.get("crackle", 0.0)),
                rng=self._rng,
            )
            for idx, layer in enumerate(pack.layers)
            if layer.engine == ENGINE_NOISE_BED
        }
        self._internal_pos_sec: float | None = None
        self._track_key: str | None = None
        self._was_active = False

    @property
    def bank_key(self) -> VoiceBankKey | None:
        """Return the cache key of the currently loaded :class:`VoiceBank`."""
        return self._bank_key

    def update_config(self, config: SchedulerConfig) -> None:
        """Apply updated runtime settings without resetting active playback state."""
        self._config = config

    def swap_voice_bank(self, bank: VoiceBank, bank_key: VoiceBankKey) -> None:
        """Atomically replace the pre-rendered voice bank."""
        self._voice_bank = bank
        self._bank_key = bank_key

    def desired_bank_key(self, timing: TrackTimingModel) -> tuple[VoiceBankKey, float | None]:
        """Compute the desired voice-bank key and folded BPM for ``timing``."""
        _, effective_bpm = BeatGrid.from_timing(
            timing,
            self._pack.bpm_bounds,
            untracked_behavior=self._config.untracked_behavior,
            default_bpm=self._config.default_bpm,
        )
        key = (
            timing.track_key,
            None if effective_bpm is None else round(effective_bpm, 2),
            timing.musical_key if self._config.enable_key_sync else None,
            self._config.enable_key_sync,
        )
        return key, effective_bpm

    def render_chunk_float32(
        self, num_frames: int, timing: TrackTimingModel
    ) -> NDArray[np.float32]:
        """
        Render the next stereo float32 PCM chunk aligned to ``timing``.

        :param num_frames: Number of stereo frames to render.
        :param timing: Latest track playback and analysis timing snapshot.
        """
        if num_frames <= 0:
            return np.zeros((0, 2), dtype=np.float32)

        sample_rate = self._config.sample_rate
        chunk_sec = num_frames / sample_rate
        grid, effective_bpm = BeatGrid.from_timing(
            timing,
            self._pack.bpm_bounds,
            untracked_behavior=self._config.untracked_behavior,
            default_bpm=self._config.default_bpm,
        )

        # Ensure a matching voice bank exists synchronously on first use in standalone tests.
        desired_key, _ = self.desired_bank_key(timing)
        if self._voice_bank is None:
            self._voice_bank = build_voice_bank(
                self._pack,
                sample_rate,
                effective_bpm,
                timing.musical_key,
                (self._config.enable_key_sync, self._rng),
            )
            self._bank_key = desired_key

        if not timing.is_playing or grid is None:
            return self._render_fade_out_silence(num_frames)

        reported_pos = timing.elapsed_sec + (self._config.phase_offset_ms / MS_PER_SECOND)
        hard_resync = self._should_resync(timing.track_key, reported_pos)
        fade_out_prev = np.zeros((num_frames, 2), dtype=np.float32)
        if hard_resync:
            fade_out_prev = self._drain_with_fade(num_frames)
            self._internal_pos_sec = reported_pos
            self._track_key = timing.track_key
            self._reset_layer_cursors()

        assert self._internal_pos_sec is not None
        window_start = self._internal_pos_sec
        window_end = window_start + chunk_sec

        self._schedule_chunk_events(window_start, window_end, grid)
        mix = self._mix_active_voices(num_frames)
        self._mix_noise_beds(mix)

        if not self._was_active or hard_resync:
            self._apply_fade_in(mix)
        self._was_active = True
        self._internal_pos_sec = window_end

        combined = (mix + fade_out_prev) * self._config.master_gain
        return np.asarray(np.tanh(combined), dtype=np.float32)

    def render_chunk_pcm16(self, num_frames: int, timing: TrackTimingModel) -> bytes:
        """
        Render the next stereo 16-bit little-endian PCM chunk aligned to ``timing``.

        :param num_frames: Number of stereo frames to render.
        :param timing: Latest track playback and analysis timing snapshot.
        """
        audio = self.render_chunk_float32(num_frames, timing)
        clipped = np.clip(audio, -1.0, 1.0)
        return np.asarray(clipped * 32767.0, dtype="<i2").tobytes()

    def _should_resync(self, track_key: str, reported_pos: float) -> bool:
        """Return ``True`` on track change, first activation, or seek/drift jump."""
        if not self._was_active or self._internal_pos_sec is None or self._track_key != track_key:
            return True
        return abs(self._internal_pos_sec - reported_pos) > DRIFT_RESYNC_THRESHOLD_SEC

    def _reset_layer_cursors(self) -> None:
        """Clear per-layer event high-water marks after a seek or track change."""
        self._last_triggered_sec = [-math.inf for _ in self._pack.layers]

    def _render_fade_out_silence(self, num_frames: int) -> NDArray[np.float32]:
        """Fade any sounding voices to exact silence when paused or unanalyzed."""
        if not self._was_active and not self._active_voices:
            return np.zeros((num_frames, 2), dtype=np.float32)
        faded = self._drain_with_fade(num_frames) * self._config.master_gain
        self._was_active = False
        self._internal_pos_sec = None
        self._reset_layer_cursors()
        return np.asarray(np.tanh(faded), dtype=np.float32)

    def _drain_with_fade(self, num_frames: int) -> NDArray[np.float32]:
        """Render residual active voices with a short linear fade-out and clear them."""
        if not self._active_voices:
            return np.zeros((num_frames, 2), dtype=np.float32)
        tail = self._mix_active_voices(num_frames)
        self._active_voices.clear()
        fade_len = min(
            num_frames, max(1, round(FADE_RAMP_MS * self._config.sample_rate / MS_PER_SECOND))
        )
        ramp = np.linspace(1.0, 0.0, fade_len, endpoint=True, dtype=np.float32)
        tail[:fade_len] *= ramp[:, np.newaxis]
        if fade_len < num_frames:
            tail[fade_len:] = 0.0
        return tail

    def _apply_fade_in(self, mix: NDArray[np.float32]) -> None:
        """Apply a short click-free fade-in ramp at stream start or after resync."""
        fade_len = min(
            mix.shape[0],
            max(1, round(FADE_RAMP_MS * self._config.sample_rate / MS_PER_SECOND)),
        )
        ramp = np.linspace(0.0, 1.0, fade_len, endpoint=False, dtype=np.float32)
        mix[:fade_len] *= ramp[:, np.newaxis]

    def _schedule_chunk_events(
        self, window_start: float, window_end: float, grid: BeatGrid
    ) -> None:
        """Queue all layer hits whose rendered buffers overlap ``[window_start, window_end)``."""
        assert self._voice_bank is not None
        sample_rate = self._config.sample_rate
        humanize_sec = self._pack.humanize_ms / MS_PER_SECOND

        for layer_idx, layer in enumerate(self._pack.layers):
            if layer.engine == ENGINE_NOISE_BED:
                continue
            layer_bank = self._voice_bank.layers[layer_idx]
            lookahead_sec = (layer_bank.max_anchor_offset_samples / sample_rate) + humanize_sec
            # Small backward margin lets events already triggered earlier avoid double-firing.
            query_start = max(window_start, self._last_triggered_sec[layer_idx] + 1e-6)
            query_end = window_end + lookahead_sec
            if query_end <= query_start:
                continue

            events = grid.events_in_window(query_start, query_end, layer.subdivision)
            pattern_len = len(layer.pattern)
            for event in events:
                if event.time_sec <= self._last_triggered_sec[layer_idx] + 1e-6:
                    continue
                self._last_triggered_sec[layer_idx] = event.time_sec

                step_idx = event.step_in_bar % pattern_len
                accent = layer.pattern[step_idx]
                if accent <= 0.0:
                    continue

                buf = self._pick_hit_buffer(layer_idx, layer, layer_bank, step_idx, accent)
                if buf is None:
                    continue

                jitter_sec = (
                    float(self._rng.uniform(-humanize_sec, humanize_sec))
                    if humanize_sec > 0.0
                    else 0.0
                )
                hit_sample = round((event.time_sec + jitter_sec - window_start) * sample_rate)
                start_offset = hit_sample - buf.anchor_offset_samples
                self._enqueue_voice(layer_idx, buf.samples, start_offset, layer, accent)

    def _pick_hit_buffer(
        self,
        layer_idx: int,
        layer: LayerDef,
        layer_bank: LayerBank,
        step_idx: int,
        accent: float,
    ) -> RenderBuffer | None:
        """Select a pre-rendered hit buffer for one triggered step."""
        if layer_bank.step_buffers:
            return layer_bank.step_buffers.get(step_idx)
        pool = (
            layer_bank.accent_pool
            if (accent >= ACCENT_THRESHOLD and layer_bank.accent_pool)
            else (layer_bank.normal_pool or layer_bank.accent_pool)
        )
        if not pool:
            return None
        cursor = self._pool_cursors[layer_idx]
        self._pool_cursors[layer_idx] = (cursor + 1) % len(pool)
        _ = layer
        return pool[cursor % len(pool)]

    def _enqueue_voice(
        self,
        layer_idx: int,
        samples: NDArray[np.float32],
        start_offset: int,
        layer: LayerDef,
        accent: float,
    ) -> None:
        """Add a new active voice and smoothly fade the oldest when over per-layer polyphony."""
        cursor = 0
        delay_samples = start_offset
        if start_offset < 0:
            cursor = -start_offset
            delay_samples = 0
            if cursor >= samples.shape[0]:
                return

        pan_l, pan_r = _pan_gains(layer.pan)
        # Pitched layers bake accent into their rendered buffers; pooled layers scale dynamically.
        scale = (
            layer.gain
            if layer.engine in (ENGINE_FM_BELL, ENGINE_OSC_ADSR, ENGINE_DRUM_808)
            else layer.gain * accent
        )
        # Trigger a short fade-out on the oldest non-fading voice of this layer to avoid mud.
        active_on_layer = [
            v for v in self._active_voices if v.layer_idx == layer_idx and v.fade_out_total == 0
        ]
        steal_fade = max(
            1, round(VOICE_STEAL_FADE_MS * self._config.sample_rate / MS_PER_SECOND)
        )
        overflow = len(active_on_layer) + 1 - MAX_VOICES_PER_LAYER
        for old_voice in active_on_layer[: max(0, overflow)]:
            old_voice.fade_out_total = steal_fade
            old_voice.fade_out_remaining = steal_fade

        self._active_voices.append(
            _ActiveVoice(
                samples=samples,
                cursor=cursor,
                delay_samples=delay_samples,
                gain_l=scale * pan_l,
                gain_r=scale * pan_r,
                layer_idx=layer_idx,
            )
        )
        if len(self._active_voices) > MAX_ACTIVE_VOICES:
            self._active_voices.pop(0)

    def _mix_active_voices(self, num_frames: int) -> NDArray[np.float32]:
        """Accumulate all sounding one-shot voices into a stereo float32 buffer."""
        mix = np.zeros((num_frames, 2), dtype=np.float32)
        remaining: list[_ActiveVoice] = []

        for voice in self._active_voices:
            if voice.delay_samples >= num_frames:
                voice.delay_samples -= num_frames
                remaining.append(voice)
                continue

            dst_start = voice.delay_samples
            voice.delay_samples = 0
            available = min(num_frames - dst_start, voice.samples.shape[0] - voice.cursor)
            if available <= 0:
                continue

            chunk = voice.samples[voice.cursor : voice.cursor + available]
            if voice.fade_out_total > 0:
                fade_len = min(available, voice.fade_out_remaining)
                if fade_len <= 0:
                    continue
                available = fade_len
                chunk = chunk[:available]
                start_gain = voice.fade_out_remaining / voice.fade_out_total
                end_gain = max(0, voice.fade_out_remaining - available) / voice.fade_out_total
                ramp = np.linspace(start_gain, end_gain, available, dtype=np.float32)
                voice.fade_out_remaining -= available
                chunk = chunk * (ramp[:, np.newaxis] if chunk.ndim > 1 else ramp)

            if chunk.ndim == 1:
                mix[dst_start : dst_start + available, 0] += chunk * voice.gain_l
                mix[dst_start : dst_start + available, 1] += chunk * voice.gain_r
            else:
                left = chunk[:, 0]
                right = chunk[:, 1] if chunk.shape[1] > 1 else chunk[:, 0]
                mix[dst_start : dst_start + available, 0] += left * voice.gain_l
                mix[dst_start : dst_start + available, 1] += right * voice.gain_r

            voice.cursor += available
            if voice.fade_out_total > 0 and voice.fade_out_remaining <= 0:
                continue
            if voice.cursor < voice.samples.shape[0]:
                remaining.append(voice)

        self._active_voices = remaining
        return mix

    def _mix_noise_beds(self, mix: NDArray[np.float32]) -> None:
        """Accumulate continuous stateful noise-bed layers into ``mix``."""
        num_frames = mix.shape[0]
        for layer_idx, bed in self._noise_beds.items():
            layer = self._pack.layers[layer_idx]
            mono = bed.render_frames(num_frames)
            pan_l, pan_r = _pan_gains(layer.pan)
            mix[:, 0] += mono * (layer.gain * pan_l)
            mix[:, 1] += mono * (layer.gain * pan_r)
