"""Live raw PCM and legacy RIFF/WAV HTTP stream generator for Beat SFX overlays."""

from __future__ import annotations

import asyncio
import inspect
import math
import struct
import time
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import numpy as np

from .const import (
    CHUNK_DURATION_MS,
    DEFAULT_BIT_DEPTH,
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    INITIAL_BANK_WAIT_SEC,
    MS_PER_SECOND,
    SILENCEREMOVE_GATE_AMPLITUDE,
    SILENCEREMOVE_GATE_DURATION_MS,
    SILENCEREMOVE_GATE_FREQ_HZ,
    SILENCEREMOVE_GATE_TAPER_MS,
    STREAM_MAX_LEAD_SEC,
    WAV_STREAM_UNKNOWN_SIZE,
)
from .scheduler import PackScheduler, SchedulerConfig, VoiceBank, VoiceBankKey, build_voice_bank

if TYPE_CHECKING:
    from .models import PackDefinition, TrackTiming


def build_streaming_wav_header(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> bytes:
    """
    Build a 44-byte RIFF/WAVE header declaring an open-ended live PCM stream.

    :param sample_rate: Output sample rate in Hz.
    :param channels: Number of interleaved PCM channels.
    :param bit_depth: Bits per sample (e.g., ``16``).
    """
    block_align = channels * (bit_depth // 8)
    byte_rate = sample_rate * block_align
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        WAV_STREAM_UNKNOWN_SIZE,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM integer format tag
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
        b"data",
        WAV_STREAM_UNKNOWN_SIZE,
    )


def build_silenceremove_gate_pcm(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> bytes:
    """
    Build a clickless tapered ~20 kHz burst that disarms FFmpeg's ``silenceremove`` filter.

    Music Assistant's overlay mixer prepends ``silenceremove=start_periods=1:start_threshold=-40dB``,
    which defaults to a 20 ms RMS detection window. Emitting a short raised-cosine tapered
    ultrasonic burst above -40 dB RMS over 20 ms permanently disarms silence trimming at sample 0,
    even when followed immediately by silence.

    :param sample_rate: Output sample rate in Hz.
    :param channels: Number of interleaved PCM channels.
    """
    num_frames = max(4, round(SILENCEREMOVE_GATE_DURATION_MS * sample_rate / MS_PER_SECOND))
    taper = min(
        num_frames // 2, max(1, round(SILENCEREMOVE_GATE_TAPER_MS * sample_rate / MS_PER_SECOND))
    )
    window = np.ones(num_frames, dtype=np.float64)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper, dtype=np.float64) / taper))
    window[:taper] = ramp
    window[-taper:] = ramp[::-1]
    t = np.arange(num_frames, dtype=np.float64) / sample_rate
    freq = min(SILENCEREMOVE_GATE_FREQ_HZ, sample_rate * 0.45)
    pulse = np.sin(2.0 * math.pi * freq * t) * window * SILENCEREMOVE_GATE_AMPLITUDE
    mono_i16 = np.asarray(np.clip(pulse, -1.0, 1.0) * 32767.0, dtype="<i2")
    if channels <= 1:
        return mono_i16.tobytes()
    return np.repeat(mono_i16[:, np.newaxis], channels, axis=1).tobytes()


def _accepts_positional_arg(fn: Callable[..., TrackTiming]) -> bool:
    """Return True if ``fn`` can be called with one positional ``stream_time_sec`` argument."""
    try:
        params = inspect.signature(fn).parameters.values()
    except TypeError, ValueError:
        return False
    return any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    )


class OverlayStreamSession:
    """Isolated async streaming session serving a live PCM or WAV overlay for one stream."""

    def __init__(  # noqa: PLR0913
        self,
        pack: PackDefinition,
        config_provider: Callable[[], SchedulerConfig],
        timing_provider: Callable[..., TrackTiming],
        *,
        pace_realtime: bool = True,
        chunk_duration_ms: int = CHUNK_DURATION_MS,
        queue_id: str | None = None,
        task_creator: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]] | None = None,
        async_initial_bank: bool = False,
    ) -> None:
        """
        Initialize an overlay stream session.

        :param pack: Sound pack to synthesize.
        :param config_provider: Callback returning the latest :class:`SchedulerConfig`.
        :param timing_provider: Callback returning the latest :class:`TrackTiming`, accepting
            an optional ``stream_time_sec`` argument for sample-locked flow sync.
        :param pace_realtime: Pace chunk output with a bounded lead when ``True``.
        :param chunk_duration_ms: Duration of each rendered PCM chunk in milliseconds.
        :param queue_id: Queue identifier for live ``StreamType.CUSTOM`` overlays, or ``None``
            for legacy HTTP WAV overlays.
        :param task_creator: Optional task factory (e.g., ``mass.create_task``) for background
            voice-bank builds; defaults to ``asyncio.create_task``.
        :param async_initial_bank: Build the initial voice bank in the background and emit
            silent keepalive chunks while waiting, avoiding Music Assistant's live timeout.
        """
        self._pack = pack
        self._config_provider = config_provider
        self._timing_provider = timing_provider
        self._timing_accepts_stream_time = _accepts_positional_arg(timing_provider)
        self._pace_realtime = pace_realtime
        self._chunk_duration_ms = max(10, chunk_duration_ms)
        self._queue_id = queue_id
        self._task_creator = task_creator or asyncio.create_task
        self._async_initial_bank = async_initial_bank
        self._scheduler = PackScheduler(pack, config_provider())
        self._bank_task: asyncio.Task[None] | None = None
        self._pending_bank_key: VoiceBankKey | None = None
        self._ready_bank: tuple[VoiceBank, VoiceBankKey] | None = None
        self._closed = False
        self._created_at: float = time.monotonic()
        self._has_been_active: bool = False

    def _get_timing(self, stream_time_sec: float) -> TrackTiming:
        if self._timing_accepts_stream_time:
            return self._timing_provider(stream_time_sec)
        return self._timing_provider()

    def _swap_ready_bank(self) -> None:
        """Install any completed background voice bank into the scheduler."""
        if self._ready_bank is not None:
            bank, ready_key = self._ready_bank
            self._ready_bank = None
            self._scheduler.swap_voice_bank(bank, ready_key)

    async def _ensure_initial_bank_ready(self, timing: TrackTiming, cfg: SchedulerConfig) -> bool:
        """Wait briefly for an async initial bank build; return False when still pending."""
        self._maybe_start_bank_build(timing, cfg)
        if self._bank_task is not None and not self._bank_task.done():
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.shield(self._bank_task),
                    timeout=INITIAL_BANK_WAIT_SEC,
                )
        self._swap_ready_bank()
        return (
            self._ready_bank is not None
            or self._scheduler.bank_key is not None
            or (self._bank_task is None or self._bank_task.done())
        )

    async def _iter_rendered_pcm_chunks(self, *, initial_frames: int = 0) -> AsyncGenerator[bytes]:
        """Yield rendered stereo S16LE PCM chunks starting at ``initial_frames``."""
        cfg = self._config_provider()
        sample_rate = cfg.sample_rate
        frame_bytes = DEFAULT_CHANNELS * (DEFAULT_BIT_DEPTH // 8)
        chunk_frames = max(1, round(self._chunk_duration_ms * sample_rate / MS_PER_SECOND))
        frames_emitted = initial_frames
        start_monotonic = time.monotonic()

        try:
            while not self._closed:
                cfg = self._config_provider()
                stream_time_sec = frames_emitted / sample_rate
                timing = self._get_timing(stream_time_sec)
                if timing.is_playing:
                    self.mark_queue_active()
                self._scheduler.update_config(cfg)
                self._swap_ready_bank()
                if self._scheduler.bank_key is None and self._async_initial_bank:
                    if not await self._ensure_initial_bank_ready(timing, cfg):
                        yield bytes(chunk_frames * frame_bytes)
                        frames_emitted += chunk_frames
                        continue
                elif self._scheduler.bank_key is not None:
                    self._maybe_start_bank_build(timing, cfg)

                pcm = await asyncio.to_thread(
                    self._scheduler.render_chunk_pcm16, chunk_frames, timing
                )
                yield pcm
                frames_emitted += chunk_frames

                if self._pace_realtime:
                    next_stream_sec = frames_emitted / sample_rate
                    target_time = start_monotonic + next_stream_sec - STREAM_MAX_LEAD_SEC
                    sleep_sec = target_time - time.monotonic()
                    if sleep_sec > 0.0:
                        await asyncio.sleep(sleep_sec)
        finally:
            await self.close()

    async def iter_pcm_chunks(self) -> AsyncGenerator[bytes]:
        """Yield continuous raw stereo S16LE PCM chunks from sample 0 with no header or gate."""
        try:
            async for chunk in self._iter_rendered_pcm_chunks(initial_frames=0):
                yield chunk
        finally:
            await self.close()

    async def iter_wav_chunks(self) -> AsyncGenerator[bytes]:
        """Yield a streaming RIFF/WAV header, gate pulse, and continuous stereo PCM chunks."""
        try:
            cfg = self._config_provider()
            sample_rate = cfg.sample_rate
            frame_bytes = DEFAULT_CHANNELS * (DEFAULT_BIT_DEPTH // 8)

            yield build_streaming_wav_header(sample_rate, DEFAULT_CHANNELS, DEFAULT_BIT_DEPTH)
            gate_pcm = build_silenceremove_gate_pcm(sample_rate, DEFAULT_CHANNELS)
            yield gate_pcm

            # silenceremove does not strip the gate pulse, so sample K mixes at amix time K / sr.
            initial_frames = len(gate_pcm) // frame_bytes
            async for chunk in self._iter_rendered_pcm_chunks(initial_frames=initial_frames):
                yield chunk
        finally:
            await self.close()

    @property
    def pack_id(self) -> str:
        """Return the sound pack ID served by this stream session."""
        return self._pack.pack_id

    @property
    def queue_id(self) -> str | None:
        """Return the queue ID bound to this session, or ``None`` for legacy HTTP streams."""
        return self._queue_id

    @property
    def created_at(self) -> float:
        """Return the monotonic timestamp when this session was created."""
        return self._created_at

    @property
    def has_been_active(self) -> bool:
        """Return True once the session has observed a non-idle queue state."""
        return self._has_been_active

    def mark_queue_active(self) -> None:
        """Record that this session's matched queue has left the ``IDLE`` state."""
        self._has_been_active = True

    async def close(self) -> None:
        """Stop the session and cancel any background voice-bank pre-render task."""
        self._closed = True
        if self._bank_task is not None and not self._bank_task.done():
            self._bank_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._bank_task
        self._bank_task = None
        self._ready_bank = None

    def _maybe_start_bank_build(self, timing: TrackTiming, cfg: SchedulerConfig) -> None:
        """Kick off background pre-rendering when track tempo or key changes."""
        desired_key, effective_bpm = self._scheduler.desired_bank_key(timing)
        if desired_key in (self._scheduler.bank_key, self._pending_bank_key):
            return
        if self._bank_task is not None and not self._bank_task.done():
            return

        self._pending_bank_key = desired_key

        async def _build() -> None:
            try:
                bank = await asyncio.to_thread(
                    build_voice_bank,
                    self._pack,
                    cfg.sample_rate,
                    effective_bpm,
                    timing.musical_key,
                    (cfg.enable_key_sync, None),
                )
                if not self._closed:
                    self._ready_bank = (bank, desired_key)
            finally:
                if self._pending_bank_key == desired_key:
                    self._pending_bank_key = None

        self._bank_task = self._task_creator(_build())
