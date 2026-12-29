"""
Beat SFX music provider for Music Assistant.

Generates real-time, BPM-synced (and optionally key-matched) rhythmic audio overlays
locally using pure-NumPy synthesis and optional user-supplied WAV sample packs.
Overlays are served over a live local HTTP RIFF/WAV stream registered on the Music
Assistant streamserver because queue overlays accept ``StreamType.HTTP`` and
``StreamType.LOCAL_FILE`` rather than ``StreamType.CUSTOM``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aiohttp import web
from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    EventType,
    MediaType,
    PlaybackState,
    ProviderFeature,
    ProviderType,
    StreamType,
)
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import AudioFormat, ProviderMapping, SoundEffect
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.music_provider import MusicProvider

from .const import (
    ANALYSIS_MAX_RETRIES,
    ANALYSIS_RETRY_INTERVAL_SEC,
    CONF_ANALYSIS_PREFETCH,
    CONF_CUSTOM_PACKS_DIR,
    CONF_DEFAULT_BPM,
    CONF_ENABLE_ADAPTIVE_DENSITY,
    CONF_ENABLE_DYNAMIC_VOLUME,
    CONF_ENABLE_HUMANIZATION,
    CONF_ENABLE_KEY_SYNC,
    CONF_ENABLE_TONE_MATCH,
    CONF_ENABLE_VOCAL_DUCKING,
    CONF_MASTER_GAIN_PCT,
    CONF_PHASE_OFFSET_MS,
    CONF_UNTRACKED_BEHAVIOR,
    DEFAULT_ANALYSIS_PREFETCH,
    DEFAULT_BIT_DEPTH,
    DEFAULT_BPM,
    DEFAULT_BPM_RANGE,
    DEFAULT_CHANNELS,
    DEFAULT_CUSTOM_PACKS_DIR,
    DEFAULT_ENABLE_ADAPTIVE_DENSITY,
    DEFAULT_ENABLE_DYNAMIC_VOLUME,
    DEFAULT_ENABLE_HUMANIZATION,
    DEFAULT_ENABLE_KEY_SYNC,
    DEFAULT_ENABLE_TONE_MATCH,
    DEFAULT_ENABLE_VOCAL_DUCKING,
    DEFAULT_MASTER_GAIN_PCT,
    DEFAULT_PHASE_OFFSET_MS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_UNTRACKED_BEHAVIOR,
    MASTER_GAIN_RANGE_PCT,
    PHASE_OFFSET_RANGE_MS,
    PREFETCH_ENDLESS,
    PREFETCH_NEXT,
    PREFETCH_OFF,
    PREFETCH_PACING_SEC,
    STREAM_ROUTE_PREFIX,
    UNTRACKED_DEFAULT_BPM,
    UNTRACKED_SILENT,
)
from .models import PackDefinition, TrackDynamics, TrackTiming
from .music_theory import parse_musical_key
from .packs import load_packs
from .scheduler import SchedulerConfig
from .stream import OverlayStreamSession

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.player_queue import PlayerQueue
    from music_assistant_models.provider import ProviderManifest
    from music_assistant_models.queue_item import QueueItem

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType
    from music_assistant.models.audio_analysis import AudioAnalysisData

SUPPORTED_FEATURES = {
    ProviderFeature.BROWSE,
    ProviderFeature.SOUND_EFFECTS,
}

_MAX_ANALYSIS_CACHE_ENTRIES = 256


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """
    Initialize the Beat SFX provider instance.

    :param mass: Running Music Assistant instance.
    :param manifest: Provider manifest metadata.
    :param config: Persisted provider configuration.
    """
    return BeatSfxProvider(mass, manifest, config, SUPPORTED_FEATURES)


class BeatSfxProvider(MusicProvider):
    """Music provider serving live BPM-synced rhythmic SFX overlays."""

    _packs: dict[str, PackDefinition]
    _analysis_cache: dict[str, AudioAnalysisData | None]
    _analysis_retry_after: dict[str, tuple[float, int]]
    _analysis_inflight: set[str]
    _analysis_tasks: set[asyncio.Task[None]]
    _prefetch_tasks: dict[str, asyncio.Task[None]]
    _unregister_handles: list[Callable[[], None]]
    _active_sessions: set[OverlayStreamSession]
    _warned_flow_mode_queues: set[str]
    _warned_multi_queue_packs: set[str]

    @property
    def is_streaming_provider(self) -> bool:
        """Return False because all sound packs are synthesized or loaded locally."""
        return False

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return provider configuration entries (labels resolve from ``strings.json``)."""
        return (
            ConfigEntry(
                key=CONF_PHASE_OFFSET_MS,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_PHASE_OFFSET_MS,
                range=PHASE_OFFSET_RANGE_MS,
                step=10,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_MASTER_GAIN_PCT,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_MASTER_GAIN_PCT,
                range=MASTER_GAIN_RANGE_PCT,
                step=5,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_KEY_SYNC,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_KEY_SYNC,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_DYNAMIC_VOLUME,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_DYNAMIC_VOLUME,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_VOCAL_DUCKING,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_VOCAL_DUCKING,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_ADAPTIVE_DENSITY,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_ADAPTIVE_DENSITY,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_TONE_MATCH,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_TONE_MATCH,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ENABLE_HUMANIZATION,
                type=ConfigEntryType.BOOLEAN,
                default_value=DEFAULT_ENABLE_HUMANIZATION,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_UNTRACKED_BEHAVIOR,
                type=ConfigEntryType.STRING,
                default_value=DEFAULT_UNTRACKED_BEHAVIOR,
                options=[
                    ConfigValueOption(UNTRACKED_SILENT),
                    ConfigValueOption(UNTRACKED_DEFAULT_BPM),
                ],
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_ANALYSIS_PREFETCH,
                type=ConfigEntryType.STRING,
                default_value=DEFAULT_ANALYSIS_PREFETCH,
                options=[
                    ConfigValueOption(PREFETCH_OFF),
                    ConfigValueOption(PREFETCH_NEXT),
                    ConfigValueOption(PREFETCH_ENDLESS),
                ],
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_DEFAULT_BPM,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_BPM,
                range=DEFAULT_BPM_RANGE,
                depends_on=CONF_UNTRACKED_BEHAVIOR,
                depends_on_value=UNTRACKED_DEFAULT_BPM,
                immediate_apply=True,
            ),
            ConfigEntry(
                key=CONF_CUSTOM_PACKS_DIR,
                type=ConfigEntryType.FOLDER,
                default_value=DEFAULT_CUSTOM_PACKS_DIR,
                required=False,
                advanced=True,
            ),
        )

    async def handle_async_init(self) -> None:
        """Load built-in and optional custom sound packs off the event loop."""
        custom_dir = str(self.config.get_value(CONF_CUSTOM_PACKS_DIR) or "").strip() or None
        self._packs = await asyncio.to_thread(load_packs, custom_dir)
        self._analysis_cache = {}
        self._analysis_retry_after = {}
        self._analysis_inflight = set()
        self._analysis_tasks = set()
        self._prefetch_tasks = {}
        self._unregister_handles = []
        self._active_sessions = set()
        self._warned_flow_mode_queues = set()
        self._warned_multi_queue_packs = set()

    async def loaded_in_mass(self) -> None:
        """Subscribe to queue events and register live WAV stream routes."""
        await super().loaded_in_mass()
        if not self.mass.get_providers(ProviderType.AUDIO_ANALYSIS):
            self.logger.warning(
                "No Audio Analysis provider (such as Smart Fades) is enabled. "
                "Beat, tempo, and key sync require audio analysis; enable an Audio Analysis "
                "provider or set 'untracked_behavior' to 'default_bpm'."
            )
        self._unregister_handles.append(
            self.mass.subscribe(
                self._on_queue_event,
                (
                    EventType.QUEUE_ADDED,
                    EventType.QUEUE_UPDATED,
                    EventType.QUEUE_ITEMS_UPDATED,
                    EventType.QUEUE_TIME_UPDATED,
                ),
            )
        )
        for pack_id in self._packs:
            route_path = f"{STREAM_ROUTE_PREFIX}/{pack_id}.wav"
            unregister = self.mass.streams.register_dynamic_route(
                route_path,
                partial(self._handle_stream_request, pack_id),
                method="GET",
            )
            self._unregister_handles.append(unregister)

    async def unload(self, is_removed: bool = False) -> None:  # noqa: FBT001, FBT002
        """
        Stop active streams, cancel background tasks, and unregister routes.

        :param is_removed: True when the provider instance is being deleted.
        """
        for session in list(self._active_sessions):
            await session.close()
        self._active_sessions.clear()

        for task in list(self._prefetch_tasks.values()):
            task.cancel()
        for task in list(self._prefetch_tasks.values()):
            with suppress(asyncio.CancelledError):
                await task
        self._prefetch_tasks.clear()

        for task in list(self._analysis_tasks):
            task.cancel()
        for task in list(self._analysis_tasks):
            with suppress(asyncio.CancelledError):
                await task
        self._analysis_tasks.clear()
        self._analysis_inflight.clear()

        for unregister in self._unregister_handles:
            unregister()
        self._unregister_handles.clear()
        self._analysis_cache.clear()
        self._analysis_retry_after.clear()
        self._warned_flow_mode_queues.clear()
        self._warned_multi_queue_packs.clear()
        await super().unload(is_removed)

    async def get_sound_effect(self, prov_sound_effect_id: str) -> SoundEffect:
        """
        Return full sound effect metadata for a pack ID.

        :param prov_sound_effect_id: Sound pack identifier.
        :raises MediaNotFoundError: When the pack ID is unknown.
        """
        pack = self._packs.get(prov_sound_effect_id)
        if pack is None:
            raise MediaNotFoundError(f"Unknown sound effect: {prov_sound_effect_id}")
        return self._build_sound_effect(pack)

    async def get_sound_effects(self) -> AsyncGenerator[SoundEffect]:
        """Yield all built-in and custom sound effect packs."""
        for pack in self._packs.values():
            yield self._build_sound_effect(pack)

    async def get_stream_details(
        self, item_id: str, media_type: MediaType = MediaType.TRACK
    ) -> StreamDetails:
        """
        Return live HTTP WAV stream details for the given sound pack.

        :param item_id: Sound pack identifier.
        :param media_type: Requested media type (expects ``MediaType.SOUND_EFFECT``).
        :raises MediaNotFoundError: When the pack ID is unknown.
        """
        _ = media_type
        if item_id not in self._packs:
            raise MediaNotFoundError(f"Unknown sound effect: {item_id}")
        parsed = urlsplit(self.mass.streams.base_url)
        stream_base = (
            f"{parsed.scheme or 'http'}://127.0.0.1:{parsed.port}"
            if parsed.port
            else self.mass.streams.base_url
        )
        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=self._audio_format(),
            media_type=MediaType.SOUND_EFFECT,
            stream_type=StreamType.HTTP,
            path=f"{stream_base}{STREAM_ROUTE_PREFIX}/{item_id}.wav",
            allow_seek=False,
            can_seek=False,
        )

    def _audio_format(self) -> AudioFormat:
        """Return the PCM WAV format served by the live overlay route."""
        return AudioFormat(
            content_type=ContentType.WAV,
            sample_rate=DEFAULT_SAMPLE_RATE,
            bit_depth=DEFAULT_BIT_DEPTH,
            channels=DEFAULT_CHANNELS,
        )

    def _build_sound_effect(self, pack: PackDefinition) -> SoundEffect:
        """Create a :class:`SoundEffect` item representing a sound pack."""
        display_name = pack.name if pack.name.startswith("BeatSFX: ") else f"BeatSFX: {pack.name}"
        item = SoundEffect(
            item_id=pack.pack_id,
            provider=self.instance_id,
            name=display_name,
            translation_key=None if pack.is_custom else pack.pack_id,
            provider_mappings={
                ProviderMapping(
                    item_id=pack.pack_id,
                    provider_domain=self.domain,
                    provider_instance=self.instance_id,
                    audio_format=self._audio_format(),
                )
            },
        )
        item.metadata.description = pack.description
        return item

    def _config_float(self, key: str, default: float) -> float:
        """Read a numeric config entry safely, falling back to ``default``."""
        raw = self.config.get_value(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return default
        return float(raw)

    def _scheduler_config(self) -> SchedulerConfig:
        """Build the latest :class:`SchedulerConfig` snapshot from provider settings."""
        gain_pct = self._config_float(CONF_MASTER_GAIN_PCT, float(DEFAULT_MASTER_GAIN_PCT))
        phase_offset_ms = self._config_float(CONF_PHASE_OFFSET_MS, float(DEFAULT_PHASE_OFFSET_MS))

        def _config_bool(key: str, *, default: bool) -> bool:
            raw = self.config.get_value(key)
            return raw if isinstance(raw, bool) else default

        untracked = str(self.config.get_value(CONF_UNTRACKED_BEHAVIOR) or UNTRACKED_SILENT)
        default_bpm = self._config_float(CONF_DEFAULT_BPM, float(DEFAULT_BPM))
        return SchedulerConfig(
            sample_rate=DEFAULT_SAMPLE_RATE,
            master_gain=max(0.0, min(1.0, gain_pct / 100.0)),
            phase_offset_ms=phase_offset_ms,
            enable_key_sync=_config_bool(CONF_ENABLE_KEY_SYNC, default=DEFAULT_ENABLE_KEY_SYNC),
            untracked_behavior=untracked,
            default_bpm=default_bpm,
            enable_dynamic_volume=_config_bool(
                CONF_ENABLE_DYNAMIC_VOLUME, default=DEFAULT_ENABLE_DYNAMIC_VOLUME
            ),
            enable_vocal_ducking=_config_bool(
                CONF_ENABLE_VOCAL_DUCKING, default=DEFAULT_ENABLE_VOCAL_DUCKING
            ),
            enable_adaptive_density=_config_bool(
                CONF_ENABLE_ADAPTIVE_DENSITY, default=DEFAULT_ENABLE_ADAPTIVE_DENSITY
            ),
            enable_tone_match=_config_bool(
                CONF_ENABLE_TONE_MATCH, default=DEFAULT_ENABLE_TONE_MATCH
            ),
            enable_humanization=_config_bool(
                CONF_ENABLE_HUMANIZATION, default=DEFAULT_ENABLE_HUMANIZATION
            ),
        )

    def _close_orphaned_sessions(self) -> None:
        """Close active stream sessions whose queue went idle, switched packs, or stopped using us."""
        for session in list(self._active_sessions):
            matched = self._find_matching_queue(session.pack_id)
            if matched is None or matched.state == PlaybackState.IDLE:
                self._active_sessions.discard(session)
                self.mass.create_task(session.close())

    def _check_queue_prerequisites(self, queue: PlayerQueue) -> None:
        """Log a one-time warning per queue when Continuous Stream (Flow Mode) is disabled."""
        if queue.queue_id in self._warned_flow_mode_queues:
            return
        if getattr(queue, "flow_mode", True) is False:
            self._warned_flow_mode_queues.add(queue.queue_id)
            self.logger.warning(
                "Queue %s (%s) has Continuous Stream (Flow Mode) disabled. "
                "Enable Flow Mode on this player for Beat SFX audio overlays to mix properly.",
                queue.queue_id,
                queue.display_name,
            )

    def _on_queue_event(self, event: MassEvent) -> None:
        """Prefetch audio analysis whenever a queue switches to a new track."""
        if self._active_sessions:
            self._close_orphaned_sessions()
        queue_id = event.object_id
        if not queue_id:
            return
        queue = self.mass.player_queues.get(queue_id)
        if queue is None or queue.current_item is None:
            return
        if queue.state == PlaybackState.IDLE or not self._queue_uses_provider(queue):
            return
        self._check_queue_prerequisites(queue)
        self._ensure_analysis_requested(queue.current_item)
        self._prefetch_queue_analysis(queue)

    def _queue_uses_provider(self, queue: PlayerQueue) -> bool:
        """Return ``True`` when ``queue`` has an overlay source belonging to this provider."""
        if not queue.overlay_enabled or queue.overlay_source is None:
            return False
        return queue.overlay_source.provider in (self.instance_id, self.domain)

    def _extract_track_identity(self, item: QueueItem) -> tuple[str, str, MediaType] | None:
        """Extract provider-native ``(item_id, provider, media_type)`` for analysis lookup."""
        if item.streamdetails is not None:
            return (
                item.streamdetails.item_id,
                item.streamdetails.provider,
                item.streamdetails.media_type,
            )
        if item.media_item is not None and item.media_item.media_type == MediaType.TRACK:
            return (item.media_item.item_id, item.media_item.provider, MediaType.TRACK)
        return None

    def _ensure_analysis_requested(self, item: QueueItem) -> None:
        """Fetch stored audio analysis in the background, retrying while analysis runs."""
        identity = self._extract_track_identity(item)
        if identity is None or identity[2] != MediaType.TRACK:
            return
        item_id, provider_key, media_type = identity
        cache_key = f"{provider_key}:{item_id}"
        if cache_key in self._analysis_inflight:
            return
        cached = self._analysis_cache.get(cache_key)
        if cached is not None and cached.beats:
            return
        retry_state = self._analysis_retry_after.get(cache_key)
        if retry_state is not None:
            retry_at, attempts = retry_state
            if attempts >= ANALYSIS_MAX_RETRIES or time.monotonic() < retry_at:
                return
        self._analysis_inflight.add(cache_key)
        task = asyncio.create_task(
            self._fetch_audio_analysis(cache_key, item_id, provider_key, media_type)
        )
        self._analysis_tasks.add(task)
        task.add_done_callback(self._analysis_tasks.discard)

    async def _fetch_audio_analysis(
        self,
        cache_key: str,
        item_id: str,
        provider_key: str,
        media_type: MediaType,
    ) -> None:
        """Query Music Assistant's audio analysis controller and cache the result."""
        try:
            analysis = await self.mass.streams.audio_analysis.get_audio_analysis(
                item_id,
                provider_key,
                media_type=media_type,
            )
            if len(self._analysis_cache) >= _MAX_ANALYSIS_CACHE_ENTRIES:
                oldest_key = next(iter(self._analysis_cache))
                self._analysis_cache.pop(oldest_key, None)
                self._analysis_retry_after.pop(oldest_key, None)
            self._analysis_cache[cache_key] = analysis
            if analysis is not None and analysis.beats:
                self._analysis_retry_after.pop(cache_key, None)
            else:
                attempts = self._analysis_retry_after.get(cache_key, (0.0, 0))[1] + 1
                self._analysis_retry_after[cache_key] = (
                    time.monotonic() + ANALYSIS_RETRY_INTERVAL_SEC,
                    attempts,
                )
                if attempts == ANALYSIS_MAX_RETRIES:
                    self.logger.warning(
                        "Beat analysis for %s remained unavailable after %d attempts. "
                        "Ensure an Audio Analysis provider is enabled or set "
                        "'untracked_behavior' to 'default_bpm'.",
                        cache_key,
                        ANALYSIS_MAX_RETRIES,
                    )
        except Exception:
            self.logger.debug("Audio analysis lookup failed for %s", cache_key, exc_info=True)
            self._analysis_cache[cache_key] = None
            attempts = self._analysis_retry_after.get(cache_key, (0.0, 0))[1] + 1
            self._analysis_retry_after[cache_key] = (
                time.monotonic() + ANALYSIS_RETRY_INTERVAL_SEC,
                attempts,
            )
            if attempts == ANALYSIS_MAX_RETRIES:
                self.logger.warning(
                    "Beat analysis for %s remained unavailable after %d attempts. "
                    "Ensure an Audio Analysis provider is enabled or set "
                    "'untracked_behavior' to 'default_bpm'.",
                    cache_key,
                    ANALYSIS_MAX_RETRIES,
                )
        finally:
            self._analysis_inflight.discard(cache_key)

    def _find_matching_queue(self, pack_id: str) -> PlayerQueue | None:
        """Find the active queue whose overlay selects ``pack_id`` (preferring playing queues)."""
        playing_matches: list[PlayerQueue] = []
        fallback: PlayerQueue | None = None
        for queue in self.mass.player_queues.all():
            if not queue.overlay_enabled or queue.overlay_source is None:
                continue
            if queue.overlay_source.provider not in (self.instance_id, self.domain):
                continue
            if queue.overlay_source.item_id != pack_id:
                continue
            if queue.state == PlaybackState.PLAYING:
                playing_matches.append(queue)
            elif fallback is None:
                fallback = queue
        if len(playing_matches) > 1 and pack_id not in self._warned_multi_queue_packs:
            self._warned_multi_queue_packs.add(pack_id)
            names = ", ".join(q.display_name for q in playing_matches)
            self.logger.warning(
                "Multiple playing queues (%s) selected pack %r. Music Assistant overlays "
                "bind one active stream per pack, so select distinct packs per player.",
                names,
                pack_id,
            )
        return playing_matches[0] if playing_matches else fallback

    def _prefetch_queue_analysis(self, queue: PlayerQueue) -> None:
        """Prefetch audio analysis according to the ``analysis_prefetch`` setting."""
        mode = str(self.config.get_value(CONF_ANALYSIS_PREFETCH) or DEFAULT_ANALYSIS_PREFETCH)
        if mode == PREFETCH_OFF:
            return
        if queue.next_item is not None:
            self._ensure_analysis_requested(queue.next_item)
        if mode != PREFETCH_ENDLESS:
            return
        task_name = f"beat_sfx_prefetch_{queue.queue_id}"
        existing = self._prefetch_tasks.get(queue.queue_id)
        if existing is not None and not existing.done():
            return
        self._prefetch_tasks[queue.queue_id] = self.mass.create_task(
            self._run_endless_prefetch(queue.queue_id), name=task_name
        )

    async def _run_endless_prefetch(self, queue_id: str) -> None:
        """Gently request analysis for remaining items in ``queue_id``."""
        try:
            queue = self.mass.player_queues.get(queue_id)
            if queue is None:
                return
            start_idx = (queue.current_index or 0) + 1
            for q_item in self.mass.player_queues.items(queue_id)[start_idx:]:
                if (
                    str(self.config.get_value(CONF_ANALYSIS_PREFETCH) or DEFAULT_ANALYSIS_PREFETCH)
                    != PREFETCH_ENDLESS
                ):
                    return
                self._ensure_analysis_requested(q_item)
                await asyncio.sleep(PREFETCH_PACING_SEC)
        except asyncio.CancelledError:
            return

    def _resolve_flow_stream_position(
        self,
        queue: PlayerQueue,
        item: QueueItem,
        stream_time_sec: float,
        playback_speed: float,
    ) -> tuple[QueueItem, float] | None:
        """Resolve active queue item and elapsed seconds from the flow-mode stream log."""
        pq_data = self.mass.player_queues.queue_data_or_none(queue.queue_id)
        flow_log = getattr(pq_data, "flow_mode_stream_log", None)
        if not flow_log:
            return None
        cumulative = 0.0
        chosen_start = 0.0
        chosen = flow_log[-1]
        for entry in flow_log:
            if entry.seconds_streamed is None:
                chosen = entry
                chosen_start = cumulative
                break
            entry_dur = float(entry.seconds_streamed)
            if stream_time_sec < cumulative + entry_dur:
                chosen = entry
                chosen_start = cumulative
                break
            chosen_start = cumulative
            cumulative += entry_dur
        resolved_item = self.mass.player_queues.get_item(queue.queue_id, chosen.queue_item_id)
        elapsed_sec = (
            float(chosen.seek_position or 0.0)
            + max(0.0, stream_time_sec - chosen_start) * playback_speed
        )
        return (resolved_item if resolved_item is not None else item), elapsed_sec

    def _resolve_timing_for_pack(
        self, pack_id: str, stream_time_sec: float | None = None
    ) -> TrackTiming:
        """Build a live :class:`TrackTiming` snapshot for ``pack_id``."""
        queue = self._find_matching_queue(pack_id)
        if queue is None or queue.current_item is None:
            return TrackTiming(track_key="", is_playing=False)
        self._check_queue_prerequisites(queue)

        item = queue.current_item
        playback_speed = float(queue.playback_speed or 1.0)
        elapsed_sec = float(queue.elapsed_time)
        if queue.state == PlaybackState.PLAYING:
            delta = max(0.0, time.time() - queue.elapsed_time_last_updated)
            elapsed_sec += delta * playback_speed

        # Lock directly to the flow stream's sample timeline when available so Sendspin/FFmpeg
        # buffering ahead of wallclock never desyncs overlay beats from the main audio in amix.
        if stream_time_sec is not None:
            flow_pos = self._resolve_flow_stream_position(
                queue, item, stream_time_sec, playback_speed
            )
            if flow_pos is not None:
                item, elapsed_sec = flow_pos

        self._ensure_analysis_requested(item)
        self._prefetch_queue_analysis(queue)

        identity = self._extract_track_identity(item)
        analysis = None
        track_key = item.queue_item_id
        if identity is not None:
            cache_key = f"{identity[1]}:{identity[0]}"
            track_key = cache_key
            analysis = self._analysis_cache.get(cache_key)

        if analysis is None:
            return TrackTiming(
                track_key=track_key,
                elapsed_sec=elapsed_sec,
                is_playing=queue.state == PlaybackState.PLAYING,
                playback_speed=playback_speed,
            )

        duration_sec = analysis.duration or getattr(item, "duration", None)
        dynamics = TrackDynamics(
            duration_sec=float(duration_sec) if duration_sec else None,
            loudness_lufs=analysis.loudness_integrated,
            rms_energy=tuple(analysis.rms_energy or ()),
            vocal_activity=tuple(analysis.vocal_activity or ()),
            band_rms_low=tuple(analysis.band_rms_low or ()),
            band_rms_high=tuple(analysis.band_rms_high or ()),
            spectral_centroid=tuple(analysis.spectral_centroid or ()),
        )
        return TrackTiming(
            track_key=track_key,
            bpm=analysis.bpm,
            beats=tuple(analysis.beats or ()),
            downbeats=tuple(analysis.downbeats or ()),
            beats_per_bar=analysis.beats_per_bar,
            musical_key=parse_musical_key(analysis.key, analysis.mode),
            elapsed_sec=elapsed_sec,
            is_playing=queue.state == PlaybackState.PLAYING,
            playback_speed=playback_speed,
            dynamics=dynamics,
        )

    async def _handle_stream_request(
        self, pack_id: str, request: web.Request
    ) -> web.StreamResponse:
        """Serve an endless live RIFF/WAV HTTP stream for FFmpeg overlay mixing."""
        pack = self._packs.get(pack_id)
        if pack is None:
            return web.Response(status=404, text=f"Unknown sound pack: {pack_id}")

        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "audio/wav",
                "Cache-Control": "no-store",
            },
        )
        await response.prepare(request)

        # Close any stale session for this pack so rapid track skips never leave orphaned streams.
        for prev in list(self._active_sessions):
            if prev.pack_id == pack_id:
                self._active_sessions.discard(prev)
                await prev.close()

        session = OverlayStreamSession(
            pack=pack,
            config_provider=self._scheduler_config,
            timing_provider=partial(self._resolve_timing_for_pack, pack_id),
        )
        self._active_sessions.add(session)
        try:
            async for chunk in session.iter_wav_chunks():
                if request.transport is None or request.transport.is_closing():
                    break
                await response.write(chunk)
        except asyncio.CancelledError, OSError:
            pass
        finally:
            self._active_sessions.discard(session)
            await session.close()
        return response
