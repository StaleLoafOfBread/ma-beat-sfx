"""
Beat SFX music provider for Music Assistant.

Generates real-time, BPM-synced (and optionally key-matched) rhythmic audio overlays
locally using pure-NumPy synthesis and optional user-supplied WAV sample packs.
On Music Assistant 2.12.0b4+, overlays stream unpaced raw PCM via ``StreamType.CUSTOM``
with per-queue ``streamdetails.queue_id`` isolation. On Music Assistant 2.11.x and
earlier 2.12 betas, overlays automatically fall back to a live local HTTP RIFF/WAV
stream registered on the Music Assistant streamserver.
"""

from __future__ import annotations

import asyncio
import re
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

from music_assistant.helpers import ffmpeg as ffmpeg_helper
from music_assistant.models.music_provider import MusicProvider

from .const import (
    ANALYSIS_MAX_RETRIES,
    ANALYSIS_RETRY_INTERVAL_SEC,
    ANALYSIS_SLOW_RETRY_INTERVAL_SEC,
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
    LIVE_OVERLAY_MIN_BETA,
    LIVE_OVERLAY_MIN_MAJOR,
    LIVE_OVERLAY_MIN_MINOR,
    MASTER_GAIN_RANGE_PCT,
    PHASE_OFFSET_RANGE_MS,
    SERVER_VERSION_PATTERN,
    SESSION_IDLE_GRACE_SEC,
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
_SERVER_VERSION_RE = re.compile(SERVER_VERSION_PATTERN)


def _version_supports_live_overlay(version: str) -> bool:
    """Return True when ``version`` is Music Assistant 2.12.0b4 or newer (non-dev)."""
    match = _SERVER_VERSION_RE.match(version.strip())
    if match is None:
        return False
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    pre_kind, pre_num, dev_tag = match.group(4), match.group(5), match.group(6)
    min_line = (LIVE_OVERLAY_MIN_MAJOR, LIVE_OVERLAY_MIN_MINOR)
    if (major, minor) > min_line:
        return True
    # Dev builds rely on feature detection because early 2.12 dev tags lacked LiveOverlay.
    if (major, minor) < min_line or dev_tag is not None:
        return False
    if patch > 0 or pre_kind is None or pre_kind == "rc":
        return True
    return pre_kind == "b" and pre_num is not None and int(pre_num) >= LIVE_OVERLAY_MIN_BETA


def _server_supports_live_overlay(version: str = "") -> bool:
    """Return True when the running Music Assistant server supports live PCM overlays."""
    return hasattr(ffmpeg_helper, "LiveOverlay") or _version_supports_live_overlay(version)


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
    _unregister_handles: list[Callable[[], None]]
    _active_sessions: set[OverlayStreamSession]
    _warned_flow_mode_queues: set[str]
    _warned_multi_queue_packs: set[str]
    _use_live_overlay: bool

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
        self._unregister_handles = []
        self._active_sessions = set()
        self._warned_flow_mode_queues = set()
        self._warned_multi_queue_packs = set()
        self._use_live_overlay = _server_supports_live_overlay(getattr(self.mass, "version", ""))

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
        if not self._use_live_overlay:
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
        Return fresh stream details for the given sound pack on every call.

        Always constructs a new :class:`StreamDetails` instance because Music Assistant
        assigns ``streamdetails.queue_id`` per queue for live overlays.

        :param item_id: Sound pack identifier.
        :param media_type: Requested media type (expects ``MediaType.SOUND_EFFECT``).
        :raises MediaNotFoundError: When the pack ID is unknown.
        """
        _ = media_type
        if item_id not in self._packs:
            raise MediaNotFoundError(f"Unknown sound effect: {item_id}")
        if self._use_live_overlay:
            return StreamDetails(
                provider=self.instance_id,
                item_id=item_id,
                audio_format=self._pcm_audio_format(),
                media_type=MediaType.SOUND_EFFECT,
                stream_type=StreamType.CUSTOM,
                allow_seek=False,
                can_seek=False,
            )
        parsed = urlsplit(self.mass.streams.base_url)
        stream_base = (
            f"{parsed.scheme or 'http'}://127.0.0.1:{parsed.port}"
            if parsed.port
            else self.mass.streams.base_url
        )
        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=self._wav_audio_format(),
            media_type=MediaType.SOUND_EFFECT,
            stream_type=StreamType.HTTP,
            path=f"{stream_base}{STREAM_ROUTE_PREFIX}/{item_id}.wav",
            allow_seek=False,
            can_seek=False,
        )

    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        """
        Yield unpaced raw stereo S16LE PCM for a live ``StreamType.CUSTOM`` overlay.

        :param streamdetails: Stream details returned by :meth:`get_stream_details`, with
            ``queue_id`` populated by Music Assistant for the target queue.
        :param seek_position: Ignored because live overlays align to the queue clock.
        :raises MediaNotFoundError: When the pack ID is unknown.
        """
        _ = seek_position
        pack_id = streamdetails.item_id
        pack = self._packs.get(pack_id)
        if pack is None:
            raise MediaNotFoundError(f"Unknown sound effect: {pack_id}")

        queue_id = streamdetails.queue_id
        session = OverlayStreamSession(
            pack=pack,
            config_provider=self._scheduler_config,
            timing_provider=partial(self._resolve_timing, pack_id, queue_id),
            pace_realtime=False,
            queue_id=queue_id,
            task_creator=self.mass.create_task,
            async_initial_bank=True,
        )
        matched = self._resolve_queue(pack_id, queue_id)
        if matched is not None and matched.state != PlaybackState.IDLE:
            session.mark_queue_active()
        self._active_sessions.add(session)
        try:
            async for chunk in session.iter_pcm_chunks():
                yield chunk
        finally:
            self._active_sessions.discard(session)
            await session.close()

    def _pcm_audio_format(self) -> AudioFormat:
        """Return the raw PCM format yielded by live ``StreamType.CUSTOM`` overlays."""
        return AudioFormat(
            content_type=ContentType.PCM_S16LE,
            sample_rate=DEFAULT_SAMPLE_RATE,
            bit_depth=DEFAULT_BIT_DEPTH,
            channels=DEFAULT_CHANNELS,
        )

    def _wav_audio_format(self) -> AudioFormat:
        """Return the PCM WAV format served by the legacy HTTP overlay route."""
        return AudioFormat(
            content_type=ContentType.WAV,
            sample_rate=DEFAULT_SAMPLE_RATE,
            bit_depth=DEFAULT_BIT_DEPTH,
            channels=DEFAULT_CHANNELS,
        )

    def _build_sound_effect(self, pack: PackDefinition) -> SoundEffect:
        """Create a :class:`SoundEffect` item representing a sound pack."""
        display_name = pack.name if pack.name.startswith("BeatSFX: ") else f"BeatSFX: {pack.name}"
        audio_format = (
            self._pcm_audio_format() if self._use_live_overlay else self._wav_audio_format()
        )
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
                    audio_format=audio_format,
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
        """Close legacy HTTP sessions whose queue went idle, switched packs, or stopped using us."""
        now = time.monotonic()
        for session in list(self._active_sessions):
            # Music Assistant closes live CUSTOM overlay generators directly on stop, seek, or error.
            if session.queue_id is not None:
                continue
            matched = self._find_matching_queue(session.pack_id)
            if matched is None:
                self._active_sessions.discard(session)
                self.mass.create_task(session.close())
                continue
            if matched.state != PlaybackState.IDLE:
                session.mark_queue_active()
                continue
            # Allow a brief startup grace period while a restarting queue transitions back
            # from IDLE to PLAYING so brand-new HTTP overlay sessions are not closed early.
            if session.has_been_active or (now - session.created_at) >= SESSION_IDLE_GRACE_SEC:
                self._active_sessions.discard(session)
                self.mass.create_task(session.close())

    def _check_queue_prerequisites(self, queue: PlayerQueue) -> None:
        """Log a one-time warning per queue when Continuous Stream (Flow Mode) is disabled."""
        if queue.queue_id in self._warned_flow_mode_queues:
            return
        if getattr(queue, "flow_mode", True) is False:
            pq_data = self.mass.player_queues.queue_data_or_none(queue.queue_id)
            if getattr(pq_data, "flow_mode_stream_log", None):
                return
            self._warned_flow_mode_queues.add(queue.queue_id)
            self.logger.warning(
                "Queue %s (%s) has Continuous Stream (Flow Mode) disabled. "
                "Enable Flow Mode on this player for Beat SFX audio overlays to mix properly.",
                queue.queue_id,
                queue.display_name,
            )

    def _on_queue_event(self, event: MassEvent) -> None:
        """Look up stored audio analysis whenever a queue switches to a new track."""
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
        media_item = item.media_item
        if media_item is not None and media_item.media_type == MediaType.TRACK:
            if media_item.provider == "library":
                for mapping in getattr(media_item, "provider_mappings", ()):
                    if not getattr(mapping, "available", True):
                        continue
                    if isinstance(self.mass.get_provider(mapping.provider_instance), MusicProvider):
                        return (mapping.item_id, mapping.provider_instance, MediaType.TRACK)
            return (media_item.item_id, media_item.provider, MediaType.TRACK)
        return None

    def _record_analysis_miss(self, cache_key: str) -> None:
        """Schedule the next analysis poll, slowing down after ``ANALYSIS_MAX_RETRIES``."""
        attempts = self._analysis_retry_after.get(cache_key, (0.0, 0))[1] + 1
        interval = (
            ANALYSIS_RETRY_INTERVAL_SEC
            if attempts < ANALYSIS_MAX_RETRIES
            else ANALYSIS_SLOW_RETRY_INTERVAL_SEC
        )
        self._analysis_retry_after[cache_key] = (time.monotonic() + interval, attempts)
        if attempts == ANALYSIS_MAX_RETRIES:
            self.logger.warning(
                "Beat analysis for %s remained unavailable after %d attempts. "
                "Continuing slow background checks; ensure an Audio Analysis provider is "
                "enabled or set 'untracked_behavior' to 'default_bpm'.",
                cache_key,
                ANALYSIS_MAX_RETRIES,
            )

    def _ensure_analysis_requested(self, item: QueueItem) -> None:
        """Fetch stored audio analysis in the background, retrying gently while playing."""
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
        if retry_state is not None and time.monotonic() < retry_state[0]:
            return
        self._analysis_inflight.add(cache_key)
        task = self.mass.create_task(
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
                self._record_analysis_miss(cache_key)
        except Exception:
            self.logger.debug("Audio analysis lookup failed for %s", cache_key, exc_info=True)
            self._analysis_cache[cache_key] = None
            self._record_analysis_miss(cache_key)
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

    def _resolve_queue(self, pack_id: str, queue_id: str | None) -> PlayerQueue | None:
        """Resolve the target queue directly by ID for live overlays, or by pack fallback."""
        if queue_id is not None:
            return self.mass.player_queues.get(queue_id)
        return self._find_matching_queue(pack_id)

    def _resolve_flow_stream_position(
        self,
        queue: PlayerQueue,
        item: QueueItem,
        stream_time_sec: float,
        playback_speed: float,
    ) -> tuple[QueueItem, float, bool] | None:
        """Resolve active queue item, elapsed seconds, and running flag from flow stream log."""
        pq_data = self.mass.player_queues.queue_data_or_none(queue.queue_id)
        flow_log = getattr(pq_data, "flow_mode_stream_log", None)
        if not flow_log:
            return None
        flow_log_running = bool(getattr(flow_log, "running", True))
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
        return (resolved_item if resolved_item is not None else item), elapsed_sec, flow_log_running

    def _resolve_timing(
        self,
        pack_id: str,
        queue_id: str | None = None,
        stream_time_sec: float | None = None,
    ) -> TrackTiming:
        """Build a live :class:`TrackTiming` snapshot for ``pack_id`` and optional ``queue_id``."""
        queue = self._resolve_queue(pack_id, queue_id)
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
        flow_log_running = False
        if stream_time_sec is not None:
            flow_pos = self._resolve_flow_stream_position(
                queue, item, stream_time_sec, playback_speed
            )
            if flow_pos is not None:
                item, elapsed_sec, flow_log_running = flow_pos

        # Keep live CUSTOM overlays active while an unpaced flow stream pre-buffers from IDLE.
        is_playing = queue.state == PlaybackState.PLAYING or (
            queue_id is not None and queue.state == PlaybackState.IDLE and flow_log_running
        )

        self._ensure_analysis_requested(item)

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
                is_playing=is_playing,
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
            is_playing=is_playing,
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
            timing_provider=partial(self._resolve_timing, pack_id, None),
            task_creator=self.mass.create_task,
        )
        matched = self._find_matching_queue(pack_id)
        if matched is not None and matched.state != PlaybackState.IDLE:
            session.mark_queue_active()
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
