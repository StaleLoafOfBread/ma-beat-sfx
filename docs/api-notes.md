# Phase 0 API Notes (`music-assistant` `2.12.0b3`)

Verified against `music-assistant/server@2.12.0b3` (commit `93a954f855afce605bb9347eacda4d65e212ae67`), `music-assistant/models@1.1.279`, and `music-assistant/community-catalog` `reserved_domains.json`.

> **Update (`2.12.0b4+`):** Starting in `music-assistant/server` commit `56f309e5` (PR #9571), queue overlays also accept `StreamType.CUSTOM` raw PCM streams from `get_audio_stream()`, with `streamdetails.queue_id` populated per queue, leading silence preserved, and unpaced read-ahead buffering. `beat_sfx` uses live `StreamType.CUSTOM` when `ffmpeg.LiveOverlay` is present or the server version is `>= 2.12.0b4`, and keeps the `StreamType.HTTP` behavior documented below as an automatic fallback for `2.11.x` and `<= 2.12.0b3`.

---

## Key Architectural Findings & Plan Adjustments

1. **Overlay transport requires `StreamType.HTTP` (not `StreamType.CUSTOM`)**
   - `PlayerQueuesController.set_overlay()` accepts `MusicProvider` items with `MediaType.SOUND_EFFECT`, so `"type": "music"` and `"provides": ["sound_effect"]` remain valid.
   - However, `StreamsAudio._resolve_overlay_input()` (`music_assistant/controllers/streams/audio.py`) strictly rejects any `StreamType` other than `StreamType.LOCAL_FILE` and `StreamType.HTTP` (with a `str` `path`), and **never** calls `get_audio_stream()`.
   - **Recommended adjustment:** Register a dynamic route on `self.mass.streams.register_dynamic_route(...)` and return `StreamType.HTTP` with `path = f"{self.mass.streams.base_url}/beat_sfx/<pack_id>"` (or a per-stream token) serving a live, endless RIFF/WAV PCM stream (`Content-Type: audio/wav`, streaming/unknown data length). Unregister the route in `unload()`.
   - Note that `_build_overlay_mixer()` passes `-reconnect 1 -reconnect_delay_max 10 -reconnect_streamed 1` and `-stream_loop -1` for `http*` inputs, so the route must stay open continuously until the client disconnects (rather than ending on silence or pause).

2. **FFmpeg `silenceremove` intro-trim quirk**
   - `_build_overlay_mixer()` (`music_assistant/helpers/ffmpeg.py`) prepends:
     ```
     silenceremove=start_periods=1:start_threshold=-40dB,
     ```
     ahead of volume scaling and resampling.
   - Leading silence on a live HTTP overlay stream would be stripped by FFmpeg and break beat alignment (or stall output start when `untracked_behavior = "silent"`).
   - **Recommended mitigation:** Emit a very brief non-silent gate-opener at stream sample 0 (e.g., a 1-sample or sub-millisecond ~20 kHz pulse slightly above `-40 dB`, around `-35 dB` peak) so `start_periods=1` permanently disarms silence trimming at `t = 0` without an audible click.

3. **No `queue_id` or `player_id` is passed to `get_stream_details()`**
   - `_resolve_overlay_input(queue)` calls:
     ```python
     streamdetails = await stream_prov.get_stream_details(mapping.item_id, MediaType.SOUND_EFFECT)
     ```
     with no queue or player identifier.
   - **Binding strategy:** Look up matching queues with `overlay_enabled=True` and `overlay_source` pointing to `(provider=self.instance_id, item_id=pack_id)` via `self.mass.player_queues`. Document the single-queue-per-pack caveat if multiple players enable the same pack simultaneously.

4. **Continuous Stream (`flow_mode`) requirement**
   - `set_overlay()` calls `self.check_playback_method(queue_id, lambda protocol: protocol.flow_mode, ...)`, refusing to enable an overlay unless the queue's player uses Continuous Stream (flow mode).
   - `overlay_mixed_in(queue, queue_item, *, flow_mode)` returns `overlay_active(queue) and (flow_mode or queue_item.media_type == MediaType.RADIO)`.
   - Changing overlay source, volume (while enabled), or `enabled` while playing restarts playback from the current position (`await self.resume(queue_id)`).

5. **Windows local dev environment caveat**
   - `uv sync` on native Windows fails while building `aiolibdatachannel==2026.12.20` (no Windows wheel; CMake fails with `Could NOT find OpenSSL`).
   - Run full `music-assistant` integration tests and `uv sync` inside WSL (Linux wheels) or GitHub Actions CI. Standalone DSP development (`scripts/render_demo.py` and pure NumPy unit tests) works natively on Windows.

---

## 1. Reserved Domain Check

- Checked `music-assistant/community-catalog/reserved_domains.json` across `builtin_providers`, `core_controllers`, `moving`, and `reserved_names`.
- `beat_sfx` is **not** reserved.

---

## 2. Reference Provider (`music_assistant/providers/ambient_sounds/`)

- `manifest.json`:
  - `"type": "music"`
  - `"domain": "ambient_sounds"`
  - `"provides": ["sound_effect"]`
  - `"requirements": []`
  - `"multi_instance": false`
- Class: `AmbientSoundsProvider(MusicProvider)`
- `SUPPORTED_FEATURES`:
  ```python
  SUPPORTED_FEATURES = {
      ProviderFeature.BROWSE,
      ProviderFeature.SOUND_EFFECTS,
  }
  ```
- Relevant `MusicProvider` methods:
  - `async def get_sound_effect(self, prov_sound_effect_id: str) -> SoundEffect`
  - `async def get_sound_effects(self) -> AsyncGenerator[SoundEffect]`
  - `async def get_stream_details(self, item_id: str, media_type: MediaType = MediaType.TRACK) -> StreamDetails`
  - `async def handle_async_init(self) -> None`
  - `async def loaded_in_mass(self) -> None`
  - `async def unload(self, is_removed: bool = False) -> None`
  - `@property def is_streaming_provider(self) -> bool` (returns `False`)
- `SoundEffect` construction:
  - `item_id`, `provider=self.instance_id`, `name`, `translation_key` (matches `strings.json` under `media.sound_effect.<key>`), `provider_mappings={ProviderMapping(item_id=..., provider_domain=self.domain, provider_instance=self.instance_id, audio_format=AudioFormat(...))}`, plus `sound_effect.metadata.description`.
- `StreamDetails` for endless sound effects:
  - `provider=self.instance_id`, `item_id=item_id`, `audio_format=AudioFormat(...)`, `media_type=MediaType.SOUND_EFFECT`, `stream_type=StreamType.HTTP` (or `StreamType.LOCAL_FILE`), `path=...`, `allow_seek=False`, `can_seek=False`.
- URI format: `<provider_instance_or_domain>://sound_effect/<item_id>` (e.g., `ambient://sound_effect/rain`).

---

## 3. Demo Music Provider (`music_assistant/providers/_demo_music_provider/`)

- Entry point: `async def setup(mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig) -> ProviderInstanceType`
- Provider only needs to implement methods for the features declared in `SUPPORTED_FEATURES` (for `Beat SFX`: `BROWSE` and `SOUND_EFFECTS`).
- `browse()` has a default implementation on `MusicProvider` only for `LIBRARY_*` features; confirm whether `SOUND_EFFECTS` needs a custom `browse()` implementation or if the base class handles it during Milestone 4.

---

## 4. Audio Overlay Pipeline

- **Accepted source items (`player_queues/controller.py`, `tests/controllers/player_queues/test_set_overlay.py`):**
  - `set_overlay(queue_id, *, enabled=None, source=None, volume=None)`
  - Resolves `source` via `self.mass.music.get_item_by_uri(source)` and raises `InvalidDataError` if `item.media_type != MediaType.SOUND_EFFECT`.
  - Validates `0 <= volume <= 200` (percentage relative to music; `100` = equal loudness).
  - Stores `ItemMapping.from_item(item)` in `queue.overlay_source`. Disabling keeps `overlay_source`.
- **Mixing (`controllers/streams/audio.py`, `helpers/ffmpeg.py`):**
  - `get_ffmpeg_overlay_stream(audio_input, overlay_input, pcm_format, overlay_volume=100, chunk_size=None, pass_fds=(), verify_ssl=True)`
  - Uses FFmpeg `amix=inputs=2:duration=first:normalize=0`.
  - Output format matches the main flow stream's `pcm_format` (`aresample={pcm_format.sample_rate}` and channel layout conform to stereo, 5.1, or 7.1 front pair).
  - Selecting `overlay_active=True` forces 2+ channels and float headroom (`F32`) in `select_flow_pcm_format()`.
  - If the overlay input fails mid-stream, the main music stream continues unaffected.
- **Dynamic HTTP routes (`controllers/streams/controller.py`, `helpers/webserver.py`):**
  - `self.mass.streams.base_url` -> `http://<publish_ip>:<publish_port>`
  - `self.mass.streams.register_dynamic_route(path: str, handler: Callable[[web.Request], Coroutine[Any, Any, web.Response | web.StreamResponse]], method: str = "*") -> Callable[[], None]`
  - `self.mass.streams.unregister_dynamic_route(path: str, method: str = "*") -> None`

---

## 5. Audio Analysis Read API

- **Method (`controllers/streams/audio_analysis.py`):**
  ```python
  async def get_audio_analysis(
      self,
      item_id: str,
      provider_instance_id_or_domain: str,
      media_type: MediaType = MediaType.TRACK,
      priority: tuple[str, ...] | None = None,
  ) -> AudioAnalysisData | None
  ```
  - Pass `streamdetails.item_id` (or provider-native item ID) and provider instance ID or domain.
  - Returns `None` when the database is not ready, the provider is not a loaded `MusicProvider`, or no analysis rows exist.
  - Only rows from currently available AA providers (plus virtual `provider_loudness`) are merged.
  - When `priority=None`, all available providers are merged latest-write-wins (`ORDER BY timestamp_created ASC`). When `priority` is given (e.g., `TRACK_EXPORT_AA_PRIORITY`), only listed domains are merged and the first-listed domain wins per-field conflicts.
- **Model (`models/audio_analysis.py` -> `AudioAnalysisData`):**
  - `bpm: float | None`
  - `beats: list[float] | None` (positions in seconds)
  - `downbeats: list[float] | None` (bar start positions in seconds)
  - `beats_per_bar: int | None`
  - `key: str | None` (pitch class, e.g., `"C"`, `"F#"`, `"Bb"`)
  - `mode: str | None` (`"major"` or `"minor"`)
  - Helper method `as_audio_metadata() -> AudioMetadata | None` formats `musical_key = f"{self.key} {self.mode}" if self.mode else self.key` and computes `camelot_key(self.key, self.mode)` via `music_assistant.helpers.camelot`.

---

## 6. Playback Events & Time Tracking

- **Event subscription (`music_assistant/mass.py`):**
  ```python
  def subscribe(
      self,
      cb_func: EventCallBackType,
      event_filter: EventType | tuple[EventType, ...] | None = None,
      id_filter: str | tuple[str, ...] | None = None,
  ) -> Callable[[], None]
  ```
  - Returns an unsubscribe callable; call all stored handles in `unload()`.
- **Relevant `EventType` members (`music_assistant_models/enums.py`):**
  - `EventType.QUEUE_ADDED` (`object_id=queue_id`, `data=PlayerQueue`)
  - `EventType.QUEUE_UPDATED` (`object_id=queue_id`, `data=PlayerQueue`)
  - `EventType.QUEUE_ITEMS_UPDATED` (`object_id=queue_id`, `data=PlayerQueue`)
  - `EventType.QUEUE_TIME_UPDATED` (`object_id=queue_id`, `data=queue.elapsed_time`)
- **`PlayerQueue` fields (`music_assistant_models/player_queue.py`):**
  - `queue_id: str`, `state: PlaybackState`
  - `overlay_enabled: bool`, `overlay_source: ItemMapping | None`, `overlay_volume: int`
  - `current_item: QueueItem | None`, `next_item: QueueItem | None`
  - `elapsed_time: float`, `elapsed_time_last_updated: float`, `playback_speed: float`
  - `flow_mode: bool`
- **`QueueItem` fields (`music_assistant_models/queue_item.py`):**
  - `queue_id: str`, `queue_item_id: str`, `duration: float | None`
  - `streamdetails: StreamDetails | None` (contains provider-native `item_id` and `provider`)
  - `media_item: PlayableMediaItemType | None`, `media_type: MediaType`

---

## 7. Config Entries, Lifecycle & Runtime Dependencies

- **`ConfigEntry` (`music_assistant_models/config_entries.py`, `kw_only=True`):**
  - Key fields: `key: str`, `type: ConfigEntryType`, `default_value: ConfigValueType = None`, `required: bool = True`, `options: list[ConfigValueOption]`, `range: tuple[int, int] | None = None`, `step: float | None = None`, `format: str | None = None`, `description: str | None = None`, `depends_on: str | None = None`, `depends_on_value: ConfigValueType | None = None`, `category: str = "generic"`, `immediate_apply: bool = False`, `requires_reload: bool = False`, `advanced: bool = False`, `validate: Callable[[ConfigValueType], bool] | None = None`.
  - **Do not set `label` or `category_label` on `ConfigEntry`** — they are populated at runtime from `strings.json`.
  - `ConfigEntryType` includes `BOOLEAN`, `STRING`, `INTEGER`, `FLOAT`, `FOLDER` (server folder picker with text-field fallback), and `SELECT` is represented via `STRING`/`INTEGER` + `options=[ConfigValueOption(...)]`.
- **Lifecycle (`music_assistant/models/provider.py`):**
  - `handle_async_init()` runs **after** `get_config_entries()`.
  - `loaded_in_mass()` runs after the provider is registered (subscribe to events and register dynamic routes here).
  - `unload(is_removed: bool = False)` cleans up subscriptions, dynamic routes, and background tasks.
- **Runtime dependencies:**
  - `music-assistant` `2.12.0b3` declares `numpy==2.3.5` in core `dependencies`, so `beat_sfx/manifest.json` can keep `"requirements": []`.
  - Verify during Milestone 4 / CI that `mypy` and the community catalog check pass with zero extra packages.
