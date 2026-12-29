"""Integration tests of Beat SFX loaded inside a real Music Assistant server."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import (
    ContentType,
    MediaType,
    PlaybackState,
    ProviderTier,
    ProviderType,
    StreamType,
)
from music_assistant_models.errors import ResourceTemporarilyUnavailable
from music_assistant_models.media_items import AudioFormat, SoundEffect

from beat_sfx.const import SESSION_IDLE_GRACE_SEC
from beat_sfx.models import TrackTiming
from beat_sfx.packs import load_packs
from beat_sfx.scheduler import SchedulerConfig
from beat_sfx.stream import OverlayStreamSession
from music_assistant.mass import MusicAssistant
from music_assistant.models.music_provider import MusicProvider
from tests import DOMAIN

if TYPE_CHECKING:
    import pytest

EXPECTED_PACKS = {
    "sleigh_bells",
    "thunderstorm",
}


async def test_provider_loads(mass: MusicAssistant) -> None:
    """The server loads Beat SFX from this repository as a community provider."""
    assert mass.get_provider_manifest(DOMAIN).tier == ProviderTier.COMMUNITY


async def test_sound_effects_and_http_stream(mass: MusicAssistant) -> None:
    """Loaded provider lists all built-in packs and serves a live WAV HTTP overlay stream."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)

    effects = [item async for item in provider.get_sound_effects()]
    effect_ids = {item.item_id for item in effects}
    assert EXPECTED_PACKS.issubset(effect_ids)

    bells = await provider.get_sound_effect("sleigh_bells")
    assert isinstance(bells, SoundEffect)
    assert bells.item_id == "sleigh_bells"

    details = await provider.get_stream_details("sleigh_bells", MediaType.SOUND_EFFECT)
    assert details.stream_type == StreamType.HTTP
    assert isinstance(details.path, str)
    assert details.path.endswith("/beat_sfx/stream/sleigh_bells.wav")

    async with mass.http_session.get(details.path) as response:
        assert response.status == 200
        assert response.content_type == "audio/wav"
        data = await response.content.readexactly(44)
        assert data[:4] == b"RIFF"
        assert data[8:12] == b"WAVE"
        pcm_chunk = await response.content.readany()
        assert len(pcm_chunk) > 0

    await provider.unload()


async def test_warns_without_audio_analysis_provider(
    mass: MusicAssistant, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider logs a warning on startup when no Audio Analysis provider is loaded."""
    orig_get_providers = mass.get_providers

    def _no_analysis(provider_type: ProviderType | None = None, *args: Any, **kwargs: Any) -> Any:
        if provider_type == ProviderType.AUDIO_ANALYSIS:
            return []
        return orig_get_providers(provider_type, *args, **kwargs)

    monkeypatch.setattr(mass, "get_providers", _no_analysis)
    with caplog.at_level(logging.WARNING):
        step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    assert any("Audio Analysis provider" in rec.message for rec in caplog.records)
    await provider.unload()


async def test_analysis_retries_continue_and_preanalyze_caches_result(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active tracks keep polling slowly past max retries, and prefetch streams 1-at-a-time."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    beat_sfx_prov: Any = provider

    # 1. Verify retry_after at >= ANALYSIS_MAX_RETRIES still re-polls once expired.
    cache_key = "fake_prov:track_1"
    beat_sfx_prov._analysis_retry_after[cache_key] = (time.monotonic() - 1.0, 20)  # noqa: SLF001
    calls: list[str] = []

    async def _fake_get_analysis(item_id: str, prov: str, **_kwargs: Any) -> Any:
        calls.append(f"{prov}:{item_id}")
        return SimpleNamespace(beats=[0.5, 1.0])

    monkeypatch.setattr(mass.streams.audio_analysis, "get_audio_analysis", _fake_get_analysis)
    fake_item = SimpleNamespace(
        streamdetails=SimpleNamespace(
            item_id="track_1", provider="fake_prov", media_type=MediaType.TRACK
        ),
        media_item=None,
    )
    beat_sfx_prov._ensure_analysis_requested(fake_item)  # noqa: SLF001
    await asyncio.gather(*list(beat_sfx_prov._analysis_tasks))  # noqa: SLF001
    assert calls == [cache_key]
    assert cache_key not in beat_sfx_prov._analysis_retry_after  # noqa: SLF001

    # 2. Verify _preanalyze_track streams start -> process -> finalize and caches beats.
    events: list[str] = []

    class _FakeAAProvider:
        domain = "fake_aa"
        media_types = frozenset({MediaType.TRACK})

        async def start_analysis(self, **_kwargs: Any) -> bool:
            events.append("start")
            return True

        async def process_pcm_chunk(self, _session_id: str, _chunk: bytes) -> None:
            events.append("chunk")

        async def finalize(self, _session_id: str) -> None:
            events.append("finalize")

        async def cancel(self, _session_id: str) -> None:
            events.append("cancel")

    class _FakeMusicProvider(MusicProvider):
        async def get_stream_details(
            self, item_id: str, media_type: MediaType = MediaType.TRACK
        ) -> Any:
            return SimpleNamespace(
                item_id=item_id,
                provider="fake_music",
                media_type=media_type,
                uri=f"fake_music://track/{item_id}",
                audio_format=AudioFormat(
                    content_type=ContentType.PCM_S16LE, sample_rate=44100, channels=2
                ),
            )

    async def _fake_media_stream(*_args: Any, **_kwargs: Any) -> Any:
        yield b"\x00\x00" * 16

    monkeypatch.setattr(
        type(mass.streams.audio_analysis),
        "providers",
        property(lambda _self: [_FakeAAProvider()]),
    )
    fake_music = _FakeMusicProvider.__new__(_FakeMusicProvider)
    fake_music.available = True
    monkeypatch.setattr(
        mass,
        "get_provider",
        lambda prov_id, *_a, **_kw: fake_music if prov_id == "fake_music" else None,
    )
    monkeypatch.setattr(mass.streams.audio, "get_media_stream", _fake_media_stream)

    await beat_sfx_prov._preanalyze_track("track_2", "fake_music", "fake_music:track_2")  # noqa: SLF001
    assert events == ["start", "chunk", "finalize"]
    cached = beat_sfx_prov._analysis_cache["fake_music:track_2"]  # noqa: SLF001
    assert cached is not None
    assert cached.beats == [0.5, 1.0]

    await provider.unload()


async def test_prefetch_caps_streaming_and_backs_off_on_rate_limit(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Endless mode caps streaming providers at next track and pauses on rate limits."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    beat_sfx_prov: Any = provider

    items = [
        SimpleNamespace(
            streamdetails=SimpleNamespace(
                item_id=f"t{i}", provider="prov_x", media_type=MediaType.TRACK
            ),
            media_item=None,
        )
        for i in range(4)
    ]
    fake_queue = SimpleNamespace(
        queue_id="q1",
        state=PlaybackState.PLAYING,
        current_index=0,
        next_item=items[1],
        overlay_enabled=True,
        overlay_source=SimpleNamespace(provider=provider.instance_id, item_id="sleigh_bells"),
    )
    monkeypatch.setattr(provider.config, "get_value", lambda _k: "endless")
    monkeypatch.setattr(mass.player_queues, "get", lambda _qid: fake_queue)
    monkeypatch.setattr(mass.player_queues, "items", lambda _qid: items)

    async def _no_stored(*_a: Any, **_kw: Any) -> Any:
        return None

    monkeypatch.setattr(mass.streams.audio_analysis, "get_audio_analysis", _no_stored)

    preanalyzed: list[str] = []

    async def _record_preanalyze(item_id: str, _prov: str, _key: str) -> None:
        preanalyzed.append(item_id)

    monkeypatch.setattr(beat_sfx_prov, "_preanalyze_track", _record_preanalyze)

    class _StreamingProv(MusicProvider):
        @property
        def is_streaming_provider(self) -> bool:
            return True

    class _LocalProv(MusicProvider):
        @property
        def is_streaming_provider(self) -> bool:
            return False

    fake_stream_prov = _StreamingProv.__new__(_StreamingProv)
    fake_stream_prov.available = True
    monkeypatch.setattr(
        mass, "get_provider", lambda pid, *_a, **_kw: fake_stream_prov if pid == "prov_x" else None
    )
    await beat_sfx_prov._run_queue_prefetch("q1")  # noqa: SLF001
    assert preanalyzed == ["t1"]

    preanalyzed.clear()
    fake_local_prov = _LocalProv.__new__(_LocalProv)
    fake_local_prov.available = True
    monkeypatch.setattr(
        mass, "get_provider", lambda pid, *_a, **_kw: fake_local_prov if pid == "prov_x" else None
    )
    await beat_sfx_prov._run_queue_prefetch("q1")  # noqa: SLF001
    assert preanalyzed == ["t1", "t2", "t3"]

    # Rate-limit error aborts loop immediately and records cooldown.
    attempts: list[str] = []

    async def _rate_limited(item_id: str, _prov: str, _key: str) -> None:
        attempts.append(item_id)
        raise ResourceTemporarilyUnavailable("429 too many requests")

    monkeypatch.setattr(beat_sfx_prov, "_preanalyze_track", _rate_limited)
    await beat_sfx_prov._run_queue_prefetch("q1")  # noqa: SLF001
    assert attempts == ["t1"]
    assert beat_sfx_prov._prefetch_rate_limited_until["prov_x"] > time.monotonic()  # noqa: SLF001

    await provider.unload()


async def test_idle_startup_grace_preserves_new_session(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh sessions survive a brief IDLE startup transition, then close normally."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    beat_sfx_prov: Any = provider

    pack = load_packs()["sleigh_bells"]
    fake_queue = SimpleNamespace(
        queue_id="q1",
        display_name="Test Queue",
        state=PlaybackState.IDLE,
        overlay_enabled=True,
        overlay_source=SimpleNamespace(provider=provider.instance_id, item_id="sleigh_bells"),
    )
    monkeypatch.setattr(mass.player_queues, "all", lambda: [fake_queue])

    def _new_session() -> OverlayStreamSession:
        return OverlayStreamSession(
            pack=pack,
            config_provider=SchedulerConfig,
            timing_provider=lambda: TrackTiming(track_key="", is_playing=False),
            pace_realtime=False,
        )

    # 1. Fresh session stays open while the queue is briefly IDLE during startup.
    session = _new_session()
    beat_sfx_prov._active_sessions.add(session)  # noqa: SLF001
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    assert session in beat_sfx_prov._active_sessions  # noqa: SLF001
    initially_closed = session._closed  # noqa: SLF001
    assert not initially_closed

    # 2. Once PLAYING is observed, the session is marked active and remains open.
    fake_queue.state = PlaybackState.PLAYING
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    assert session.has_been_active
    assert session in beat_sfx_prov._active_sessions  # noqa: SLF001

    # 3. Returning to IDLE after PLAYING closes the session immediately.
    fake_queue.state = PlaybackState.IDLE
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    await asyncio.sleep(0)
    assert session not in beat_sfx_prov._active_sessions  # noqa: SLF001
    assert session._closed  # noqa: SLF001

    # 4. Disabling the overlay closes even a fresh session immediately.
    session2 = _new_session()
    beat_sfx_prov._active_sessions.add(session2)  # noqa: SLF001
    fake_queue.overlay_enabled = False
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    await asyncio.sleep(0)
    assert session2 not in beat_sfx_prov._active_sessions  # noqa: SLF001
    assert session2._closed  # noqa: SLF001

    # 5. A fresh session whose grace period expired while IDLE is closed.
    fake_queue.overlay_enabled = True
    session3 = _new_session()
    session3._created_at -= SESSION_IDLE_GRACE_SEC + 1.0  # noqa: SLF001
    beat_sfx_prov._active_sessions.add(session3)  # noqa: SLF001
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    await asyncio.sleep(0)
    assert session3 not in beat_sfx_prov._active_sessions  # noqa: SLF001
    assert session3._closed  # noqa: SLF001

    await provider.unload()
