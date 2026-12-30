"""Integration tests of Beat SFX loaded inside a real Music Assistant server."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace
from typing import Any

import pytest
from music_assistant_models.enums import (
    ContentType,
    MediaType,
    PlaybackState,
    ProviderTier,
    ProviderType,
    StreamType,
)
from music_assistant_models.media_items import SoundEffect

import beat_sfx as beat_sfx_mod
from beat_sfx.const import (
    DEFAULT_BIT_DEPTH,
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    SESSION_IDLE_GRACE_SEC,
)
from beat_sfx.models import TrackTiming
from beat_sfx.packs import load_packs
from beat_sfx.scheduler import SchedulerConfig
from beat_sfx.stream import OverlayStreamSession
from music_assistant.helpers import ffmpeg as ffmpeg_helper
from music_assistant.mass import MusicAssistant
from music_assistant.models.music_provider import MusicProvider
from tests import DOMAIN

EXPECTED_PACKS = {
    "sleigh_bells",
    "thunderstorm",
}


async def test_provider_loads(mass: MusicAssistant) -> None:
    """The server loads Beat SFX from this repository as a community provider."""
    assert mass.get_provider_manifest(DOMAIN).tier == ProviderTier.COMMUNITY


async def test_sound_effects_and_http_stream(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loaded provider lists all built-in packs and serves a live WAV HTTP overlay stream."""
    monkeypatch.delattr(ffmpeg_helper, "LiveOverlay", raising=False)
    monkeypatch.setattr(mass, "version", "2.11.3")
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


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.11.3", False),
        ("2.12.0b3", False),
        ("2.12.0.dev2026122903", False),
        ("2.12.0a1", False),
        ("2.12.0b4", True),
        ("2.12.0rc1", True),
        ("2.12.0", True),
        ("2.12.1", True),
        ("2.13.0", True),
        ("3.0.0", True),
        ("0.0.0", False),
    ],
)
def test_version_supports_live_overlay(version: str, *, expected: bool) -> None:
    """Version check enables live CUSTOM overlays from Music Assistant 2.12.0b4 onward."""
    assert beat_sfx_mod._version_supports_live_overlay(version) is expected  # noqa: SLF001


def _make_live_overlay_queue(
    queue_id: str,
    display_name: str,
    provider_id: str,
    track_id: str,
    now: float,
) -> SimpleNamespace:
    """Build a mock playing queue configured with the ``sleigh_bells`` overlay."""
    item = SimpleNamespace(
        queue_item_id=f"qi_{queue_id}",
        duration=120.0,
        streamdetails=SimpleNamespace(
            item_id=track_id, provider="fake_prov", media_type=MediaType.TRACK
        ),
        media_item=None,
    )
    return SimpleNamespace(
        queue_id=queue_id,
        display_name=display_name,
        state=PlaybackState.PLAYING,
        flow_mode=True,
        overlay_enabled=True,
        overlay_source=SimpleNamespace(provider=provider_id, item_id="sleigh_bells"),
        current_item=item,
        elapsed_time=0.0,
        elapsed_time_last_updated=now,
        playback_speed=1.0,
    )


async def test_sound_effects_and_live_custom_stream(
    mass: MusicAssistant,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live CUSTOM overlays isolate queues by queue_id and preserve leading silence."""
    monkeypatch.setattr(ffmpeg_helper, "LiveOverlay", object, raising=False)
    monkeypatch.setattr(mass, "version", "2.12.0b4")
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    beat_sfx_prov: Any = provider

    details_a = await provider.get_stream_details("sleigh_bells", MediaType.SOUND_EFFECT)
    details_b = await provider.get_stream_details("sleigh_bells", MediaType.SOUND_EFFECT)
    assert details_a is not details_b
    for details in (details_a, details_b):
        assert details.stream_type == StreamType.CUSTOM
        assert details.audio_format.content_type == ContentType.PCM_S16LE
        assert (
            details.audio_format.sample_rate,
            details.audio_format.bit_depth,
            details.audio_format.channels,
        ) == (DEFAULT_SAMPLE_RATE, DEFAULT_BIT_DEPTH, DEFAULT_CHANNELS)
        assert not details.allow_seek
        assert not details.can_seek

    # Legacy HTTP WAV route must not be registered when using live CUSTOM overlays.
    async with mass.http_session.get(
        f"{mass.streams.base_url}/beat_sfx/stream/sleigh_bells.wav"
    ) as response:
        assert response.status == 404

    now = time.time()
    queue_a = _make_live_overlay_queue("room_a", "Room A", provider.instance_id, "track_a", now)
    queue_b = _make_live_overlay_queue("room_b", "Room B", provider.instance_id, "track_b", now)
    queues = {"room_a": queue_a, "room_b": queue_b}
    monkeypatch.setattr(mass.player_queues, "get", queues.get)
    monkeypatch.setattr(mass.player_queues, "all", lambda: list(queues.values()))
    beat_sfx_prov._analysis_cache["fake_prov:track_a"] = SimpleNamespace(  # noqa: SLF001
        bpm=120.0,
        beats=[0.0, 0.5, 1.0, 1.5],
        downbeats=[0.0],
        beats_per_bar=4,
        key=None,
        mode=None,
        duration=120.0,
        loudness_integrated=None,
        rms_energy=None,
        vocal_activity=None,
        band_rms_low=None,
        band_rms_high=None,
        spectral_centroid=None,
    )

    details_a.queue_id = "room_a"
    details_b.queue_id = "room_b"
    gen_a = provider.get_audio_stream(details_a)
    gen_b = provider.get_audio_stream(details_b)

    with caplog.at_level(logging.WARNING):
        chunk_b_first = await anext(gen_b)
        chunk_a_chunks = [await anext(gen_a) for _ in range(8)]
        chunk_b_second = await anext(gen_b)

    # Room B has no beat analysis, so leading silence must stay exact zeros without header or gate.
    assert not chunk_b_first.startswith(b"RIFF")
    assert chunk_b_first == bytes(len(chunk_b_first))
    assert chunk_b_second == bytes(len(chunk_b_second))
    # Room A uses the same pack and must still produce non-zero beat-synced audio.
    assert any(any(chunk) for chunk in chunk_a_chunks)
    assert not any("distinct packs" in rec.message for rec in caplog.records)

    sessions = list(beat_sfx_prov._active_sessions)  # noqa: SLF001
    assert len(sessions) == 2
    assert {s.queue_id for s in sessions} == {"room_a", "room_b"}

    # Queue-event orphan cleanup must leave live CUSTOM sessions under MA's lifecycle control.
    queue_a.state = PlaybackState.IDLE
    beat_sfx_prov._close_orphaned_sessions()  # noqa: SLF001
    await asyncio.sleep(0)
    assert len(beat_sfx_prov._active_sessions) == 2  # noqa: SLF001

    await gen_a.aclose()
    await gen_b.aclose()
    assert not beat_sfx_prov._active_sessions  # noqa: SLF001
    assert all(s._closed for s in sessions)  # noqa: SLF001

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


async def test_analysis_retries_continue_past_max_retries(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active tracks keep polling slowly past max retries."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    provider = mass.get_provider(step.result["instance_id"])
    assert isinstance(provider, MusicProvider)
    beat_sfx_prov: Any = provider

    # Verify retry_after at >= ANALYSIS_MAX_RETRIES still re-polls once expired.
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
