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
    ProviderTier,
    ProviderType,
    StreamType,
)
from music_assistant_models.media_items import AudioFormat, SoundEffect

from beat_sfx import BeatSfxProvider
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
    assert isinstance(provider, BeatSfxProvider)
    # 1. Verify retry_after at >= ANALYSIS_MAX_RETRIES still re-polls once expired.
    cache_key = "fake_prov:track_1"
    provider._analysis_retry_after[cache_key] = (time.monotonic() - 1.0, 20)  # noqa: SLF001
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
    provider._ensure_analysis_requested(fake_item)  # type: ignore[arg-type]  # noqa: SLF001
    await asyncio.gather(*list(provider._analysis_tasks))  # noqa: SLF001
    assert calls == [cache_key]
    assert cache_key not in provider._analysis_retry_after  # noqa: SLF001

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

    await provider._preanalyze_track("track_2", "fake_music", "fake_music:track_2")  # noqa: SLF001
    assert events == ["start", "chunk", "finalize"]
    cached = provider._analysis_cache["fake_music:track_2"]  # noqa: SLF001
    assert cached is not None
    assert cached.beats == [0.5, 1.0]

    await provider.unload()
