"""Integration tests of Beat SFX loaded inside a real Music Assistant server."""

from __future__ import annotations

from music_assistant_models.enums import MediaType, ProviderTier, StreamType
from music_assistant_models.media_items import SoundEffect

from music_assistant.mass import MusicAssistant
from music_assistant.models.music_provider import MusicProvider
from tests import DOMAIN

EXPECTED_PACKS = {
    "sleigh_bells",
    "festive_chimes",
    "more_cowbell",
    "stadium_claps",
    "lofi_shaker",
    "metronome",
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
    assert details.path.startswith(mass.streams.base_url)

    async with mass.http_session.get(details.path) as response:
        assert response.status == 200
        assert response.content_type == "audio/wav"
        data = await response.content.readexactly(44)
        assert data[:4] == b"RIFF"
        assert data[8:12] == b"WAVE"
        pcm_chunk = await response.content.readany()
        assert len(pcm_chunk) > 0

    await provider.unload()
