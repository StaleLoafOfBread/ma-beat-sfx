"""Unit tests for musical key parsing and scale-degree frequency mapping."""

from __future__ import annotations

import pytest

from beat_sfx.music_theory import degree_to_hz, degree_to_midi, midi_to_hz, parse_musical_key


@pytest.mark.parametrize(
    ("raw", "mode", "expected_tonic", "expected_mode", "expected_pc"),
    [
        ("C major", None, "C", "major", 0),
        ("Am", None, "A", "minor", 9),
        ("F# minor", None, "F#", "minor", 6),
        ("Bb", None, "A#", "major", 10),
        ("Db maj", None, "C#", "major", 1),
        ("G", "minor", "G", "minor", 7),
        ("8A", None, "A", "minor", 9),
        ("8B", None, "C", "major", 0),
        ("11A", None, "F#", "minor", 6),
    ],
)
def test_parse_valid_keys(
    raw: str,
    mode: str | None,
    expected_tonic: str,
    expected_mode: str,
    expected_pc: int,
) -> None:
    """Common key strings, explicit modes, and Camelot codes parse cleanly."""
    parsed = parse_musical_key(raw, mode=mode)
    assert parsed is not None
    assert parsed.tonic == expected_tonic
    assert parsed.mode == expected_mode
    assert parsed.pitch_class == expected_pc


@pytest.mark.parametrize("raw", [None, "", "   ", "H major", "13A", "0B", "unknown", "C lydian"])
def test_parse_invalid_keys_returns_none(raw: str | None) -> None:
    """Unrecognized or malformed keys return None so callers can mute safely."""
    assert parse_musical_key(raw) is None


def test_midi_to_hz_a4() -> None:
    """MIDI note 69 maps to concert A4 = 440.0 Hz."""
    assert midi_to_hz(69) == pytest.approx(440.0)
    assert midi_to_hz(60) == pytest.approx(261.625565, rel=1e-5)


def test_degree_to_hz_major_and_minor() -> None:
    """Scale degrees resolve accurately across major, minor, and octave shifts."""
    c_major = parse_musical_key("C major")
    assert c_major is not None
    assert degree_to_midi(c_major, "1", octave=4) == 60
    assert degree_to_hz(c_major, "1", octave=4) == pytest.approx(261.625565, rel=1e-5)
    assert degree_to_hz(c_major, "5", octave=4) == pytest.approx(391.995436, rel=1e-5)
    assert degree_to_hz(c_major, "1+1", octave=4) == pytest.approx(523.251131, rel=1e-5)
    assert degree_to_hz(c_major, "5-1", octave=4) == pytest.approx(195.997718, rel=1e-5)

    fs_minor = parse_musical_key("F# minor")
    assert fs_minor is not None
    # F#4 = MIDI 66, minor third b3 = A4 = MIDI 69 (440 Hz), fifth = C#5 = MIDI 73.
    assert degree_to_midi(fs_minor, "b3", octave=4) == 69
    assert degree_to_hz(fs_minor, "b3", octave=4) == pytest.approx(440.0, rel=1e-5)
    assert degree_to_midi(fs_minor, "5", octave=4) == 73


def test_degree_to_hz_rest_or_missing_key() -> None:
    """Rest notes and missing keys return None."""
    c_major = parse_musical_key("C major")
    assert degree_to_hz(None, "1") is None
    assert degree_to_hz(c_major, None) is None
    assert degree_to_hz(c_major, "9") is None
