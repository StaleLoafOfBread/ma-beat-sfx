"""Musical key parsing and scale-degree frequency conversion."""

from __future__ import annotations

import re

from beat_sfx.const import (
    A4_HZ,
    DEFAULT_OCTAVE,
    MIDI_A4,
    MIDI_MAX,
    MIDI_MIN,
    SEMITONES_PER_OCTAVE,
)
from beat_sfx.models import MusicalKey

_PITCH_CLASSES: dict[str, int] = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}

_CANONICAL_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

# Camelot wheel mapping: (wheel_number, letter) -> (canonical_tonic, mode).
_CAMELOT_TO_KEY: dict[str, tuple[str, str]] = {
    "1A": ("G#", "minor"),
    "2A": ("D#", "minor"),
    "3A": ("A#", "minor"),
    "4A": ("F", "minor"),
    "5A": ("C", "minor"),
    "6A": ("G", "minor"),
    "7A": ("D", "minor"),
    "8A": ("A", "minor"),
    "9A": ("E", "minor"),
    "10A": ("B", "minor"),
    "11A": ("F#", "minor"),
    "12A": ("C#", "minor"),
    "1B": ("B", "major"),
    "2B": ("F#", "major"),
    "3B": ("C#", "major"),
    "4B": ("G#", "major"),
    "5B": ("D#", "major"),
    "6B": ("A#", "major"),
    "7B": ("F", "major"),
    "8B": ("C", "major"),
    "9B": ("G", "major"),
    "10B": ("D", "major"),
    "11B": ("A", "major"),
    "12B": ("E", "major"),
}

_MAJOR_DEGREE_OFFSETS: dict[str, int] = {
    "1": 0,
    "b2": 1,
    "2": 2,
    "#2": 3,
    "b3": 3,
    "3": 4,
    "4": 5,
    "#4": 6,
    "b5": 6,
    "5": 7,
    "#5": 8,
    "b6": 8,
    "6": 9,
    "b7": 10,
    "7": 11,
}

_MINOR_DEGREE_OFFSETS: dict[str, int] = {
    "1": 0,
    "b2": 1,
    "2": 2,
    "b3": 3,
    "3": 3,
    "4": 5,
    "#4": 6,
    "b5": 6,
    "5": 7,
    "b6": 8,
    "6": 8,
    "b7": 10,
    "7": 10,
    "#7": 11,
}

_KEY_PATTERN = re.compile(
    r"^\s*([A-Ga-g][#b]?)\s*(major|minor|maj|min|m)?\s*$",
    re.IGNORECASE,
)
_CAMELOT_PATTERN = re.compile(r"^\s*(1[0-2]|[1-9])([ABab])\s*$")
_DEGREE_PATTERN = re.compile(r"^\s*([#b]?[1-7])([+-]\d+)?\s*$")


def parse_musical_key(raw: str | None, mode: str | None = None) -> MusicalKey | None:
    """
    Parse a musical key string or (pitch class, mode) pair.

    Accepts standard names (e.g., ``"C major"``, ``"Am"``, ``"F# minor"``, ``"Bb"``)
    and Camelot wheel codes (e.g., ``"8A"``, ``"8B"``). Returns ``None`` when the
    input cannot be parsed so callers can safely mute key-synced layers.

    :param raw: Key text or pitch class name.
    :param mode: Optional explicit mode (``"major"`` or ``"minor"``) when ``raw`` holds
        only a pitch class, as returned by Music Assistant's ``AudioAnalysisData``.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    if camelot_match := _CAMELOT_PATTERN.fullmatch(text):
        code = f"{camelot_match.group(1)}{camelot_match.group(2).upper()}"
        tonic, camelot_mode = _CAMELOT_TO_KEY[code]
        return MusicalKey(
            pitch_class=_PITCH_CLASSES[tonic.upper()],
            tonic=tonic,
            mode=camelot_mode,
        )

    return _parse_standard_key(text, mode)


def _parse_standard_key(text: str, default_mode: str | None) -> MusicalKey | None:
    """Parse standard key notation such as ``'F# minor'`` or ``'Am'``."""
    match = _KEY_PATTERN.fullmatch(text)
    if not match:
        return None

    pitch_class = _PITCH_CLASSES.get(match.group(1).upper())
    raw_mode = (match.group(2) or default_mode or "major").strip().lower()
    normalized_mode = _normalize_mode(raw_mode)
    if pitch_class is None or normalized_mode is None:
        return None

    return MusicalKey(
        pitch_class=pitch_class,
        tonic=_CANONICAL_NAMES[pitch_class],
        mode=normalized_mode,
    )


def degree_to_midi(key: MusicalKey, degree: str, octave: int = DEFAULT_OCTAVE) -> int | None:
    """
    Convert a scale degree string within a musical key to a MIDI note number.

    Supports octave shifts such as ``"1+1"`` (one octave up) or ``"5-1"`` (one octave down).
    Returns ``None`` for unrecognized degrees.

    :param key: Parsed musical key.
    :param degree: Scale degree token (e.g., ``"1"``, ``"b3"``, ``"5"``, ``"1+1"``).
    :param octave: Base scientific pitch octave (C4 = MIDI 60).
    """
    match = _DEGREE_PATTERN.fullmatch(degree)
    if not match:
        return None

    degree_token = match.group(1)
    shift_text = match.group(2)
    octave_shift = int(shift_text) if shift_text else 0

    table = _MINOR_DEGREE_OFFSETS if key.mode == "minor" else _MAJOR_DEGREE_OFFSETS
    semitone_offset = table.get(degree_token)
    if semitone_offset is None:
        return None

    # MIDI note 60 is C4, so scientific octave 4 maps to base offset (4 + 1) * 12 = 60.
    midi_note = (
        (octave + octave_shift + 1) * SEMITONES_PER_OCTAVE + key.pitch_class + semitone_offset
    )
    if not (MIDI_MIN <= midi_note <= MIDI_MAX):
        return None
    return midi_note


def midi_to_hz(midi_note: int) -> float:
    """
    Convert a MIDI note number to frequency in Hertz using A4 = 440 Hz.

    :param midi_note: MIDI note number (0..127).
    """
    return float(A4_HZ * (2.0 ** ((midi_note - MIDI_A4) / SEMITONES_PER_OCTAVE)))


def degree_to_hz(
    key: MusicalKey | None, degree: str | None, octave: int = DEFAULT_OCTAVE
) -> float | None:
    """
    Resolve a musical key and scale degree directly to frequency in Hertz.

    Returns ``None`` when the key is missing, the degree is a rest (``None``), or the
    degree cannot be parsed.

    :param key: Parsed musical key, or ``None``.
    :param degree: Scale degree string, or ``None`` for a rest.
    :param octave: Base scientific pitch octave.
    """
    if key is None or degree is None:
        return None
    midi_note = degree_to_midi(key, degree, octave=octave)
    if midi_note is None:
        return None
    return midi_to_hz(midi_note)


def _normalize_mode(raw_mode: str) -> str | None:
    """Normalize a mode token to ``'major'`` or ``'minor'``, or ``None`` if invalid."""
    if raw_mode in ("major", "maj"):
        return "major"
    if raw_mode in ("minor", "min", "m"):
        return "minor"
    return None
