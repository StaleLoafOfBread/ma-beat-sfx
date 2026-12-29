"""Data models for Beat SFX synthesis, sound packs, and track timing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class MusicalKey:
    """Normalized representation of a song's musical key."""

    # Pitch class index where C = 0, C# = 1, ..., B = 11.
    pitch_class: int
    # Canonical sharp-normalized pitch class name (e.g., "C", "F#", "A#").
    tonic: str
    # Either "major" or "minor".
    mode: str


@dataclass(frozen=True)
class RenderBuffer:
    """Rendered floating-point audio buffer with rhythmic anchor metadata."""

    # Mono 1D (N,) or stereo 2D (N, 2) float32 audio samples.
    samples: NDArray[np.float32]
    sample_rate: int
    # Offset in samples from buffer start to the perceptual beat peak.
    anchor_offset_samples: int = 0


@dataclass(frozen=True)
class BpmBounds:
    """Preferred tempo range used to fold track BPM by powers of two."""

    min_bpm: float
    max_bpm: float


@dataclass(frozen=True)
class LayerDef:
    """Definition of one synth or sample layer inside a sound pack."""

    layer_type: str
    subdivision: int
    pattern: tuple[float, ...]
    pan: float = 0.0
    gain: float = 1.0
    engine: str | None = None
    key_sync: bool = False
    notes: tuple[str | None, ...] = ()
    octave: int = 4
    params: dict[str, Any] = field(default_factory=dict)
    accent_samples: tuple[Path, ...] = ()
    normal_samples: tuple[Path, ...] = ()
    trigger: str = "always"
    cooldown_bars: int = 0


@dataclass(frozen=True)
class PackDefinition:
    """Validated sound pack loaded from built-in or custom JSON definitions."""

    pack_id: str
    name: str
    description: str
    bpm_bounds: BpmBounds
    humanize_ms: float
    layers: tuple[LayerDef, ...]
    source_dir: Path
    is_custom: bool = False


@dataclass(frozen=True)
class TrackDynamics:
    """Time-aligned analysis curves used for dynamics, ducking, density, and tone matching."""

    duration_sec: float | None = None
    loudness_lufs: float | None = None
    rms_energy: tuple[float, ...] = ()
    vocal_activity: tuple[float, ...] = ()
    band_rms_low: tuple[float, ...] = ()
    band_rms_high: tuple[float, ...] = ()
    spectral_centroid: tuple[float, ...] = ()


@dataclass(frozen=True)
class TrackTiming:
    """Timing and tonal snapshot for the currently playing track."""

    track_key: str
    bpm: float | None = None
    beats: tuple[float, ...] = ()
    downbeats: tuple[float, ...] = ()
    beats_per_bar: int | None = None
    musical_key: MusicalKey | None = None
    elapsed_sec: float = 0.0
    is_playing: bool = False
    playback_speed: float = 1.0
    dynamics: TrackDynamics | None = None
