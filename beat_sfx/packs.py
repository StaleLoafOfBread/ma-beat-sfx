"""Sound pack loading, schema validation, and pure-stdlib WAV decoding."""

from __future__ import annotations

import json
import logging
import math
import struct
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from .const import (
    CUSTOM_PACK_ID_PREFIX,
    DEFAULT_OCTAVE,
    ENGINE_DRUM_808,
    ENGINE_FM_BELL,
    ENGINE_FORMANT_REED,
    ENGINE_NOISE_BED,
    ENGINE_OSC_ADSR,
    INT24_SIGN_BIT,
    INT24_WRAP,
    LAYER_TYPE_SAMPLE,
    LAYER_TYPE_SYNTH,
    MAX_BPM_BOUND,
    MAX_COOLDOWN_BARS,
    MAX_GAIN,
    MAX_HUMANIZE_MS,
    MAX_PAN,
    MAX_SUBDIVISION,
    MIN_BPM_BOUND,
    MIN_GAIN,
    MIN_HUMANIZE_MS,
    MIN_PAN,
    MIN_SUBDIVISION,
    MS_PER_SECOND,
    NORMALIZATION_CEILING,
    PACK_SCHEMA_VERSION,
    PCM_16_SCALE,
    PCM_24_SCALE,
    PCM_32_SCALE,
    SAMPLE_AUTO_ANCHOR_RMS_MS,
    SAMPLE_AUTO_ANCHOR_WINDOW_MS,
    TRIGGER_ALWAYS,
    VALID_LAYER_TYPES,
    VALID_SYNTH_ENGINES,
    VALID_TRIGGERS,
    WAV_EXTENSIBLE_FORMAT_TAG,
    WAV_FLOAT_FORMAT_TAG,
    WAV_PCM_FORMAT_TAG,
)
from .models import BpmBounds, LayerDef, PackDefinition, RenderBuffer

LOGGER = logging.getLogger(__name__)
BUILTIN_PACKS_DIR = Path(__file__).parent / "packs"

_SYNTH_ENUM_PARAMS: dict[str, tuple[str, str, frozenset[str]]] = {
    ENGINE_DRUM_808: ("mode", "clap", frozenset({"kick", "clap", "snare", "shaker", "hat"})),
    ENGINE_OSC_ADSR: (
        "waveform",
        "sine",
        frozenset({"sine", "triangle", "square", "saw", "theremin"}),
    ),
    ENGINE_FM_BELL: ("preset", "", frozenset({"", "cowbell", "woodblock"})),
    ENGINE_NOISE_BED: ("color", "pink", frozenset({"pink", "brown"})),
}
_NUMERIC_SYNTH_PARAMS: frozenset[str] = frozenset(
    {
        "duration_ms",
        "decay_ms",
        "freq_hz",
        "freq_low_hz",
        "freq_high_hz",
        "attack_ms",
        "hold_ms",
        "release_ms",
        "sustain",
        "ratio",
        "mod_index",
        "mod_decay_ms",
        "crack_ms",
        "low_hz",
        "high_hz",
        "shake_ms",
        "pre_shake_ms",
        "tail_ms",
        "brightness",
        "crackle",
        "vibrato_hz",
        "vibrato_depth",
        "bpm",
        "start_hz",
        "end_hz",
        "pitch_decay_ms",
        "anchor_frac",
        "sharpness",
        "asymmetry",
        "jitter",
        "jitter_hz",
        "flutter_hz",
        "flutter",
        "air_noise",
        "air_low_hz",
        "air_high_hz",
        "splutter",
        "reverb",
        "drive",
    }
)


def load_packs(custom_packs_dir: str | Path | None = None) -> dict[str, PackDefinition]:
    """
    Load all built-in sound packs and optional custom packs from a read-only folder.

    Malformed custom packs are logged and skipped without interrupting startup. If a
    custom pack ID collides with a built-in pack ID, it is namespaced with ``custom_``.

    :param custom_packs_dir: Optional directory containing custom JSON packs (and WAV assets).
    """
    packs: dict[str, PackDefinition] = {}
    if BUILTIN_PACKS_DIR.is_dir():
        for json_path in sorted(BUILTIN_PACKS_DIR.glob("*.json")):
            pack = load_pack_file(json_path, is_custom=False)
            packs[pack.pack_id] = pack

    if not custom_packs_dir:
        return packs

    custom_dir = Path(custom_packs_dir)
    if not custom_dir.is_dir():
        LOGGER.warning("Custom packs directory does not exist: %s", custom_dir)
        return packs

    loaded_custom = 0
    for json_path in sorted(custom_dir.rglob("*.json")):
        try:
            pack = load_pack_file(json_path, is_custom=True)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as err:
            LOGGER.warning("Skipping invalid custom pack %s: %s", json_path, err)
            continue

        if pack.pack_id in packs:
            base_id = f"{CUSTOM_PACK_ID_PREFIX}{pack.pack_id}"
            namespaced_id = base_id
            suffix = 2
            while namespaced_id in packs:
                namespaced_id = f"{base_id}_{suffix}"
                suffix += 1
            LOGGER.info(
                "Custom pack ID %r collides with existing pack; registering as %r",
                pack.pack_id,
                namespaced_id,
            )
            pack = PackDefinition(
                pack_id=namespaced_id,
                name=pack.name,
                description=pack.description,
                bpm_bounds=pack.bpm_bounds,
                humanize_ms=pack.humanize_ms,
                layers=pack.layers,
                source_dir=pack.source_dir,
                is_custom=True,
            )
        packs[pack.pack_id] = pack
        loaded_custom += 1

    if loaded_custom == 0:
        LOGGER.warning("Custom packs directory %s contains no valid .json sound packs", custom_dir)

    return packs


def load_pack_file(path: Path, *, is_custom: bool = False) -> PackDefinition:
    """
    Read and validate a single JSON sound pack definition.

    :param path: Path to the JSON pack file.
    :param is_custom: Whether the pack originates from the user's custom folder.
    :raises ValueError: If the schema version, fields, bounds, or sample paths are invalid.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Pack definition must be a JSON object")

    schema_version = raw.get("schema_version")
    if schema_version != PACK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {schema_version!r} (expected {PACK_SCHEMA_VERSION})"
        )

    pack_id = _require_non_empty_str(raw, "id")
    name = _require_non_empty_str(raw, "name")
    description = str(raw.get("description", ""))
    bpm_bounds = _parse_bpm_bounds(raw.get("bpm_bounds"))
    humanize_ms = _parse_bounded_float(
        raw.get("humanize_ms", 0.0), "humanize_ms", MIN_HUMANIZE_MS, MAX_HUMANIZE_MS
    )

    raw_layers = raw.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValueError("Pack must define at least one layer")

    pack_dir = path.parent.resolve()
    layers = tuple(_parse_layer(layer_obj, pack_dir) for layer_obj in raw_layers)
    return PackDefinition(
        pack_id=pack_id,
        name=name,
        description=description,
        bpm_bounds=bpm_bounds,
        humanize_ms=humanize_ms,
        layers=layers,
        source_dir=pack_dir,
        is_custom=is_custom,
    )


def _detect_sample_anchor(samples: NDArray[np.float32], sample_rate: int) -> int:
    """Locate the perceptual onset (50% of peak RMS in the opening window) in samples."""
    if samples.size == 0 or sample_rate <= 0:
        return 0
    mono = np.mean(samples, axis=1) if samples.ndim > 1 else samples
    window_len = min(
        mono.size,
        max(1, round(SAMPLE_AUTO_ANCHOR_WINDOW_MS * sample_rate / MS_PER_SECOND)),
    )
    rms_len = min(
        window_len,
        max(1, round(SAMPLE_AUTO_ANCHOR_RMS_MS * sample_rate / MS_PER_SECOND)),
    )
    opening = mono[:window_len].astype(np.float64)
    sq = opening * opening
    kernel = np.ones(rms_len, dtype=np.float64) / float(rms_len)
    rms = np.sqrt(np.convolve(sq, kernel, mode="same"))
    peak_idx = int(np.argmax(rms))
    peak_val = float(rms[peak_idx])
    if peak_val <= 1e-6:
        return 0
    threshold = 0.5 * peak_val
    anchor = peak_idx
    while anchor > 0 and float(rms[anchor - 1]) >= threshold:
        anchor -= 1
    return anchor


def load_wav_sample(
    path: Path, target_sample_rate: int, *, anchor_ms: float | None = None
) -> RenderBuffer:
    """
    Decode, resample, peak-normalize, and auto-anchor a WAV file.

    Uses only Python's standard library and NumPy (no ``scipy`` or ``soundfile`` dependency).

    :param path: Path to the WAV file on disk.
    :param target_sample_rate: Engine sample rate in Hz.
    :param anchor_ms: Optional explicit beat anchor offset in milliseconds.
    :raises ValueError: If the WAV encoding or format is unsupported.
    """
    raw_bytes = path.read_bytes()
    samples, src_rate = _decode_wav_bytes(raw_bytes)
    resampled = _resample_audio(samples, src_rate, target_sample_rate)
    peak = float(np.max(np.abs(resampled))) if resampled.size else 0.0
    if peak > 1e-4:
        resampled = np.asarray(resampled * (NORMALIZATION_CEILING / peak), dtype=np.float32)
    if anchor_ms is not None:
        anchor_offset = (
            max(
                0,
                min(resampled.shape[0] - 1, round(anchor_ms * target_sample_rate / MS_PER_SECOND)),
            )
            if resampled.shape[0] > 0
            else 0
        )
    else:
        anchor_offset = _detect_sample_anchor(resampled, target_sample_rate)
    return RenderBuffer(
        samples=resampled,
        sample_rate=target_sample_rate,
        anchor_offset_samples=anchor_offset,
    )


def _require_non_empty_str(obj: dict[str, Any], key: str) -> str:
    """Return a validated non-empty string field."""
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field {key!r} must be a non-empty string")
    return val.strip()


def _parse_bounded_float(value: Any, name: str, low: float, high: float) -> float:
    """Parse a finite numeric field within ``[low, high]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Field {name!r} must be a number")
    num = float(value)
    if not (low <= num <= high):
        raise ValueError(f"Field {name!r}={num} outside [{low}, {high}]")
    return num


def _parse_bpm_bounds(raw: Any) -> BpmBounds:
    """Validate and parse the ``bpm_bounds`` object."""
    if not isinstance(raw, dict):
        raise TypeError("Field 'bpm_bounds' must be an object with 'min' and 'max'")
    min_bpm = _parse_bounded_float(raw.get("min"), "bpm_bounds.min", MIN_BPM_BOUND, MAX_BPM_BOUND)
    max_bpm = _parse_bounded_float(raw.get("max"), "bpm_bounds.max", MIN_BPM_BOUND, MAX_BPM_BOUND)
    if min_bpm >= max_bpm:
        raise ValueError(f"bpm_bounds.min ({min_bpm}) must be less than max ({max_bpm})")
    return BpmBounds(min_bpm=min_bpm, max_bpm=max_bpm)


def _parse_layer(raw: Any, pack_dir: Path) -> LayerDef:
    """Validate and construct a :class:`LayerDef` from parsed JSON."""
    if not isinstance(raw, dict):
        raise TypeError("Each layer must be a JSON object")

    layer_type = raw.get("type")
    if layer_type not in VALID_LAYER_TYPES:
        raise ValueError(f"Invalid layer type {layer_type!r}")

    subdivision = _parse_subdivision(raw.get("subdivision", 1))
    pattern = _parse_pattern(raw.get("pattern"))
    if not any(step > 0.0 for step in pattern) and raw.get("engine") != ENGINE_NOISE_BED:
        LOGGER.warning("Layer in %s has an all-zero pattern and will remain silent", pack_dir)
    pan = _parse_bounded_float(raw.get("pan", 0.0), "pan", MIN_PAN, MAX_PAN)
    gain = _parse_bounded_float(raw.get("gain", 1.0), "gain", MIN_GAIN, MAX_GAIN)
    key_sync = bool(raw.get("key_sync", False))
    notes = _parse_notes(raw.get("notes", []))
    octave = _parse_octave(raw.get("octave", DEFAULT_OCTAVE))
    trigger = _parse_trigger(raw.get("trigger", TRIGGER_ALWAYS))
    cooldown_bars = _parse_cooldown_bars(raw.get("cooldown_bars", 0))

    if layer_type == LAYER_TYPE_SYNTH:
        return _parse_synth_layer(
            raw, (subdivision, pattern, pan, gain, key_sync, notes, octave, trigger, cooldown_bars)
        )

    accent_paths, normal_paths = _parse_sample_paths(raw, pack_dir)
    raw_params = raw.get("params")
    params = dict(raw_params) if isinstance(raw_params, dict) else {}
    return LayerDef(
        layer_type=LAYER_TYPE_SAMPLE,
        subdivision=subdivision,
        pattern=pattern,
        pan=pan,
        gain=gain,
        params=params,
        accent_samples=accent_paths,
        normal_samples=normal_paths,
        trigger=trigger,
        cooldown_bars=cooldown_bars,
    )


def _parse_subdivision(subdivision: Any) -> int:
    """Validate layer subdivision count."""
    if isinstance(subdivision, bool) or not isinstance(subdivision, int):
        raise TypeError("Layer 'subdivision' must be an integer")
    if not (MIN_SUBDIVISION <= subdivision <= MAX_SUBDIVISION):
        raise ValueError(
            f"Layer 'subdivision'={subdivision} outside [{MIN_SUBDIVISION}, {MAX_SUBDIVISION}]"
        )
    return subdivision


def _parse_pattern(raw_pattern: Any) -> tuple[float, ...]:
    """Validate layer velocity/accent pattern steps."""
    if not isinstance(raw_pattern, list) or not raw_pattern:
        raise ValueError("Layer 'pattern' must be a non-empty list")
    return tuple(_parse_bounded_float(step, "pattern[]", 0.0, 1.0) for step in raw_pattern)


def _parse_notes(raw_notes: Any) -> tuple[str | None, ...]:
    """Validate optional scale-degree notes list."""
    if not isinstance(raw_notes, list) or any(
        note is not None and not isinstance(note, str) for note in raw_notes
    ):
        raise ValueError("Layer 'notes' must be a list of strings or nulls")
    return tuple(raw_notes)


def _parse_octave(octave: Any) -> int:
    """Validate base octave for key-synced synth layers."""
    if isinstance(octave, bool) or not isinstance(octave, int) or not (1 <= octave <= 7):
        raise ValueError("Layer 'octave' must be an integer between 1 and 7")
    return octave


def _parse_trigger(trigger: Any) -> str:
    """Validate optional layer trigger mode."""
    if not isinstance(trigger, str) or trigger not in VALID_TRIGGERS:
        raise ValueError(f"Invalid layer trigger {trigger!r}")
    return trigger


def _parse_cooldown_bars(cooldown_bars: Any) -> int:
    """Validate optional minimum bar cooldown between triggered hits."""
    if (
        isinstance(cooldown_bars, bool)
        or not isinstance(cooldown_bars, int)
        or not (0 <= cooldown_bars <= MAX_COOLDOWN_BARS)
    ):
        raise ValueError(
            f"Layer 'cooldown_bars'={cooldown_bars!r} outside [0, {MAX_COOLDOWN_BARS}]"
        )
    return cooldown_bars


def _validate_finite_number(value: Any, label: str) -> float:
    """Validate that ``value`` is a finite int or float (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Synth param {label} must be a finite number, got {value!r}")
    return float(value)


def _validate_breakpoint_list(value: Any, name: str) -> None:
    """Validate a list of ``[time_frac, val]`` pairs with times in ``[0.0, 1.0]``."""
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"Synth param {name!r} must be a list of at least two [t, value] pairs")
    prev_t = -1.0
    for idx, pair in enumerate(value):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"Synth param {name}[{idx}] must be a [t, value] pair")
        t_val = _validate_finite_number(pair[0], f"{name}[{idx}][0]")
        _validate_finite_number(pair[1], f"{name}[{idx}][1]")
        if not (0.0 <= t_val <= 1.0):
            raise ValueError(f"Synth param {name}[{idx}][0]={t_val} outside [0.0, 1.0]")
        if t_val < prev_t:
            raise ValueError(f"Synth param {name!r} times must be non-decreasing")
        prev_t = t_val


def _validate_formant_list(value: Any) -> None:
    """Validate a list of ``[freq_hz, bandwidth_hz, gain]`` formant triples."""
    if not isinstance(value, list) or not value:
        raise ValueError("Synth param 'formants' must be a non-empty list of [hz, bw, gain] items")
    for idx, item in enumerate(value):
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError(f"Synth param formants[{idx}] must be [freq_hz, bw_hz, gain]")
        freq_hz = _validate_finite_number(item[0], f"formants[{idx}][0]")
        bw_hz = _validate_finite_number(item[1], f"formants[{idx}][1]")
        _validate_finite_number(item[2], f"formants[{idx}][2]")
        if freq_hz <= 0.0 or bw_hz <= 0.0:
            raise ValueError(f"Synth param formants[{idx}] frequency and bandwidth must be > 0")


def _validate_formant_reed_lists(params: dict[str, Any]) -> None:
    """Validate structured list parameters accepted by the ``formant_reed`` engine."""
    if "pitch_contour" in params:
        _validate_breakpoint_list(params["pitch_contour"], "pitch_contour")
    if "amp_envelope" in params:
        _validate_breakpoint_list(params["amp_envelope"], "amp_envelope")
    if "formants" in params:
        _validate_formant_list(params["formants"])


def _validate_synth_params(engine: str, params: dict[str, Any]) -> None:
    """Validate engine-specific mode/preset enums and numeric synth parameter types."""
    enum_spec = _SYNTH_ENUM_PARAMS.get(engine)
    if enum_spec is not None:
        key, default, allowed = enum_spec
        raw_val = params.get(key, default)
        if not isinstance(raw_val, str) or raw_val.lower() not in allowed:
            raise ValueError(f"Invalid {engine} {key} {raw_val!r}")

    for key in _NUMERIC_SYNTH_PARAMS:
        if key not in params:
            continue
        val = params[key]
        if key == "bpm" and val is None:
            continue
        _validate_finite_number(val, repr(key))

    if engine == ENGINE_FORMANT_REED:
        _validate_formant_reed_lists(params)


def _parse_synth_layer(
    raw: dict[str, Any],
    common: tuple[
        int, tuple[float, ...], float, float, bool, tuple[str | None, ...], int, str, int
    ],
) -> LayerDef:
    """Validate synth engine fields and return a synth :class:`LayerDef`."""
    subdivision, pattern, pan, gain, key_sync, notes, octave, trigger, cooldown_bars = common
    engine = raw.get("engine")
    if engine not in VALID_SYNTH_ENGINES:
        raise ValueError(f"Invalid synth engine {engine!r}")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise TypeError("Synth layer 'params' must be an object")
    _validate_synth_params(engine, params)
    return LayerDef(
        layer_type=LAYER_TYPE_SYNTH,
        subdivision=subdivision,
        pattern=pattern,
        pan=pan,
        gain=gain,
        engine=engine,
        key_sync=key_sync,
        notes=notes,
        octave=octave,
        params=dict(params),
        trigger=trigger,
        cooldown_bars=cooldown_bars,
    )


def _parse_sample_paths(
    raw: dict[str, Any], pack_dir: Path
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Validate sample file paths inside ``pack_dir``."""
    samples_obj = raw.get("samples")
    if not isinstance(samples_obj, dict):
        raise TypeError("Sample layer must define a 'samples' object")

    accent_paths = _resolve_sample_list(samples_obj.get("accent", []), pack_dir)
    normal_paths = _resolve_sample_list(samples_obj.get("normal", []), pack_dir)
    if not accent_paths and not normal_paths:
        raise ValueError("Sample layer must provide at least one accent or normal WAV file")
    return accent_paths, normal_paths


def _resolve_sample_list(raw_list: Any, pack_dir: Path) -> tuple[Path, ...]:
    """Resolve relative WAV paths and reject directory traversal or escaping symlinks."""
    if not isinstance(raw_list, list):
        raise TypeError("Sample list must be an array of relative file paths")
    resolved: list[Path] = []
    for entry in raw_list:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("Each sample path must be a non-empty string")
        candidate_rel = Path(entry)
        if candidate_rel.is_absolute():
            raise ValueError(f"Absolute sample paths are not allowed: {entry!r}")
        target = (pack_dir / candidate_rel).resolve()
        if not target.is_relative_to(pack_dir):
            raise ValueError(f"Sample path escapes pack directory: {entry!r}")
        if not target.is_file():
            raise ValueError(f"Sample file not found: {entry!r}")
        _decode_wav_bytes(target.read_bytes())
        resolved.append(target)
    return tuple(resolved)


def _scan_wav_chunks(data: bytes) -> tuple[tuple[int, int, int, int] | None, bytes | None]:
    """Scan RIFF/WAVE chunks and return ``(fmt_tuple, pcm_bytes)``."""
    fmt_info: tuple[int, int, int, int] | None = None
    pcm_data: bytes | None = None
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_size
        if chunk_end > len(data):
            break
        if chunk_id == b"fmt " and chunk_size >= 16:
            format_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", data, chunk_start
            )
            if format_tag == WAV_EXTENSIBLE_FORMAT_TAG and chunk_size >= 40:
                format_tag = struct.unpack_from("<H", data, chunk_start + 24)[0]
            fmt_info = (format_tag, channels, sample_rate, bits_per_sample)
        elif chunk_id == b"data":
            pcm_data = data[chunk_start:chunk_end]
            if fmt_info is not None:
                break
        offset = chunk_end + (chunk_size % 2)
    return fmt_info, pcm_data


def _decode_wav_bytes(data: bytes) -> tuple[NDArray[np.float32], int]:
    """Decode RIFF/WAV bytes (PCM 16/24/32-bit or IEEE float32) to float32 ``(frames, ch)``."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE file")

    fmt_info, pcm_data = _scan_wav_chunks(data)
    if fmt_info is None or pcm_data is None:
        raise ValueError("WAV file missing required fmt or data chunk")
    format_tag, channels, sample_rate, bits_per_sample = fmt_info
    if channels <= 0 or sample_rate <= 0:
        raise ValueError("WAV file has invalid channel count or sample rate")

    if format_tag == WAV_FLOAT_FORMAT_TAG and bits_per_sample == 32:
        flat = np.frombuffer(pcm_data, dtype="<f4").astype(np.float32)
    elif format_tag == WAV_PCM_FORMAT_TAG:
        flat = _decode_pcm_integer(pcm_data, bits_per_sample)
    else:
        raise ValueError(f"Unsupported WAV format tag={format_tag}, bits={bits_per_sample}")

    total_frames = flat.size // channels
    if total_frames == 0:
        return np.zeros((0, channels), dtype=np.float32), sample_rate
    return flat[: total_frames * channels].reshape((total_frames, channels)), sample_rate


def _decode_pcm_integer(pcm_data: bytes, bits_per_sample: int) -> NDArray[np.float32]:
    """Convert little-endian integer PCM bytes into float32 in ``[-1.0, 1.0]``."""
    if bits_per_sample == 16:
        raw_i16 = np.frombuffer(pcm_data, dtype="<i2").astype(np.float32)
        return np.asarray(raw_i16 / PCM_16_SCALE, dtype=np.float32)
    if bits_per_sample == 24:
        raw = np.frombuffer(pcm_data, dtype=np.uint8)
        usable = (raw.size // 3) * 3
        triples = raw[:usable].reshape((-1, 3)).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        signed = np.where(values >= INT24_SIGN_BIT, values - INT24_WRAP, values)
        return np.asarray(signed.astype(np.float32) / PCM_24_SCALE, dtype=np.float32)
    if bits_per_sample == 32:
        raw_i32 = np.frombuffer(pcm_data, dtype="<i4").astype(np.float32)
        return np.asarray(raw_i32 / PCM_32_SCALE, dtype=np.float32)
    raise ValueError(f"Unsupported PCM bit depth: {bits_per_sample}")


def _resample_audio(
    samples: NDArray[np.float32], src_rate: int, dst_rate: int
) -> NDArray[np.float32]:
    """Resample ``(frames, channels)`` float32 audio linearly when rates differ."""
    if samples.shape[0] == 0 or src_rate == dst_rate:
        return samples
    dst_frames = max(1, round(samples.shape[0] * dst_rate / src_rate))
    src_positions = np.linspace(0.0, float(samples.shape[0] - 1), num=dst_frames, dtype=np.float64)
    src_indices = np.arange(samples.shape[0], dtype=np.float64)
    channels = [
        np.interp(src_positions, src_indices, samples[:, ch]).astype(np.float32)
        for ch in range(samples.shape[1])
    ]
    return np.stack(channels, axis=1).astype(np.float32)


def write_wav_s16le(path: Path, samples: NDArray[np.float32], sample_rate: int) -> None:
    """
    Write mono or stereo float32 audio samples as a 16-bit PCM WAV file.

    :param path: Destination WAV file path.
    :param samples: Audio array shaped ``(N,)`` for mono or ``(N, C)`` for multi-channel.
    :param sample_rate: Sample rate in Hz.
    """
    if samples.ndim == 1:
        channels = 1
        data = samples[:, np.newaxis]
    else:
        channels = samples.shape[1]
        data = samples
    clipped = np.clip(data, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(int16.tobytes())
