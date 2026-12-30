"""Unit tests for sound pack loading, validation, and WAV resampling."""

from __future__ import annotations

import json
import logging
import math
import struct
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from beat_sfx.packs import _decode_wav_bytes, load_packs, load_wav_sample

if TYPE_CHECKING:
    import pytest

EXPECTED_BUILTIN_PACKS = {
    "sleigh_bells",
    "thunderstorm",
}


def test_all_builtin_packs_load_and_validate() -> None:
    """All built-in packs load cleanly without custom directories."""
    packs = load_packs()
    assert EXPECTED_BUILTIN_PACKS.issubset(packs)
    for pack_id in EXPECTED_BUILTIN_PACKS:
        pack = packs[pack_id]
        assert pack.pack_id == pack_id
        assert pack.layers
        assert not pack.is_custom


def test_invalid_custom_packs_are_skipped(tmp_path: Path) -> None:
    """Malformed JSON, out-of-range subdivision, and path traversal are rejected safely."""
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "bad_subdiv.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "bad_subdiv",
                "name": "Bad Subdivision",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "sleigh_bells",
                        "subdivision": 12,
                        "pattern": [1.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    outside_wav = tmp_path / "outside.wav"
    _write_sine_wav(outside_wav, sample_rate=22050, duration_sec=0.05)
    pack_dir = tmp_path / "traversal_pack"
    pack_dir.mkdir()
    (pack_dir / "pack.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "traversal",
                "name": "Traversal",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "sample",
                        "subdivision": 1,
                        "pattern": [1.0],
                        "samples": {"accent": ["../outside.wav"]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    packs = load_packs(tmp_path)
    assert EXPECTED_BUILTIN_PACKS.issubset(packs)
    assert "bad_subdiv" not in packs
    assert "traversal" not in packs


def test_custom_pack_id_collision_is_namespaced(tmp_path: Path) -> None:
    """A custom pack sharing a built-in ID is registered under the custom_ prefix."""
    (tmp_path / "sleigh_bells.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "sleigh_bells",
                "name": "My Sleigh Bells",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "sleigh_bells",
                        "subdivision": 1,
                        "pattern": [1.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    packs = load_packs(tmp_path)
    assert "sleigh_bells" in packs
    assert not packs["sleigh_bells"].is_custom
    assert "custom_sleigh_bells" in packs
    assert packs["custom_sleigh_bells"].is_custom


def test_duplicate_custom_pack_ids_get_unique_suffixes(tmp_path: Path) -> None:
    """Multiple colliding custom packs receive unique namespaced IDs."""
    for idx in range(3):
        (tmp_path / f"dup_{idx}.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "sleigh_bells",
                    "name": f"Dup {idx}",
                    "bpm_bounds": {"min": 80, "max": 140},
                    "layers": [
                        {
                            "type": "synth",
                            "engine": "sleigh_bells",
                            "subdivision": 1,
                            "pattern": [1.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    packs = load_packs(tmp_path)
    assert "custom_sleigh_bells" in packs
    assert "custom_sleigh_bells_2" in packs
    assert "custom_sleigh_bells_3" in packs


def test_wav_decoder_accepts_data_chunk_before_fmt() -> None:
    """WAV decoder locates both chunks even when ``data`` appears before ``fmt ``."""
    pcm = struct.pack("<hh", 0, 16384)
    data_chunk = b"data" + struct.pack("<I", len(pcm)) + pcm
    fmt_payload = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
    body = b"WAVE" + data_chunk + fmt_chunk
    wav_bytes = b"RIFF" + struct.pack("<I", len(body)) + body

    samples, sample_rate = _decode_wav_bytes(wav_bytes)
    assert sample_rate == 48000
    assert samples.shape == (2, 1)
    assert abs(float(samples[1, 0]) - 0.5) < 1e-4


def test_invalid_synth_params_are_rejected_at_load_time(tmp_path: Path) -> None:
    """Invalid synth enum values and non-numeric params are skipped cleanly by load_packs."""
    bad_packs = {
        "bad_drum_mode": {"engine": "drum_808", "params": {"mode": "laser"}},
        "bad_waveform": {"engine": "osc_adsr", "params": {"waveform": "chaos"}},
        "bad_decay_type": {"engine": "fm_bell", "params": {"decay_ms": "fast"}},
        "null_freq_hz": {"engine": "fm_bell", "params": {"freq_hz": None}},
    }
    for pack_id, layer_extra in bad_packs.items():
        (tmp_path / f"{pack_id}.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": pack_id,
                    "name": pack_id,
                    "bpm_bounds": {"min": 80, "max": 140},
                    "layers": [
                        {
                            "type": "synth",
                            "subdivision": 1,
                            "pattern": [1.0],
                            **layer_extra,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    packs = load_packs(tmp_path)
    for pack_id in bad_packs:
        assert pack_id not in packs


def test_wav_round_trip_and_resample(tmp_path: Path) -> None:
    """Mono 22.05 kHz PCM WAV decodes and resamples cleanly to 48 kHz float32."""
    wav_path = tmp_path / "tone_22k.wav"
    _write_sine_wav(wav_path, sample_rate=22050, duration_sec=0.1)

    buf = load_wav_sample(wav_path, target_sample_rate=48000)
    assert buf.sample_rate == 48000
    assert buf.samples.dtype == np.float32
    assert buf.samples.shape == (4800, 1)
    assert np.all(np.isfinite(buf.samples))
    assert float(np.max(np.abs(buf.samples))) > 0.3


def test_empty_custom_packs_dir_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Configuring an empty custom packs directory logs a warning."""
    with caplog.at_level(logging.WARNING):
        load_packs(tmp_path)
    assert any("no valid .json sound packs" in rec.message for rec in caplog.records)


def test_corrupted_wav_sample_is_skipped_at_load_time(tmp_path: Path) -> None:
    """A custom pack referencing a corrupted or non-WAV file is rejected safely on load."""
    (tmp_path / "bad.wav").write_bytes(b"not a real wav file")
    (tmp_path / "corrupt_pack.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "corrupt_pack",
                "name": "Corrupt Pack",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "sample",
                        "subdivision": 1,
                        "pattern": [1.0],
                        "samples": {"accent": ["bad.wav"]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    packs = load_packs(tmp_path)
    assert "corrupt_pack" not in packs


def test_all_zero_pattern_logs_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A non-noise-bed layer with an all-zero pattern logs a warning."""
    (tmp_path / "silent_pack.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "silent_pack",
                "name": "Silent Pack",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "sleigh_bells",
                        "subdivision": 1,
                        "pattern": [0.0, 0.0, 0.0, 0.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        packs = load_packs(tmp_path)
    assert "silent_pack" in packs
    assert any("all-zero pattern" in rec.message for rec in caplog.records)


def test_formant_reed_pack_validation(tmp_path: Path) -> None:
    """Valid formant_reed packs load; malformed formant or contour lists are rejected."""
    (tmp_path / "valid_reed.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "valid_reed",
                "name": "Valid Reed",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "formant_reed",
                        "subdivision": 1,
                        "pattern": [1.0, 0.0, 0.5, 0.0],
                        "params": {
                            "freq_hz": 110,
                            "pitch_contour": [[0.0, 1.0], [1.0, 0.85]],
                            "amp_envelope": [[0.0, 0.0], [0.1, 1.0], [1.0, 0.0]],
                            "formants": [[320, 120, 1.0], [820, 240, 0.8]],
                            "splutter": 0.25,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "bad_reed_formants.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "bad_reed_formants",
                "name": "Bad Reed Formants",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "formant_reed",
                        "subdivision": 1,
                        "pattern": [1.0],
                        "params": {"formants": [[-10, 100, 1.0]]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "bad_reed_contour.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "bad_reed_contour",
                "name": "Bad Reed Contour",
                "bpm_bounds": {"min": 80, "max": 140},
                "layers": [
                    {
                        "type": "synth",
                        "engine": "formant_reed",
                        "subdivision": 1,
                        "pattern": [1.0],
                        "params": {"pitch_contour": [[0.8, 1.0], [0.2, 0.9]]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    packs = load_packs(tmp_path)
    assert "valid_reed" in packs
    assert "bad_reed_formants" not in packs
    assert "bad_reed_contour" not in packs


def _write_sine_wav(path: Path, sample_rate: int, duration_sec: float) -> None:
    """Write a short mono 16-bit PCM sine wave fixture."""
    num_frames = round(sample_rate * duration_sec)
    t = np.arange(num_frames, dtype=np.float64) / sample_rate
    pcm = (np.sin(2.0 * math.pi * 440.0 * t) * 16000.0).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
