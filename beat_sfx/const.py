"""Constants, configuration keys, and DSP defaults for Beat SFX."""

from __future__ import annotations

from typing import Final

DOMAIN: Final[str] = "beat_sfx"

# Default internal and output PCM audio parameters.
DEFAULT_SAMPLE_RATE: Final[int] = 48000
DEFAULT_CHANNELS: Final[int] = 2
DEFAULT_BIT_DEPTH: Final[int] = 16
CHUNK_DURATION_MS: Final[int] = 50
MS_PER_SECOND: Final[float] = 1000.0
SECONDS_PER_MINUTE: Final[float] = 60.0

# Music Assistant config entry keys, defaults, and bounds.
CONF_PHASE_OFFSET_MS: Final[str] = "phase_offset_ms"
CONF_MASTER_GAIN_PCT: Final[str] = "master_gain_pct"
CONF_ENABLE_KEY_SYNC: Final[str] = "enable_key_sync"
CONF_UNTRACKED_BEHAVIOR: Final[str] = "untracked_behavior"
CONF_DEFAULT_BPM: Final[str] = "default_bpm"
CONF_CUSTOM_PACKS_DIR: Final[str] = "custom_packs_dir"

UNTRACKED_SILENT: Final[str] = "silent"
UNTRACKED_DEFAULT_BPM: Final[str] = "default_bpm"
VALID_UNTRACKED_BEHAVIORS: Final[frozenset[str]] = frozenset(
    {UNTRACKED_SILENT, UNTRACKED_DEFAULT_BPM}
)

DEFAULT_PHASE_OFFSET_MS: Final[int] = 0
PHASE_OFFSET_RANGE_MS: Final[tuple[int, int]] = (-2000, 2000)
DEFAULT_MASTER_GAIN_PCT: Final[int] = 70
MASTER_GAIN_RANGE_PCT: Final[tuple[int, int]] = (10, 100)
DEFAULT_ENABLE_KEY_SYNC: Final[bool] = True
DEFAULT_UNTRACKED_BEHAVIOR: Final[str] = UNTRACKED_SILENT
DEFAULT_BPM: Final[int] = 120
DEFAULT_BPM_RANGE: Final[tuple[int, int]] = (40, 240)
DEFAULT_CUSTOM_PACKS_DIR: Final[str] = ""

# Pack schema validation constants.
PACK_SCHEMA_VERSION: Final[int] = 1
MIN_SUBDIVISION: Final[int] = 1
MAX_SUBDIVISION: Final[int] = 8
MIN_GAIN: Final[float] = 0.0
MAX_GAIN: Final[float] = 2.0
MIN_PAN: Final[float] = -1.0
MAX_PAN: Final[float] = 1.0
MIN_HUMANIZE_MS: Final[float] = 0.0
MAX_HUMANIZE_MS: Final[float] = 30.0
MIN_BPM_BOUND: Final[float] = 20.0
MAX_BPM_BOUND: Final[float] = 300.0
MAX_BPM_FOLD_ITERATIONS: Final[int] = 8
CUSTOM_PACK_ID_PREFIX: Final[str] = "custom_"

LAYER_TYPE_SYNTH: Final[str] = "synth"
LAYER_TYPE_SAMPLE: Final[str] = "sample"
VALID_LAYER_TYPES: Final[frozenset[str]] = frozenset({LAYER_TYPE_SYNTH, LAYER_TYPE_SAMPLE})

ENGINE_SLEIGH_BELLS: Final[str] = "sleigh_bells"
ENGINE_FM_BELL: Final[str] = "fm_bell"
ENGINE_DRUM_808: Final[str] = "drum_808"
ENGINE_OSC_ADSR: Final[str] = "osc_adsr"
ENGINE_NOISE_BED: Final[str] = "noise_bed"
VALID_SYNTH_ENGINES: Final[frozenset[str]] = frozenset(
    {
        ENGINE_SLEIGH_BELLS,
        ENGINE_FM_BELL,
        ENGINE_DRUM_808,
        ENGINE_OSC_ADSR,
        ENGINE_NOISE_BED,
    }
)

# Music theory constants.
A4_HZ: Final[float] = 440.0
MIDI_A4: Final[int] = 69
SEMITONES_PER_OCTAVE: Final[int] = 12
DEFAULT_OCTAVE: Final[int] = 4
MIDI_MIN: Final[int] = 0
MIDI_MAX: Final[int] = 127

# Synthesis defaults and physical modeling ratios.
NORMALIZATION_CEILING: Final[float] = 0.92
MIN_ACCENT: Final[float] = 0.0
MAX_ACCENT: Final[float] = 1.0
ACCENT_THRESHOLD: Final[float] = 0.7
DEFAULT_SLEIGH_POOL_SIZE: Final[int] = 10
DEFAULT_SLEIGH_SHAKE_MS: Final[float] = 85.0
DEFAULT_SLEIGH_PRE_SHAKE_MS: Final[float] = 28.0
DEFAULT_SLEIGH_BRIGHTNESS: Final[float] = 0.75
DEFAULT_SLEIGH_TAIL_MS: Final[float] = 220.0
SLEIGH_REFERENCE_BPM: Final[float] = 120.0
SLEIGH_MIN_TEMPO_SCALE: Final[float] = 0.55
SLEIGH_MAX_TEMPO_SCALE: Final[float] = 1.25
# Perry Cook PhISEM sleigh bell physical model parameters (derived from STK Shakers.cpp at 44.1 kHz).
SLEIGH_PHISEM_REF_SAMPLE_RATE: Final[float] = 44100.0
SLEIGH_PHISEM_COLLISION_SCALE: Final[float] = 1024.0
SLEIGH_PHISEM_FREQUENCIES_HZ: Final[tuple[float, ...]] = (
    2500.0,
    5300.0,
    6500.0,
    8300.0,
    9800.0,
)
SLEIGH_PHISEM_GAINS: Final[tuple[float, ...]] = (0.75, 1.0, 1.0, 0.55, 0.35)
SLEIGH_PHISEM_RADIUS_44K: Final[float] = 0.992
SLEIGH_PHISEM_SOUND_DECAY_44K: Final[float] = 0.97
SLEIGH_PHISEM_VARY_FACTOR: Final[float] = 0.035
SLEIGH_PHISEM_NUM_BELLS_MIN: Final[float] = 20.0
SLEIGH_PHISEM_NUM_BELLS_MAX: Final[float] = 36.0

# FM bell and classic percussion presets.
DEFAULT_FM_FREQ_HZ: Final[float] = 523.25
DEFAULT_FM_RATIO: Final[float] = 2.76
DEFAULT_FM_MOD_INDEX: Final[float] = 3.2
DEFAULT_FM_MOD_DECAY_MS: Final[float] = 260.0
DEFAULT_FM_DECAY_MS: Final[float] = 850.0
COWBELL_FREQ_LOW_HZ: Final[float] = 540.0
COWBELL_FREQ_HIGH_HZ: Final[float] = 800.0
COWBELL_DECAY_MS: Final[float] = 240.0
WOODBLOCK_DEFAULT_FREQ_HZ: Final[float] = 920.0
WOODBLOCK_DECAY_MS: Final[float] = 75.0

# 808-style drum defaults.
DRUM_KICK_START_HZ: Final[float] = 155.0
DRUM_KICK_END_HZ: Final[float] = 48.0
DRUM_KICK_PITCH_DECAY_MS: Final[float] = 45.0
DRUM_KICK_AMP_DECAY_MS: Final[float] = 280.0
DRUM_CLAP_BURST_OFFSETS_MS: Final[tuple[float, ...]] = (0.0, 11.0, 23.0, 36.0)
DRUM_CLAP_BURST_DECAY_MS: Final[float] = 16.0
DRUM_CLAP_TAIL_DECAY_MS: Final[float] = 160.0
DRUM_SHAKER_DURATION_MS: Final[float] = 75.0

# Oscillator ADSR defaults.
DEFAULT_OSC_FREQ_HZ: Final[float] = 440.0
DEFAULT_OSC_ATTACK_MS: Final[float] = 5.0
DEFAULT_OSC_DECAY_MS: Final[float] = 60.0
DEFAULT_OSC_SUSTAIN: Final[float] = 0.0
DEFAULT_OSC_RELEASE_MS: Final[float] = 120.0
DEFAULT_OSC_HOLD_MS: Final[float] = 40.0

# WAV decoding and resampling limits.
PCM_16_SCALE: Final[float] = 32768.0
PCM_24_SCALE: Final[float] = 8388608.0
PCM_32_SCALE: Final[float] = 2147483648.0
INT24_SIGN_BIT: Final[int] = 0x800000
INT24_WRAP: Final[int] = 0x1000000
WAV_FLOAT_FORMAT_TAG: Final[int] = 3
WAV_PCM_FORMAT_TAG: Final[int] = 1
WAV_EXTENSIBLE_FORMAT_TAG: Final[int] = 0xFFFE

# Scheduler timing, smoothing, and polyphony limits.
DOWNBEAT_TOLERANCE_SEC: Final[float] = 0.030
DRIFT_RESYNC_THRESHOLD_SEC: Final[float] = 0.120
FADE_RAMP_MS: Final[float] = 10.0
MAX_ACTIVE_VOICES: Final[int] = 64
MAX_VOICES_PER_LAYER: Final[int] = 4
VOICE_STEAL_FADE_MS: Final[float] = 15.0
SAMPLE_AUTO_ANCHOR_WINDOW_MS: Final[float] = 120.0
SAMPLE_AUTO_ANCHOR_RMS_MS: Final[float] = 6.0
ANALYSIS_RETRY_INTERVAL_SEC: Final[float] = 1.5
ANALYSIS_MAX_RETRIES: Final[int] = 20
MIN_VALID_BPM: Final[float] = 1.0
MAX_VALID_BPM: Final[float] = 400.0
DEFAULT_BEATS_PER_BAR: Final[int] = 4
DEFAULT_DRUM_POOL_SIZE: Final[int] = 4

# Live HTTP RIFF/WAV streaming and FFmpeg silenceremove mitigation.
SILENCEREMOVE_GATE_FREQ_HZ: Final[float] = 20000.0
SILENCEREMOVE_GATE_DURATION_MS: Final[float] = 0.5
# Amplitude 0.02 (~ -34 dB) stays safely above FFmpeg's -40 dB silenceremove threshold.
SILENCEREMOVE_GATE_AMPLITUDE: Final[float] = 0.02
STREAM_ROUTE_PREFIX: Final[str] = "/beat_sfx/stream"
WAV_STREAM_UNKNOWN_SIZE: Final[int] = 0xFFFFFFFF
STREAM_LEAD_CHUNKS: Final[int] = 2
STREAM_MAX_LEAD_SEC: Final[float] = 2.0
