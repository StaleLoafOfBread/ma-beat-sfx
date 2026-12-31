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
CONF_ENABLE_DYNAMIC_VOLUME: Final[str] = "enable_dynamic_volume"
CONF_ENABLE_VOCAL_DUCKING: Final[str] = "enable_vocal_ducking"
CONF_ENABLE_ADAPTIVE_DENSITY: Final[str] = "enable_adaptive_density"
CONF_ENABLE_TONE_MATCH: Final[str] = "enable_tone_match"
CONF_ENABLE_HUMANIZATION: Final[str] = "enable_humanization"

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
DEFAULT_ENABLE_DYNAMIC_VOLUME: Final[bool] = True
DEFAULT_ENABLE_VOCAL_DUCKING: Final[bool] = True
DEFAULT_ENABLE_ADAPTIVE_DENSITY: Final[bool] = True
DEFAULT_ENABLE_TONE_MATCH: Final[bool] = True
DEFAULT_ENABLE_HUMANIZATION: Final[bool] = True

# Musical-intelligence dynamics, ducking, density, tone, and humanization constants.
LUFS_REFERENCE: Final[float] = -14.0
LUFS_COMPENSATION_SLOPE: Final[float] = 0.45
LUFS_MIN_GAIN: Final[float] = 0.45
LUFS_MAX_GAIN: Final[float] = 1.35
DYNAMICS_MIN_GAIN: Final[float] = 0.28
DYNAMICS_MAX_GAIN: Final[float] = 1.15
DYNAMICS_RMS_GAMMA: Final[float] = 0.75
DYNAMICS_SMOOTH_ATTACK_MS: Final[float] = 80.0
DYNAMICS_SMOOTH_RELEASE_MS: Final[float] = 280.0
SILENCE_GATE_LOW_RMS: Final[float] = 0.06
SILENCE_GATE_HIGH_RMS: Final[float] = 0.15
BREAKDOWN_LOW_BAND_THRESHOLD: Final[float] = 0.08
BREAKDOWN_RMS_CEILING: Final[float] = 0.25
BREAKDOWN_MIN_GAIN: Final[float] = 0.50
VOCAL_DUCK_MAX_REDUCTION: Final[float] = 0.42
DENSITY_SPARSE_THRESHOLD: Final[float] = 0.38
DENSITY_FULL_THRESHOLD: Final[float] = 0.65
DENSITY_OFFBEAT_ACCENT_CUTOFF: Final[float] = 0.65
CENTROID_DARK_HZ: Final[float] = 1000.0
CENTROID_BRIGHT_HZ: Final[float] = 4500.0
TONE_MIN_ALPHA: Final[float] = 0.38
HIGH_BAND_MASK_START: Final[float] = 0.60
HIGH_BAND_MASK_MAX_REDUCTION: Final[float] = 0.25
HUMANIZE_PITCH_PCT: Final[float] = 0.022
HUMANIZE_VELOCITY_PCT: Final[float] = 0.08
HUMANIZE_PAN_DRIFT: Final[float] = 0.14
PHRASE_BARS: Final[int] = 4
PHRASE_DOWNBEAT_BOOST: Final[float] = 1.12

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
ENGINE_RAIN_PULSE: Final[str] = "rain_pulse"
ENGINE_THUNDER: Final[str] = "thunder"
ENGINE_FORMANT_REED: Final[str] = "formant_reed"
VALID_SYNTH_ENGINES: Final[frozenset[str]] = frozenset(
    {
        ENGINE_SLEIGH_BELLS,
        ENGINE_FM_BELL,
        ENGINE_DRUM_808,
        ENGINE_OSC_ADSR,
        ENGINE_NOISE_BED,
        ENGINE_RAIN_PULSE,
        ENGINE_THUNDER,
        ENGINE_FORMANT_REED,
    }
)

TRIGGER_ALWAYS: Final[str] = "always"
TRIGGER_BIG_MOMENT: Final[str] = "big_moment"
VALID_TRIGGERS: Final[frozenset[str]] = frozenset({TRIGGER_ALWAYS, TRIGGER_BIG_MOMENT})
MAX_COOLDOWN_BARS: Final[int] = 64
BIG_MOMENT_DENSITY_THRESHOLD: Final[float] = 0.72
BIG_MOMENT_ENERGY_JUMP: Final[float] = 0.14
BIG_MOMENT_LOOKBACK_SEC: Final[float] = 1.5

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
DEFAULT_TEMPO_REFERENCE_BPM: Final[float] = 120.0
DEFAULT_MIN_TEMPO_SCALE: Final[float] = 0.55
DEFAULT_MAX_TEMPO_SCALE: Final[float] = 1.25
DEFAULT_TAIL_FADE_MS: Final[float] = 10.0
DEFAULT_RAMP_FLOOR: Final[float] = 0.06
DEFAULT_RAMP_POWER: Final[float] = 2.0
# Perry Cook PhISEM shaker physical model reference constants (derived from STK Shakers.cpp at 44.1 kHz).
PHISEM_REF_SAMPLE_RATE: Final[float] = 44100.0
PHISEM_COLLISION_SCALE: Final[float] = 1024.0
# Sleigh bell PhISEM acoustic presets.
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
# Warm resonant sleigh bell PhISEM preset (strong 2.5 kHz body and 10 kHz sparkle tail).
SLEIGH_WARM_FREQUENCIES_HZ: Final[tuple[float, ...]] = (
    2512.0,
    5071.0,
    6522.0,
    8533.0,
    10091.0,
    13224.0,
)
SLEIGH_WARM_GAINS: Final[tuple[float, ...]] = (0.70, 0.65, 0.45, 0.90, 1.35, 0.55)
SLEIGH_WARM_RADIUS_44K: Final[float] = 0.9962
SLEIGH_WARM_SOUND_DECAY_44K: Final[float] = 0.985
SLEIGH_WARM_VARY_FACTOR: Final[float] = 0.018
SLEIGH_WARM_NUM_BELLS_MIN: Final[float] = 16.0
SLEIGH_WARM_NUM_BELLS_MAX: Final[float] = 28.0
SLEIGH_WARM_FAST_WEIGHT: Final[float] = 0.58
SLEIGH_WARM_TAIL_WEIGHT: Final[float] = 0.42
SLEIGH_WARM_FAST_DECAY_SEC: Final[float] = 0.028
SLEIGH_WARM_TAIL_DECAY_SEC: Final[float] = 0.145

# FM bell and classic percussion presets.
DEFAULT_FM_FREQ_HZ: Final[float] = 523.25
DEFAULT_FM_RATIO: Final[float] = 2.76
DEFAULT_FM_MOD_INDEX: Final[float] = 3.2
DEFAULT_FM_MOD_DECAY_MS: Final[float] = 260.0
DEFAULT_FM_DECAY_MS: Final[float] = 850.0
COWBELL_FREQ_LOW_HZ: Final[float] = 640.0
COWBELL_FREQ_HIGH_HZ: Final[float] = 644.5
COWBELL_DECAY_MS: Final[float] = 175.0
# Measured acoustic steel cowbell modes relative to freq_low_hz: (ratio, amp, decay_scale).
COWBELL_SHELL_MODES: Final[tuple[tuple[float, float, float], ...]] = (
    (1.0, 1.00, 1.00),  # 640 Hz hollow fundamental (~47% energy)
    (2.41, 0.34, 0.72),  # 1543 Hz low shell partial
    (4.47, 1.05, 0.85),  # 2858 Hz dominant steel clang (~25% energy)
    (6.93, 0.65, 0.62),  # 4437 Hz split upper mode A
    (7.16, 0.78, 0.58),  # 4580 Hz split upper mode B (~22% combined 4-7 kHz)
    (10.14, 0.20, 0.30),  # 6492 Hz steel shimmer
    (10.83, 0.16, 0.26),  # 6932 Hz upper shimmer
)
COWBELL_STICK_CLICK_HZ: Final[float] = 2850.0
COWBELL_STICK_DECAY_MS: Final[float] = 6.0
COWBELL_STICK_MIX: Final[float] = 0.22
COWBELL_NOISE_MIX: Final[float] = 0.18
COWBELL_PITCH_ENV_PCT: Final[float] = 0.008
COWBELL_PITCH_ENV_MS: Final[float] = 8.0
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
DEFAULT_RAIN_PULSE_DURATION_MS: Final[float] = 95.0
DEFAULT_RAIN_POOL_SIZE: Final[int] = 12
DEFAULT_THUNDER_POOL_SIZE: Final[int] = 3
DEFAULT_THUNDER_DURATION_MS: Final[float] = 2800.0
DEFAULT_THUNDER_CRACK_MS: Final[float] = 140.0

# Physical-modeling lip-reed and formant-cavity synthesizer defaults.
DEFAULT_FORMANT_REED_POOL_SIZE: Final[int] = 6
DEFAULT_REED_FREQ_HZ: Final[float] = 110.0
DEFAULT_REED_DURATION_MS: Final[float] = 280.0
REED_KEY_SYNC_MIN_HZ: Final[float] = 55.0
REED_KEY_SYNC_MAX_HZ: Final[float] = 280.0
DEFAULT_REED_FORMANTS: Final[tuple[tuple[float, float, float], ...]] = (
    (320.0, 130.0, 1.0),
    (750.0, 220.0, 0.75),
    (1500.0, 450.0, 0.40),
)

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
MAX_VOICES_PER_LAYER: Final[int] = 12
VOICE_STEAL_FADE_MS: Final[float] = 45.0
AUDIO_ANALYSIS_MIN_RMS: Final[float] = 1e-6
DEFAULT_PEAK_RMS_WINDOW_MS: Final[float] = 10.0
DEFAULT_PEAK_SEARCH_BEFORE_MS: Final[float] = 10.0
DEFAULT_PEAK_SEARCH_AFTER_MS: Final[float] = 35.0
SAMPLE_AUTO_ANCHOR_WINDOW_MS: Final[float] = 120.0
SAMPLE_AUTO_ANCHOR_RMS_MS: Final[float] = 6.0
SAMPLE_AUTO_ANCHOR_THRESHOLD_RATIO: Final[float] = 0.5
ANALYSIS_RETRY_INTERVAL_SEC: Final[float] = 1.5
ANALYSIS_SLOW_RETRY_INTERVAL_SEC: Final[float] = 5.0
ANALYSIS_MAX_RETRIES: Final[int] = 20
MIN_VALID_BPM: Final[float] = 1.0
MAX_VALID_BPM: Final[float] = 400.0
DEFAULT_BEATS_PER_BAR: Final[int] = 4
DEFAULT_DRUM_POOL_SIZE: Final[int] = 4

# Live HTTP RIFF/WAV streaming and FFmpeg silenceremove mitigation.
SILENCEREMOVE_GATE_FREQ_HZ: Final[float] = 20000.0
SILENCEREMOVE_GATE_DURATION_MS: Final[float] = 16.0
SILENCEREMOVE_GATE_TAPER_MS: Final[float] = 2.0
# A 16 ms tapered 20 kHz pulse at 0.03 amplitude (-30.5 dB peak) produces -35.2 dB RMS
# over FFmpeg's default 20 ms silenceremove RMS window, safely above the -40 dB threshold.
SILENCEREMOVE_GATE_AMPLITUDE: Final[float] = 0.03
SILENCEREMOVE_WINDOW_MS: Final[float] = 20.0
SESSION_IDLE_GRACE_SEC: Final[float] = 5.0
STREAM_ROUTE_PREFIX: Final[str] = "/beat_sfx/stream"
WAV_STREAM_UNKNOWN_SIZE: Final[int] = 0xFFFFFFFF
STREAM_MAX_LEAD_SEC: Final[float] = 2.0
# Wait briefly for the initial live overlay voice bank before emitting a silent keepalive chunk
# so slow hardware stays safely below Music Assistant's 5 s LIVE_OVERLAY_TIMEOUT.
INITIAL_BANK_WAIT_SEC: Final[float] = 1.0

# Minimum Music Assistant version supporting live StreamType.CUSTOM raw PCM overlays.
LIVE_OVERLAY_MIN_MAJOR: Final[int] = 2
LIVE_OVERLAY_MIN_MINOR: Final[int] = 12
LIVE_OVERLAY_MIN_BETA: Final[int] = 4
SERVER_VERSION_PATTERN: Final[str] = r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+)|(\.dev\d+))?"
