# Beat SFX (`ma-beat-sfx`)

A [Music Assistant](https://music-assistant.io) community provider that generates real-time,
BPM-synced (and optionally key-matched) rhythmic audio overlays locally using pure NumPy
synthesis and optional user-supplied `.wav` sample packs.

## Prerequisites

- **Audio Analysis provider (e.g., Smart Fades)** enabled in Music Assistant for beat, downbeat,
  tempo, key, and energy sync (otherwise Beat SFX stays silent unless `untracked_behavior` is set
  to `default_bpm`).
- **Continuous Stream (Flow Mode)** enabled on the target player so Music Assistant's queue
  overlay mixer can blend Beat SFX into normal playback.
- **Radio / non-track streams** do not receive beat analysis; set `untracked_behavior` to
  `default_bpm` if you want Beat SFX to play on radio or podcast streams.

## Built-in Sound Packs

| ID | Name | Description |
| --- | --- | --- |
| `sleigh_bells` | Sleigh Bells | Warm, resonant sleigh bells on eighth notes with accented beats 1 and 3. |
| `thunderstorm` | Thunderstorm | Beat-synced raindrops, tin-roof pings, puddle splashes, and rolling thunderclaps on big moments. |

## Installation

### Community Catalog (once released)

Publish a release (for example `v0.1.0`) and submit it to the
[Music Assistant Community Catalog](https://github.com/music-assistant/community-catalog).
Once admitted, install **Beat SFX** from Music Assistant under **Settings -> Community Providers**.

### Local Development / Manual Testing

Copy or clone `beat_sfx/` into your Music Assistant server's development providers folder, restart
the server, and add **Beat SFX** under **Settings -> Music sources**. No extra Python dependencies
are required because `numpy` ships with Music Assistant.

## Usage & Setup Notes

1. **Continuous Stream (Flow Mode) is required.** Music Assistant's queue audio overlay mixes into
   continuous flow streams (and radio streams). Enable Continuous Stream / Flow Mode on your target
   player before enabling an overlay.
2. **Select a Beat SFX pack as the queue's audio overlay source** and adjust overlay volume as
   desired.
3. **Single-queue-per-pack caveat.** Music Assistant does not pass `queue_id` or `player_id` into
   `get_stream_details()` for audio overlays. Each pack binds to the active playing queue whose
   overlay selects that pack (avoid enabling the exact same pack on multiple players at once).
4. **Live HTTP WAV transport.** Music Assistant's overlay mixer accepts `StreamType.HTTP` and
   `StreamType.LOCAL_FILE` (not `StreamType.CUSTOM`). Beat SFX registers dynamic routes under
   `<streamserver>/beat_sfx/stream/<pack_id>.wav` and emits a sub-millisecond ~20 kHz gate pulse at
   sample 0 to disarm FFmpeg's `silenceremove=start_periods=1:start_threshold=-40dB` filter so beat
   alignment is preserved.

## Configuration

| Setting | Default | Description |
| --- | --- | --- |
| `phase_offset_ms` | `0` | Sync offset (`-2000` to `2000` ms). **Positive values play hits earlier** relative to the track clock to compensate for downstream buffer delay; negative values delay hits. |
| `master_gain_pct` | `70` | Overall output trim (`10` to `100`%) applied before the queue overlay volume. |
| `enable_key_sync` | `true` | Tune harmonic synth layers (custom `key_sync: true` layers) to the track's detected musical key when available. |
| `enable_dynamic_volume` | `true` | Match overlay level to track loudness (LUFS) and real-time energy (RMS), fading out during quiet intros, breakdowns, and fade-outs. |
| `enable_vocal_ducking` | `true` | Gently lower overlay volume when vocals are active so effects stay out of the singer's way. |
| `enable_adaptive_density` | `true` | Thin weak off-beat hits during quiet verses and bring in the full groove during energetic choruses. |
| `enable_tone_match` | `true` | Warm bright effects on dark tracks using spectral centroid and trim high-end overlap during cymbal-heavy sections. |
| `enable_humanization` | `true` | Add subtle per-hit pitch, velocity, stereo drift, and 4-bar phrase downbeat emphasis (keeping key-synced layers in tune). |
| `untracked_behavior` | `silent` | `silent` fades out cleanly when a track has no BPM/beat analysis; `default_bpm` plays a steady grid using `default_bpm`. |
| `analysis_prefetch` | `next` | How far ahead to pre-analyze upcoming tracks (1 at a time): `off` (current track only), `next` (current + next track), or `endless` (full remaining queue for local/non-streaming tracks). Online streaming providers are capped at the next track to comply with Community Catalog rules and avoid extra load on online services, with an automatic 5-minute backoff on rate limits. |
| `default_bpm` | `120` | Tempo (`40` to `240` BPM) used when `untracked_behavior` is `default_bpm`. |
| `custom_packs_dir` | `""` | Optional local read-only folder containing custom JSON and `.wav` sound packs. |

## Custom Sound Pack Format (v1)

Place custom `.json` pack files (plus any referenced `.wav` samples) inside `custom_packs_dir`.
Paths are strictly confined to the pack's own directory (absolute paths and `..` traversal are
rejected). Colliding IDs are automatically namespaced with `custom_`.

```json
{
  "schema_version": 1,
  "id": "my_claps",
  "name": "My Claps",
  "description": "Custom WAV claps on beats 2 and 4.",
  "bpm_bounds": { "min": 75, "max": 145 },
  "humanize_ms": 5,
  "layers": [
    {
      "type": "sample",
      "subdivision": 1,
      "pattern": [0.0, 1.0, 0.0, 1.0],
      "samples": {
        "accent": ["clap_hard_1.wav", "clap_hard_2.wav"],
        "normal": ["clap_soft_1.wav"]
      },
      "pan": 0.0,
      "gain": 0.65
    }
  ]
}
```

Supported synth engines for `"type": "synth"` layers: `sleigh_bells`, `fm_bell` (with optional
`"preset": "cowbell"` or `"woodblock"`), `drum_808` (`kick`, `clap`, `snare`, `shaker`, `hat`),
`osc_adsr` (`sine`, `triangle`, `square`, `saw`, `theremin`), `noise_bed` (`pink`, `brown`, optional
`crackle`), `rain_pulse`, and `thunder`.

## Standalone Audition Script

Preview DSP packs directly without starting Music Assistant:

```bash
uv run --no-project --with numpy python scripts/render_demo.py \
  --pack sleigh_bells --bpm 120 --bars 8 --out sleigh_120.wav

uv run --no-project --with numpy python scripts/render_demo.py \
  --all --bpm 120 --bars 8

uv run --no-project --with numpy python scripts/render_demo.py \
  --pack sleigh_bells --bpm 120 --mix-with input.wav --out mixed.wav
```

## Development & Tests

On Linux/macOS (or in the dev container / GitHub Actions CI):

```bash
uv sync
uv run pytest
uv run ruff check --no-fix .
uv run ruff format --check .
uv run mypy
uv run codespell
```

## License

Apache-2.0
