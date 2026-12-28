# Implementation Plan: Beat SFX (`ma-beat-sfx`)

Build **Beat SFX**, a Music Assistant Community Catalog provider that generates real-time, BPM-synced (and optionally key-matched) rhythmic audio overlays—starting with synthesized sleigh bells, expanding to additional synth presets and user-supplied `.wav` sample packs.

## 1. Identity & Repository Setup

Start from `music-assistant/community-provider-template` and run:
```bash
uv run python scripts/rename.py beat_sfx
uv lock
rm scripts/rename.py

```

| Field | Value |
| --- | --- |
| GitHub repo | `ma-beat-sfx` |
| `domain` (`manifest.json`) | `beat_sfx` |
| `name` (`manifest.json`) | `Beat SFX` |
| `description` | `Add BPM-synced sleigh bells, sound effects, and key-matched synth layers to any song.` |
| `type` | `music` (confirm overlay compatibility in Phase 0) |
| `provides` | `["sound_effect"]` |
| `stage` | `"alpha"` |
| License | Open-source (Apache-2.0 or MIT, matching template) |

**Scope (v1):**

* Synthesized rhythmic SFX with zero external audio asset licensing risk (sleigh bells first).
* Hybrid JSON sound pack format supporting both `synth` and `sample` (`.wav`) layers.
* Key-matched synthesis using Music Assistant's stored `musical_key` when available.
* Beat/downbeat grid alignment using Music Assistant's stored Audio Analysis (`bpm`, `beats`, `downbeats`) plus a user-configurable millisecond phase offset slider.
* Optional read-only custom packs directory so users can add their own JSON + `.wav` packs without modifying provider code.
* Standalone CLI demo renderer (`scripts/render_demo.py`) so humans can audition the DSP output directly.

**Out of scope (v1 — defer to v2):**

* Real-time audio beat tracking on unanalyzed streams/radio (e.g., aubio/librosa).
* Built-in web UI pack editor / uploader.
* Downloading packs from remote URLs at runtime.
* Heavy or OS-dependent synth libraries (`pyfluidsynth`, `tinysoundfont`, etc.).

---

## 2. Hard Constraints (Community Catalog Compliance)

Follow every rule from `music-assistant/community-provider-template` (`AGENTS.md`) and `music-assistant/community-catalog`:

1. **Never block the event loop.** Wrap all CPU-bound NumPy pre-rendering, `.wav` file decoding, resampling, and directory scanning in `asyncio.to_thread(...)`.
2. **Never write into the provider's own folder.** Custom pack directories are strictly read-only. Store any transient cache (if needed at all) in memory or inside MA's approved storage path.
3. **Minimal, wheel-only `requirements`.** Target **zero** extra packages if `numpy` is already importable from the server runtime (verify in Phase 0 how isolated community requirements interact with server-provided `numpy` and `mypy`). Never add packages requiring source builds or OS libraries.
4. **Forbidden `manifest.json` keys:** Do **not** include `tier`, `icon_images`, or `has_setup_flow` (the server populates these automatically).
5. **No dynamic remote code or outbound telemetry.** All synthesis and sample loading is 100% local and offline.
6. **Code style:** Follow MA server conventions—full type hints, Sphinx docstrings with `:param:`, multi-line docstring summary on the line after opening quotes, concise comments only where logic is non-obvious.
7. **Quality gates (all must pass before completion):**
* `uv run pytest`
* `uv run ruff check .`
* `uv run ruff format .`
* `uv run mypy`
* `uv run codespell`
* Keep `.github/workflows/ci.yml` configured with `music-assistant/community-catalog/.github/workflows/check-provider.yml@main` pointing at `folder: beat_sfx`.



---

## 3. Phase 0: Mandatory API Discovery Gate

Before implementing provider integration code, inspect the pinned `music-assistant` package installed in the dev container and record the exact signatures in a short `docs/api-notes.md` (or PR/commit summary). **Do not guess internal method names or event payloads.**

Inspect:

1. **Reserved domain check:** Verify `beat_sfx` is absent from `music-assistant/community-catalog/reserved_domains.json`.
2. **Reference provider:** Read `music_assistant/providers/ambient_sounds/` (exact class, `SUPPORTED_FEATURES`, `get_sound_effects` / browsing methods, `get_stream_details`, `get_audio_stream`, `StreamDetails` fields, and `builtin://sound_effect/...` or equivalent URI handling).
3. **Demo provider template:** Check `music_assistant/providers/_demo_music_provider/` for required abstract methods and return types.
4. **Audio overlay pipeline:** Read:
* `music_assistant/controllers/player_queues/controller.py` and `tests/controllers/player_queues/test_set_overlay.py`
* `music_assistant/controllers/streams/audio.py` and `music_assistant/controllers/streams/controller.py`
* Confirm:
* Does queue overlay consume `MediaType.SOUND_EFFECT` items from a `MusicProvider`, a `PluginProvider` with `AUDIO_SOURCE`, or both? (If `SOUND_EFFECT` requires `MusicProvider`, keep `type: "music"`; adjust only if the server requires `plugin`.)
* Expected raw PCM format (`sample_rate`, `channels`, `sample_format` / `ContentType`, chunk size/duration).
* How/whether the active `queue_id` or `player_id` is passed into `get_stream_details` / `get_audio_stream` when multiple players run overlays concurrently.
* Whether overlay playback forces or requires Continuous Stream (flow mode) and how seeking/pausing affects the overlay stream.




5. **Audio Analysis read API:** Read `music_assistant/controllers/streams/audio_analysis.py` and `music_assistant/models/audio_analysis.py`.
* Find the exact internal Python method to fetch stored per-track features including `beats`, `downbeats`, `bpm`, and `musical_key` (or Camelot notation / key object).
* Check priority merging across providers and behavior when a track has never been analyzed (returns `None` or missing fields).


6. **Playback events & time tracking:** Check `EventType` values and `PlayerQueue` fields for:
* Detecting track transitions (currently playing `QueueItem` -> source `item_id` + `provider_instance_id_or_domain`).
* Reading current `elapsed_time` and `elapsed_time_last_updated` (plus play/pause/stop/seek state).


7. **Config entries & runtime dependencies:** Confirm `ConfigEntry` APIs, `ConfigEntryType` options (range sliders/integers, booleans, selects, strings), `on_unload()` cleanup, and whether `numpy` is guaranteed in the MA server environment.

---

## 4. Target Directory Layout

```text
ma-beat-sfx/
├── .github/workflows/ci.yml        # Template CI + catalog check workflow
├── pyproject.toml                  # Updated by scripts/rename.py
├── README.md                       # Setup, presets, flow-mode & offset notes, custom pack format
├── PLAN.md
├── scripts/
│   └── render_demo.py              # Standalone NumPy + wave CLI audition script
├── beat_sfx/
│   ├── __init__.py                 # MusicProvider entry point, setup(), ConfigEntries, event tracking
│   ├── manifest.json
│   ├── strings.json
│   ├── icon.svg                    # Simple clean monochrome-friendly bell/waveform SVG
│   ├── const.py                    # Constants, config keys, default audio format
│   ├── models.py                   # Dataclasses: TrackTiming, PackDefinition, LayerDef, RenderBuffer
│   ├── music_theory.py             # Key/Camelot parser, scale intervals, degree -> Hz
│   ├── synth.py                    # Pure-NumPy DSP engines (sleigh bells, FM bell, 808 drum, osc, noise)
│   ├── packs.py                    # Built-in + read-only custom pack loader, validator, WAV resampler
│   ├── scheduler.py                # Dual-mode beat/downbeat grid scheduler, phase sync, soft-clip mixer
│   ├── stream.py                   # Async PCM chunk generator tying TrackTiming + scheduler together
│   └── packs/                      # Built-in JSON packs (pure synth, zero bundled WAVs in v1)
│       ├── sleigh_bells.json
│       ├── festive_chimes.json
│       ├── more_cowbell.json
│       ├── stadium_claps.json
│       ├── lofi_shaker.json
│       └── metronome.json
└── tests/
    ├── conftest.py                 # pytest_plugins = ["music_assistant.testing"]
    ├── test_music_theory.py
    ├── test_synth.py
    ├── test_packs.py
    ├── test_scheduler.py
    └── test_provider.py            # Manifest/strings/icon checks + server fixture load/stream test

```

*(Note: Verify in Phase 0 whether `scripts/rename.py` keeps the provider at `beat_sfx/` or `provider/` and match `.github/workflows/ci.yml` accordingly.)*

---

## 5. Module Specifications

### 5.1 `beat_sfx/manifest.json` & `strings.json`

* Populate required fields per MA manifest docs (`type`, `domain`, `name`, `description`, `codeowners`, `stage`, `requirements`, `documentation`, `support_url`, `provides`, `multi_instance: false`).
* Omit `tier`, `icon_images`, and `has_setup_flow`.
* Put all English labels, descriptions, and config entry names/descriptions in `strings.json`.

### 5.2 `beat_sfx/music_theory.py`

* Parse common key representations returned by MA Audio Analysis (e.g., `"C major"`, `"Am"`, `"F# minor"`, `"Bb"`, Camelot `"8A"`/`"8B"` if applicable).
* Map scale degrees (`"1"`, `"b3"`, `"3"`, `"4"`, `"5"`, `"b7"`, `"7"`, plus optional octave suffixes like `"1+1"` or `"5-1"` and `null` for rests) to frequency in Hz using A4 = 440 Hz.
* Return `None` cleanly for unknown/unparsable keys so `key_sync: true` layers mute instead of playing out of key.

### 5.3 `beat_sfx/synth.py` (Pure NumPy, zero extra deps)

All generators return 1D or 2D `np.float32` buffers at the target `sample_rate` (mono internal, stereo panned during mixing) normalized sensibly below `1.0`. Use explicit `np.random.Generator` instances for deterministic testing.

1. **`sleigh_bells` (stochastic modal synthesis):**
* Generate 15–30 staggered micro-impacts distributed over a configurable shake window (`shake_ms`, default ~70–95 ms, scaling shorter at high BPM so fast tempos never smear).
* Apply a **pre-shake ramp-in envelope** (~20–35 ms rising lead-in peaking at the nominal beat anchor, followed by a crisp decay tail). Expose `anchor_offset_samples` on the rendered buffer so the scheduler places the *peak* (not the start of the pre-shake!) right on the beat.
* Excite 5–8 inharmonic metallic resonances predominantly in **2.5 kHz–10 kHz** (strong shimmer 4–8 kHz) with randomized slight detuning/amplitudes per hit (e.g., ratios around `1.0`, `1.53`, `2.14`, `2.89`, `3.67`, plus light high-passed noise transient for metal-on-metal click).
* Support an `accent` parameter (0.0–1.0) adjusting collision density, brightness, and amplitude.
* Pre-render a round-robin pool (e.g., 8–12 unique randomized hits per accent tier) on track/BPM change in `asyncio.to_thread` to guarantee organic non-robotic variation at near-zero runtime CPU cost.


2. **`fm_bell`:**
* 2-operator FM (carrier + modulator at configurable `ratio`, `mod_index`, `mod_decay_ms`, `decay_ms`).
* Supports tubular bells, chimes, glockenspiel, cowbell (dual inharmonic square/FM blend around ~540 Hz + ~800 Hz bandpass-shaped), and woodblock/metronome clicks.


3. **`drum_808`:**
* Sub-modes: `kick` (pitch-swept sine), `snare`/`clap` (multi-burst staggered bandpass noise + optional tone body), `shaker`/`hat` (high-pass/band-pass shaped noise bursts with attack/decay).


4. **`osc_adsr`:**
* `sine`, `triangle`, `square`, `saw` oscillators with linear/exponential ADSR envelope (supports soft practice clicks, synth pulses, bass accents).


5. **`noise_bed`:**
* Continuous stateful generator (not one-shot) producing filtered pink/brown noise and optional sparse vinyl crackle impulses without audible loop seams.



### 5.4 `beat_sfx/packs.py` (Unified Hybrid Pack Schema)

Support loading built-in packs from `beat_sfx/packs/*.json` and optional custom packs from `custom_packs_dir` (read-only).

**Pack JSON schema (v1):**

```json
{
  "schema_version": 1,
  "id": "festive_chimes",
  "name": "Sleigh Bells + Chimes (In Key)",
  "description": "Synthesized sleigh bells paired with key-matched FM chimes.",
  "bpm_bounds": { "min": 75, "max": 145 },
  "humanize_ms": 6,
  "layers": [
    {
      "type": "synth",
      "engine": "sleigh_bells",
      "subdivision": 2,
      "pattern": [1.0, 0.42, 0.85, 0.42, 0.95, 0.42, 0.85, 0.42],
      "pan": 0.1,
      "gain": 0.75,
      "params": {
        "shake_ms": 80,
        "pre_shake_ms": 28,
        "brightness": 0.75
      }
    },
    {
      "type": "synth",
      "engine": "fm_bell",
      "key_sync": true,
      "subdivision": 1,
      "pattern": [0.9, 0.0, 0.55, 0.0],
      "notes": ["1", null, "5", null],
      "octave": 5,
      "pan": -0.15,
      "gain": 0.3,
      "params": {
        "ratio": 2.76,
        "mod_index": 3.2,
        "decay_ms": 850
      }
    },
    {
      "type": "sample",
      "subdivision": 1,
      "pattern": [0.0, 1.0, 0.0, 1.0],
      "samples": {
        "accent": ["clap_hard_1.wav", "clap_hard_2.wav"],
        "normal": ["clap_soft_1.wav"]
      },
      "pan": 0.0,
      "gain": 0.6
    }
  ]
}

```

*(In the built-in `festive_chimes.json`, omit the `sample` layer since v1 built-in packs ship pure synth with zero WAV files.)*

**Validation & safety rules:**

* Validate schema version, numeric bounds (`subdivision` in `1..8`, `bpm_bounds.min < max`, gains `0.0..2.0`, `humanize_ms` `0..30`, valid `engine` names).
* For `sample` layers, resolve relative paths strictly inside that pack's directory (`Path.resolve().is_relative_to(pack_dir)` — reject `..` / symlinks escaping the folder).
* Load `.wav` files (PCM 16/24/32-bit or float32) via Python stdlib `wave` + `numpy` (avoid `scipy`/`soundfile` dependencies); resample linearly (or windowed-sinc via NumPy) to the engine sample rate, convert mono/stereo cleanly.
* If a custom pack is malformed or has missing WAVs, log a clear warning and skip that pack without breaking built-in packs or provider startup.
* If a custom pack ID collides with a built-in pack ID, either namespace custom IDs (e.g., `custom_<id>`) or document override precedence explicitly.

**Built-in starter packs (`beat_sfx/packs/`):**

1. `sleigh_bells.json` — Sleigh Bells (8th notes, accented beats 1 & 3, subtle humanization, `bpm_bounds: 75..145`).
2. `festive_chimes.json` — Sleigh Bells + In-Key Chimes (`sleigh_bells` + `fm_bell`, `key_sync: true`, scale degrees `"1"` & `"5"`).
3. `more_cowbell.json` — More Cowbell (quarter notes `[1.0, 0.75, 0.9, 0.75]`, metallic dual-tone `fm_bell` preset).
4. `stadium_claps.json` — Stadium Claps (backbeat 2 & 4, staggered multi-burst `drum_808` clap).
5. `lofi_shaker.json` — Lo-Fi Shaker (16th-note groove + quiet pink/vinyl `noise_bed`).
6. `metronome.json` — Practice Metronome (high woodblock on downbeat, low on other beats; works in 3/4, 4/4, 6/8 via `downbeats` reset).

### 5.5 `beat_sfx/scheduler.py` & `beat_sfx/stream.py`

**BPM folding:**

* Fold raw track BPM by powers of 2 until `bpm_bounds.min <= effective_bpm <= bpm_bounds.max` (guard against invalid `bpm <= 0` or `NaN` and cap iterations).

**Dual-mode timing:**

1. **Beat-grid mode** (preferred when `beats` array is non-empty and monotonic):
* Interpolate subdivisions evenly between consecutive beat timestamps `[beats[i], beats[i+1]]`.
* When a beat timestamp matches an entry in `downbeats` (within tolerance, e.g., 30 ms), reset the pattern step index to `0` so 3/4 waltzes and odd meters stay anchored on beat 1.
* Extrapolate before `beats[0]` and after `beats[-1]` using `60 / effective_bpm`.


2. **BPM-only mode** (when `bpm` is valid but `beats` is missing/empty):
* Place beats at `k * (60 / effective_bpm)` anchored to track elapsed `0.0`.


3. **Unanalyzed track fallback:**
* Read `untracked_behavior`:
* `"silent"` (default): output smooth silence (fade out cleanly if previously playing).
* `"default_bpm"`: run a steady beat grid at `default_bpm` (with `key_sync` layers muted).





**Pre-shake anchor placement:**

* For hits with `anchor_offset_samples > 0` (like `sleigh_bells`), schedule the buffer start at `hit_sample - anchor_offset_samples` so the perceptual peak lands squarely on the beat timestamp.

**Phase offset, drift & seek handling:**

* Apply `phase_offset_ms` (`track_pos_sec = elapsed_sec + phase_offset_ms / 1000.0`).
* Remember the sign convention in `strings.json` and `README.md` (positive = bells play earlier relative to track clock to compensate for downstream buffer delay, or vice versa—verify intuitively in testing and document clearly).
* Smoothly re-anchor when paused/resumed, when a track changes, or when `|internal_pos - reported_pos| > 0.12s` (seek/drift). Apply a short fade-out/in ramp (5–15 ms) on hard cuts to eliminate audible clicks.
* Track active overlapping voices in a lightweight list of `(buffer, cursor_idx, pan_l, pan_r, gain)`. Accumulate in `float32` stereo, apply `master_gain`, soft-clip cleanly with `np.tanh`, and quantize to the target output PCM format (e.g., `s16le` stereo).

**Concurrency / multi-player safety:**

* Isolate scheduler state per active stream session (do not share mutable voice lists across streams).
* Phase 0 confirmed `StreamsAudio._resolve_overlay_input()` calls `get_stream_details(mapping.item_id, MediaType.SOUND_EFFECT)` with **no** `queue_id` or `player_id`. Bind each stream by inspecting `self.mass.player_queues` for active queues with `overlay_enabled=True` and matching `overlay_source` (`provider == self.instance_id`, `item_id == pack_id`), and document the single-queue-per-pack caveat clearly.

**Overlay transport & FFmpeg `silenceremove` quirk (Phase 0 discovery):**

* `StreamsAudio._resolve_overlay_input()` accepts only `StreamType.LOCAL_FILE` and `StreamType.HTTP` and **never** calls `get_audio_stream()`. Serve the live overlay over `StreamType.HTTP` via a dynamic route registered on `self.mass.streams.register_dynamic_route(...)` (`self.mass.streams.base_url`), returning an endless live RIFF/WAV PCM stream (`Content-Type: audio/wav`, streaming/unknown data length). Unregister the route in `unload()`.
* `_build_overlay_mixer()` passes `-reconnect 1 -reconnect_delay_max 10 -reconnect_streamed 1` and `-stream_loop -1` for `http*` inputs, so the HTTP stream must remain open continuously until the client disconnects.
* `_build_overlay_mixer()` also prepends `silenceremove=start_periods=1:start_threshold=-40dB,`. Emit a brief non-silent gate-opener at sample 0 (e.g., a sub-millisecond ~20 kHz pulse slightly above `-40 dB`) so `start_periods=1` permanently disarms silence trimming at `t = 0` without an audible click.

**Audio Analysis read API (Phase 0 discovery):**

* Read stored features via `await self.mass.streams.audio_analysis.get_audio_analysis(item_id, provider_instance_id_or_domain, media_type=MediaType.TRACK, priority=None) -> AudioAnalysisData | None`.
* `AudioAnalysisData` exposes `bpm`, `beats`, `downbeats`, `beats_per_bar`, `key`, and `mode` (plus `as_audio_metadata()` / `camelot_key(key, mode)`).

### 5.6 `beat_sfx/__init__.py` (Provider & ConfigEntries)

* Expose `setup(mass, manifest, config)` returning `BeatSfxProvider`.
* Register the live WAV dynamic route in `loaded_in_mass()` and unregister it in `unload()`.
* Config entries (`get_config_entries`; omit `label`, which the server populates from `strings.json`):
* `phase_offset_ms` (`INTEGER`, default `0`, range `-2000`..`2000`): audio overlay sync calibration.
* `master_gain_pct` (`INTEGER`, default `70`, range `10`..`100`): overall output trim before overlay volume.
* `enable_key_sync` (`BOOLEAN`, default `True`): enable/disable key-matched synth layers.
* `untracked_behavior` (`STRING` select via `options`: `"silent"` / `"default_bpm"`, default `"silent"`).
* `default_bpm` (`INTEGER`, default `120`, range `40`..`240`).
* `custom_packs_dir` (`FOLDER`, default `""`): optional local read-only folder of custom sound packs (with text-field fallback on clients without a folder picker).


* Subscribe to MA playback/queue events on load; clean up all listeners, cached tasks, and active streams in `unload()`.
* On track change: kick off background `asyncio.to_thread` pre-rendering for the new track's BPM/key; swap the voice bank atomically once ready without stalling PCM chunk yields.

---

## 6. Standalone Audition Script (`scripts/render_demo.py`)

Create a self-contained CLI tool (depends only on `numpy` + Python stdlib `wave` + `argparse`) that imports `synth.py`, `packs.py`, and `scheduler.py` directly (no MA server needed):

```bash
uv run python scripts/render_demo.py --pack sleigh_bells --bpm 120 --bars 8 --out sleigh_120.wav
uv run python scripts/render_demo.py --pack festive_chimes --bpm 112 --key "G minor" --bars 8 --out chimes_gm.wav
uv run python scripts/render_demo.py --pack sleigh_bells --bpm 120 --mix-with input.wav --out mixed.wav

```

This lets the developer tune sleigh-bell resonance frequencies, pre-shake timing, brightness, and mix level with their own ears before running the full MA server.

---

## 7. Verification & Testing Plan

1. **Unit tests (`tests/test_music_theory.py`):**
* Parsing major/minor/sharps/flats/Camelot keys; unknown inputs return `None`.
* Scale degree -> Hz accuracy (A4=440, C major 1/5, F# minor b3/5, octave shifts).


2. **Unit tests (`tests/test_synth.py`):**
* All engines return finite `float32` buffers (no `NaN`/`Inf`), expected length, peak <= 1.0.
* `sleigh_bells` shows pre-shake energy ramping before `anchor_offset_samples` and dominant spectral energy in 2.5–10 kHz.
* Two consecutive sleigh-bell pool renders differ (stochastic variation, not identical copies).


3. **Unit tests (`tests/test_packs.py`):**
* All 6 built-in packs load and validate cleanly.
* Invalid JSON, bad subdivision, and `../` path traversal attempts are safely rejected/skipped.
* Temp `.wav` round-trip (mono 22.05 kHz -> stereo 48 kHz) succeeds cleanly.


4. **Unit tests (`tests/test_scheduler.py`):**
* BPM folding (170 BPM -> 85 BPM for `75..145` bounds; 50 BPM -> 100 BPM).
* 4/4 beat placement accuracy and 3/4 `downbeats` reset accuracy.
* `anchor_offset_samples` aligns sleigh bell peak within <= 1 ms of beat timestamp.
* `phase_offset_ms` shifts hit positions accurately in both directions.
* Seek jump (> 120 ms) re-anchors smoothly; pause fades to exact silence; unanalyzed track respects `silent` vs `default_bpm`.
* Concurrent heavy voices soft-clip without integer wraparound.


5. **Integration tests (`tests/test_provider.py`):**
* Template checks for `manifest.json`, `strings.json`, `icon.svg`, `requirements`.
* Boot real `mass` fixture from `music_assistant.testing`, verify `beat_sfx` loads, lists all built-in packs, returns valid `StreamDetails`, yields properly formatted PCM chunks without blocking the event loop, and unloads cleanly.



---

## 8. Execution Milestones

Execute sequentially and keep tests green at each milestone:

1. **Milestone 1 — Discovery & Scaffolding:** Complete Phase 0 discovery, document exact server APIs, rename template to `beat_sfx`, write `manifest.json`, `strings.json`, `icon.svg`.
2. **Milestone 2 — DSP & Standalone Audition:** Implement `music_theory.py`, `synth.py`, `packs.py` (with `sleigh_bells.json` + remaining 5 built-in packs), and `scripts/render_demo.py`. Run unit tests and render demo `.wav` files.
3. **Milestone 3 — Scheduler & PCM Engine:** Implement `scheduler.py` and `stream.py` with dual-mode beat/downbeat grid, phase offset, seek/pause smoothing, and soft-clip mixing. Run scheduler unit tests.
4. **Milestone 4 — Music Assistant Provider Integration:** Implement `__init__.py` using verified Phase 0 APIs, wire `ConfigEntry` settings, queue/analysis event tracking, background pre-rendering, and full `mass` integration tests.
5. **Milestone 5 — Polish & Release Readiness:** Write concise `README.md` (covering installation, Continuous Stream / flow mode requirement, phase-offset tuning, and custom `.wav` pack format). Run all CI checks (`pytest`, `ruff check`, `ruff format --check`, `mypy`, `codespell`). Confirm clean state ready for GitHub release `v0.1.0` and Community Catalog submission.
