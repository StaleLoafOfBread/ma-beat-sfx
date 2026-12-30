"""
Standalone CLI audition script for Beat SFX synthesis and packs.

Example usage:
    uv run --no-project --with numpy python scripts/render_demo.py \
        --pack sleigh_bells --bpm 120 --bars 8 --out sleigh_120.wav
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

# Allow standalone runs without music-assistant installed by bypassing beat_sfx/__init__.py.
if importlib.util.find_spec("music_assistant_models") is None and "beat_sfx" not in sys.modules:
    _stub_pkg = types.ModuleType("beat_sfx")
    _stub_pkg.__path__ = [str(REPOSITORY / "beat_sfx")]
    sys.modules["beat_sfx"] = _stub_pkg

from beat_sfx.const import (  # noqa: E402
    DEFAULT_SAMPLE_RATE,
    ENGINE_DRUM_808,
    ENGINE_FM_BELL,
    ENGINE_FORMANT_REED,
    ENGINE_NOISE_BED,
    ENGINE_OSC_ADSR,
    ENGINE_RAIN_PULSE,
    ENGINE_SLEIGH_BELLS,
    ENGINE_THUNDER,
    LAYER_TYPE_SAMPLE,
    MAX_BPM_FOLD_ITERATIONS,
    MS_PER_SECOND,
    SECONDS_PER_MINUTE,
)
from beat_sfx.models import (  # noqa: E402
    BpmBounds,
    LayerDef,
    MusicalKey,
    PackDefinition,
    RenderBuffer,
)
from beat_sfx.music_theory import degree_to_hz, parse_musical_key  # noqa: E402
from beat_sfx.packs import load_packs, load_wav_sample, write_wav_s16le  # noqa: E402
from beat_sfx.synth import (  # noqa: E402
    NoiseBedGenerator,
    render_drum_808,
    render_fm_bell,
    render_formant_reed,
    render_osc_adsr,
    render_rain_pulse,
    render_sleigh_bell_pool,
    render_thunder,
)

_BEATS_PER_BAR = 4
_TAIL_PADDING_SEC = 1.0


@dataclass(frozen=True)
class _RenderContext:
    """Shared timing and synthesis parameters for rendering one demo track."""

    total_beats: int
    beat_sec: float
    effective_bpm: float
    humanize_ms: float
    sample_rate: int
    musical_key: MusicalKey | None
    rng: np.random.Generator


def _fold_bpm(raw_bpm: float, bounds: BpmBounds) -> float:
    """Fold ``raw_bpm`` by powers of two until it falls within ``bounds``."""
    if raw_bpm <= 0.0 or not math.isfinite(raw_bpm):
        return bounds.min_bpm
    bpm = raw_bpm
    for _ in range(MAX_BPM_FOLD_ITERATIONS):
        if bpm < bounds.min_bpm:
            bpm *= 2.0
        elif bpm > bounds.max_bpm:
            bpm *= 0.5
        else:
            break
    return bpm


def _pan_gains(pan: float) -> tuple[float, float]:
    """Compute equal-power stereo panning gains for ``pan`` in ``[-1.0, 1.0]``."""
    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
    return math.cos(angle), math.sin(angle)


def _mix_buffer(
    mix: NDArray[np.float32],
    buf: RenderBuffer,
    anchor_sample: int,
    gain: float,
    pan: float,
) -> None:
    """Accumulate ``buf`` into stereo ``mix`` aligned at ``anchor_sample``."""
    pan_l, pan_r = _pan_gains(pan)
    start = anchor_sample - buf.anchor_offset_samples
    src_start = max(0, -start)
    dst_start = max(0, start)
    available = min(buf.samples.shape[0] - src_start, mix.shape[0] - dst_start)
    if available <= 0:
        return
    src = buf.samples[src_start : src_start + available]
    if src.ndim == 1:
        mix[dst_start : dst_start + available, 0] += src * (gain * pan_l)
        mix[dst_start : dst_start + available, 1] += src * (gain * pan_r)
    else:
        left = src[:, 0]
        right = src[:, 1] if src.shape[1] > 1 else src[:, 0]
        mix[dst_start : dst_start + available, 0] += left * (gain * pan_l)
        mix[dst_start : dst_start + available, 1] += right * (gain * pan_r)


def _render_noise_bed(mix: NDArray[np.float32], layer: LayerDef, ctx: _RenderContext) -> None:
    """Render a continuous noise bed layer across the full buffer."""
    bed = NoiseBedGenerator(
        sample_rate=ctx.sample_rate,
        color=str(layer.params.get("color", "pink")),
        crackle=float(layer.params.get("crackle", 0.0)),
        rng=ctx.rng,
    )
    mono = bed.render_frames(mix.shape[0])
    pan_l, pan_r = _pan_gains(layer.pan)
    mix[:, 0] += mono * (layer.gain * pan_l)
    mix[:, 1] += mono * (layer.gain * pan_r)


def _resolve_layer_freq(layer: LayerDef, step_idx: int, ctx: _RenderContext) -> float | None:
    """Resolve frequency in Hz for a synth hit, or ``None`` if a key-synced hit should mute."""
    if not layer.key_sync:
        return float(layer.params.get("freq_hz", 523.25))
    note = layer.notes[step_idx % len(layer.notes)] if layer.notes else "1"
    return degree_to_hz(ctx.musical_key, note, octave=layer.octave)


def _render_synth_hit(
    layer: LayerDef,
    accent: float,
    freq_hz: float,
    ctx: _RenderContext,
    sleigh_hit: RenderBuffer | None,
) -> tuple[RenderBuffer, float] | None:
    """Synthesize one hit and return ``(buffer, gain_scale)``."""
    buf: RenderBuffer | None = None
    scale = layer.gain
    if layer.engine == ENGINE_SLEIGH_BELLS and sleigh_hit is not None:
        buf, scale = sleigh_hit, layer.gain * accent
    elif layer.engine == ENGINE_FM_BELL:
        buf = render_fm_bell(
            ctx.sample_rate, freq_hz=freq_hz, accent=accent, params=layer.params, rng=ctx.rng
        )
    elif layer.engine == ENGINE_DRUM_808:
        buf = render_drum_808(ctx.sample_rate, accent=accent, params=layer.params, rng=ctx.rng)
    elif layer.engine == ENGINE_OSC_ADSR:
        buf = render_osc_adsr(
            ctx.sample_rate, freq_hz=freq_hz, accent=accent, params=layer.params, rng=ctx.rng
        )
    elif layer.engine == ENGINE_RAIN_PULSE:
        buf = render_rain_pulse(ctx.sample_rate, accent=accent, params=layer.params, rng=ctx.rng)
    elif layer.engine == ENGINE_THUNDER:
        buf = render_thunder(ctx.sample_rate, accent=accent, params=layer.params, rng=ctx.rng)
    elif layer.engine == ENGINE_FORMANT_REED:
        reed_freq = freq_hz if layer.key_sync else None
        buf = render_formant_reed(
            ctx.sample_rate,
            freq_hz=reed_freq,
            accent=accent,
            params=layer.params,
            rng=ctx.rng,
        )
    return (buf, scale) if buf is not None else None


def _pick_sample_hit(
    accent: float,
    sample_accent: list[RenderBuffer],
    sample_normal: list[RenderBuffer],
    rng: np.random.Generator,
) -> RenderBuffer | None:
    """Choose an accent or normal sample buffer for one hit."""
    choices = (
        sample_accent if (accent >= 0.7 and sample_accent) else (sample_normal or sample_accent)
    )
    return choices[int(rng.integers(0, len(choices)))] if choices else None


def _jittered_anchor_sample(step_idx: int, step_sec: float, ctx: _RenderContext) -> int:
    """Compute the sample index for a step anchor with optional humanize jitter."""
    jitter_sec = (
        float(ctx.rng.uniform(-ctx.humanize_ms, ctx.humanize_ms)) / MS_PER_SECOND
        if ctx.humanize_ms > 0.0
        else 0.0
    )
    return round((step_idx * step_sec + jitter_sec) * ctx.sample_rate)


def _render_layer(mix: NDArray[np.float32], layer: LayerDef, ctx: _RenderContext) -> None:
    """Render one pack layer across the timeline into ``mix``."""
    if layer.engine == ENGINE_NOISE_BED:
        _render_noise_bed(mix, layer, ctx)
        return

    sleigh_pool = (
        render_sleigh_bell_pool(
            ctx.sample_rate,
            count=10,
            accent=1.0,
            params={**layer.params, "bpm": ctx.effective_bpm},
            rng=ctx.rng,
        )
        if layer.engine == ENGINE_SLEIGH_BELLS
        else None
    )
    pool_idx = 0
    sample_accent = [load_wav_sample(p, ctx.sample_rate) for p in layer.accent_samples]
    sample_normal = [load_wav_sample(p, ctx.sample_rate) for p in layer.normal_samples]
    step_sec = ctx.beat_sec / layer.subdivision
    steps_per_bar = _BEATS_PER_BAR * layer.subdivision
    pattern_len = len(layer.pattern)
    last_triggered_bar = -10_000

    for step_idx in range(ctx.total_beats * layer.subdivision):
        bar_index = step_idx // steps_per_bar
        if layer.cooldown_bars > 0 and (bar_index - last_triggered_bar) < layer.cooldown_bars:
            continue
        accent = layer.pattern[step_idx % pattern_len]
        if accent <= 0.0:
            continue
        last_triggered_bar = bar_index
        anchor_sample = _jittered_anchor_sample(step_idx, step_sec, ctx)

        if layer.layer_type == LAYER_TYPE_SAMPLE:
            buf = _pick_sample_hit(accent, sample_accent, sample_normal, ctx.rng)
            if buf is not None:
                _mix_buffer(mix, buf, anchor_sample, layer.gain * accent, layer.pan)
            continue

        freq_hz = _resolve_layer_freq(layer, step_idx, ctx)
        if freq_hz is None:
            continue
        sleigh_hit = sleigh_pool[pool_idx % len(sleigh_pool)] if sleigh_pool is not None else None
        if sleigh_pool is not None:
            pool_idx += 1
        rendered = _render_synth_hit(layer, accent, freq_hz, ctx, sleigh_hit)
        if rendered is not None:
            _mix_buffer(mix, rendered[0], anchor_sample, rendered[1], layer.pan)


@dataclass(frozen=True)
class DemoOptions:
    """CLI rendering parameters for :func:`render_pack_demo`."""

    bpm: float
    bars: int
    sample_rate: int
    musical_key: MusicalKey | None
    master_gain: float
    seed: int


def render_pack_demo(pack: PackDefinition, options: DemoOptions) -> NDArray[np.float32]:
    """Render ``options.bars`` measures of ``pack`` into stereo float32 audio."""
    effective_bpm = _fold_bpm(options.bpm, pack.bpm_bounds)
    total_beats = max(1, options.bars) * _BEATS_PER_BAR
    beat_sec = SECONDS_PER_MINUTE / effective_bpm
    duration_sec = total_beats * beat_sec + _TAIL_PADDING_SEC
    total_frames = max(1, round(duration_sec * options.sample_rate))
    mix = np.zeros((total_frames, 2), dtype=np.float32)
    ctx = _RenderContext(
        total_beats=total_beats,
        beat_sec=beat_sec,
        effective_bpm=effective_bpm,
        humanize_ms=pack.humanize_ms,
        sample_rate=options.sample_rate,
        musical_key=options.musical_key,
        rng=np.random.default_rng(options.seed),
    )

    for layer in pack.layers:
        _render_layer(mix, layer, ctx)

    return np.asarray(np.tanh(mix * options.master_gain), dtype=np.float32)


def _overlay_with_wav(
    sfx: NDArray[np.float32], input_wav: Path, sample_rate: int
) -> NDArray[np.float32]:
    """Overlay rendered SFX audio on top of an existing WAV track."""
    backing = load_wav_sample(input_wav, sample_rate).samples
    backing = np.repeat(backing, 2, axis=1) if backing.shape[1] == 1 else backing[:, :2]
    total_frames = max(backing.shape[0], sfx.shape[0])
    out = np.zeros((total_frames, 2), dtype=np.float32)
    out[: backing.shape[0]] += backing
    out[: sfx.shape[0]] += sfx
    return np.asarray(np.tanh(out), dtype=np.float32)


def main() -> int:
    """Parse CLI arguments and write the rendered demo WAV file."""
    parser = argparse.ArgumentParser(description="Render a Beat SFX demo WAV file.")
    parser.add_argument("--pack", default="sleigh_bells", help="Sound pack ID to render.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Render all built-in packs into demo_out/ for quick auditioning.",
    )
    parser.add_argument("--bpm", type=float, default=120.0, help="Target song BPM.")
    parser.add_argument("--key", default=None, help='Optional musical key, e.g. "G minor".')
    parser.add_argument("--bars", type=int, default=8, help="Number of 4/4 bars to render.")
    parser.add_argument("--gain", type=float, default=0.75, help="Master output gain multiplier.")
    parser.add_argument(
        "--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Sample rate in Hz."
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed for reproducible output.")
    parser.add_argument("--custom-packs-dir", default=None, help="Optional custom packs directory.")
    parser.add_argument(
        "--mix-with", default=None, help="Optional backing WAV file to mix under SFX."
    )
    parser.add_argument("--out", default="demo.wav", help="Output WAV file path.")
    args = parser.parse_args()

    packs = load_packs(args.custom_packs_dir)
    if args.all:
        out_dir = REPOSITORY / "demo_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        key_text = args.key or "G minor"
        musical_key = parse_musical_key(key_text)
        options = DemoOptions(
            bpm=args.bpm,
            bars=args.bars,
            sample_rate=args.sample_rate,
            musical_key=musical_key,
            master_gain=args.gain,
            seed=args.seed,
        )
        for pack_id, pack in sorted(packs.items()):
            audio = render_pack_demo(pack, options)
            if args.mix_with:
                audio = _overlay_with_wav(audio, Path(args.mix_with), args.sample_rate)
            out_path = out_dir / f"{pack_id}.wav"
            write_wav_s16le(out_path, audio, args.sample_rate)
            effective_bpm = _fold_bpm(args.bpm, pack.bpm_bounds)
            print(
                f"Wrote {out_path} ({pack.pack_id}, effective_bpm={effective_bpm:.1f}, "
                f"key={key_text}, frames={audio.shape[0]}, sr={args.sample_rate})"
            )
        return 0

    if args.pack not in packs:
        available = ", ".join(sorted(packs))
        print(f"Unknown pack {args.pack!r}. Available: {available}", file=sys.stderr)
        return 1

    pack = packs[args.pack]
    musical_key = parse_musical_key(args.key) if args.key else None
    if args.key and musical_key is None:
        print(
            f"Warning: could not parse key {args.key!r}; key-synced layers muted.", file=sys.stderr
        )

    options = DemoOptions(
        bpm=args.bpm,
        bars=args.bars,
        sample_rate=args.sample_rate,
        musical_key=musical_key,
        master_gain=args.gain,
        seed=args.seed,
    )
    audio = render_pack_demo(pack, options)
    if args.mix_with:
        audio = _overlay_with_wav(audio, Path(args.mix_with), args.sample_rate)

    out_path = Path(args.out)
    write_wav_s16le(out_path, audio, args.sample_rate)
    effective_bpm = _fold_bpm(args.bpm, pack.bpm_bounds)
    print(
        f"Wrote {out_path} ({pack.pack_id}, raw_bpm={args.bpm:.1f}, "
        f"effective_bpm={effective_bpm:.1f}, key={args.key or 'none'}, "
        f"frames={audio.shape[0]}, sr={args.sample_rate})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
