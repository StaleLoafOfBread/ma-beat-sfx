"use strict";

const SAMPLE_RATE = 44100;
const PY_MODULES = [
  "audio_analysis.py",
  "const.py",
  "models.py",
  "music_theory.py",
  "packs.py",
  "scheduler.py",
  "synth.py",
];

const state = {
  pyodide: null,
  audioCtx: null,
  sfxSource: null,
  musicSource: null,
  dryGainNode: null,
  wetGainNode: null,
  uploadedAudioBuffer: null,
  packs: {},
};

const els = {
  dot: document.getElementById("status-dot"),
  status: document.getElementById("status-text"),
  packSelect: document.getElementById("pack-select"),
  packFile: document.getElementById("pack-file"),
  packJson: document.getElementById("pack-json"),
  bpmInput: document.getElementById("bpm-input"),
  keyInput: document.getElementById("key-input"),
  barsInput: document.getElementById("bars-input"),
  musicSelect: document.getElementById("music-select"),
  musicFileWrap: document.getElementById("music-file-wrap"),
  musicFile: document.getElementById("music-file"),
  dryGain: document.getElementById("dry-gain"),
  wetGain: document.getElementById("wet-gain"),
  dryVal: document.getElementById("dry-val"),
  wetVal: document.getElementById("wet-val"),
  loopToggle: document.getElementById("loop-toggle"),
  renderBtn: document.getElementById("render-btn"),
  stopBtn: document.getElementById("stop-btn"),
  renderMeta: document.getElementById("render-meta"),
};

function setStatus(kind, message) {
  els.dot.className = `dot ${kind}`;
  els.status.textContent = message;
}

function getAudioContext() {
  if (!state.audioCtx) {
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: SAMPLE_RATE,
    });
    state.dryGainNode = state.audioCtx.createGain();
    state.wetGainNode = state.audioCtx.createGain();
    state.dryGainNode.gain.value = Number(els.dryGain.value);
    state.wetGainNode.gain.value = Number(els.wetGain.value);
    state.dryGainNode.connect(state.audioCtx.destination);
    state.wetGainNode.connect(state.audioCtx.destination);
  }
  return state.audioCtx;
}

function stopPlayback() {
  if (state.sfxSource) {
    try {
      state.sfxSource.stop();
    } catch (_err) {
      // Ignore if already stopped.
    }
    state.sfxSource.disconnect();
    state.sfxSource = null;
  }
  if (state.musicSource) {
    try {
      state.musicSource.stop();
    } catch (_err) {
      // Ignore if already stopped.
    }
    state.musicSource.disconnect();
    state.musicSource = null;
  }
  els.stopBtn.disabled = true;
}

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url} (${response.status})`);
  }
  return response.text();
}

async function initPyodideAndPacks() {
  try {
    const pyodide = await loadPyodide();
    setStatus("loading", "Loading NumPy in WebAssembly…");
    await pyodide.loadPackage("numpy");

    setStatus("loading", "Loading Beat SFX Python modules…");
    pyodide.FS.mkdirTree("/app/beat_sfx/packs");

    for (const file of PY_MODULES) {
      const code = await fetchText(`./py/beat_sfx/${file}`);
      pyodide.FS.writeFile(`/app/beat_sfx/${file}`, code);
    }
    const renderDemoCode = await fetchText("./py/render_demo.py");
    pyodide.FS.writeFile("/app/render_demo.py", renderDemoCode);

    await pyodide.runPythonAsync(`
import sys, types
sys.path.insert(0, "/app")
pkg = types.ModuleType("beat_sfx")
pkg.__path__ = ["/app/beat_sfx"]
sys.modules["beat_sfx"] = pkg
import json
import numpy as np
from pathlib import Path
from beat_sfx.packs import load_pack_file
from beat_sfx.music_theory import parse_musical_key
from beat_sfx.scheduler import fold_bpm
from render_demo import DemoOptions, render_pack_demo

def render_pack_json(pack_json: str, bpm: float, key_text: str, bars: int, sample_rate: int):
    pack_path = Path("/app/beat_sfx/packs/_preview.json")
    pack_path.write_text(pack_json, encoding="utf-8")
    pack = load_pack_file(pack_path)
    musical_key = parse_musical_key(key_text) if key_text.strip() else None
    options = DemoOptions(
        bpm=float(bpm),
        bars=int(bars),
        sample_rate=int(sample_rate),
        musical_key=musical_key,
        master_gain=0.85,
        seed=42,
    )
    audio = render_pack_demo(pack, options)
    effective_bpm = fold_bpm(float(bpm), pack.bpm_bounds) or pack.bpm_bounds.min_bpm
    left = np.ascontiguousarray(audio[:, 0], dtype=np.float32)
    right = np.ascontiguousarray(audio[:, 1], dtype=np.float32)
    return left.tobytes(), right.tobytes(), float(effective_bpm), int(audio.shape[0]), pack.name
`);

    const packList = JSON.parse(await fetchText("./packs/index.json"));
    els.packSelect.innerHTML = "";
    for (const entry of packList) {
      const text = await fetchText(`./packs/${entry.file}`);
      state.packs[entry.id] = text;
      const opt = document.createElement("option");
      opt.value = entry.id;
      opt.textContent = entry.name || entry.id;
      els.packSelect.appendChild(opt);
    }

    if (packList.length > 0) {
      els.packJson.value = state.packs[packList[0].id];
    }

    state.pyodide = pyodide;
    els.packSelect.disabled = false;
    els.renderBtn.disabled = false;
    setStatus("ready", "Ready. Pick a pack and click Render & Play.");
  } catch (err) {
    console.error(err);
    setStatus("error", `Initialization failed: ${err.message}`);
  }
}

function synthesizeDemoBackingBuffer(ctx, bpm, bars) {
  const beatsPerBar = 4;
  const totalBeats = Math.max(1, bars) * beatsPerBar;
  const beatSec = 60 / bpm;
  const durationSec = totalBeats * beatSec;
  const frameCount = Math.max(1, Math.round(durationSec * ctx.sampleRate));
  const buffer = ctx.createBuffer(2, frameCount, ctx.sampleRate);
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);

  // Simple royalty-free I - V - vi - IV style chord progression in G minor.
  const chords = [
    [196.0, 233.08, 293.66],
    [155.56, 196.0, 233.08],
    [130.81, 155.56, 196.0],
    [146.83, 185.0, 220.0],
  ];

  for (let i = 0; i < frameCount; i++) {
    const t = i / ctx.sampleRate;
    const beatPos = t / beatSec;
    const barIdx = Math.floor(beatPos / beatsPerBar);
    const beatInBar = beatPos - barIdx * beatsPerBar;
    const chord = chords[barIdx % chords.length];

    // Soft electric-piano style pad envelope per beat.
    const env = Math.min(1, beatInBar * 18) * Math.exp(-beatInBar * 2.2);
    let padL = 0;
    let padR = 0;
    for (let c = 0; c < chord.length; c++) {
      const f = chord[c];
      const s = Math.sin(2 * Math.PI * f * t) + 0.3 * Math.sin(4 * Math.PI * f * t);
      padL += s * (c === 0 ? 0.5 : 0.35);
      padR += s * (c === 2 ? 0.5 : 0.35);
    }

    // Subtle kick on beats 1 and 3.
    let kick = 0;
    if (beatInBar < 0.25 || (beatInBar >= 2 && beatInBar < 2.25)) {
      const kt = beatInBar >= 2 ? beatInBar - 2 : beatInBar;
      const kEnv = Math.exp(-kt * 16);
      const kFreq = 55 + 95 * Math.exp(-kt * 24);
      kick = Math.sin(2 * Math.PI * kFreq * (kt * beatSec)) * kEnv * 0.45;
    }

    left[i] = Math.tanh(padL * env * 0.14 + kick);
    right[i] = Math.tanh(padR * env * 0.14 + kick);
  }
  return buffer;
}

async function renderAndPlay() {
  if (!state.pyodide) return;
  stopPlayback();

  const ctx = getAudioContext();
  if (ctx.state === "suspended") {
    await ctx.resume();
  }

  const bpm = Number(els.bpmInput.value) || 120;
  const keyText = els.keyInput.value || "";
  const bars = Math.max(2, Math.min(32, Number(els.barsInput.value) || 8));
  const packJson = els.packJson.value;

  setStatus("loading", "Rendering pack in Python (Pyodide)…");
  els.renderBtn.disabled = true;

  try {
    state.pyodide.globals.set("_pack_json", packJson);
    state.pyodide.globals.set("_bpm", bpm);
    state.pyodide.globals.set("_key_text", keyText);
    state.pyodide.globals.set("_bars", bars);
    state.pyodide.globals.set("_sr", ctx.sampleRate);

    const result = await state.pyodide.runPythonAsync(
      "render_pack_json(_pack_json, _bpm, _key_text, _bars, _sr)"
    );
    const [leftBytes, rightBytes, effectiveBpm, frames, packName] = result.toJs();
    result.destroy();

    const leftArr = new Float32Array(
      leftBytes.buffer.slice(leftBytes.byteOffset, leftBytes.byteOffset + leftBytes.byteLength)
    );
    const rightArr = new Float32Array(
      rightBytes.buffer.slice(rightBytes.byteOffset, rightBytes.byteOffset + rightBytes.byteLength)
    );

    const sfxBuffer = ctx.createBuffer(2, frames, ctx.sampleRate);
    sfxBuffer.copyToChannel(leftArr, 0);
    sfxBuffer.copyToChannel(rightArr, 1);

    const startTime = ctx.currentTime + 0.05;
    const loop = els.loopToggle.checked;

    const sfxSource = ctx.createBufferSource();
    sfxSource.buffer = sfxBuffer;
    sfxSource.loop = loop;
    sfxSource.connect(state.wetGainNode);
    state.sfxSource = sfxSource;

    const musicMode = els.musicSelect.value;
    if (musicMode === "demo-chords") {
      const musicBuffer = synthesizeDemoBackingBuffer(ctx, effectiveBpm, bars);
      const musicSource = ctx.createBufferSource();
      musicSource.buffer = musicBuffer;
      musicSource.loop = loop;
      musicSource.connect(state.dryGainNode);
      musicSource.start(startTime);
      state.musicSource = musicSource;
    } else if (musicMode === "upload" && state.uploadedAudioBuffer) {
      const musicSource = ctx.createBufferSource();
      musicSource.buffer = state.uploadedAudioBuffer;
      musicSource.loop = loop;
      musicSource.connect(state.dryGainNode);
      musicSource.start(startTime);
      state.musicSource = musicSource;
    }

    sfxSource.start(startTime);
    els.stopBtn.disabled = false;
    els.renderMeta.textContent = `Rendered "${packName}" • Effective BPM: ${effectiveBpm.toFixed(1)} • ${(
      frames / ctx.sampleRate
    ).toFixed(2)}s @ ${ctx.sampleRate} Hz`;
    setStatus("ready", "Playing.");
  } catch (err) {
    console.error(err);
    setStatus("error", `Render failed: ${err.message}`);
  } finally {
    els.renderBtn.disabled = false;
  }
}

els.packSelect.addEventListener("change", () => {
  const json = state.packs[els.packSelect.value];
  if (json) {
    els.packJson.value = json;
  }
});

els.packFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  els.packJson.value = await file.text();
});

els.musicSelect.addEventListener("change", () => {
  els.musicFileWrap.classList.toggle("hidden", els.musicSelect.value !== "upload");
});

els.musicFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const ctx = getAudioContext();
  const arrayBuf = await file.arrayBuffer();
  state.uploadedAudioBuffer = await ctx.decodeAudioData(arrayBuf);
  setStatus("ready", `Loaded backing track: ${file.name}`);
});

els.dryGain.addEventListener("input", () => {
  els.dryVal.textContent = `${Math.round(Number(els.dryGain.value) * 100)}%`;
  if (state.dryGainNode) {
    state.dryGainNode.gain.value = Number(els.dryGain.value);
  }
});

els.wetGain.addEventListener("input", () => {
  els.wetVal.textContent = `${Math.round(Number(els.wetGain.value) * 100)}%`;
  if (state.wetGainNode) {
    state.wetGainNode.gain.value = Number(els.wetGain.value);
  }
});

els.renderBtn.addEventListener("click", renderAndPlay);
els.stopBtn.addEventListener("click", () => {
  stopPlayback();
  setStatus("ready", "Stopped.");
});

initPyodideAndPacks();
