/** Procedural Howler.js sound manager: zero audio files, synthesized to WAV data-URIs on first user gesture. */
import { Howl, Howler } from "howler";
import type { components } from "../api/schema";
import { useSceneStore } from "../store/useSceneStore";

export type MaterialSFX = components["schemas"]["MaterialSFX"];
type UiKind = "press" | "success" | "error" | "stamp";

const SR = 22050, TAU = Math.PI * 2, MASTER_VOL = 0.5, ZOOM_COOLDOWN_MS = 120, MAX_VOICES = 14, STAGGER_MS = 45;
const PENTA = [523.25, 587.33, 659.25, 783.99, 880.0];
const MATERIALS: ReadonlySet<string> = new Set(["paper", "wood", "ceramic", "plant", "fabric", "glass", "pet_cute", "metal"]);

let seed = 1234567;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const lpNoise = (a: number) => { let y = 0; return () => (y += a * (rnd() - y)); };
const hpNoise = (a: number) => { const lp = lpNoise(a); return () => rnd() - lp(); };

function gen(dur: number, fn: (t: number) => number, peak = 0.9): Float32Array {
  const n = Math.max(1, Math.floor(dur * SR)), out = new Float32Array(n);
  let max = 1e-9;
  for (let i = 0; i < n; i++) {
    const t = i / SR, v = fn(t) * Math.min(1, t / 0.002) * Math.min(1, (dur - t) / 0.005);
    out[i] = v; if (Math.abs(v) > max) max = Math.abs(v);
  }
  const g = peak / max;
  for (let i = 0; i < n; i++) out[i] *= g;
  return out;
}

const ping = (freqs: number[], amps: number[], decay: number, dur: number) =>
  gen(dur, (t) => freqs.reduce((s, f, k) => s + amps[k] * Math.sin(TAU * f * t), 0) * Math.exp(-t * decay));

function encodeWav(samples: Float32Array): { uri: string; bytes: number } {
  const dataLen = samples.length * 2, buf = new ArrayBuffer(44 + dataLen), v = new DataView(buf);
  const w = (o: number, str: string) => { for (let i = 0; i < str.length; i++) v.setUint8(o + i, str.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + dataLen, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, dataLen, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
  const bytes = new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, Array.from(bytes.subarray(i, i + 0x8000)));
  return { uri: "data:audio/wav;base64," + btoa(s), bytes: buf.byteLength };
}

function buildSamples(): Record<string, Float32Array> {
  seed = 1234567;
  const nPaper = hpNoise(0.3), nFabric = lpNoise(0.12), nStamp = lpNoise(0.2);
  const S: Record<string, Float32Array> = {
    woodblock: gen(0.08, (t) => { const f = 950 - 250 * Math.min(1, t / 0.03); return (Math.sin(TAU * f * t) + 0.4 * Math.sin(TAU * f * 1.6 * t)) * Math.exp(-t * 60); }),
    zoomTick: gen(0.04, (t) => (Math.sin(TAU * 1300 * t) + 0.3 * rnd()) * Math.exp(-t * 120), 0.7),
    paper: gen(0.09, (t) => nPaper() * Math.exp(-t * 40), 0.8),
    wood: gen(0.09, (t) => (Math.sin(TAU * 420 * t) + 0.3 * Math.sin(TAU * 840 * t)) * Math.exp(-t * 50)),
    ceramic: ping([1850, 2790, 4100], [1, 0.5, 0.2], 32, 0.12),
    plant: gen(0.1, (t) => Math.sin(TAU * (300 + 2000 * t) * t) * Math.exp(-t * 28)),
    fabric: gen(0.12, (t) => nFabric() * Math.min(1, t / 0.02) * Math.exp(-t * 22), 0.7),
    glass: ping([2400, 3600, 5100], [1, 0.6, 0.25], 22, 0.15),
    pet_cute: gen(0.12, (t) => Math.sin(TAU * (650 + 2800 * t + 40 * Math.sin(TAU * 35 * t)) * t) * Math.exp(-t * 16)),
    metal: ping([1230, 1910, 3170], [1, 0.7, 0.4], 24, 0.15),
    uiPress: gen(0.06, (t) => Math.sin(TAU * 700 * t) * Math.exp(-t * 55), 0.8),
    uiSuccess: gen(0.34, (t) => Math.sin(TAU * 659.25 * t) * Math.exp(-t * 14) * 0.8 + (t > 0.11 ? Math.sin(TAU * 987.77 * (t - 0.11)) * Math.exp(-(t - 0.11) * 12) : 0), 0.85),
    uiError: gen(0.16, (t) => (Math.sin(TAU * 170 * t) + 0.25 * Math.sin(TAU * 340 * t)) * Math.exp(-t * 16), 0.8),
    uiStamp: gen(0.2, (t) => Math.sin(TAU * (120 - 70 * Math.min(1, t / 0.12)) * t) * Math.exp(-t * 20) + 0.5 * nStamp() * Math.exp(-t * 70)),
  };
  PENTA.forEach((f, i) => { S["marimba" + i] = gen(0.4, (t) => Math.sin(TAU * f * t) * Math.exp(-t * 8) + 0.3 * Math.sin(TAU * f * 4 * t) * Math.exp(-t * 30) + 0.08 * Math.sin(TAU * f * 9.2 * t) * Math.exp(-t * 90)); });
  return S;
}

const howls: Record<string, Howl> = {};
let totalBytesBuilt = 0, inited = false, unlocked = false, built = false, muted = false, activeVoices = 0, lastZoomTick = -Infinity;
const safe = (fn: () => void) => { try { fn(); } catch { /* audio must never throw */ } };

function unlock(): void {
  if (!unlocked) {
    unlocked = true;
    safe(() => Howler.volume(MASTER_VOL));
    if (!built) {
      built = true;
      safe(() => {
        for (const [key, samples] of Object.entries(buildSamples())) {
          const { uri, bytes } = encodeWav(samples);
          totalBytesBuilt += bytes;
          howls[key] = new Howl({ src: [uri], format: ["wav"], volume: key.startsWith("marimba") ? 0.55 : key === "zoomTick" ? 0.25 : 0.5, preload: true, onloaderror: () => undefined, onplayerror: () => undefined });
        }
      });
    }
  }
  safe(() => void Howler.ctx?.resume());
}

function play(key: string, rate = 1): void {
  const h = !muted && unlocked && activeVoices < MAX_VOICES ? howls[key] : undefined;
  if (!h) return;
  safe(() => {
    const id = h.play();
    if (rate !== 1) h.rate(Math.max(0.5, Math.min(4, rate)), id);
    activeVoices++;
    let done = false;
    const release = () => { if (!done) { done = true; activeVoices = Math.max(0, activeVoices - 1); } };
    h.once("end", release, id); h.once("stop", release, id); setTimeout(release, 1000);
  });
}

function playNotes(n: number, descending: boolean): void {
  if (muted || !unlocked) return;
  const count = Math.max(1, Math.min(12, Math.floor(n)));
  for (let k = 0; k < count; k++) {
    const layer = descending ? count - 1 - k : k;
    setTimeout(() => play("marimba" + (layer % PENTA.length), Math.pow(2, Math.floor(layer / PENTA.length))), k * STAGGER_MS);
  }
}

export const soundManager = {
  init(): void {
    if (inited) return;
    inited = true;
    safe(() => {
      const evs = ["pointerdown", "keydown", "touchstart"] as const;
      if (typeof window !== "undefined") {
        const handler = () => { unlock(); evs.forEach((e) => window.removeEventListener(e, handler, true)); };
        evs.forEach((ev) => window.addEventListener(ev, handler, { capture: true, passive: true }));
      }
      muted = !!useSceneStore.getState().muted;
      useSceneStore.subscribe((s, p) => { if (s.muted !== p.muted) soundManager.setMuted(s.muted); });
      Howler.mute(muted);
    });
  },
  setMuted(m: boolean): void { muted = !!m; safe(() => Howler.mute(muted)); },
  playExpand: (layerCount = 5) => playNotes(layerCount, false),
  playCollapse: (layerCount = 5) => playNotes(layerCount, true),
  playWoodblock: (layerId: number) => play("woodblock", 0.8 + ((Number.isFinite(layerId) ? Math.abs(Math.floor(layerId)) : 0) % 5) * 0.12),
  playMaterial: (sfx: MaterialSFX) => { if (MATERIALS.has(sfx)) play(sfx); },
  playZoomTick(): void {
    if (muted || !unlocked) return;
    const now = performance.now();
    if (now - lastZoomTick >= ZOOM_COOLDOWN_MS) { lastZoomTick = now; play("zoomTick"); }
  },
  playUi: (kind: UiKind) => play({ press: "uiPress", success: "uiSuccess", error: "uiError", stamp: "uiStamp" }[kind]),
  get totalBytes(): number { return totalBytesBuilt; },
};
