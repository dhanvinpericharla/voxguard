// VoxGuard measuring engine, part 5: the same clean-up for every recording, and the phone line.
// Twins of clean_up() and phone_ideal() from Step 2.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { mean, absMax, percentile, bandpassFilter, convolveSame, resample } from "./dsp.js";
import { segments } from "./speech.js";

let BAND = null;
export function telephoneBand(x) {
  BAND ||= bandpassFilter(801, 300, 3400, 8000, 7);
  return convolveSame(x, BAND);
}

// ---------------------------------------------------------------- G.711 mu-law, the standard phone codec
const decode = (c) => {
  c = ~c & 255;
  const e = (c >> 4) & 7,
    v = ((((c & 15) << 3) + 132) << e) - 132;
  return (c & 128 ? -v : v) / 32768;
};
let TABLE = null;
function encodeTable() {
  // the look-up table that FFmpeg uses, so the codes are identical
  const dec = Array.from({ length: 256 }, (_, i) => Math.round(decode(i) * 32768)),
    T = new Uint8Array(16384);
  T[8192] = 255;
  let j = 1;
  for (let i = 0; i < 127; i++) {
    const v = (dec[i ^ 255] + dec[(i + 1) ^ 255] + 4) >> 3;
    for (; j < v; j++) {
      T[8192 - j] = i ^ 127;
      T[8192 + j] = i ^ 255;
    }
  }
  for (; j < 8192; j++) {
    T[8192 - j] = 127 ^ 127;
    T[8192 + j] = 127 ^ 255;
  }
  T[0] = T[1];
  return T;
}
export function phoneCodec(x) {
  TABLE ||= encodeTable();
  return Float64Array.from(x, (v) => {
    const s = Math.min(32767, Math.max(-32768, Math.round(v * 32768)));
    return decode(TABLE[(s + 32768) >> 2]);
  });
}

/** Phone-quality copy: 8 kHz, 300 to 3,400 Hz, G.711. The input is clean 16 kHz audio. */
export function phoneCopy(x16) {
  return phoneCodec(telephoneBand(resample(x16, 16000, 8000)));
}

// ---------------------------------------------------------------- clean-up
export function speechLevel(x, rate) {
  // loudness of the talking, pauses ignored
  const n = Math.floor(rate * 0.02),
    m = Math.floor(x.length / n);
  if (!m) return 1e-6;
  const e = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += x[i * n + j] ** 2;
    e[i] = s / n;
  }
  const limit = percentile(e, 95) * 10 ** -3.5;
  let s = 0,
    k = 0;
  for (const v of e)
    if (v > limit) {
      s += v;
      k++;
    }
  return Math.sqrt((k ? s / k : 0) + 1e-12);
}
function hiss(seed) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}
/** One level, silent ends cut to 0.10 s, and one very faint hiss for every recording. Returns null when nobody talks. */
export function cleanUp(samples, from, finder) {
  let x = resample(samples, from, 16000);
  const m = mean(x);
  for (let i = 0; i < x.length; i++) x[i] -= m;
  const g = 0.7 / (absMax(x) + 1e-9),
    { p, hop } = finder.probabilities(
      Float32Array.from(x, (v) => v * g),
      16000,
    ),
    S = segments(p, hop);
  if (!S.length) return null;
  const a = Math.max(0, Math.trunc((S[0][0] - 0.1) * 16000)),
    b = Math.min(x.length, Math.trunc((S[S.length - 1][1] + 0.1) * 16000));
  x = x.slice(a, b);
  const k = 10 ** (-26 / 20) / speechLevel(x, 16000),
    noise = hiss(x.length),
    h = 10 ** (-76 / 20);
  for (let i = 0; i < x.length; i++) x[i] = Math.min(0.999, Math.max(-0.999, x[i] * k + h * noise()));
  return { audio: x, start: a / 16000, speech: S.map(([u, v]) => [u - a / 16000, v - a / 16000]) };
}
