// VoxGuard engine, part 6: the trained ear. Draws the picture that the ear reads, runs it (ear.c, compiled to WebAssembly) and turns its 512 numbers per moment into one answer.
// The ear is the beginning of Whisper base.en (OpenAI, MIT license). Our training added the last step: a weighted sum that says person or AI.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { fft } from "./dsp.js";

// ---------------------------------------------------------------- the picture: 80 mel bands, 100 columns a second (16 kHz audio)
const SIZE = 400,
  STEP = 160,
  BANDS = 80;
const MEL = (() => {
  // Slaney's scale: even steps up to 1,000 Hz, then even ratios
  const up = Math.log(6.4) / 27,
    toMel = (f) => (f < 1000 ? (f * 3) / 200 : 15 + Math.log(f / 1000) / up),
    toHz = (m) => (m < 15 ? (m * 200) / 3 : 1000 * Math.exp(up * (m - 15))),
    p = Array.from({ length: BANDS + 2 }, (_, i) => toHz((toMel(8000) * i) / (BANDS + 1)));
  return Array.from({ length: BANDS }, (_, b) => {
    const w = [];
    for (let k = 0; k <= SIZE / 2; k++) {
      const f = k * 40,
        v = Math.min((f - p[b]) / (p[b + 1] - p[b]), (p[b + 2] - f) / (p[b + 2] - p[b + 1]));
      if (v > 0) w.push([k, (v * 2) / (p[b + 2] - p[b])]);
    }
    return w;
  });
})();
const WINDOW = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));
// 400 is no power of two, so the transform is done with Bluestein's trick (three transforms of length 1,024)
const B = (() => {
  const n = SIZE,
    m = 1024,
    c = new Float64Array(n),
    s = new Float64Array(n),
    hr = new Float64Array(m),
    hi = new Float64Array(m);
  for (let i = 0; i < n; i++) {
    const a = (Math.PI * ((i * i) % (2 * n))) / n;
    c[i] = Math.cos(a);
    s[i] = Math.sin(a);
  }
  hr[0] = c[0];
  hi[0] = s[0];
  for (let i = 1; i < n; i++) {
    hr[i] = hr[m - i] = c[i];
    hi[i] = hi[m - i] = s[i];
  }
  fft(hr, hi);
  return { m, c, s, hr, hi };
})();
function powers(a, b, out, i, two) {
  // power spectrum of two frames at once
  const { m, c, s, hr, hi } = B,
    re = new Float64Array(m),
    im = new Float64Array(m),
    n = SIZE,
    nf = n / 2 + 1;
  for (let k = 0; k < n; k++) {
    re[k] = a[k] * c[k] + b[k] * s[k];
    im[k] = b[k] * c[k] - a[k] * s[k];
  }
  fft(re, im);
  for (let k = 0; k < m; k++) {
    const x = re[k] * hr[k] - im[k] * hi[k],
      y = re[k] * hi[k] + im[k] * hr[k];
    re[k] = x;
    im[k] = -y;
  }
  fft(re, im);
  const X = new Float64Array(n),
    Y = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const x = re[k] / m,
      y = -im[k] / m;
    X[k] = x * c[k] + y * s[k];
    Y[k] = y * c[k] - x * s[k];
  }
  for (let k = 0; k < nf; k++) {
    const q = (n - k) % n,
      ar = X[k] + X[q],
      ai = Y[k] - Y[q],
      br = Y[k] + Y[q],
      bi = X[q] - X[k];
    out[i * nf + k] = (ar * ar + ai * ai) / 4;
    if (two) out[(i + 1) * nf + k] = (br * br + bi * bi) / 4;
  }
}
/** Brightness of every band and column on Whisper's own scale. The brightest spot is always 1.25, so loud and soft recordings look the same. */
export function melPicture(x) {
  const pad = SIZE / 2,
    T = Math.floor(x.length / STEP),
    nf = SIZE / 2 + 1,
    P = new Float64Array((T + 1) * nf),
    at = (i) => {
      if (i < 0) i = -i;
      if (i >= x.length) i = 2 * x.length - 2 - i;
      return x[i] || 0;
    },
    a = new Float64Array(SIZE),
    b = new Float64Array(SIZE),
    M = new Float32Array(T * BANDS);
  for (let t = 0; t < T; t += 2) {
    for (let k = 0; k < SIZE; k++) {
      a[k] = at(t * STEP + k - pad) * WINDOW[k];
      b[k] = t + 1 < T ? at((t + 1) * STEP + k - pad) * WINDOW[k] : 0;
    }
    powers(a, b, P, t, t + 1 < T);
  }
  let top = -Infinity;
  for (let t = 0; t < T; t++)
    for (let j = 0; j < BANDS; j++) {
      let e = 0;
      for (const [k, w] of MEL[j]) e += w * P[t * nf + k];
      const v = Math.log10(Math.max(e, 1e-10));
      M[t * BANDS + j] = v;
      if (v > top) top = v;
    }
  for (let i = 0; i < M.length; i++) M[i] = (Math.max(M[i] - top, -8) + 5) / 4;
  return { M, T };
}

// ---------------------------------------------------------------- the network
export class Ear {
  /** wasm: the compiled ear.c; m: names, sizes and positions of the numbers; bytes: the numbers, stored as whole numbers from -127 to 127 with one scale per output. */
  static async open(wasm, m, bytes) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    return new Ear(instance.exports, m, bytes);
  }
  constructor(w, m, bytes) {
    this.w = w;
    this.D = m.width;
    this.depth = m.depth ?? [2];
    const get = (name) => {
      const t = m.tensors[name],
        n = t.shape.reduce((a, b) => a * b, 1);
      if (!t.scale) return new Float32Array(bytes.buffer, bytes.byteOffset + t.at, n);
      const q = new Int8Array(bytes.buffer, bytes.byteOffset + t.at, n),
        s = new Float32Array(bytes.buffer, bytes.byteOffset + t.scale, t.shape[0]),
        out = new Float32Array(n),
        k = n / t.shape[0];
      for (let o = 0; o < t.shape[0]; o++) for (let i = 0; i < k; i++) out[o * k + i] = q[o * k + i] * s[o];
      return out;
    };
    const put = (x) => {
        const p = w.room(x.length);
        new Float32Array(w.memory.buffer, p, x.length).set(x);
        return p;
      },
      table = (name) => {
        const [out, inp] = m.tensors[name].shape,
          p = w.room(out * inp),
          before = w.mark(),
          q = put(get(name));
        w.strips(q, p, inp, out);
        w.clear(before);
        return p;
      };
    this.first = [table("conv1.w"), put(get("conv1.b")), table("conv2.w"), put(get("conv2.b"))];
    this.blocks = Array.from({ length: m.blocks }, (_, i) => {
      const n = (s) => `b${i}.${s}`,
        P = [
          put(get(n("ln1.w"))),
          put(get(n("ln1.b"))),
          table(n("q.w")),
          put(get(n("q.b"))),
          table(n("k.w")),
          table(n("v.w")),
          put(get(n("v.b"))),
          table(n("o.w")),
          put(get(n("o.b"))),
          put(get(n("ln2.w"))),
          put(get(n("ln2.b"))),
          table(n("up.w")),
          put(get(n("up.b"))),
          table(n("down.w")),
          put(get(n("down.b"))),
        ],
        l = w.room(16);
      new Uint32Array(w.memory.buffer, l, 15).set(P);
      return l;
    });
    this.head = { mean: get("head.mean").slice(), spread: get("head.spread").slice(), b: m.head_b };
    this.free = w.mark();
    this.look = m.tensors["look.w"]
      ? {
          K: m.tensors["look.w"].shape[0],
          every: m.look_every,
          w: get("look.w").slice(),
          b: get("look.b").slice(),
          mean: get("look.mean").slice(),
          spread: get("look.spread").slice(),
        }
      : null;
  }
  /** x: 16 kHz audio of one piece. Returns the answer (above 0 = sounds like AI) and the answer around every second. */
  listen(x) {
    const { w, D } = this,
      { M, T: T0 } = melPicture(x),
      T = T0 - (T0 % 2);
    w.clear(this.free);
    const mel = w.room(T * BANDS);
    new Float32Array(w.memory.buffer, mel, T * BANDS).set(M.subarray(0, T * BANDS));
    const n = T / 2,
      X = w.room(n * D);
    w.begin(mel, T, ...this.first, X);
    const v = new Float32Array(w.memory.buffer, X, n * D),
      half = Math.log(10000) / (D / 2 - 1);
    for (let j = 0; j < D / 2; j++) {
      const f = Math.exp(-half * j);
      for (let t = 0; t < n; t++) {
        v[t * D + j] += Math.sin(t * f);
        v[t * D + D / 2 + j] += Math.cos(t * f);
      }
    } // where in time each moment lies
    const copy = () => new Float32Array(w.memory.buffer, X, n * D).slice(),
      layers = [copy()];
    for (const l of this.blocks) {
      w.block(X, n, l);
      layers.push(copy());
    } // layer 0 = the picture layer, 1 and 2 = after the first and the second block
    const y = this.depth.map((d) => layers[d]),
      acts = this.detect(layers[this.blocks.length], n),
      value = this.say(y, acts, n),
      moments = [];
    for (let s = 0.5; s < n / 50; s++)
      moments.push(
        this.say(y, acts, n, Math.max(0, Math.round((s - 1) * 50)), Math.min(n, Math.round((s + 1) * 50))),
      );
    const shift = value - moments.reduce((a, b) => a + b, 0) / Math.max(1, moments.length);
    return { value, moments: moments.map((m) => m + shift), picture: { M, bands: BANDS, n: T0 } }; // the line in the chart has the same average as the answer
  }
  /** The detectors look at every second moment on their own. Each one is a weighted sum of the last layer's 512 numbers with a bend (GELU), so it can react to something short. */
  detect(y, n) {
    const L = this.look,
      D = this.D;
    if (!L) return null;
    const K = L.K,
      R = Math.ceil(n / L.every),
      A = new Float32Array(R * K),
      c = Math.sqrt(2 / Math.PI);
    for (let r = 0; r < R; r++)
      for (let k = 0; k < K; k++) {
        let a = L.b[k];
        const o = k * D,
          q = r * L.every * D;
        for (let j = 0; j < D; j += 4)
          a +=
            L.w[o + j] * y[q + j] +
            L.w[o + j + 1] * y[q + j + 1] +
            L.w[o + j + 2] * y[q + j + 2] +
            L.w[o + j + 3] * y[q + j + 3];
        A[r * K + k] = 0.5 * a * (1 + Math.tanh(c * (a + 0.044715 * a * a * a)));
      }
    return A;
  }
  /** Average and spread of every number (and of every detector) over a stretch of time, then one weighted sum. The picture layer also holds the place in time, so it always counts as a whole. */
  say(y, acts, n, from = 0, to = n) {
    const { D, head, look: L, depth } = this;
    let out = head.b;
    const add = (z, width, j, a, b, mean, spread, tiny) => {
      let m = 0,
        s = 0;
      for (let t = a; t < b; t++) m += z[t * width + j];
      m /= b - a;
      for (let t = a; t < b; t++) s += (z[t * width + j] - m) ** 2;
      out += mean * m + spread * Math.sqrt(s / (b - a) + tiny);
    };
    y.forEach((z, i) => {
      const [a, b] = depth[i] ? [from, to] : [0, n];
      for (let j = 0; j < D; j++) add(z, D, j, a, b, head.mean[i * D + j], head.spread[i * D + j], 0);
    });
    if (L) {
      const a = Math.floor(from / L.every),
        b = Math.max(a + 1, Math.ceil(to / L.every));
      for (let k = 0; k < L.K; k++) add(acts, L.K, k, a, b, L.mean[k], L.spread[k], 1e-5);
    }
    return out;
  }
}
