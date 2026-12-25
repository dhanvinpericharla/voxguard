// VoxGuard engine: the picture of the sound that the chart shows. 80 mel bands, 100 columns a second.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { fft } from "./dsp.js";

const SIZE = 400,
  STEP = 160;
export const BANDS = 80; // for 16 kHz sound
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
