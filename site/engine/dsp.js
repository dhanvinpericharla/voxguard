// VoxGuard measuring engine, part 1: basic sound mathematics.
// Every function here has a twin in the Python code of Steps 1 to 3 and must give the same numbers.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.

// ---------------------------------------------------------------- small statistics
export function mean(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s / a.length;
}
export function std(a) {
  const m = mean(a);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2;
  return Math.sqrt(s / a.length);
}
export function max(a) {
  let m = -Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
  return m;
}
export function absMax(a) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]);
    if (v > m) m = v;
  }
  return m;
}
export function percentile(a, q) {
  return percentiles(a, [q])[0];
}
export function percentiles(a, qs) {
  // same rule as NumPy: straight line between the two neighbours
  const s = Float64Array.from(a).sort(),
    n = s.length;
  return qs.map((q) => {
    const p = (q / 100) * (n - 1),
      lo = Math.floor(p),
      hi = Math.min(lo + 1, n - 1);
    return s[lo] + (s[hi] - s[lo]) * (p - lo);
  });
}
export const median = (a) => percentile(a, 50);
export function roundHalfEven(x) {
  const f = Math.floor(x),
    d = x - f;
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1;
} // Python's round()

// ---------------------------------------------------------------- Fourier transform
const twiddle = new Map();
function tables(n) {
  if (!twiddle.has(n)) {
    const c = new Float64Array(n / 2),
      s = new Float64Array(n / 2),
      rev = new Uint32Array(n),
      bits = Math.log2(n);
    for (let i = 0; i < n / 2; i++) {
      c[i] = Math.cos((2 * Math.PI * i) / n);
      s[i] = -Math.sin((2 * Math.PI * i) / n);
    }
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = r;
    }
    twiddle.set(n, { c, s, rev });
  }
  return twiddle.get(n);
}
export function fft(re, im) {
  // in place; the length must be a power of two
  const n = re.length,
    { c, s, rev } = tables(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2,
      step = n / size;
    for (let i = 0; i < n; i += size)
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const a = i + k,
          b = a + half,
          x = re[b] * c[t] - im[b] * s[t],
          y = re[b] * s[t] + im[b] * c[t];
        re[b] = re[a] - x;
        im[b] = im[a] - y;
        re[a] += x;
        im[a] += y;
      }
  }
}

// ---------------------------------------------------------------- power spectrum every 10 ms
const hann = new Map();
function hannWindow(w) {
  if (!hann.has(w))
    hann.set(
      w,
      Float64Array.from({ length: w }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (w - 1))),
    );
  return hann.get(w);
}
export function powerFrames(x, win, hop, size) {
  // Returns the power of size/2+1 frequencies for every frame. Two real frames share one complex transform, which halves the work.
  const n = 1 + Math.max(0, Math.floor((x.length - win) / hop)),
    nf = size / 2 + 1,
    P = new Float64Array(n * nf),
    h = hannWindow(win);
  const re = new Float64Array(size),
    im = new Float64Array(size);
  for (let i = 0; i < n; i += 2) {
    re.fill(0);
    im.fill(0);
    const a = i * hop,
      b = (i + 1) * hop,
      two = i + 1 < n;
    for (let j = 0; j < win; j++) {
      re[j] = (x[a + j] || 0) * h[j];
      if (two) im[j] = x[b + j] * h[j];
    }
    fft(re, im);
    for (let k = 0; k < nf; k++) {
      const m = (size - k) % size,
        ar = 0.5 * (re[k] + re[m]),
        ai = 0.5 * (im[k] - im[m]),
        br = 0.5 * (im[k] + im[m]),
        bi = 0.5 * (re[m] - re[k]);
      P[i * nf + k] = ar * ar + ai * ai;
      if (two) P[(i + 1) * nf + k] = br * br + bi * bi;
    }
  }
  return { P, n, nf };
}

// ---------------------------------------------------------------- filters and sample-rate changes
function bessel0(x) {
  let s = 1,
    t = 1;
  for (let k = 1; k < 60; k++) {
    t *= (x / (2 * k)) ** 2;
    s += t;
    if (t < 1e-18 * s) break;
  }
  return s;
}
export function kaiser(n, beta) {
  const d = bessel0(beta);
  return Float64Array.from(
    { length: n },
    (_, i) => bessel0(beta * Math.sqrt(Math.max(0, 1 - ((2 * i) / (n - 1) - 1) ** 2))) / d,
  );
}
export function bandpassFilter(taps, lo, hi, rate, beta) {
  // the same design as SciPy's firwin
  const w = kaiser(taps, beta),
    a = (taps - 1) / 2,
    L = (2 * lo) / rate,
    H = (2 * hi) / rate,
    sinc = (v) => (v === 0 ? 1 : Math.sin(Math.PI * v) / (Math.PI * v));
  const h = Float64Array.from(
    { length: taps },
    (_, i) => (H * sinc(H * (i - a)) - L * sinc(L * (i - a))) * w[i],
  );
  let g = 0;
  const c = (L + H) / 2;
  for (let i = 0; i < taps; i++) g += h[i] * Math.cos(Math.PI * (i - a) * c);
  return h.map((v) => v / g);
}
export function convolveSame(x, h) {
  // filter with the delay removed, by Fourier blocks
  const n = x.length,
    m = h.length,
    d = (m - 1) / 2;
  let size = 1024;
  while (size < 4 * m) size *= 2;
  const step = size - m + 1;
  const hr = new Float64Array(size),
    hi = new Float64Array(size);
  hr.set(h);
  fft(hr, hi);
  const full = new Float64Array(n + m - 1);
  for (let s = 0; s < n; s += step) {
    const re = new Float64Array(size),
      im = new Float64Array(size);
    for (let i = 0; i < step && s + i < n; i++) re[i] = x[s + i];
    fft(re, im);
    for (let k = 0; k < size; k++) {
      const a = re[k] * hr[k] - im[k] * hi[k],
        b = re[k] * hi[k] + im[k] * hr[k];
      re[k] = a;
      im[k] = -b;
    }
    fft(re, im);
    for (let i = 0; i < size && s + i < full.length; i++) full[s + i] += re[i] / size;
  }
  return full.slice(d, d + n);
}
export function resample(x, from, to) {
  // band-limited resampling with a long Kaiser-windowed sinc
  if (from === to) return Float64Array.from(x);
  const ratio = to / from,
    cut = Math.min(1, ratio) * 0.955,
    zeros = 48,
    half = Math.ceil(zeros / cut),
    beta = 12,
    d = bessel0(beta),
    n = Math.max(1, Math.round(x.length * ratio)),
    y = new Float64Array(n);
  const res = 512,
    table = new Float64Array((half + 2) * res + 2); // filter values on a fine grid, read with a straight line in between
  for (let i = 0; i < table.length; i++) {
    const t = i / res,
      u = t / half;
    table[i] =
      u >= 1
        ? 0
        : (cut *
            (t === 0 ? 1 : Math.sin(Math.PI * cut * t) / (Math.PI * cut * t)) *
            bessel0(beta * Math.sqrt(1 - u * u))) /
          d;
  }
  for (let i = 0; i < n; i++) {
    const p = i / ratio,
      c = Math.floor(p),
      a = Math.max(0, c - half + 1),
      b = Math.min(x.length - 1, c + half);
    let s = 0;
    for (let j = a; j <= b; j++) {
      const t = Math.abs(p - j) * res,
        k = t | 0;
      s += x[j] * (table[k] + (table[k + 1] - table[k]) * (t - k));
    }
    y[i] = s;
  }
  return y;
}
let HALF = null;
export function halveRate(x) {
  // SciPy's resample_poly(x, 1, 2): 16 kHz to 8 kHz for the resonances
  if (!HALF) {
    const w = kaiser(41, 5),
      h = Float64Array.from(w, (v, i) => {
        const t = (i - 20) / 2;
        return 0.5 * (t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t)) * v;
      }),
      s = h.reduce((a, b) => a + b, 0);
    HALF = h.map((v) => v / s);
  }
  const n = Math.ceil(x.length / 2),
    y = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let s = 0;
    for (let j = 0; j < 41; j++) {
      const i = 2 * k + 20 - j;
      if (i >= 0 && i < x.length) s += HALF[j] * x[i];
    }
    y[k] = s;
  }
  return y;
}
