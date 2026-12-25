// VoxGuard measuring engine, part 3: pitch, voice wobble (jitter, shimmer), clearness and mouth resonances.
// These methods are translated from Praat (Paul Boersma and David Weenink, University of Amsterdam, praat.org),
// which is free software under the GNU General Public License. This file therefore carries the same license.
// Copyright (C) 1992-2024 Paul Boersma and David Weenink; JavaScript version (C) 2026 the VoxGuard team (written with Claude).
// License: GPL-3.0-or-later.

// ---------------------------------------------------------------- reading a value between two samples
function sincValue(y, x, depth) {
  // y[1..n] is stored as y[0..n-1]; x counts from 1
  const n = y.length,
    left0 = Math.floor(x),
    right0 = left0 + 1;
  if (x < 1) return y[0];
  if (x > n) return y[n - 1];
  if (x === left0) return y[left0 - 1];
  depth = Math.min(depth, right0 - 1, n - left0);
  if (depth <= 0) return y[Math.floor(x + 0.5) - 1];
  if (depth === 1) return y[left0 - 1] + (x - left0) * (y[right0 - 1] - y[left0 - 1]);
  if (depth === 2) {
    const yl = y[left0 - 1],
      yr = y[right0 - 1],
      dl = 0.5 * (yr - y[left0 - 2]),
      dr = 0.5 * (y[right0] - yl),
      a = x - left0,
      b = right0 - x;
    return yl * b + yr * a - a * b * (0.5 * (dr - dl) + (a - 0.5) * (dl + dr - 2 * (yr - yl)));
  }
  const left = right0 - depth,
    right = left0 + depth;
  let sum = 0;
  let a = Math.PI * (x - left0),
    half = 0.5 * Math.sin(a),
    w = a / (x - left + 1),
    dw = Math.PI / (x - left + 1),
    cw = Math.cos(w),
    sw = Math.sin(w),
    cd = Math.cos(dw),
    sd = Math.sin(dw);
  for (let i = left0; i >= left; i--) {
    sum += ((y[i - 1] * half) / a) * (1 + cw);
    a += Math.PI;
    const h = cw * cd - sw * sd;
    sw = cw * sd + sw * cd;
    cw = h;
    half = -half;
  }
  a = Math.PI * (right0 - x);
  half = 0.5 * Math.sin(a);
  w = a / (right - x + 1);
  dw = Math.PI / (right - x + 1);
  cw = Math.cos(w);
  sw = Math.sin(w);
  cd = Math.cos(dw);
  sd = Math.sin(dw);
  for (let i = right0; i <= right; i++) {
    sum += ((y[i - 1] * half) / a) * (1 + cw);
    a += Math.PI;
    const h = cw * cd - sw * sd;
    sw = cw * sd + sw * cd;
    cw = h;
    half = -half;
  }
  return sum;
}
const GOLD = 1 - 0.6180339887498948482045868343656381177203,
  ROOT_EPS = Math.sqrt(2.220446049250313e-16);
function peakNear(y, mid, depth) {
  // exact place and height of a peak (Brent's method); mid counts from 1
  if (mid <= 1) return [1, y[0]];
  if (mid >= y.length) return [y.length, y[y.length - 1]];
  const f = (t) => -sincValue(y, t, depth);
  let a = mid - 1,
    b = mid + 1,
    v = a + GOLD * (b - a),
    fv = f(v),
    x = v,
    w = v,
    fx = fv,
    fw = fv;
  for (let it = 0; it < 60; it++) {
    const m = (a + b) / 2,
      tol = ROOT_EPS * Math.abs(x) + 1e-10 / 3;
    if (Math.abs(x - m) + (b - a) / 2 <= 2 * tol) break;
    let step = GOLD * (x < m ? b - x : a - x);
    if (Math.abs(x - w) >= tol) {
      const t = (x - w) * (fx - fv);
      let q = (x - v) * (fx - fw),
        p = (x - v) * q - (x - w) * t;
      q = 2 * (q - t);
      if (q > 0) p = -p;
      else q = -q;
      if (Math.abs(p) < Math.abs(step * q) && p > q * (a - x + 2 * tol) && p < q * (b - x - 2 * tol))
        step = p / q;
    }
    if (Math.abs(step) < tol) step = step > 0 ? tol : -tol;
    const t = x + step,
      ft = f(t);
    if (ft <= fx) {
      if (t < x) b = x;
      else a = x;
      v = w;
      w = x;
      x = t;
      fv = fw;
      fw = fx;
      fx = ft;
    } else {
      if (t < x) a = t;
      else b = t;
      if (ft <= fw || w === x) {
        v = w;
        w = t;
        fv = fw;
        fw = ft;
      } else if (ft <= fv || v === x || v === w) {
        v = t;
        fv = ft;
      }
    }
  }
  return [x, -fx];
}

// ---------------------------------------------------------------- pitch by cross-correlation, with a best path through all frames
export function pitchTrack(
  z,
  rate,
  { step = 0.01, floor, ceiling, candidates = 15, precise = false, silence, voicing, octave, jump, change },
) {
  const nx = z.length,
    dx = 1 / rate,
    x1 = 0.5 * dx,
    duration = nx * dx;
  const window = 1 / floor;
  if (floor < 1 / duration) return null;
  const maxCand = Math.max(candidates, Math.floor(ceiling / floor));
  ceiling = Math.min(ceiling, 0.5 / dx);
  const period = Math.floor(1 / dx / floor),
    halfPeriod = Math.floor(period / 2) + 1,
    halfWin = Math.floor(Math.floor(window / dx) / 2) - 1,
    win = halfWin * 2;
  if (halfWin < 2) return null;
  const maxLag = win,
    span = 1 / floor + window;
  if (span > duration) return null;
  const n = Math.floor((duration - span) / step) + 1,
    t1 = x1 - 0.5 * dx + 0.5 * duration - 0.5 * n * step + 0.5 * step;
  let m = 0;
  for (let i = 0; i < nx; i++) m += z[i];
  m /= nx;
  let globalPeak = 0;
  for (let i = 0; i < nx; i++) {
    const v = Math.abs(z[i] - m);
    if (v > globalPeak) globalPeak = v;
  }
  const F = new Array(n),
    S = new Array(n),
    loud = new Float64Array(n),
    r = new Float64Array(2 * win + 1),
    c = new Float64Array(maxLag + win + 1);
  for (let k = 0; k < n; k++) {
    const t = t1 + k * step,
      left = Math.floor((t - x1) / dx + 1),
      f = [0],
      s = [0],
      at = [0];
    F[k] = f;
    S[k] = s;
    if (globalPeak === 0) continue;
    let mu = 0;
    for (let i = Math.max(0, left - period); i < Math.min(nx, left + period); i++) mu += z[i];
    mu /= 2 * period; // local mean, one longest period to both sides
    const start = left + 1 - halfWin - 1;
    let peak = 0;
    for (let j = Math.max(0, halfWin - halfPeriod); j < Math.min(win, halfWin + halfPeriod); j++) {
      const v = Math.abs(z[start + j] - mu);
      if (v > peak) peak = v;
    }
    loud[k] = peak > globalPeak ? 1 : peak / globalPeak;
    const first = Math.max(1, Math.floor((t - 0.5 * span - x1) / dx + 1)),
      total = Math.min(maxLag + win, nx + 1 - first),
      lags = total - win;
    for (let i = 0; i < total; i++) c[i] = z[first - 1 + i] - mu;
    let sx = 0;
    for (let i = 0; i < win; i++) sx += c[i] * c[i];
    let sy = sx;
    r[win] = 1;
    for (let lag = 1; lag <= lags; lag++) {
      const y0 = c[lag - 1],
        yZ = c[lag - 1 + win];
      sy += yZ * yZ - y0 * y0;
      let p = 0,
        j = 0;
      for (; j + 3 < win; j += 4)
        p +=
          c[j] * c[lag + j] +
          c[j + 1] * c[lag + j + 1] +
          c[j + 2] * c[lag + j + 2] +
          c[j + 3] * c[lag + j + 3];
      for (; j < win; j++) p += c[j] * c[lag + j];
      r[win + lag] = r[win - lag] = p / Math.sqrt(sx * sy);
    }
    if (peak === 0) continue;
    for (let i = 2; i < maxLag && i < win; i++) {
      const a = r[win + i - 1],
        b = r[win + i],
        d = r[win + i + 1];
      if (!(b > 0.5 * voicing && b > a && b >= d)) continue;
      const freq = 1 / dx / (i + (0.5 * (d - a)) / (2 * b - a - d));
      let str = sincValue(r, 1 / dx / freq + win + 1, 30);
      if (str > 1) str = 1 / str;
      let place = -1;
      if (f.length < maxCand) {
        place = f.length;
        f.push(0);
        s.push(0);
        at.push(0);
      } else {
        let weak = 2;
        for (let q = 1; q < maxCand; q++) {
          const v = s[q] - octave * Math.log2(floor / f[q]);
          if (v < weak) {
            weak = v;
            place = q;
          }
        }
        if (str - octave * Math.log2(floor / freq) <= weak) place = -1;
      }
      if (place > 0) {
        f[place] = freq;
        s[place] = str;
        at[place] = i;
      }
    }
    for (let i = 1; i < f.length; i++) {
      const [x, y] = peakNear(r, at[i] + win + 1, f[i] > 0.3 / dx || precise ? 700 : 70);
      f[i] = 1 / dx / (x - win - 1);
      s[i] = y > 1 ? 1 / y : y;
    } // exact place of every peak
  }
  // the most likely path: strong candidates, few octave jumps, few changes between voice and no voice
  const jumpCost = (jump * 0.01) / step,
    changeCost = (change * 0.01) / step,
    D = new Array(n),
    B = new Array(n),
    voiced = (v) => v > 0 && v < ceiling;
  for (let k = 0; k < n; k++) {
    const u = voicing + Math.max(0, silence <= 0 ? 0 : 2 - loud[k] / (silence / (1 + voicing))),
      d = (D[k] = F[k].map((v, i) => (voiced(v) ? S[k][i] - octave * Math.log2(ceiling / v) : u))),
      b = (B[k] = new Array(d.length).fill(0));
    if (k === 0) continue;
    for (let i = 0; i < d.length; i++) {
      let best = -1e30,
        place = 0;
      const f2 = F[k][i],
        v2 = voiced(f2);
      for (let j = 0; j < F[k - 1].length; j++) {
        const f1 = F[k - 1][j],
          v1 = voiced(f1),
          cost = v1 !== v2 ? changeCost : v2 ? jumpCost * Math.abs(Math.log2(f1 / f2)) : 0,
          v = D[k - 1][j] - cost + d[i];
        if (v > best) {
          best = v;
          place = j;
        }
      }
      d[i] = best;
      b[i] = place;
    }
  }
  const freq = new Float64Array(n),
    strength = new Float64Array(n);
  let p = 0;
  for (let i = 1; i < D[n - 1].length; i++) if (D[n - 1][i] > D[n - 1][p]) p = i;
  for (let k = n - 1; k >= 0; k--) {
    freq[k] = F[k][p];
    strength[k] = S[k][p];
    p = B[k][p];
  }
  return { freq, strength, n, t1, step, ceiling, duration, time: (i) => t1 + i * step };
}

function valueAt(P, t, get) {
  // straight line between two frames; undefined where there is no voice
  if (t < 0 || t > P.duration) return undefined;
  const x = (t - P.t1) / P.step + 1,
    l = Math.floor(x);
  let ph = x - l,
    near = l,
    far = l + 1;
  if (ph >= 0.5) {
    far = l;
    near = l + 1;
    ph = 1 - ph;
  }
  if (near < 1 || near > P.n) return undefined;
  const a = get(near - 1);
  if (a === undefined) return undefined;
  if (far < 1 || far > P.n) return a;
  const b = get(far - 1);
  return b === undefined ? a : a + ph * (b - a);
}

/** Harmonics-to-noise ratio of every frame in dB (-200 where there is no voice). */
export function harmonicity(z, rate, floor, silence = 0.1) {
  const P = pitchTrack(z, rate, {
    floor,
    ceiling: 0.5 * rate,
    precise: true,
    silence,
    voicing: 0,
    octave: 0,
    jump: 0,
    change: 0,
  });
  if (!P) return new Float64Array(0);
  return P.freq.map((f, i) => {
    const r = P.strength[i];
    return f === 0 ? -200 : r <= 1e-15 ? -150 : r > 1 - 1e-15 ? 150 : 10 * Math.log10(r / (1 - r));
  });
}

// ---------------------------------------------------------------- one time stamp per vibration of the vocal folds
export function voicePulses(z, rate, P) {
  const nx = z.length,
    dx = 1 / rate,
    x1 = 0.5 * dx,
    points = [],
    voiced = (i) => P.freq[i] > 0 && P.freq[i] < P.ceiling,
    f0 = (t) => valueAt(P, t, (i) => (voiced(i) ? P.freq[i] : undefined));
  let globalPeak = 0;
  for (let i = 0; i < nx; i++) globalPeak = Math.max(globalPeak, Math.abs(z[i]));
  const add = (t) => {
    if (!points.length || t >= points[points.length - 1]) points.push(t);
    else {
      let i = points.length;
      while (i > 0 && points[i - 1] > t) i--;
      if (i === 0 || points[i - 1] !== t) points.splice(i, 0, t);
    }
  };
  const extremum = (a, b) => {
    const lo = Math.max(1, Math.floor((a - x1) / dx + 1)),
      hi = Math.min(nx, Math.ceil((b - x1) / dx + 1)),
      n = hi - lo + 1,
      v = (i) => z[lo + i - 2];
    let e;
    if (n <= 0) return (a + b) / 2;
    if (n === 1) e = 1;
    else if (n === 2) e = Math.abs(v(1)) > Math.abs(v(2)) ? 1 : Math.abs(v(1)) < Math.abs(v(2)) ? 2 : 1.5;
    else {
      let imin = 1,
        imax = 1;
      for (let i = 2; i <= n; i++) {
        if (v(i) < v(imin)) imin = i;
        if (v(i) > v(imax)) imax = i;
      }
      if (v(imin) === v(imax)) e = 0.5 * (n + 1);
      else {
        const i = Math.abs(v(imin)) > Math.abs(v(imax)) ? imin : imax;
        e = i === 1 || i === n ? i : i + (0.5 * (v(i + 1) - v(i - 1))) / (2 * v(i) - v(i - 1) - v(i + 1));
      }
    }
    return x1 + (lo - 1 + e - 1) * dx;
  };
  const match = (t0, width, a, b) => {
    // where does the next period look most like this one?
    const h = 0.5 * width,
      near = (t) => Math.round((t - x1) / dx + 1),
      l1 = near(t0 - h),
      r1 = near(t0 + h),
      lo = Math.floor((a - h - x1) / dx + 1),
      hi = Math.ceil((b - h - x1) / dx + 1);
    let best = -1,
      b1 = 0,
      b3 = 0,
      ir = 0,
      peak = 0,
      c1 = 0,
      c2 = 0,
      c3 = 0;
    for (let l2 = lo; l2 <= hi; l2++) {
      let n1 = 0,
        n2 = 0,
        p = 0,
        top = 0;
      for (let i = l1, j = l2; i <= r1; i++, j++) {
        if (i < 1 || i > nx || j < 1 || j > nx) continue;
        const u = z[i - 1],
          v = z[j - 1];
        n1 += u * u;
        n2 += v * v;
        p += u * v;
        if (Math.abs(v) > top) top = Math.abs(v);
      }
      c1 = c2;
      c2 = c3;
      c3 = p !== 0 ? p / Math.sqrt(n1 * n2) : 0;
      if (c2 > best && c2 >= c1 && c2 >= c3) {
        b1 = c1;
        best = c2;
        b3 = c3;
        ir = l2 - 1;
        peak = top;
      }
    }
    if (best <= -1) return { corr: -1, t: t0, peak };
    const d2 = 2 * best - b1 - b3;
    if (d2 !== 0) {
      const d = 0.5 * (b3 - b1);
      best += (0.5 * d * d) / d2;
      ir += d / d2;
    }
    return { corr: best, t: t0 + (ir - l1) * dx, peak };
  };
  let t = 0,
    added = -1e308;
  for (;;) {
    let i = Math.max(1, Math.ceil((t - P.t1) / P.step + 1));
    while (i <= P.n && !voiced(i - 1)) i++;
    if (i > P.n) break;
    let j = i;
    while (j <= P.n && voiced(j - 1)) j++;
    j--;
    let tl = P.t1 + (i - 1) * P.step - 0.5 * P.step,
      tr = P.t1 + (j - 1) * P.step + 0.5 * P.step;
    if (tl >= P.duration - 0.5 * P.step) break;
    tl = Math.max(0, tl);
    tr = Math.min(P.duration, tr);
    if (tr <= t) break;
    const mid = (tl + tr) / 2,
      fm = f0(mid);
    if (fm === undefined) {
      t = tr;
      continue;
    }
    const start = extremum(mid - 0.5 / fm, mid + 0.5 / fm);
    add(start);
    for (let x = start; ;) {
      // walk to the left ...
      const f = f0(x);
      if (f === undefined) break;
      const q = match(x, 1 / f, x - 1.25 / f, x - 0.8 / f);
      x = q.corr === -1 ? x - 1 / f : q.t;
      if (x < tl) {
        if (q.corr > 0.7 && q.peak > 0.023333 * globalPeak && x - added > 0.8 / f) add(x);
        break;
      }
      if (q.corr > 0.3 && (q.peak === 0 || q.peak > 0.01 * globalPeak) && x - added > 0.8 / f) add(x);
    }
    for (let x = start; ;) {
      // ... and to the right
      const f = f0(x);
      if (f === undefined) break;
      const q = match(x, 1 / f, x + 0.8 / f, x + 1.25 / f);
      x = q.corr === -1 ? x + 1 / f : q.t;
      if (x > tr) {
        if (q.corr > 0.7 && q.peak > 0.023333 * globalPeak) {
          add(x);
          added = x;
        }
        break;
      }
      if (q.corr > 0.3 && (q.peak === 0 || q.peak > 0.01 * globalPeak)) {
        add(x);
        added = x;
      }
    }
    t = tr;
  }
  return points.filter((v) => v >= 0 && v <= P.duration);
}

// ---------------------------------------------------------------- wobble in length (jitter) and loudness (shimmer) of the vibrations
const PMIN = 0.0001,
  PMAX = 0.02,
  FACTOR = 1.3,
  AMP = 1.6,
  ok = (p) => p >= PMIN && p <= PMAX,
  ratio = (a, b) => (a > b ? a / b : b / a);
export function jitter(t) {
  const n = t.length,
    out = { local: NaN, rap: NaN };
  if (n < 3) return out;
  let sum = 0,
    cnt = 0;
  for (let i = 0; i < n - 1; i++) {
    // mean period
    const d = t[i + 1] - t[i];
    if (d <= 0 || d < PMIN || d > PMAX) continue;
    const a = i > 0 && t[i] - t[i - 1] > 0 ? ratio(d, t[i] - t[i - 1]) : undefined,
      b = i < n - 2 && t[i + 2] - t[i + 1] > 0 ? ratio(d, t[i + 2] - t[i + 1]) : undefined;
    if (a !== undefined && a > FACTOR && b !== undefined && b > FACTOR) continue;
    sum += d;
    cnt++;
  }
  if (!cnt) return out;
  const meanPeriod = sum / cnt;
  let s = 0,
    k = n - 1;
  for (let i = 1; i < n - 1; i++) {
    const p = t[i] - t[i - 1],
      q = t[i + 1] - t[i];
    if (ok(p) && ok(q) && ratio(p, q) <= FACTOR) s += Math.abs(p - q);
    else k--;
  }
  if (k >= 2) out.local = s / (k - 1) / meanPeriod;
  s = 0;
  k = n - 1;
  if (k < 3) return out;
  for (let i = 2; i < n - 1; i++) {
    const p = t[i - 1] - t[i - 2],
      q = t[i] - t[i - 1],
      r = t[i + 1] - t[i];
    if (ok(p) && ok(q) && ok(r) && ratio(p, q) <= FACTOR && ratio(q, r) <= FACTOR)
      s += Math.abs(q - (p + q + r) / 3);
    else k--;
  }
  if (k >= 3) out.rap = s / (k - 2) / meanPeriod;
  return out;
}
export function shimmer(z, rate, t) {
  const dx = 1 / rate,
    x1 = 0.5 * dx,
    P = [],
    out = { local: NaN, apq5: NaN };
  if (t.length < 3) return out;
  for (let i = 1; i < t.length - 1; i++) {
    // loudness of each vibration under a soft window
    const p = t[i] - t[i - 1],
      q = t[i + 1] - t[i];
    if (!(ok(p) && ok(q) && ratio(p, q) <= FACTOR)) continue;
    const wl = 0.2 * p,
      wr = 0.2 * q,
      a = Math.max(1, 1 + Math.ceil((t[i] - wl - x1) / dx)),
      b = Math.min(z.length, 1 + Math.floor((t[i] + wr - x1) / dx));
    if (b - a + 1 < 3) continue;
    let s = 0,
      w2 = 0;
    for (let j = a; j <= b; j++) {
      const u = x1 + (j - 1) * dx,
        w = 0.5 + 0.5 * Math.cos((Math.PI * (u - t[i])) / (u < t[i] ? wl : wr)),
        v = z[j - 1] * w;
      s += v * v;
      w2 += w * w;
    }
    const e = Math.sqrt(s / w2);
    if (e > 0) P.push([t[i], e]);
  }
  if (P.length < 2) return out;
  let den = 0;
  for (let i = 0; i < P.length - 1; i++) den += P[i][1];
  den /= P.length - 1;
  if (den === 0) return out;
  let s = 0,
    k = 0;
  for (let i = 1; i < P.length; i++)
    if (ok(P[i][0] - P[i - 1][0]) && ratio(P[i][1], P[i - 1][1]) <= AMP) {
      s += Math.abs(P[i][1] - P[i - 1][1]);
      k++;
    }
  if (k) out.local = s / k / den;
  s = 0;
  k = 0;
  for (let i = 2; i < P.length - 2; i++) {
    let good = true,
      sum = P[i - 2][1];
    for (let j = i - 1; j <= i + 2; j++) {
      good = good && ok(P[j][0] - P[j - 1][0]) && ratio(P[j][1], P[j - 1][1]) <= AMP;
      sum += P[j][1];
    }
    if (good) {
      s += Math.abs(P[i][1] - sum / 5);
      k++;
    }
  }
  if (k) out.apq5 = s / k / den;
  return out;
}

// ---------------------------------------------------------------- resonances of the mouth (formants), Burg's method
function burg(x, n, m, a) {
  // linear prediction with m coefficients
  const b1 = new Float64Array(n + 1),
    b2 = new Float64Array(n + 1),
    aa = new Float64Array(m + 1);
  a.fill(0);
  let p = 0;
  for (let j = 0; j < n; j++) p += x[j] * x[j];
  if (p <= 0) return false;
  b1[1] = x[0];
  b2[n - 1] = x[n - 1];
  for (let j = 2; j <= n - 1; j++) b1[j] = b2[j - 1] = x[j - 1];
  for (let i = 1; i <= m; i++) {
    let num = 0,
      den = 0;
    for (let j = 1; j <= n - i; j++) {
      num += b1[j] * b2[j];
      den += b1[j] * b1[j] + b2[j] * b2[j];
    }
    if (den <= 0) return false;
    const k = (a[i] = (2 * num) / den);
    for (let j = 1; j < i; j++) a[j] = aa[j] - k * aa[i - j];
    if (i < m) {
      for (let j = 1; j <= i; j++) aa[j] = a[j];
      for (let j = 1; j <= n - i - 1; j++) {
        b1[j] -= aa[i] * b2[j];
        b2[j] = b2[j + 1] - aa[i] * b1[j + 1];
      }
    }
  }
  return true;
}
function roots(c, m, re, im) {
  // all zeros of z^m + c[m-1] z^(m-1) + ... + c[0] at once (Aberth's method)
  let R = 0;
  for (let i = 0; i < m; i++) R = Math.max(R, Math.abs(c[i]) ** (1 / (m - i)));
  R = Math.min(R, 1.2) || 1;
  for (let i = 0; i < m; i++) {
    const a = (2 * Math.PI * i) / m + 0.4;
    re[i] = 0.9 * R * Math.cos(a);
    im[i] = 0.9 * R * Math.sin(a);
  }
  for (let it = 0; it < 200; it++) {
    let move = 0;
    for (let i = 0; i < m; i++) {
      const x = re[i],
        y = im[i];
      let pr = 1,
        pi = 0,
        dr = 0,
        di = 0;
      for (let k = m - 1; k >= 0; k--) {
        let t = dr * x - di * y + pr;
        di = dr * y + di * x + pi;
        dr = t;
        t = pr * x - pi * y + c[k];
        pi = pr * y + pi * x;
        pr = t;
      }
      let d = dr * dr + di * di;
      if (d === 0) d = 1e-300;
      const nr = (pr * dr + pi * di) / d,
        ni = (pi * dr - pr * di) / d;
      let sr = 0,
        si = 0;
      for (let j = 0; j < m; j++)
        if (j !== i) {
          const u = x - re[j],
            v = y - im[j],
            q = u * u + v * v || 1e-300;
          sr += u / q;
          si -= v / q;
        }
      const ar = 1 - (nr * sr - ni * si),
        ai = -(nr * si + ni * sr),
        q = ar * ar + ai * ai || 1e-300,
        wr = (nr * ar + ni * ai) / q,
        wi = (ni * ar - nr * ai) / q;
      re[i] -= wr;
      im[i] -= wi;
      move = Math.max(move, Math.abs(wr) + Math.abs(wi));
    }
    if (move < 1e-14) break;
  }
}
export function formants(
  x,
  rate,
  { step = 0.01, poles = 8, window = 0.05, emphasis = 50, margin = 50 } = {},
) {
  const nx = x.length,
    dx = 1 / rate,
    nyq = 0.5 * rate,
    dur = nx * dx,
    z = Float64Array.from(x),
    g = Math.exp(-2 * Math.PI * emphasis * dx);
  for (let i = nx - 1; i >= 1; i--) z[i] -= g * z[i - 1];
  const n = 1 + Math.floor((dur - window) / step),
    win = Math.floor(window / dx),
    half = Math.floor(win / 2);
  if (n < 1) return null;
  const t1 = 0.5 * dx + 0.5 * (dur - dx - (n - 1) * step),
    edge = Math.exp(-12);
  const w = Float64Array.from(
      { length: win },
      (_, i) => (Math.exp((-48 * (i + 1 - 0.5 * (win + 1)) ** 2) / (win + 1) ** 2) - edge) / (1 - edge),
    ),
    f = [],
    b = [],
    buf = new Float64Array(win + 2),
    a = new Float64Array(poles + 1),
    c = new Float64Array(poles),
    re = new Float64Array(poles),
    im = new Float64Array(poles);
  for (let k = 0; k < n; k++) {
    const left = Math.floor((t1 + k * step - 0.5 * dx) / dx + 1),
      s = Math.max(1, left + 1 - half),
      e = Math.min(nx, left + half),
      len = e - s + 1,
      list = [];
    let any = false;
    for (let i = 0; i < len; i++) {
      const v = z[s - 1 + i];
      if (v !== 0) any = true;
      buf[i] = v * (w[i] || 0);
    }
    if (any && burg(buf, len, poles, a)) {
      for (let i = 0; i < poles; i++) c[i] = -a[poles - i];
      roots(c, poles, re, im);
      for (let i = 0; i < poles; i++)
        if (im[i] >= 0) {
          let u = re[i],
            v = im[i],
            q = u * u + v * v;
          if (q > 1) {
            u /= q;
            v /= q;
            q = 1 / q;
          }
          const hz = (Math.abs(Math.atan2(v, u)) * nyq) / Math.PI;
          if (hz >= margin && hz <= nyq - margin) list.push([hz, (-Math.log(q) * nyq) / Math.PI]);
        }
      list.sort((p, q) => p[0] - q[0]);
    }
    f.push(list.map((v) => v[0]));
    b.push(list.map((v) => v[1]));
  }
  const P = { n, t1, step, duration: dur };
  return {
    frequency: (i, t) => valueAt(P, t, (k) => f[k][i]),
    bandwidth: (i, t) => valueAt(P, t, (k) => b[k][i]),
  };
}
