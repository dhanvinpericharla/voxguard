// VoxGuard measuring engine, part 4: the 41 clues of one piece of audio.
// measure() is the twin of vg_features.py (Step 3). Every frequency number is taken inside the telephone band, 300 to 3,400 Hz.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import {
  mean,
  std,
  max,
  absMax,
  percentile,
  percentiles,
  median,
  roundHalfEven,
  powerFrames,
  halveRate,
} from "./dsp.js";
import { segments } from "./speech.js";
import { pitchTrack, harmonicity, voicePulses, jitter, shimmer, formants } from "./voice.js";

export const CLUES = {
  frequency: [
    "band_300_800",
    "band_800_1500",
    "band_1500_2500",
    "band_2500_3400",
    "centroid_mean",
    "centroid_sd",
    "tilt_db_oct",
    "flatness_db",
    "rolloff85",
    "flux_mean",
    "flux_sd",
    "f1_mean",
    "f1_sd",
    "f1_iqr",
    "f1_bw",
    "f1_speed",
    "f2_mean",
    "f2_sd",
  ],
  pitch: [
    "f0_mean",
    "f0_sd_st",
    "f0_range_st",
    "f0_slope_st_s",
    "jitter_local",
    "jitter_rap",
    "shimmer_local",
    "shimmer_apq5",
    "hnr_mean",
    "hnr_sd",
    "voiced_prop",
  ],
  timing: [
    "micro_per_min",
    "macro_per_min",
    "pause_per_min",
    "speech_prop",
    "speech_seg_mean",
    "speech_seg_sd",
    "pause_mean_s",
    "pause_sd_s",
    "pause_max_s",
    "breath_per_min",
    "breath_s_mean",
    "breath_pause_share",
  ],
};
export const ALL_CLUES = [...CLUES.frequency, ...CLUES.pitch, ...CLUES.timing];
const LO = 300,
  HI = 3400,
  EDGES = [300, 800, 1500, 2500, 3400],
  NOTHING = 1e-12;

// ---------------------------------------------------------------- pauses
function findPauses(x, rate, p, hop) {
  const size = rate === 16000 ? 512 : 256,
    { P, n, nf } = powerFrames(x, rate * 0.02, rate * 0.01, size),
    f = Float64Array.from({ length: nf }, (_, k) => k * (1 / (size * (1 / rate))));
  let a = 0,
    b = nf - 1;
  while (f[a] < LO) a++;
  while (f[b] > HI) b--; // first and last frequency of the telephone band
  const db = new Float64Array(n),
    pv = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = a; k <= b; k++) s += P[i * nf + k];
    db[i] = 10 * Math.log10(s + NOTHING); // loudness in the band every 10 ms
    const q = (i * 0.01 + 0.01) / hop - 0.5,
      l = Math.floor(q);
    pv[i] = q <= 0 ? p[0] : l + 1 >= p.length ? p[p.length - 1] : p[l] + (p[l + 1] - p[l]) * (q - l);
  }
  const loud = db.filter((_, i) => pv[i] > 0.6);
  if (loud.length < 20) return null;
  const top = percentile(loud, 85),
    floor = percentile(db, 5),
    limit = Math.min(Math.max(floor + 0.65 * (top - floor), top - 24), top - 12);
  let pauses;
  if (rate === 16000) {
    // clean audio: quiet AND the speech finder agrees
    const q = Array.from(db, (v, i) => ((v < limit && pv[i] < 0.65) || pv[i] < 0.05 ? 1 : 0)),
      m = q.map((v, i) => (q[i - 1] || 0) + v + (q[i + 1] || 0) >= 2),
      runs = [];
    for (let i = 0; i < n; i++)
      if (m[i]) {
        let j = i;
        while (j < n && m[j]) j++;
        if (runs.length && i - runs[runs.length - 1][1] <= 3) runs[runs.length - 1][1] = j;
        else runs.push([i, j]);
        i = j;
      }
    pauses = runs.filter(([u, v]) => v - u >= 10).map(([u, v]) => [u * 0.01 + 0.005, v * 0.01 + 0.005]);
  } else {
    const s = segments(p, hop);
    pauses = s.slice(1).map((v, i) => [s[i][1], v[0]]);
  } // phone audio: the speech finder alone
  return { pauses, db, P, nf, f, a, b, pv, top, n };
}

// ---------------------------------------------------------------- breaths: soft, noisy, unvoiced sounds inside a pause of 0.2 s or more
function findBreaths(d) {
  const out = [],
    quiet = [];
  for (const [u, v] of d.pauses)
    for (let i = Math.trunc(u * 100); i < Math.min(d.n, Math.trunc(v * 100)); i++) quiet.push(d.db[i]);
  if (quiet.length < 10) return out;
  const back = percentile(quiet, 10),
    nb = d.b - d.a + 1;
  for (const [t0, t1] of d.pauses) {
    const i = roundHalfEven(t0 * 100),
      j = Math.min(d.n, roundHalfEven(t1 * 100)),
      n = j - i;
    if (t1 - t0 < 0.2 || n < 1) continue;
    const at = (k) => d.db[i + Math.min(n - 1, Math.max(0, k))],
      s = Array.from({ length: n }, (_, k) => (at(k - 2) + at(k - 1) + at(k) + at(k + 1) + at(k + 2)) / 5),
      hot = s.map((v) => v > back + 8 && v < d.top - 8);
    for (let u = 0; u < n; u++)
      if (hot[u]) {
        let v = u;
        while (v < n && hot[v]) v++;
        const start = u;
        u = v;
        const len = (v - start) * 0.01;
        if (!(len >= 0.15 && len <= 0.9)) continue;
        const Q = new Float64Array(nb);
        for (let k = start; k < v; k++) for (let q = 0; q < nb; q++) Q[q] += d.P[(i + k) * d.nf + d.a + q];
        let sum = 0,
          logs = 0,
          cen = 0;
        for (let q = 0; q < nb; q++) {
          const w = Q[q] / (v - start) + 1e-15;
          sum += w;
          logs += Math.log(w);
          cen += w * d.f[d.a + q];
        }
        const flat = Math.exp(logs / nb) / (sum / nb);
        cen /= sum;
        const part = s.slice(start, v),
          peak = max(part);
        if (flat < 0.05 || cen < 600 || cen > 2700 || peak < d.top - 45) continue;
        const left = start > 0 ? Math.min(...s.slice(Math.max(0, start - 3), start + 1)) : s[start],
          right = v < n ? Math.min(...s.slice(v - 1, v + 3)) : s[v - 1];
        if (Math.min(left, right) > peak - 3) continue; // still part of a word
        out.push([t0 + start * 0.01, t0 + v * 0.01, mean(part) - d.top]);
      }
  }
  return out;
}

// ---------------------------------------------------------------- pitch and voice quality, then the resonances
function pitchClues(x, rate, o) {
  const set = { silence: 0.03, voicing: 0.6, octave: 0.01, jump: 0.7, change: 0.14 },
    first = pitchTrack(x, rate, { floor: 60, ceiling: 500, ...set });
  if (!first) return null;
  let v = first.freq.filter((f) => f > 0);
  if (v.length < 30) return null;
  const [q1, q3] = percentiles(v, [25, 75]),
    lo = Math.max(60, 0.75 * q1),
    hi = Math.max(Math.min(500, 1.5 * q3), lo * 1.8); // range fitted to this talker
  const track = pitchTrack(x, rate, { floor: lo, ceiling: hi, ...set }),
    f = track.freq;
  v = f.filter((q) => q > 0);
  if (v.length < 30) return null;
  const mid = median(v),
    st = v.map((q) => 12 * Math.log2(q / mid)),
    glide = [];
  for (let i = 0; i < f.length; i++)
    if (f[i] > 0) {
      let j = i;
      while (j < f.length && f[j] > 0) j++;
      if (j - i >= 6)
        for (let k = i; k < j - 1; k++)
          glide.push(Math.abs(12 * Math.log2(f[k + 1]) - 12 * Math.log2(f[k])) / 0.01);
      i = j;
    }
  const pulses = voicePulses(x, rate, track),
    J = jitter(pulses),
    S = shimmer(x, rate, pulses),
    h = harmonicity(x, rate, lo).filter((q) => q > -100),
    [p5, p95] = percentiles(st, [5, 95]);
  Object.assign(o, {
    f0_mean: mean(v),
    f0_median: mid,
    f0_sd_st: std(st),
    f0_range_st: p95 - p5,
    f0_slope_st_s: glide.length ? median(glide) : NaN,
    jitter_local: 100 * J.local,
    jitter_rap: 100 * J.rap,
    shimmer_local: 100 * S.local,
    shimmer_apq5: 100 * S.apq5,
    hnr_mean: h.length ? mean(h) : NaN,
    hnr_sd: h.length ? std(h) : NaN,
    voiced_s: v.length * 0.01,
  });
  o.voiced_prop = o.voiced_s / Math.max(0.1, o.duration_s * o.speech_prop);
  return track;
}
function resonanceClues(x, rate, track, o) {
  const F = formants(rate === 8000 ? x : halveRate(x), 8000),
    a = [],
    b = [],
    w = [],
    T = [];
  if (!F) return;
  for (let i = 0; i < track.n; i++)
    if (track.freq[i] > 0) {
      const t = track.time(i),
        f1 = F.frequency(0, t),
        f2 = F.frequency(1, t);
      if (f1 > 150 && f1 < 1200 && f2 !== undefined) {
        a.push(f1);
        b.push(f2);
        w.push(F.bandwidth(0, t));
        T.push(t);
      }
    }
  if (a.length < 30) return;
  const jumps = [];
  for (let i = 1; i < a.length; i++) if (T[i] - T[i - 1] < 0.0101) jumps.push(Math.abs(a[i] - a[i - 1]));
  const [q1, q3] = percentiles(a, [25, 75]);
  Object.assign(o, {
    f1_mean: mean(a),
    f1_sd: std(a),
    f1_iqr: q3 - q1,
    f1_bw: median(w),
    f1_speed: jumps.length > 10 ? median(jumps) / 0.01 : NaN,
    f2_mean: mean(b),
    f2_sd: std(b),
  });
}

// ---------------------------------------------------------------- energy, brightness and change of the spectrum while talking
function spectrumClues(d, rate, o) {
  const keep = [];
  for (let i = 0; i < d.n; i++) if (d.pv[i] > 0.5 && d.db[i] > d.top - 25) keep.push(i);
  if (keep.length < 30) return;
  const M = new Float64Array(d.nf),
    nb = d.b - d.a + 1,
    fb = d.f.subarray(d.a, d.b + 1),
    cen = [],
    flat = [],
    roll = [],
    flux = [];
  let last = null,
    lastAt = -2;
  for (const i of keep) {
    const row = d.P.subarray(i * d.nf, (i + 1) * d.nf);
    for (let k = 0; k < d.nf; k++) M[k] += row[k];
    let s = 0,
      c = 0,
      lg = 0,
      sl = 0;
    for (let k = d.a; k <= d.b; k++) {
      s += row[k];
      c += row[k] * d.f[k];
      lg += Math.log(row[k] + 1e-15);
      sl += row[k];
    }
    cen.push(c / s);
    flat.push(10 * Math.log10(Math.exp(lg / nb) / (sl / nb)));
    let sum = 0,
      r = 0;
    for (let k = d.a; k <= d.b; k++) {
      sum += row[k] / s;
      if (sum < 0.85) r++;
    }
    roll.push(fb[Math.min(r, nb - 1)]);
    const root = new Float64Array(nb);
    for (let k = 0; k < nb; k++) root[k] = Math.sqrt(row[d.a + k] / s);
    if (i - lastAt === 1) {
      let q = 0;
      for (let k = 0; k < nb; k++) q += (root[k] - last[k]) ** 2;
      flux.push(Math.sqrt(q));
    }
    last = root;
    lastAt = i;
  }
  const P = M.map((v) => v / keep.length),
    power = (lo, hi) => {
      let s = 0;
      for (let k = 0; k < d.nf; k++) if (d.f[k] >= lo && d.f[k] < hi) s += P[k];
      return s;
    };
  let total = 0;
  for (let k = d.a; k <= d.b; k++) total += P[k];
  for (let i = 0; i < 4; i++)
    o[`band_${EDGES[i]}_${EDGES[i + 1]}`] = 10 * Math.log10(power(EDGES[i], EDGES[i + 1]) / total + NOTHING);
  const lx = Array.from(fb, (v) => Math.log2(v)),
    ly = Array.from(fb, (_, k) => 10 * Math.log10(P[d.a + k] + 1e-15)),
    mx = mean(lx),
    my = mean(ly);
  let up = 0,
    dn = 0;
  for (let k = 0; k < nb; k++) {
    up += (lx[k] - mx) * (ly[k] - my);
    dn += (lx[k] - mx) ** 2;
  }
  Object.assign(o, {
    centroid_mean: mean(cen),
    centroid_sd: std(cen),
    tilt_db_oct: up / dn,
    flatness_db: mean(flat),
    rolloff85: mean(roll),
    flux_mean: mean(flux),
    flux_sd: std(flux),
  });
}

// ---------------------------------------------------------------- everything for one piece
export function measure(samples, rate, finder) {
  const m = mean(samples),
    x = Float64Array.from(samples, (v) => v - m),
    dur = x.length / rate,
    o = { duration_s: dur },
    g = 0.7 / (absMax(x) + 1e-9),
    { p, hop } = finder.probabilities(
      Float32Array.from(x, (v) => v * g),
      rate,
    ),
    d = findPauses(x, rate, p, hop);
  if (!d) return { clues: o, detail: { probabilities: p, hop } };
  d.pauses = d.pauses.filter(([a, b]) => a > 0.15 && b < dur - 0.15); // the cut ends are not pauses
  const L = d.pauses.map(([a, b]) => b - a),
    sum = L.reduce((a, b) => a + b, 0),
    cuts = [0, ...d.pauses.flat(), dur],
    talk = [];
  for (let i = 0; i < cuts.length; i += 2) if (cuts[i + 1] - cuts[i] > 0.03) talk.push(cuts[i + 1] - cuts[i]);
  const min = dur / 60;
  Object.assign(o, {
    micro_per_min: L.filter((v) => v < 0.5).length / min,
    macro_per_min: L.filter((v) => v >= 0.5).length / min,
    pause_per_min: L.length / min,
    speech_prop: 1 - sum / dur,
    speech_seg_mean: mean(talk),
    speech_seg_sd: std(talk),
    pause_mean_s: L.length ? mean(L) : 0,
    pause_sd_s: L.length ? std(L) : 0,
    pause_max_s: L.length ? max(L) : 0,
    n_pauses: L.length,
  });
  const B = findBreaths(d),
    long = d.pauses.filter(([a, b]) => b - a >= 0.2),
    hit = long.filter(([a, b]) => B.some(([u, v]) => a <= u && v <= b + 0.02)).length;
  Object.assign(o, {
    breath_per_min: B.length / min,
    breath_s_mean: B.length ? mean(B.map(([u, v]) => v - u)) : 0,
    breath_pause_share: long.length ? hit / long.length : 0,
    n_breaths: B.length,
  });
  const track = pitchClues(x, rate, o);
  if (track) resonanceClues(x, rate, track, o);
  spectrumClues(d, rate, o);
  return {
    clues: o,
    detail: {
      probabilities: p,
      hop,
      pauses: d.pauses,
      breaths: B,
      pitch: track ? { freq: track.freq, t1: track.t1, step: track.step } : null,
      frames: d,
    },
  };
}
