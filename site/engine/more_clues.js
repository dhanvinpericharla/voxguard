// VoxGuard measuring engine, part 6: more clues for version 3. Everything is measured on the phone copy (8 kHz, 300 to 3,400 Hz).
//   sound colour (cepstrum), rhythm (how the loudness swings, syllable beats), the finest movements of the pitch, voice clarity, breaths, and the background in the pauses
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { mean, std, median, percentiles, powerFrames, fft } from "./dsp.js";

const NC = 11,
  NB = 20;
const seq = (n, f) => Array.from({ length: n }, (_, i) => f(i));
export const MORE = {
  frequency: [
    ...seq(NC, (i) => `colour_${i + 1}`),
    ...seq(NC, (i) => `colour_sd_${i + 1}`),
    ...seq(NC, (i) => `colour_move_${i + 1}`),
  ],
  pitch: [
    "f0_micro_50",
    "f0_micro_110",
    "f0_bend",
    "f0_flat_share",
    "f0_fast_share",
    "f0_run_range",
    "f0_run_spread",
    "f0_fall",
    "f0_skew",
    "f0_jump_share",
    "voiced_run_s",
    "voiced_run_sd",
    "clarity_mean",
    "clarity_sd",
    "loud_pitch_link",
  ],
  timing: [
    "swing_1_2",
    "swing_2_4",
    "swing_4_6",
    "swing_6_10",
    "swing_10_16",
    "swing_16_30",
    "beat_rate",
    "beat_gap_sd",
    "beat_npvi",
    "beat_level_sd",
    "beat_dip",
    "rise_speed",
    "fall_speed",
    "seg_cv",
    "pause_cv",
  ],
  breath: ["breath_level", "breath_level_sd", "breath_s_sd", "breath_to_word"],
  background: ["gap_level", "gap_level_sd", "gap_flat", "gap_tilt", "gap_change"],
};
export const MORE_CLUES = Object.values(MORE).flat();
const DCT = seq(NC, (k) => seq(NB, (j) => Math.sqrt(2 / NB) * Math.cos((Math.PI * (k + 1) * (j + 0.5)) / NB)));

export function moreClues(x, rate, clues, detail) {
  const o = {},
    d = detail.frames;
  if (!d) return o;
  const talk = [];
  for (let i = 0; i < d.n; i++) if (d.pv[i] > 0.5 && d.db[i] > d.top - 25) talk.push(i);
  if (talk.length < 50) return o;
  colour(d, talk, o);
  swing(d, detail, clues, o);
  if (detail.pitch) finePitch(x, rate, d, detail.pitch, o);
  breaths(detail, d, o);
  background(d, detail, talk, o);
  return o;
}

// ---------------------------------------------------------------- sound colour: 11 numbers that describe the shape of the spectrum, their spread and their speed
function colour(d, talk, o) {
  const nb = d.b - d.a + 1,
    C = new Map();
  for (const i of talk) {
    const L = new Float64Array(NB),
      row = i * d.nf + d.a;
    for (let j = 0; j < NB; j++) {
      const u = Math.floor((j * nb) / NB),
        v = Math.floor(((j + 1) * nb) / NB);
      let s = 0;
      for (let k = u; k < v; k++) s += d.P[row + k];
      L[j] = 10 * Math.log10(s / (v - u) + 1e-12);
    }
    C.set(
      i,
      DCT.map((w) => w.reduce((s, c, j) => s + c * L[j], 0)),
    );
  }
  const all = [...C.values()];
  for (let k = 0; k < NC; k++) {
    const v = all.map((c) => c[k]),
      move = [];
    for (const [i, c] of C) {
      const q = C.get(i + 2);
      if (q) move.push(Math.abs(q[k] - c[k]));
    }
    o[`colour_${k + 1}`] = mean(v);
    o[`colour_sd_${k + 1}`] = std(v);
    o[`colour_move_${k + 1}`] = move.length ? mean(move) : NaN;
  }
}

// ---------------------------------------------------------------- rhythm: how fast the loudness swings, and the beat of the syllables
function smooth(v, h) {
  const n = v.length,
    y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0,
      k = 0;
    for (let j = Math.max(0, i - h); j <= Math.min(n - 1, i + h); j++) {
      s += v[j];
      k++;
    }
    y[i] = s / k;
  }
  return y;
}
function swing(d, detail, clues, o) {
  const env = Float64Array.from(d.db, (v) => 10 ** (Math.max(v, d.top - 45) / 20)),
    m = mean(env),
    size = 256,
    S = new Float64Array(size / 2 + 1);
  let count = 0;
  for (let s = 0; s === 0 || s + size <= d.n; s += size / 2) {
    const re = new Float64Array(size),
      im = new Float64Array(size),
      n = Math.min(size, d.n - s);
    for (let i = 0; i < n; i++) re[i] = (env[s + i] / m - 1) * (0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / n));
    fft(re, im);
    for (let k = 0; k <= size / 2; k++) S[k] += re[k] ** 2 + im[k] ** 2;
    count++;
  }
  const hz = 100 / size,
    E = (a, b) => {
      let s = 0;
      for (let k = 0; k <= size / 2; k++) if (k * hz >= a && k * hz < b) s += S[k];
      return s;
    },
    all = E(0.8, 30) + 1e-12;
  for (const [a, b, name] of [
    [0.8, 2, "swing_1_2"],
    [2, 4, "swing_2_4"],
    [4, 6, "swing_4_6"],
    [6, 10, "swing_6_10"],
    [10, 16, "swing_10_16"],
    [16, 30, "swing_16_30"],
  ])
    o[name] = 10 * Math.log10(E(a, b) / all + 1e-6);
  // beats: loudness peaks that stand out by 2 dB or more
  const L = smooth(d.db, 3),
    peaks = [];
  let low = L[0],
    top = -Infinity,
    at = 0,
    up = true,
    dip = [];
  for (let i = 1; i < d.n; i++) {
    if (up) {
      if (L[i] > top) {
        top = L[i];
        at = i;
      } else if (L[i] < top - 2) {
        if (top > d.top - 22 && d.pv[at] > 0.5) peaks.push({ at, level: top, before: low });
        up = false;
        low = L[i];
      }
    } else if (L[i] < low) low = L[i];
    else if (L[i] > low + 2) {
      up = true;
      top = L[i];
      at = i;
    }
  }
  const inPause = (a, b) => detail.pauses.some(([u, v]) => u * 100 < b && v * 100 > a),
    gaps = [],
    pair = [];
  for (let i = 1; i < peaks.length; i++) {
    if (inPause(peaks[i - 1].at, peaks[i].at)) {
      gaps.push(NaN);
      continue;
    }
    gaps.push((peaks[i].at - peaks[i - 1].at) / 100);
    dip.push((peaks[i].level + peaks[i - 1].level) / 2 - peaks[i].before);
  }
  for (let i = 1; i < gaps.length; i++)
    if (gaps[i] > 0 && gaps[i - 1] > 0) pair.push((200 * Math.abs(gaps[i] - gaps[i - 1])) / (gaps[i] + gaps[i - 1]));
  const g = gaps.filter((v) => v > 0);
  o.beat_rate = peaks.length / Math.max(0.5, clues.duration_s * clues.speech_prop);
  o.beat_gap_sd = g.length > 4 ? std(g.map(Math.log)) : NaN;
  o.beat_npvi = pair.length > 3 ? mean(pair) : NaN;
  o.beat_level_sd = peaks.length > 4 ? std(peaks.map((p) => p.level)) : NaN;
  o.beat_dip = dip.length > 3 ? mean(dip) : NaN;
  const rise = [],
    fall = [];
  for (let i = 2; i < d.n - 2; i++)
    if (d.db[i] > d.top - 30) {
      const s = (d.db[i + 2] - d.db[i - 2]) / 4;
      if (s > 0.5) rise.push(s);
      else if (s < -0.5) fall.push(-s);
    }
  o.rise_speed = rise.length ? mean(rise) : NaN;
  o.fall_speed = fall.length ? mean(fall) : NaN;
  o.seg_cv = clues.speech_seg_mean ? clues.speech_seg_sd / clues.speech_seg_mean : NaN;
  o.pause_cv = clues.pause_mean_s ? clues.pause_sd_s / clues.pause_mean_s : NaN;
}

// ---------------------------------------------------------------- the finest movements of the pitch, and how clear the voice is
function finePitch(x, rate, d, pitch, o) {
  const f = pitch.freq,
    runs = [];
  for (let i = 0; i < f.length; i++)
    if (f[i] > 0) {
      let j = i;
      while (j < f.length && f[j] > 0) j++;
      runs.push([i, j]);
      i = j;
    }
  const st = Float64Array.from(f, (v) => (v > 0 ? 12 * Math.log2(v) : NaN)),
    m50 = [],
    m110 = [],
    bend = [],
    slope = [],
    range = [],
    mids = [],
    fall = [];
  let jumps = 0,
    steps = 0;
  for (const [a, b] of runs) {
    const v = st.slice(a, b);
    for (let i = 1; i < v.length; i++) {
      steps++;
      if (Math.abs(v[i] - v[i - 1]) > 4) jumps++;
    }
    if (v.length < 8) continue;
    const s2 = smooth(v, 2),
      s5 = smooth(v, 5);
    for (let i = 2; i < v.length - 2; i++) m50.push(Math.abs(v[i] - s2[i]));
    if (v.length >= 14) for (let i = 5; i < v.length - 5; i++) m110.push(Math.abs(v[i] - s5[i]));
    for (let i = 1; i < v.length - 1; i++) bend.push(Math.abs(v[i + 1] - 2 * v[i] + v[i - 1]));
    for (let i = 2; i < v.length - 2; i++) slope.push((v[i + 2] - v[i - 2]) / 0.04);
    const [p10, p50, p90] = percentiles(v, [10, 50, 90]);
    range.push(p90 - p10);
    mids.push(p50);
    if (v.length >= 20) {
      const h = v.length >> 1;
      fall.push(mean(v.slice(h)) - mean(v.slice(0, h)));
    }
  }
  if (slope.length < 20) return;
  const v = Array.from(st).filter((q) => q === q),
    mv = mean(v),
    sv = std(v),
    len = runs.map(([a, b]) => (b - a) * pitch.step);
  Object.assign(o, {
    f0_micro_50: 100 * mean(m50),
    f0_micro_110: m110.length ? 100 * mean(m110) : NaN,
    f0_bend: 100 * mean(bend),
    f0_flat_share: slope.filter((s) => Math.abs(s) < 5).length / slope.length,
    f0_fast_share: slope.filter((s) => Math.abs(s) > 50).length / slope.length,
    f0_run_range: mean(range),
    f0_run_spread: mids.length > 2 ? std(mids) : NaN,
    f0_fall: fall.length ? mean(fall) : NaN,
    f0_skew: sv > 0 ? mean(v.map((q) => ((q - mv) / sv) ** 3)) : NaN,
    f0_jump_share: steps ? jumps / steps : NaN,
    voiced_run_s: mean(len),
    voiced_run_sd: std(len),
  });
  // clarity: how far the peak of the voice stands out in the spectrum of the spectrum
  const size = 512,
    { P, n, nf } = powerFrames(x, 320, 160, size),
    hz = rate / size,
    a = Math.ceil(300 / hz),
    b = Math.floor(3400 / hz),
    w = b - a + 1,
    big = 1024,
    from = Math.round(big * hz * 0.002),
    to = Math.round(big * hz * 0.0165),
    clear = [],
    link = [[], []];
  for (let i = 0; i < n; i++) {
    const t = (i * 160 + 160) / rate,
      q = Math.round((t - pitch.t1) / pitch.step);
    if (!(f[q] > 0)) continue;
    const L = new Float64Array(w);
    let sy = 0,
      sxy = 0;
    const mx = (w - 1) / 2,
      sxx = (w * (w * w - 1)) / 12;
    for (let k = 0; k < w; k++) {
      L[k] = 10 * Math.log10(P[i * nf + a + k] + 1e-13);
      sy += L[k];
      sxy += (k - mx) * L[k];
    }
    const re = new Float64Array(big),
      im = new Float64Array(big);
    for (let k = 0; k < w; k++)
      re[k] = (L[k] - sy / w - (sxy / sxx) * (k - mx)) * (0.5 - 0.5 * Math.cos((2 * Math.PI * (k + 0.5)) / w));
    fft(re, im);
    let peak = 0,
      sum = 0;
    for (let k = from; k <= to; k++) {
      const v = Math.hypot(re[k], im[k]);
      sum += v;
      if (v > peak) peak = v;
    }
    clear.push(20 * Math.log10(peak / (sum / (to - from + 1)) + 1e-9));
    const j = Math.min(d.n - 1, Math.round(t * 100 - 1));
    link[0].push(d.db[j]);
    link[1].push(st[q]);
  }
  if (clear.length < 20) return;
  o.clarity_mean = mean(clear);
  o.clarity_sd = std(clear);
  const [u, z] = link,
    mu = mean(u),
    mz = mean(z),
    su = std(u),
    sz = std(z);
  o.loud_pitch_link = su > 0 && sz > 0 ? mean(u.map((v, i) => (v - mu) * (z[i] - mz))) / (su * sz) : NaN;
}

// ---------------------------------------------------------------- breaths, and the background in the pauses
function breaths(detail, d, o) {
  const B = detail.breaths;
  if (!B.length) return; // no breath: these four stay empty, the judge has a rule for that
  o.breath_level = mean(B.map((b) => b[2]));
  o.breath_level_sd = B.length > 1 ? std(B.map((b) => b[2])) : NaN;
  o.breath_s_sd = B.length > 1 ? std(B.map((b) => b[1] - b[0])) : NaN;
  o.breath_to_word = mean(
    B.map(([, v]) => {
      const p = detail.pauses.find(([a, b]) => a <= v && v <= b + 0.03);
      return p ? Math.max(0, p[1] - v) : 0;
    }),
  );
}
function background(d, detail, talk, o) {
  const quiet = [],
    level = [];
  for (const [u, v] of detail.pauses) {
    const a = Math.ceil(u * 100 + 3),
      b = Math.min(d.n, Math.floor(v * 100 - 3)),
      part = [];
    for (let i = a; i < b; i++) {
      quiet.push(i);
      part.push(d.db[i]);
    }
    if (part.length > 3) level.push(median(part));
  }
  if (quiet.length < 15) return;
  const v = quiet.map((i) => d.db[i]),
    [p20, p80] = percentiles(v, [20, 80]),
    nb = d.b - d.a + 1,
    Q = new Float64Array(nb),
    T = new Float64Array(nb);
  for (const i of quiet) for (let k = 0; k < nb; k++) Q[k] += d.P[i * d.nf + d.a + k];
  for (const i of talk) for (let k = 0; k < nb; k++) T[k] += d.P[i * d.nf + d.a + k];
  let s = 0,
    lg = 0;
  for (let k = 0; k < nb; k++) {
    const w = Q[k] / quiet.length + 1e-15;
    s += w;
    lg += Math.log(w);
  }
  const half = nb >> 1,
    part = (A, a, b) => {
      let q = 1e-15;
      for (let k = a; k < b; k++) q += A[k];
      return q;
    };
  o.gap_level = median(v) - d.top;
  o.gap_level_sd = p80 - p20;
  o.gap_flat = 10 * Math.log10(Math.exp(lg / nb) / (s / nb));
  o.gap_tilt =
    10 * Math.log10(part(Q, half, nb) / part(Q, 0, half)) - 10 * Math.log10(part(T, half, nb) / part(T, 0, half));
  o.gap_change = level.length > 1 ? std(level) : NaN;
}
