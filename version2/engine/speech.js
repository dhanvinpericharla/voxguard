// VoxGuard measuring engine, part 2: where is somebody talking?
// Runs the Silero speech finder (MIT license, github.com/snakers4/silero-vad), a small neural network, in plain JavaScript.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { fft } from "./dsp.js";

const sigmoid = (v) => 1 / (1 + Math.exp(-v));
function dot(a, i, b, j, n) {
  // sum of products; four at a time is faster
  let s = 0,
    t = 0,
    u = 0,
    v = 0,
    k = 0;
  for (; k + 3 < n; k += 4) {
    s += a[i + k] * b[j + k];
    t += a[i + k + 1] * b[j + k + 1];
    u += a[i + k + 2] * b[j + k + 2];
    v += a[i + k + 3] * b[j + k + 3];
  }
  for (; k < n; k++) s += a[i + k] * b[j + k];
  return s + t + u + v;
}

export class SpeechFinder {
  constructor(numbers, index) {
    // numbers: Float32Array with all weights, index: name -> [start, shape]
    this.nets = {};
    for (const [rate, chunk, context, size, tag] of [
      [8000, 256, 32, 128, "8k"],
      [16000, 512, 64, 256, "16k"],
    ]) {
      const w = (name) => {
          const [start, shape] = index[`${tag}/${name}`];
          return numbers.subarray(start, start + shape.reduce((a, b) => a * b, 1));
        },
        bins = size / 2 + 1;
      const conv = [
        [bins, 128, 1],
        [128, 64, 2],
        [64, 64, 2],
        [64, 128, 1],
      ].map(([i, o, step], k) => {
        // weights sorted so that values used together lie together
        const raw = w(`encoder.${k}.reparam_conv.weight`),
          s = new Float32Array(raw.length);
        for (let a = 0; a < o; a++)
          for (let b = 0; b < i; b++)
            for (let c = 0; c < 3; c++) s[(a * 3 + c) * i + b] = raw[(a * i + b) * 3 + c];
        return { i, o, step, w: s, b: w(`encoder.${k}.reparam_conv.bias`) };
      });
      const bias = Float32Array.from(w("decoder.rnn.bias_ih")),
        more = w("decoder.rnn.bias_hh");
      for (let k = 0; k < 512; k++) bias[k] += more[k];
      this.nets[rate] = {
        chunk,
        context,
        size,
        bins,
        conv,
        bias,
        ih: w("decoder.rnn.weight_ih"),
        hh: w("decoder.rnn.weight_hh"),
        ow: w("decoder.decoder.2.weight"),
        ob: w("decoder.decoder.2.bias")[0],
        hann: Float64Array.from({ length: size }, (_, t) => 0.5 - 0.5 * Math.cos((2 * Math.PI * t) / size)),
      };
    }
  }

  /** Chance of speech, one value for every 32 ms. */
  probabilities(x, rate) {
    const N = this.nets[rate],
      { chunk, context, size, bins, hann } = N,
      m = Math.ceil(x.length / chunk),
      p = new Float32Array(m),
      hop = size / 2,
      end = context + chunk;
    const h = new Float32Array(128),
      c = new Float32Array(128),
      buf = new Float64Array(end + context),
      re = new Float64Array(size),
      im = new Float64Array(size),
      gate = new Float64Array(512);
    for (let i = 0; i < m; i++) {
      buf.copyWithin(0, chunk, end);
      if (i === 0) buf.fill(0, 0, context); // the last samples of the chunk before
      for (let j = 0; j < chunk; j++) {
        const q = i * chunk + j;
        buf[context + j] = q < x.length ? x[q] : 0;
      }
      for (let j = 0; j < context; j++) buf[end + j] = buf[end - 2 - j]; // mirror at the right edge
      let y = new Float32Array(bins * 4),
        len = 4; // spectrum of four overlapping windows, two per transform
      for (let t = 0; t < 4; t += 2) {
        for (let j = 0; j < size; j++) {
          re[j] = buf[t * hop + j] * hann[j];
          im[j] = buf[(t + 1) * hop + j] * hann[j];
        }
        fft(re, im);
        for (let k = 0; k < bins; k++) {
          const q = (size - k) % size,
            a = re[k] + re[q],
            b = im[k] - im[q],
            c = im[k] + im[q],
            d = re[q] - re[k];
          y[t * bins + k] = 0.5 * Math.sqrt(a * a + b * b);
          y[(t + 1) * bins + k] = 0.5 * Math.sqrt(c * c + d * d);
        }
      }
      for (const L of N.conv) {
        // four small filters, each looks at three neighbours in time
        const out = Math.floor((len - 1) / L.step) + 1,
          z = new Float32Array(L.o * out);
        for (let t = 0; t < out; t++)
          for (let o = 0; o < L.o; o++) {
            let s = L.b[o];
            for (let k = 0; k < 3; k++) {
              const q = t * L.step - 1 + k;
              if (q >= 0 && q < len) s += dot(L.w, (o * 3 + k) * L.i, y, q * L.i, L.i);
            }
            z[t * L.o + o] = s > 0 ? s : 0;
          }
        y = z;
        len = out;
      }
      for (let g = 0; g < 512; g++)
        gate[g] = N.bias[g] + dot(N.ih, g * 128, y, 0, 128) + dot(N.hh, g * 128, h, 0, 128);
      let out = N.ob; // memory cell (LSTM) and the final value
      for (let k = 0; k < 128; k++) {
        c[k] = sigmoid(gate[128 + k]) * c[k] + sigmoid(gate[k]) * Math.tanh(gate[256 + k]);
        h[k] = sigmoid(gate[384 + k]) * Math.tanh(c[k]);
        if (h[k] > 0) out += N.ow[k] * h[k];
      }
      p[i] = sigmoid(out);
    }
    return { p, hop: chunk / rate };
  }
}

/** Speech parts in seconds. Silero's own rule: speech starts at 0.5 and ends at 0.35. */
export function segments(p, hop, on = 0.5, off = 0.35, minSpeech = 0.1, minSilence = 0.1) {
  const seg = [],
    out = [];
  let active = false,
    a = 0;
  for (let i = 0; i < p.length; i++) {
    if (!active && p[i] >= on) {
      active = true;
      a = i;
    } else if (active && p[i] < off) {
      active = false;
      seg.push([a * hop, i * hop]);
    }
  }
  if (active) seg.push([a * hop, p.length * hop]);
  for (const s of seg) {
    if (out.length && s[0] - out[out.length - 1][1] < minSilence) out[out.length - 1][1] = s[1];
    else out.push(s);
  }
  return out.filter((s) => s[1] - s[0] >= minSpeech);
}
