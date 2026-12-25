// Draws the five small pictures of "How it works" from a real recording (LibriSpeech, CC BY 4.0), with the website's own engine.
import fs from "fs";
import { execFileSync } from "child_process";
import { SpeechFinder } from "../site/engine/speech.js";
import { cleanUp, phoneCopy } from "../site/engine/phone.js";
import { measure } from "../site/engine/clues.js";
import { powerFrames } from "../site/engine/dsp.js";
import { melPicture } from "../site/engine/ear.js";
const M = "/voxguard/site/models/",
  b = fs.readFileSync(M + "speech-finder.bin"),
  F = new SpeechFinder(
    new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)),
    JSON.parse(fs.readFileSync(M + "speech-finder.json")),
  );
const read = (f) =>
    new Float32Array(
      new Uint8Array(
        execFileSync("ffmpeg", ["-v", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], {
          maxBuffer: 1 << 30,
        }),
      ).buffer,
    ),
  n1 = (v) => Number(v.toFixed(1));
const [raw, c2, c3] = process.argv.slice(2).map(read),
  W = 220,
  H = 96;
const peakOf = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const bars = (x, x0, w, mid, h, step = 2.4) => {
  const n = Math.floor(w / step),
    p = peakOf(x);
  let d = "";
  for (let i = 0; i < n; i++) {
    let m = 0;
    for (let j = Math.floor((i * x.length) / n); j < ((i + 1) * x.length) / n; j++)
      m = Math.max(m, Math.abs(x[j] || 0));
    const a = Math.max(0.6, ((m / p) * h) / 2);
    d += `M${n1(x0 + i * step + step / 2)} ${n1(mid - a)}v${n1(2 * a)}`;
  }
  return d;
};
const svg = (inner, label) => `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">${inner}</svg>`,
  line = (d, w = 1.6, more = "") =>
    `<path d="${d}" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" ${more}/>`;
// 1 clean up
const pad = 16000 * 1.4,
  x = new Float32Array(raw.length + 2 * pad);
for (let i = 0; i < x.length; i++) x[i] = (Math.random() - 0.5) * 0.004;
raw.forEach((v, i) => (x[i + pad] += v));
const c = cleanUp(x, 16000, F),
  a = ((c.start * 16000) / x.length) * W,
  e = a + (c.audio.length / x.length) * W,
  cutW = [x.subarray(0, c.start * 16000), x.subarray(c.start * 16000, c.start * 16000 + c.audio.length)];
const one = svg(
  line(bars(cutW[1], a, e - a, 48, 74), 1.5) +
    line(`M0 48H${n1(a - 4)}M${n1(e + 4)} 48H${W}`, 1.5, 'opacity=".45" stroke-dasharray="1 5"') +
    line(`M${n1(a)} 6V90M${n1(e)} 6V90`, 2),
  "A voice with its silent ends cut off",
);
// 2 cut
const two = svg(
  [raw, c2, c3]
    .map(
      (v, i) =>
        `<rect x="${i * 76}" y="8" width="68" height="62" rx="6" fill="currentColor" opacity=".09"/>` +
        line(bars(v.subarray(0, 160000), i * 76 + 5, 58, 39, 50), 1.5) +
        `<text x="${i * 76 + 34}" y="90" text-anchor="middle" font-size="14" fill="currentColor">10 s</text>`,
    )
    .join(""),
  "A recording cut into three pieces of ten seconds",
);
// 3 phone line
const { P, n, nf } = powerFrames(c.audio, 400, 160, 512),
  L = Array.from({ length: nf }, (_, k) => {
    let s = 0;
    for (let t = 0; t < n; t++) s += P[t * nf + k];
    return 10 * Math.log10(s / n + 1e-12);
  }),
  hi = Math.max(...L),
  S = L.map((_, k) => {
    let s = 0,
      m = 0;
    for (let j = Math.max(0, k - 3); j <= Math.min(nf - 1, k + 3); j++) {
      s += L[j];
      m++;
    }
    return s / m;
  }),
  X = (k) => (k / (nf - 1)) * W,
  Y = (v) => Math.min(70, 8 + ((hi - v) / 58) * 62),
  area = (lo, up) => {
    let d = "";
    for (let k = 0; k < nf; k++) {
      const f = k * 31.25;
      if (f >= lo && f <= up) d += `${d ? "L" : `M${n1(X(k))} 70L`}${n1(X(k))} ${n1(Y(S[k]))}`;
    }
    return d + `L${n1((up / 8000) * W)} 70Z`;
  };
const three = svg(
  `<path d="${area(0, 8000)}" fill="currentColor" opacity=".18"/><path d="${area(300, 3400)}" fill="currentColor"/>` +
    line(`M0 70H${W}`, 1.6) +
    `<text x="${(300 / 8000) * W}" y="90" font-size="14" fill="currentColor">300 to 3,400 Hz</text>`,
  "The tones of a voice. Only those from 300 to 3,400 hertz pass the phone line",
);
// 4 measure
const ph = phoneCopy(c.audio.subarray(0, 160000)),
  { detail: d } = measure(ph, 8000, F),
  sx = (t) => (t / 10) * W,
  p = d.pitch,
  V = p.freq.filter((v) => v > 0).sort((q, r) => q - r),
  lo = V[Math.floor(V.length * 0.03)],
  up = V[Math.floor(V.length * 0.97)];
let pd = "",
  on = false;
p.freq.forEach((v, i) => {
  const ok = v > 0,
    y = 34 - Math.min(1, Math.max(0, Math.log(v / lo) / Math.log(up / lo))) * 28;
  if (ok && (i % 2 === 0 || !on)) pd += `${on ? "L" : "M"}${n1(sx(p.t1 + i * p.step))} ${n1(y)}`;
  on = ok;
});
const four = svg(
  line(pd, 1.8) +
    `<rect x="0" y="50" width="${W}" height="30" rx="3" fill="currentColor"/>` +
    d.pauses
      .map(
        ([q, r]) =>
          `<rect x="${n1(sx(q))}" y="49" width="${n1(sx(r - q))}" height="32" fill="var(--panel)"/>`,
      )
      .join("") +
    d.breaths
      .map(([q, r]) => {
        const m = n1(sx((q + r) / 2));
        return line(`M${m - 6} 62q3 -4 6 0t6 0M${m - 6} 69q3 -4 6 0t6 0`, 1.8);
      })
      .join("") +
    `<text x="0" y="95" font-size="13" fill="currentColor">pauses and breaths</text>`,
  "The pitch line of a voice above its pauses and breaths",
);
// 5 listen: the picture that the trained ear reads, as squares of different size
const { M: mel, T } = melPicture(c.audio.subarray(16000, 16000 * 5)),
  cols = 26,
  rowsN = 10,
  cell = W / cols;
let sq = "";
for (let q = 0; q < cols; q++)
  for (let r = 0; r < rowsN; r++) {
    let v = 0,
      m = 0;
    for (let t = Math.floor((q * T) / cols); t < ((q + 1) * T) / cols; t++)
      for (let j = r * 8; j < r * 8 + 8; j++) {
        v += mel[t * 80 + j];
        m++;
      }
    const z = Math.max(0, Math.min(1, (v / m - 0.15) / 0.75)),
      e = n1(cell * 0.94 * Math.sqrt(z));
    if (e > 1)
      sq += `M${n1(q * cell + (cell - e) / 2)} ${n1((rowsN - 1 - r) * cell + (cell - e) / 2 + 4)}h${e}v${e}h-${e}z`;
  }
const ear = svg(
  `<path d="${sq}" fill="currentColor"/>`,
  "A picture of the sound, made of squares: big squares are strong tones",
);
// 6 decide
const five = svg(
  line("M44 12L22 38M44 12L66 38M22 38L10 64M22 38L34 64M66 38L54 64M66 38L78 64", 1.8) +
    [
      [44, 12],
      [22, 38],
      [66, 38],
      [10, 64],
      [34, 64],
      [54, 64],
      [78, 64],
    ]
      .map(
        ([q, r], i) =>
          `<circle cx="${q}" cy="${r}" r="5" fill="${i % 3 === 1 ? "var(--panel)" : "currentColor"}" stroke="currentColor" stroke-width="1.8"/>`,
      )
      .join("") +
    line(
      [14, 38, 62]
        .flatMap((q) => [26, 50].map((r) => `M142 ${q}L176 ${r}`))
        .concat([26, 50].map((r) => `M176 ${r}L208 38`))
        .join(""),
      1.3,
    ) +
    [
      [142, 14],
      [142, 38],
      [142, 62],
      [176, 26],
      [176, 50],
      [208, 38],
    ]
      .map(([q, r]) => `<circle cx="${q}" cy="${r}" r="5" fill="currentColor"/>`)
      .join("") +
    `<text x="44" y="90" text-anchor="middle" font-size="14" fill="currentColor">trees</text><text x="175" y="90" text-anchor="middle" font-size="14" fill="currentColor">trained ear</text><text x="110" y="44" text-anchor="middle" font-size="22" font-weight="700" fill="currentColor">+</text>`,
  "Decision trees and a small neural network decide together",
);
const steps = [
  [
    "Clean up",
    "VoxGuard finds where somebody is talking, cuts the silent ends off, and sets every recording to the same loudness. A loud voice and a soft voice get the same chance.",
    one,
  ],
  [
    "Cut",
    "The recording is cut into pieces of about 10 seconds. A pause clue needs that long. A 30-second call becomes three pieces.",
    two,
  ],
  [
    "Phone line",
    "For the clues, each piece goes through a phone line made of math: only sounds from 300 to 3,400 hertz get through. Every voice is measured at phone quality, because that is where scam calls happen.",
    three,
  ],
  [
    "Measure",
    "It measures 41 clues: 18 about frequency (which tones are strong), 11 about pitch (how the voice moves up and down), and 12 about timing (pauses and breaths).",
    four,
  ],
  [
    "Listen",
    "A trained ear, a small neural network, looks at a picture of the full sound. It started as part of Whisper, an open network that already knows speech, and we trained it to tell people from AI.",
    ear,
  ],
  [
    "Decide",
    "Hundreds of small decision trees read the clues. The trained ear gives its own answer. Both answers are combined, and the pieces are averaged into one result.",
    five,
  ],
];
let h = fs.readFileSync("../site/index.html", "utf8");
const from = h.indexOf('<ol class="steps">'),
  to = h.indexOf("</ol>", from) + 5;
h =
  h.slice(0, from) +
  '<ol class="steps">\n' +
  steps.map(([q, t, pic]) => `    <li>${pic}<h3>${q}</h3><p>${t}</p></li>`).join("\n") +
  "\n  </ol>" +
  h.slice(to);
fs.writeFileSync("../site/index.html", h);
console.log("drawn");
