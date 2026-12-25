// Does the website's measuring engine give the same 41 numbers as the Python code of Steps 1 to 3?
// usage: node parity_test.mjs [folder with reference.json and .f64 files]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpeechFinder } from "../site/engine/speech.js";
import { measure, ALL_CLUES } from "../site/engine/clues.js";
const here = path.dirname(fileURLToPath(import.meta.url)),
  dir = process.argv[2] || path.join(here, "parity"),
  M = path.join(here, "../site/models");
const bin = fs.readFileSync(path.join(M, "speech-finder.bin")),
  finder = new SpeechFinder(
    new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length)),
    JSON.parse(fs.readFileSync(path.join(M, "speech-finder.json"))),
  );
const ref = JSON.parse(fs.readFileSync(path.join(dir, "reference.json"))),
  err = {},
  val = {};
let vad = 0,
  ms = 0,
  sec = 0,
  missing = 0;
for (const r of ref) {
  const b = fs.readFileSync(path.join(dir, r.name + ".f64")),
    x = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)),
    t = performance.now(),
    { clues, detail } = measure(x, r.rate, finder);
  ms += performance.now() - t;
  sec += x.length / r.rate;
  r.vad.forEach((v, i) => (vad = Math.max(vad, Math.abs(v - detail.probabilities[i]))));
  for (const c of ALL_CLUES) {
    const a = r.clues[c],
      q = clues[c];
    const A = a === null || a === undefined,
      Q = q === undefined || !Number.isFinite(q);
    if (A !== Q) {
      missing++;
      console.log("missing differs", r.name, c, a, q);
      continue;
    }
    if (A) continue;
    (err[c] ||= []).push(Math.abs(a - q));
    (val[c] ||= []).push(a);
  }
}
const sd = (a) => {
  const m = a.reduce((x, y) => x + y, 0) / a.length;
  return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length);
};
console.log(
  `${ref.length} files, speech finder off by at most ${vad.toExponential(1)}, ${((ms / sec) * 10).toFixed(0)} ms per 10 s of audio, ${missing} missing values that differ`,
);
console.log(
  "clue".padEnd(20),
  "largest error",
  " in % of the clue's spread",
  " share within 1% of the spread",
);
for (const c of ALL_CLUES) {
  const s = sd(val[c]),
    m = Math.max(...err[c]);
  console.log(
    c.padEnd(20),
    m.toExponential(2).padStart(12),
    ((100 * m) / s).toFixed(4).padStart(14),
    (((err[c].filter((e) => e < 0.01 * s).length / err[c].length) * 100).toFixed(1) + "%").padStart(22),
  );
}
