// Whole chain: original recording -> clean-up -> phone line -> clues. Compares the website's code with the dataset of Steps 1 to 3.
import fs from "node:fs";
import { SpeechFinder } from "../site/engine/speech.js";
import { measure, ALL_CLUES } from "../site/engine/clues.js";
import { cleanUp, phoneCopy } from "../site/engine/phone.js";
const D = "parity_chain/",
  rd = (f) => {
    const b = fs.readFileSync(f);
    return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  },
  bin = fs.readFileSync("../site/models/speech-finder.bin"),
  finder = new SpeechFinder(
    new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length)),
    JSON.parse(fs.readFileSync("../site/models/speech-finder.json")),
  );
const ref = JSON.parse(fs.readFileSync(D + "reference.json")),
  P = { clean: {}, phone: {} },
  snr = { clean: [], phone_ideal: [] };
let len = 0,
  ms = [0, 0, 0];
const db = (a, b) => {
  let s = 0,
    e = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    s += b[i] ** 2;
    e += (a[i] - b[i]) ** 2;
  }
  return 10 * Math.log10(s / e);
};
for (const r of ref) {
  let t = performance.now();
  const c = cleanUp(rd(D + r.name + ".raw.f64"), r.rate, finder),
    q = rd(D + r.name + ".clean.f64");
  ms[0] += performance.now() - t;
  len = Math.max(len, Math.abs(c.audio.length - q.length));
  snr.clean.push(db(c.audio, q));
  t = performance.now();
  const ph = phoneCopy(c.audio);
  ms[1] += performance.now() - t;
  snr.phone_ideal.push(db(ph, rd(D + r.name + ".phone_ideal.f64")));
  for (const [v, x, sr] of [
    ["clean", c.audio, 16000],
    ["phone", ph, 8000],
  ]) {
    t = performance.now();
    const o = measure(x, sr, finder).clues;
    if (v === "phone") ms[2] += performance.now() - t;
    for (const k of ALL_CLUES) {
      const a = r[v][k],
        b = o[k];
      if (a !== null && Number.isFinite(b)) (P[v][k] ||= []).push([a, b]);
    }
  }
}
const mid = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1],
  corr = (p) => {
    const n = p.length,
      mx = p.reduce((s, v) => s + v[0], 0) / n,
      my = p.reduce((s, v) => s + v[1], 0) / n;
    let a = 0,
      b = 0,
      c = 0;
    for (const [x, y] of p) {
      a += (x - mx) * (y - my);
      b += (x - mx) ** 2;
      c += (y - my) ** 2;
    }
    return a / Math.sqrt(b * c);
  };
console.log(
  ref.length,
  "recordings | length differs by at most",
  len,
  "samples | clean copies match to",
  mid(snr.clean).toFixed(1),
  "dB (worst",
  Math.min(...snr.clean).toFixed(1) + ") | phone copies to",
  mid(snr.phone_ideal).toFixed(1),
  "dB (worst",
  Math.min(...snr.phone_ideal).toFixed(1) + ") | ms clean-up, phone, clues:",
  ms.map((v) => (v / ref.length).toFixed(0)).join(", "),
);
for (const v of ["clean", "phone"]) {
  const c = ALL_CLUES.map((k) => [k, corr(P[v][k])]).sort((a, b) => a[1] - b[1]);
  console.log(
    v,
    "correlation with the published clue table: lowest",
    c
      .slice(0, 8)
      .map(([k, r]) => k + " " + r.toFixed(4))
      .join(", "),
    "| median",
    mid(c.map((x) => x[1])).toFixed(5),
  );
}
