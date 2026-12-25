// Step 4, part 2. Measure the 41 clues of every piece with the website's own engine (site/engine). So the models learn from exactly the numbers the website will produce.
// usage: node a2_measure_pieces.mjs worker n_workers [samples folder] [output prefix]        (safe to stop and start again)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpeechFinder } from "../site/engine/speech.js";
import { measure, ALL_CLUES } from "../site/engine/clues.js";
const here = path.dirname(fileURLToPath(import.meta.url)),
  k = +process.argv[2],
  n = +process.argv[3],
  dir = process.argv[4] || path.join(here, "samples"),
  out = `${process.argv[5] || path.join(here, "clues")}_${k}.csv`;
const bin = fs.readFileSync(path.join(here, "../site/models/speech-finder.bin")),
  finder = new SpeechFinder(
    new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length)),
    JSON.parse(fs.readFileSync(path.join(here, "../site/models/speech-finder.json"))),
  );
const index = JSON.parse(fs.readFileSync(path.join(dir, "index.json"))),
  jobs = [];
for (const v of Object.keys(index)) for (const q of index[v]) jobs.push([v, ...q]);
jobs.sort((a, b) => (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
const col = [
  "clip_id",
  "piece",
  "version",
  "duration_s",
  "voiced_s",
  "n_pauses",
  "n_breaths",
  "f0_median",
  ...ALL_CLUES,
];
const done = new Set(
    fs.existsSync(out)
      ? fs
          .readFileSync(out, "utf8")
          .split("\n")
          .slice(1)
          .filter(Boolean)
          .map((l) => l.split(",").slice(0, 3).join(","))
      : [],
  ),
  fh = fs.openSync(out, "a");
if (!done.size) fs.writeSync(fh, col.join(",") + "\n");
const files = Object.fromEntries(Object.keys(index).map((v) => [v, fs.openSync(path.join(dir, v + ".i16"))])),
  t = Date.now();
let c = 0,
  rows = [];
jobs.forEach(([v, id, piece, off, len, rate], i) => {
  if (i % n !== k || done.has([id, piece, v].join(","))) return;
  const b = Buffer.alloc(len * 2);
  fs.readSync(files[v], b, 0, len * 2, off * 2);
  const x = new Float64Array(len);
  for (let j = 0; j < len; j++) x[j] = b.readInt16LE(j * 2) / 32768;
  const o = { ...measure(x, rate, finder).clues, clip_id: id, piece, version: v };
  rows.push(
    col
      .map((q) => (typeof o[q] === "string" ? o[q] : Number.isFinite(o[q]) ? +o[q].toFixed(6) : ""))
      .join(","),
  );
  if (++c % 200 === 0) {
    fs.writeSync(fh, rows.join("\n") + "\n");
    rows = [];
  }
  if (c % 2000 === 0) console.log(c, ((Date.now() - t) / c).toFixed(0), "ms each");
});
if (rows.length) fs.writeSync(fh, rows.join("\n") + "\n");
console.log("DONE", c, "pieces in", ((Date.now() - t) / 60000).toFixed(1), "min");
