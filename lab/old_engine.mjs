// Runs the website's engine (as published) on many recordings.  usage: node old_engine.mjs list.tsv out.csv     list: id <tab> file
import fs from "fs";
import { load, read } from "../step4/d0_try.mjs";
import { Problem } from "../site/engine/pipeline.js";
const g = await load(),
  L = fs
    .readFileSync(process.argv[2], "utf8")
    .trim()
    .split("\n")
    .map((l) => l.split("\t")),
  out = fs.openSync(process.argv[3], "w");
fs.writeSync(out, "id,seconds,p,word,clues,ear\n");
let n = 0;
const t0 = Date.now();
for (const [id, f] of L) {
  try {
    const { answer: a } = g.check(read(f), 16000);
    fs.writeSync(
      out,
      [id, a.seconds.toFixed(2), a.p.toFixed(4), a.word, a.cluesSay.toFixed(3), a.earSays.toFixed(3)].join(
        ",",
      ) + "\n",
    );
  } catch (e) {
    if (e instanceof Problem) fs.writeSync(out, [id, "", "", "problem:" + e.code, "", ""].join(",") + "\n");
    else throw e;
  }
  if (++n % 50 === 0) console.log(n, "of", L.length, Math.round((Date.now() - t0) / 1000) + " s");
}
console.log("DONE", n);
