// Step 5 test: the website's answers for a list of sound files.  usage: node d2_parity.mjs list.txt out.json     (one path per line)
import fs from "fs";
import { load, read } from "./d0_try.mjs";
const g = await load(),
  out = [];
for (const f of fs.readFileSync(process.argv[2], "utf8").trim().split("\n")) {
  try {
    const { answer: a, list } = g.check(read(f), 16000);
    out.push({
      f,
      p: a.p,
      word: a.word,
      value: a.value,
      pieces: list.map((q) => ({
        from: q.from,
        to: q.to,
        forest: q.forest,
        ear: q.ear,
        value: q.value,
        clues: q.clues,
      })),
    });
  } catch (e) {
    out.push({ f, problem: e.code || String(e) });
  }
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
