// The published version 2 answers many sounds. Reads from a pipe: 4 bytes length, then 32-bit floats at 16 kHz. Writes one JSON line per sound.
import fs from "fs";
const S = new URL("../site/", import.meta.url),
  { VoxGuard, Problem } = await import(new URL("engine/pipeline.js", S));
const get = (n) => {
  const q = Buffer.alloc(n);
  let k = 0;
  while (k < n) {
    let r = 0;
    try {
      r = fs.readSync(0, q, k, n - k, null);
    } catch (e) {
      if (e.code === "EAGAIN") continue;
      if (e.code === "EOF") return null;
      throw e;
    }
    if (!r) return null;
    k += r;
  }
  return q;
};
const v = await VoxGuard.open(async (p, kind) => {
  const b = fs.readFileSync(new URL(p, S));
  return kind === "json" ? JSON.parse(b) : b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
});
for (;;) {
  const h = get(4);
  if (!h) break;
  const q = get(4 * Math.abs(h.readInt32LE(0)));
  let out;
  try {
    const a = v.check(new Float32Array(q.buffer, q.byteOffset, q.length / 4), 16000).answer;
    out = { word: a.word, p: a.p, value: a.value, talk: a.talk };
  } catch (e) {
    out = {
      word: e instanceof Problem ? e.code : "crash",
      p: null,
      value: null,
      talk: e.facts?.talk ?? null,
    };
  }
  fs.writeSync(1, JSON.stringify(out) + "\n");
}
