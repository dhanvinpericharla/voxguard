// Measures all clues of version 3 with the website's own engine. Reads sounds from a pipe: 4 bytes length, then 32-bit floats at 16 kHz. Writes one JSON line per sound.
import fs from "fs";
const S = new URL("../site3/", import.meta.url);
const { SpeechFinder } = await import(new URL("engine/speech.js", S)),
  { measure, ALL_CLUES } = await import(new URL("engine/clues.js", S)),
  { phoneCopy } = await import(new URL("engine/phone.js", S)),
  { resample } = await import(new URL("engine/dsp.js", S)),
  { moreClues, MORE_CLUES } = await import(new URL("engine/more_clues.js", S));
const b = fs.readFileSync(new URL("models/speech-finder.bin", S)),
  F = new SpeechFinder(
    new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)),
    JSON.parse(fs.readFileSync(new URL("models/speech-finder.json", S))),
  );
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
for (;;) {
  const h = get(4);
  if (!h) break;
  const len = h.readInt32LE(0),
    raw = len < 0,
    q = get(4 * Math.abs(len)),
    x = new Float32Array(q.buffer, q.byteOffset, q.length / 4);
  let out = null;
  try {
    // the sound was already cleaned up by clean_up() in ways.py, the twin of cleanUp()
    if (x.length > 24000) {
      const w = x.subarray(0, Math.min(x.length, 14 * 16000)),
        p = raw ? resample(w, 16000, 8000) : phoneCopy(w),
        m = measure(p, 8000, F),
        o = moreClues(p, 8000, m.clues, m.detail);
      out = { duration_s: m.clues.duration_s };
      for (const k of ALL_CLUES) out[k] = m.clues[k] ?? null;
      for (const k of MORE_CLUES) out[k] = o[k] ?? null;
    }
  } catch (e) {
    out = { error: String(e).slice(0, 200) };
  }
  fs.writeSync(1, JSON.stringify(out) + "\n");
}
