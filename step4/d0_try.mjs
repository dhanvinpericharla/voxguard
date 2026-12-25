// Quick look: runs the website's engine on sound files in Node.  usage: node d0_try.mjs file.wav ...
import fs from "fs";
import { execFileSync } from "child_process";
import { VoxGuard, Problem } from "../site/engine/pipeline.js";
const SITE = new URL("../site/", import.meta.url);
export const load = () =>
  VoxGuard.open(async (name, kind) => {
    const b = fs.readFileSync(new URL(name, SITE));
    return kind === "json" ? JSON.parse(b) : b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
  });
export const read = (f, rate = 16000) =>
  new Float32Array(
    new Uint8Array(
      execFileSync(
        "ffmpeg",
        [
          "-v",
          "error",
          "-i",
          f,
          "-ac",
          "1",
          "-af",
          `aresample=${rate}:resampler=soxr:precision=28`,
          "-f",
          "f32le",
          "-",
        ],
        { maxBuffer: 1 << 30 },
      ),
    ).buffer,
  );
if (process.argv[1].endsWith("d0_try.mjs")) {
  const g = await load();
  for (const f of process.argv.slice(2)) {
    const t = performance.now();
    try {
      const { answer: a, list } = g.check(read(f), 16000);
      console.log(
        f.split("/").pop(),
        a.seconds.toFixed(1) + " s",
        "p " + a.p.toFixed(3),
        a.word,
        "| clues",
        a.cluesSay.toFixed(2),
        "ear",
        a.earSays.toFixed(2),
        "|",
        Math.round(performance.now() - t) + " ms",
        "| moments",
        list[0].moments
          .slice(0, 5)
          .map((v) => v.toFixed(2))
          .join(" "),
      );
    } catch (e) {
      if (e instanceof Problem) console.log(f.split("/").pop(), "PROBLEM", e.code, e.facts);
      else throw e;
    }
  }
}
