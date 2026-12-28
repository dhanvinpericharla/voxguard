// The finished website engine, run in Node. SITE says which website: SITE=../site4/ (version 4, the default is version 3).   import { load, read } from "./node_engine.mjs"
import fs from "fs";
import { execFileSync } from "child_process";
import { pathToFileURL } from "url";
const S = new URL(process.env.SITE || "../site3/", import.meta.url),
  { VoxGuard } = await import(new URL("engine/pipeline.js", S)),
  { Ear } = await import(new URL("engine/ear.js", S)),
  ort = await import(new URL("engine/ort/ort.wasm.min.mjs", S));
ort.env.wasm.wasmPaths = new URL("engine/ort/", S).href;
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";
export const load = () =>
  VoxGuard.open(
    async (p, kind) => {
      const b = fs.readFileSync(new URL(p, S));
      return kind === "json" ? JSON.parse(b) : b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
    },
    async (info) => {
      const all = new Uint8Array(info.bytes);
      let k = 0;
      for (const f of info.files) {
        const b = fs.readFileSync(new URL(f.name, S));
        all.set(b, k);
        k += b.length;
      }
      return Ear.open(ort, all, "wasm");
    },
  );
export const read = (f) => {
  const b = execFileSync("ffmpeg", ["-v", "error", "-i", f, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], {
    maxBuffer: 1 << 30,
  });
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
if (process.argv[1].endsWith("node_engine.mjs")) {
  const g = await load();
  for (const f of process.argv.slice(2)) {
    const t = Date.now();
    try {
      const { answer: a } = await g.check(read(f), 16000);
      console.log(
        f.split("/").pop(),
        a.word,
        a.p.toFixed(3),
        "| clues",
        a.cluesSay.toFixed(2),
        "ear",
        a.earSays.toFixed(2),
        "|",
        a.seconds.toFixed(1),
        "s,",
        Date.now() - t,
        "ms",
      );
    } catch (e) {
      console.log(f.split("/").pop(), "problem", e.code || e);
    }
  }
}
