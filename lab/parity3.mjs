// Gives sounds to the finished website engine and writes down its answers.   usage: node parity3.mjs folder out.csv     (every .f32 file in the folder: 32-bit floats at 16 kHz)
import fs from "fs";
import { load } from "./node_engine.mjs";
const [dir, out] = process.argv.slice(2),
  g = await load(),
  o = fs.openSync(out, "w");
fs.writeSync(o, "name,word,p,value,forest,ear,ms\n");
for (const f of fs
  .readdirSync(dir)
  .filter((f) => f.endsWith(".f32"))
  .sort()) {
  const b = fs.readFileSync(`${dir}/${f}`),
    x = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)),
    t = Date.now();
  try {
    const { answer: a, list } = await g.check(x, 16000);
    const m = (k) => list.reduce((s, q) => s + q[k], 0) / list.length;
    fs.writeSync(
      o,
      `${f.slice(0, -4)},${a.word},${a.p.toFixed(4)},${a.value.toFixed(4)},${m("forest").toFixed(4)},${m("ear").toFixed(4)},${Date.now() - t}\n`,
    );
  } catch (e) {
    fs.writeSync(o, `${f.slice(0, -4)},${e.code || "crash"},,,,,\n`);
  }
}
