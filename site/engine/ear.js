// VoxGuard engine, part 6: the trained ear. It listens to the full sound, four seconds at a time, and gives one number: above 0 = sounds like AI.
// The ear is the beginning of WavLM-Large (Microsoft, MIT license), a network that already knows how speech sounds. We trained its upper layers and its last part to tell people from AI.
// ONNX Runtime Web (Microsoft, MIT license) does the arithmetic, on the graphics chip if the browser allows it.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
export const LONG = 4,
  STEP = 3; // seconds

/** Where the ear listens: windows of 4 seconds, about every 3 seconds, the last one ends with the sound. n = number of samples at 16 kHz. Twin of windows() in listen3.py. */
export function windows(n) {
  const w = LONG * 16000;
  if (n <= w + 8000) return [[0, n]];
  const k = Math.ceil((n - w) / (STEP * 16000)) + 1;
  return Array.from({ length: k }, (_, i) => {
    const a = Math.round((i * (n - w)) / (k - 1));
    return [a, a + w];
  });
}

export class Ear {
  /** ort: the runtime. bytes: the network file. where: "webgpu" (graphics chip) or "wasm" (processor). */
  static async open(ort, bytes, where) {
    const session = await ort.InferenceSession.create(bytes, {
        executionProviders: [where],
        graphOptimizationLevel: "all",
      }),
      ear = new Ear(ort, session, where);
    await ear.hear(new Float32Array(LONG * 16000)); // the first run is slow, so it happens before anybody waits
    return ear;
  }
  constructor(ort, session, where) {
    this.ort = ort;
    this.session = session;
    this.where = where;
  }
  async hear(sound) {
    const t = new this.ort.Tensor("float32", sound, [1, sound.length]),
      out = await this.session.run({ sound: t }, ["value"]),
      v = out.value.data[0];
    t.dispose?.();
    out.value.dispose?.();
    return v;
  }
  /** x: 16 kHz sound of one piece. Returns the answer and the answer around every second. In long recordings the ear listens to fewer windows of every piece (most). */
  async listen(x, most = Infinity) {
    let list = windows(x.length);
    if (list.length > most)
      list = most === 1 ? [list[list.length >> 1]] : Array.from({ length: most }, (_, i) => list[Math.round((i * (list.length - 1)) / (most - 1))]);
    const values = [];
    for (const [a, b] of list) values.push(await this.hear(Float32Array.from(x.subarray(a, b))));
    const value = values.reduce((s, v) => s + v, 0) / values.length,
      moments = [];
    if (!Number.isFinite(value)) throw new Error("the ear gave no number");
    for (let s = 0.5; s < x.length / 16000; s++) {
      const near = values.filter((_, i) => list[i][0] <= s * 16000 && list[i][1] >= s * 16000);
      moments.push(near.length ? near.reduce((p, v) => p + v, 0) / near.length : value);
    }
    return { value, moments, windows: list.map(([a, b], i) => [a / 16000, b / 16000, values[i]]) };
  }
}
