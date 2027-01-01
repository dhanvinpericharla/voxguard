// SoundJudge: the measuring work runs here, beside the page, so the page never freezes. Nothing in this file sends anything anywhere:
// its only downloads are the program and model files of this website.
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
import { VoxGuard, Problem } from "./engine/pipeline.js";
import { Ear } from "./engine/ear.js";

let guard = null,
  current = 0,
  live = [],
  line = Promise.resolve();
const breathe = () => new Promise((r) => setTimeout(r)),
  here = (path) => new URL(path, import.meta.url);
async function get(path, kind) {
  const r = await fetch(here(path));
  if (!r.ok) throw new Error(path + " " + r.status);
  return kind === "json" ? r.json() : r.arrayBuffer();
}

// ---------------------------------------------------------------- the trained ear is big, so its download shows how far it is
/** Is this really the ear of this version? A browser can still hold an older one of the same size. */
async function isRight(bytes, info) {
  if (!self.crypto?.subtle) return true; // browsers offer the fingerprint only on secure pages
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...h].map((x) => x.toString(16).padStart(2, "0")).join("") === info.sha256;
}
async function download(info, fresh = false) {
  const all = new Uint8Array(info.bytes),
    done = info.files.map(() => 0);
  let last = 0;
  const show = () => {
    const n = done.reduce((a, b) => a + b, 0);
    if (performance.now() - last < 150 && n < info.bytes) return;
    last = performance.now();
    postMessage({ type: "loading", done: n, all: info.bytes });
  };
  const part = async (f, i, at) => {
    for (let again = 0; ; again++) {
      try {
        const r = await fetch(here(f.name), fresh ? { cache: "reload" } : {});
        if (!r.ok) throw new Error(f.name + " " + r.status);
        const reader = r.body.getReader();
        let k = 0;
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          if (k + value.length > f.bytes) throw new Error(f.name + " is too long");
          all.set(value, at + k);
          k += value.length;
          done[i] = k;
          show();
        }
        if (k !== f.bytes) throw new Error(f.name + " is incomplete");
        return;
      } catch (e) {
        if (again === 2) throw e;
        await new Promise((r) => setTimeout(r, 800 * (again + 1)));
      }
    }
  };
  let at = 0;
  const jobs = info.files.map((f, i) => {
    const a = at;
    at += f.bytes;
    return () => part(f, i, a);
  });
  await Promise.all(
    [0, 1, 2].map(async () => {
      while (jobs.length) await jobs.shift()();
    }),
  );
  return all;
}
/** The same short test sound on every device. If a graphics chip calculates it wrong, the processor takes over. */
function testSound() {
  return Float32Array.from({ length: 64000 }, (_, i) => {
    const t = i / 16000,
      f = 140 + 30 * Math.sin(5 * t);
    let v = 0;
    for (let k = 1; k <= 12; k++) v += Math.sin(2 * Math.PI * k * f * t) / k;
    return 0.05 * v * (0.6 + 0.4 * Math.sin(20 * t));
  });
}
/** The ear on the processor. Works everywhere, but is slower. */
async function onProcessor(bytes) {
  const ort = await import("./engine/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = here("engine/ort/").href;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1))
    : 1;
  ort.env.logLevel = "error";
  return Ear.open(ort, bytes, "wasm");
}
/** The ear on the graphics chip, if there is a real one that calculates correctly and is quick enough. Otherwise null. */
async function onChip(bytes, info, sure) {
  const chip = navigator.gpu && (await navigator.gpu.requestAdapter()),
    kind = [chip?.info?.architecture, chip?.info?.device, chip?.info?.description].join(" ");
  if (!chip) return null;
  // some computers only pretend to have a graphics chip; that is far slower than the processor
  if (
    !sure &&
    (chip.isFallbackAdapter ||
      chip.info?.isFallbackAdapter ||
      /swiftshader|llvmpipe|software|basic render/i.test(kind))
  )
    return null;
  const ort = await import("./engine/ort/ort.webgpu.min.mjs");
  ort.env.wasm.wasmPaths = here("engine/ort/").href;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  const check = async () => {
      const ear = await Ear.open(ort, bytes, "webgpu"),
        v = await ear.hear(testSound());
      if (Math.abs(v - info.test) < 0.5) return ear;
      console.warn("The graphics chip gave", v, "instead of", info.test);
      return null;
    },
    late = new Promise((_, no) => setTimeout(() => no(new Error("too slow")), sure ? 1.8e6 : 3e4));
  return Promise.race([check(), late]);
}
async function openEar(info) {
  let bytes = await download(info);
  if (!(await isRight(bytes, info))) {
    bytes = await download(info, true); // an older ear was kept somewhere: get the new one from the website itself
    if (!(await isRight(bytes, info))) throw new Error("the ear does not belong to this version");
  }
  postMessage({ type: "loading", done: info.bytes, all: info.bytes });
  const wish = new URLSearchParams(self.location.search).get("ear"); // for tests: ?ear=cpu or ?ear=gpu
  let ear = null;
  try {
    if (wish !== "cpu") ear = await onChip(bytes, info, wish === "gpu");
  } catch (e) {
    console.warn("No graphics chip:", e);
  }
  return ear || onProcessor(bytes);
}
const loading = VoxGuard.open(get, openEar).then((v) => {
  guard = v;
  const m = v.model;
  postMessage({
    type: "ready",
    human: m.human,
    limits: m.limits,
    version: `version ${m.version} (${m.made})`,
    share: m.mix.share,
    where: v.ear.where,
  });
});
loading.catch((e) => postMessage({ type: "problem", code: "load", id: 0, say: String((e && e.stack) || e) }));

/** What the chart needs of one piece, small enough to send to the page. */
function forPage(q) {
  const p = q.detail.pitch;
  let pitch = null;
  if (p) {
    pitch = new Float32Array(Math.round((q.to - q.from) * 100) + 1);
    for (let i = 0; i < p.freq.length; i++) {
      const k = Math.round((p.t1 + i * p.step) * 100);
      if (k >= 0 && k < pitch.length) pitch[k] = p.freq[i];
    }
  }
  return {
    from: q.from,
    to: q.to,
    phone: Float32Array.from(q.phone),
    clues: q.clues,
    push: q.push,
    value: q.value,
    moments: q.moments,
    pauses: q.detail.pauses || [],
    breaths: q.detail.breaths || [],
    pitch,
    picture: q.picture,
  };
}
const slim = (q) => {
  q.picture = q.phone = q.detail = null; // only the numbers stay
};
async function check({ id, samples, rate }) {
  const t = performance.now(),
    ready = guard.prepare(samples, rate),
    list = [];
  postMessage({
    type: "prepared",
    id,
    audio: Float32Array.from(ready.audio),
    seconds: ready.seconds,
    talk: ready.talk,
    cut: ready.cut,
    pieces: ready.pieces,
  });
  for (let i = 0; i < ready.pieces.length; i++) {
    await breathe();
    if (current !== id) return;
    const q = await guard.piece(ready, i);
    if (current !== id) return;
    list.push(q);
    postMessage({ type: "piece", id, i, piece: forPage(q), so_far: guard.answer(ready, list) });
    slim(q);
  }
  postMessage({ type: "answer", id, answer: guard.answer(ready, list), took: performance.now() - t });
}
/** One block while the microphone is still on. Blocks with too little talking are skipped. */
async function block({ samples, rate, first }) {
  if (first) live = [];
  try {
    const ready = guard.prepare(samples, rate),
      q = await guard.piece(ready, 0);
    slim(q);
    live.push(q);
    postMessage({ type: "live", so_far: guard.answer(ready, live), blocks: live.length });
  } catch (e) {
    if (!(e instanceof Problem)) throw e;
    postMessage({ type: "live", so_far: null, blocks: live.length, code: e.code });
  }
}
async function work(data) {
  try {
    await loading;
    if (data.type === "block") await block(data);
    else if (data.type === "check" && current === data.id) await check(data);
  } catch (e) {
    if (!guard) return;
    if (e instanceof Problem) postMessage({ type: "problem", id: data.id, code: e.code, facts: e.facts });
    else if (guard.ear.where === "webgpu") {
      // the graphics chip stopped answering, for example because the computer slept: the processor takes over
      console.warn("The graphics chip stopped:", e);
      guard.ear = await onProcessor(await download(guard.model.ear));
      return work(data);
    } else {
      console.error(e);
      postMessage({ type: "problem", id: data.id, code: "crash", say: String((e && e.stack) || e) });
    }
  }
}
onmessage = ({ data }) => {
  if (data.type === "stop") current = -1;
  if (data.type === "check") current = data.id;
  if (data.type !== "stop") line = line.then(() => work(data)); // one job after the other
};
