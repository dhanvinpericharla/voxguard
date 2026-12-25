// VoxGuard: the measuring work runs here, beside the page, so the page never freezes. Nothing in this file sends anything anywhere:
// its only downloads are the model files of this website.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { VoxGuard, Problem } from "./engine/pipeline.js";

let guard = null,
  current = 0,
  live = [];
const breathe = () => new Promise((r) => setTimeout(r));
async function get(path, kind) {
  const r = await fetch(new URL(path, import.meta.url));
  if (!r.ok) throw new Error(path + " " + r.status);
  return kind === "json" ? r.json() : r.arrayBuffer();
}
const loading = VoxGuard.open(get).then((v) => {
  guard = v;
  const m = v.model;
  postMessage({ type: "ready", human: m.human, limits: m.limits, version: m.version, share: m.mix.share });
});
loading.catch((e) => postMessage({ type: "problem", code: "load", id: 0, say: String(e) }));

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
    const q = guard.piece(ready, i);
    list.push(q);
    postMessage({ type: "piece", id, i, piece: forPage(q), so_far: guard.answer(ready, list) });
    q.picture = null;
  }
  postMessage({ type: "answer", id, answer: guard.answer(ready, list), took: performance.now() - t });
}
/** One 10-second block while the microphone is still on. Blocks with too little talking are skipped. */
function block({ samples, rate, first }) {
  if (first) live = [];
  try {
    const ready = guard.prepare(samples, rate);
    live.push(guard.piece(ready, 0));
    live.at(-1).picture = null;
    postMessage({ type: "live", so_far: guard.answer(ready, live), blocks: live.length });
  } catch (e) {
    if (!(e instanceof Problem)) throw e;
    postMessage({ type: "live", so_far: null, blocks: live.length, code: e.code });
  }
}
onmessage = async ({ data }) => {
  try {
    await loading;
    if (data.type === "stop") current = -1;
    else if (data.type === "block") block(data);
    else if (data.type === "check") {
      current = data.id;
      await check(data);
    }
  } catch (e) {
    if (!guard) return;
    if (e instanceof Problem) postMessage({ type: "problem", id: data.id, code: e.code, facts: e.facts });
    else {
      console.error(e);
      postMessage({ type: "problem", id: data.id, code: "crash", say: String((e && e.stack) || e) });
    }
  }
};
