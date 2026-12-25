// VoxGuard engine: from a recording to an answer. The website and the tests in Node both use exactly this file.
//   1 clean up   2 cut into pieces of about 10 s   3 phone line   4 measure 113 clues (on the phone line) and let the trained ear listen (to the full sound)   5 two judges, one answer
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { absMax } from "./dsp.js";
import { SpeechFinder } from "./speech.js";
import { measure, CLUES as FIRST } from "./clues.js";
import { moreClues, MORE } from "./more_clues.js";
import { cleanUp, phoneCopy } from "./phone.js";
import { melPicture, BANDS } from "./picture.js";
import { Forest, sigmoid, logit } from "./models.js";
import { pieces } from "./pieces.js";

/** The clues in five groups. The three breath clues of version 2 now have a group of their own. */
export const CLUES = {
  frequency: [...FIRST.frequency, ...MORE.frequency],
  pitch: [...FIRST.pitch, ...MORE.pitch],
  timing: [...FIRST.timing.filter((c) => !c.startsWith("breath")), ...MORE.timing],
  breath: [...FIRST.timing.filter((c) => c.startsWith("breath")), ...MORE.breath],
  background: MORE.background,
};
export const ALL_CLUES = Object.values(CLUES).flat();
export const GROUP = Object.fromEntries(Object.entries(CLUES).flatMap(([g, list]) => list.map((c) => [c, g])));
export const LEAST_TALK = 2, // seconds of talking needed
  SHORT = 6, // below this the answer comes with a warning
  MOST = 600; // seconds that are checked at most
const average = (list, f) => (list.length ? list.reduce((s, q) => s + f(q), 0) / list.length : NaN);

export class Problem extends Error {
  constructor(code, facts = {}) {
    super(code);
    this.code = code;
    this.facts = facts;
  }
}

export class VoxGuard {
  /** Loads everything. get(name, kind) returns a model file as "json" or "bytes" (ArrayBuffer), openEar(info) returns the trained ear. */
  static async open(get, openEar) {
    const [finderNumbers, finderIndex, model, modelBytes] = await Promise.all([
      get("models/speech-finder.bin", "bytes"),
      get("models/speech-finder.json", "json"),
      get("models/voxguard.json", "json"),
      get("models/voxguard.bin", "bytes"),
    ]);
    const v = new VoxGuard();
    v.finder = new SpeechFinder(new Float32Array(finderNumbers), finderIndex);
    v.model = model;
    v.forest = new Forest(model.forest, new Uint8Array(modelBytes));
    v.ear = await openEar(model.ear);
    return v;
  }

  /** Steps 1 and 2. Throws a Problem that the page can explain. */
  prepare(samples, rate) {
    const cut = samples.length > MOST * rate,
      x = cut ? samples.subarray(0, MOST * rate) : samples;
    if (x.length < rate * 0.5) throw new Problem("empty");
    for (let i = 0; i < x.length; i += 97) if (!Number.isFinite(x[i])) throw new Problem("unreadable");
    if (absMax(x) < 1e-4) throw new Problem("silent");
    const c = cleanUp(x, rate, this.finder);
    if (!c) throw new Problem("no_talk");
    const talk = c.speech.reduce((s, [a, b]) => s + b - a, 0),
      seconds = c.audio.length / 16000;
    if (talk < LEAST_TALK) throw new Problem("too_short", { talk });
    return { audio: c.audio, start: c.start, speech: c.speech, talk, seconds, cut, pieces: pieces(seconds) };
  }

  /** Steps 3 to 5 for one piece. */
  async piece(ready, i) {
    const [a, b] = ready.pieces[i],
      n = ready.audio.length,
      x = ready.audio.subarray(
        Math.trunc(a * 16000),
        i === ready.pieces.length - 1 ? n : Math.min(n, Math.round(b * 16000)),
      ),
      phone = phoneCopy(x),
      { clues, detail } = measure(phone, 8000, this.finder);
    Object.assign(clues, moreClues(phone, 8000, clues, detail));
    const tree = this.forest.explain(clues),
      many = ready.pieces.length, // up to a minute the ear hears everything, in longer recordings a part of every piece
      heard = await this.ear.listen(x, many <= 6 ? Infinity : many <= 18 ? 2 : 1),
      m = this.model.mix,
      f = m.forest[0] * logit(Math.min(1 - 1e-4, Math.max(1e-4, tree.p))) + m.forest[1],
      ear = (v) => m.ear[0] * v + m.ear[1],
      e = ear(heard.value),
      { a: ka, b: kb } = this.model.calibrate,
      { M, T } = melPicture(x);
    return {
      from: a,
      to: b,
      phone,
      clues,
      detail,
      push: tree.push,
      forest: f,
      ear: e,
      value: m.share * f + (1 - m.share) * e,
      moments: heard.moments.map((v) => sigmoid(ka * ear(v) + kb)),
      picture: { M, bands: BANDS, n: T },
    };
  }

  /** The recording's value is the average over its pieces. */
  answer(ready, list) {
    const { a, b } = this.model.calibrate,
      { fake, real } = this.model.limits,
      say = (z) => {
        const p = sigmoid(a * z + b);
        return { p, word: p >= fake ? "fake" : p <= real ? "real" : "unsure" };
      },
      avg = (k) => average(list, (q) => q[k]),
      all = say(avg("value"));
    const push = Object.fromEntries(ALL_CLUES.map((c) => [c, average(list, (q) => q.push[c])])),
      clues = Object.fromEntries(
        ALL_CLUES.map((c) => [
          c,
          average(
            list.filter((q) => Number.isFinite(q.clues[c])),
            (q) => q.clues[c],
          ),
        ]),
      ),
      group = Object.fromEntries(Object.keys(CLUES).map((g) => [g, 0]));
    for (const c of ALL_CLUES) group[GROUP[c]] += push[c];
    return {
      ...all,
      confidence: all.word === "real" ? 1 - all.p : all.word === "fake" ? all.p : Math.max(all.p, 1 - all.p),
      value: avg("value"),
      cluesSay: say(avg("forest")).p,
      earSays: say(avg("ear")).p,
      pieces: list.map((q) => ({ from: q.from, to: q.to, ...say(q.value) })),
      push,
      group,
      clues,
      seconds: ready.seconds,
      talk: ready.talk,
      short: ready.talk < SHORT,
    };
  }

  /** Everything at once (used by the tests). */
  async check(samples, rate, onPiece = () => {}) {
    const ready = this.prepare(samples, rate),
      list = [];
    for (let i = 0; i < ready.pieces.length; i++) {
      list.push(await this.piece(ready, i));
      onPiece(i, list[i], ready);
    }
    return { ready, list, answer: this.answer(ready, list) };
  }
}
