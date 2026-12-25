// Final test of the software itself: the website's engine, exactly as published, on whole recordings.
// usage: node e2_app_test.mjs val|test|calls worker n_workers      (test and calls: only once, after everything is fixed; safe to stop and start again)
// Writes results_app/<part>_<worker>.csv: one line per recording with the word, the chance of AI, the talking time and the computing time.
import fs from "fs";
import { load, read } from "./d0_try.mjs";
import { Problem } from "../site/engine/pipeline.js";
const B = "/voxguard",
  S = B + "/step4",
  [part, k, n] = [process.argv[2], Number(process.argv[3]), Number(process.argv[4])],
  rows = (s) => {
    const L = fs.readFileSync(s, "utf8").trim().split(/\r?\n/),
      h = L[0].split(",");
    return L.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [h[i], v])));
  };
const all = rows(B + "/package/VoxGuard_Step4_Package/data/clues_all_clips.csv"),
  end = new Set(JSON.parse(fs.readFileSync(S + "/real_call_people.json")).only_at_the_end);
let jobs;
if (part === "calls")
  jobs = all
    .filter((r) => r.version === "real_call" && end.has(r.person_group))
    .map((r) => [r.clip_id, "real_call", `${B}/audio/real_call/${r.clip_id}.flac`]);
else
  jobs = all
    .filter(
      (r) =>
        r.split === part &&
        r.version === "clean" &&
        (part === "test" || r.system_role !== "hold_out") &&
        Number(r.duration_s) >= 4,
    )
    .flatMap((r) =>
      [
        ["clean", "clean", "flac"],
        ["phone_ideal", "phone_ideal", "wav"],
        ["phone_rough", "phone_real", "wav"],
      ].map(([v, d, e]) => [r.clip_id, v, `${B}/audio/${d}/${r.clip_id}.${e}`]),
    );
fs.mkdirSync(S + "/results_app", { recursive: true });
const out = `${S}/results_app/${part}_${k}.csv`,
  done = new Set(fs.existsSync(out) ? rows(out).map((r) => r.clip_id + r.version) : []);
if (!fs.existsSync(out))
  fs.writeFileSync(out, "clip_id,version,word,p,value,forest,ear,talk_s,seconds,ms,problem\n");
jobs = jobs.filter((_, i) => i % n === k);
const g = await load();
let c = 0;
const t0 = Date.now();
for (const [id, v, f] of jobs) {
  if (done.has(id + v)) continue;
  const x = read(f),
    t = performance.now();
  let line;
  try {
    const { answer: a, list } = g.check(x, 16000),
      m = (q) => list.reduce((s, p) => s + p[q], 0) / list.length;
    line = [
      id,
      v,
      a.word,
      a.p.toFixed(5),
      a.value.toFixed(5),
      m("forest").toFixed(5),
      m("ear").toFixed(5),
      a.talk.toFixed(2),
      a.seconds.toFixed(2),
      Math.round(performance.now() - t),
      "",
    ];
  } catch (e) {
    if (!(e instanceof Problem)) throw e;
    line = [
      id,
      v,
      "",
      "",
      "",
      "",
      "",
      e.facts.talk?.toFixed(2) ?? "",
      (x.length / 16000).toFixed(2),
      Math.round(performance.now() - t),
      e.code,
    ];
  }
  fs.appendFileSync(out, line.join(",") + "\n");
  if (++c % 200 === 0) console.log(part, c, jobs.length, ((Date.now() - t0) / 1000 / c).toFixed(2), "s each");
}
console.log("DONE", part, c);
