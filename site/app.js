// SoundJudge: the page. Takes a recording or the microphone, hands the sound to the worker, and shows the answer with its clues.
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
import { Chart } from "./chart.js";
import { WORDS, GROUPS, KIND, KINDS, PROBLEMS, ADVICE, amount } from "./words.js";

const $ = (id) => document.getElementById(id),
  el = (tag, props = {}, ...kids) => {
    const e = Object.assign(document.createElement(tag), props);
    e.append(...kids);
    return e;
  };
const S = {
  id: 0,
  human: null,
  limits: { fake: 0.6, real: 0.25 },
  name: "",
  result: null,
  prepared: null,
  pieces: [],
  busy: false,
  sound: null,
  mic: null,
  loading: null,
};
const chart = new Chart($("paper"), $("chart"), (t) => play(t)),
  worker = new Worker(new URL("worker.js" + location.search, import.meta.url), { type: "module" }); // ?ear=cpu switches the graphics chip off
const percent = (p) => Math.min(99, Math.max(1, Math.round(100 * p))),
  time = (s) =>
    s < 60
      ? `${s < 10 ? s.toFixed(1) : Math.round(s)} seconds`
      : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;

// ---------------------------------------------------------------- the answer panel
function scale(p) {
  const n = $("needle");
  n.hidden = p === null;
  if (p !== null) n.style.setProperty("--at", `${Math.min(99, Math.max(1, 100 * p))}%`);
}
function word(kind, big, small, advice) {
  $("answer").dataset.word = kind;
  $("word").textContent = big;
  $("sure").textContent = small;
  $("advice").textContent = advice;
}
const NAMES = { fake: "Likely fake", real: "Likely real", unsure: "Not sure" };
function sureness(a) {
  if (a.word === "unsure")
    return a.p >= 0.5
      ? `It leans toward AI (${percent(a.p)}%), but that is too close to call.`
      : `It leans toward a person (${percent(1 - a.p)}%), but that is too close to call.`;
  return `Confidence ${percent(a.confidence)}%. ${a.word === "fake" ? "It sounds like AI." : "It sounds like a person."}`;
}
const brief = (a) =>
  a.short ? ` There were only ${a.talk.toFixed(1)} seconds of talking. A longer recording gives a safer answer.` : "";
function working(share, text) {
  S.busy = share !== null;
  $("work").hidden = share === null;
  if (share !== null) {
    S.step = [share, text];
    showWork();
  }
  for (const b of document.querySelectorAll("#examples button")) b.disabled = S.busy;
}
/** The bar. While the trained ear is still being downloaded, that is what it shows. */
function showWork() {
  const L = S.loading,
    mb = (b) => Math.round(b / 1e6);
  let [share, text] = S.step || [0, ""];
  if (!S.human && L) {
    share = L.done / L.all;
    text =
      L.done < L.all
        ? `Getting the trained ear ready: ${mb(L.done)} of ${mb(L.all)} MB. This happens only the first time.`
        : "Waking up the trained ear";
  }
  $("bar").style.setProperty("--done", `${Math.round(100 * share)}%`);
  $("work-word").textContent = text;
}
function problem(code, facts = {}) {
  working(null);
  scale(null);
  const [big, small] = PROBLEMS[code] || PROBLEMS.crash;
  word(
    "none",
    big,
    small.replace("{talk}", facts.talk >= 0.1 ? `about ${facts.talk.toFixed(1)} seconds` : "almost none"),
    "SoundJudge can be wrong. Never send money or codes because of a voice alone.",
  );
  $("strip").hidden = $("why").hidden = $("truth").hidden = true;
}
function reset() {
  halt();
  S.id++;
  worker.postMessage({ type: "stop" });
  S.result = S.prepared = null;
  S.pieces = [];
  working(null);
  scale(null);
  word(
    "none",
    "Waiting for a voice",
    "The answer shows up here.",
    "SoundJudge can be wrong. Never send money or codes because of a voice alone.",
  );
  $("strip").hidden = $("why").hidden = $("truth").hidden = true;
}

// ---------------------------------------------------------------- from a file to samples
async function decode(buffer) {
  for (const rate of [16000, 48000]) {
    try {
      const c = new OfflineAudioContext(1, 1, rate),
        a = await c.decodeAudioData(buffer.slice(0));
      const x = new Float32Array(a.length);
      for (let k = 0; k < a.numberOfChannels; k++) {
        const d = a.getChannelData(k);
        for (let i = 0; i < x.length; i++) x[i] += d[i] / a.numberOfChannels;
      }
      return { samples: x, rate: a.sampleRate };
    } catch (e) {
      if (rate === 48000) throw e;
    }
  }
}
async function open(blob, name, truth) {
  reset();
  const id = S.id;
  S.name = name;
  S.truth = truth;
  if (blob.size > 300e6) return problem("big");
  if (!blob.size) return problem("empty");
  working(0.02, "Opening the recording");
  word("none", "Listening", name, "This takes a few seconds.");
  let a;
  try {
    a = await decode(await blob.arrayBuffer());
  } catch {
    if (id === S.id) problem("unreadable");
    return;
  }
  if (id !== S.id) return;
  begin(a.samples, a.rate);
}
function begin(samples, rate) {
  working(0.06, "Finding the talking");
  worker.postMessage({ type: "check", id: S.id, samples, rate }, [samples.buffer]);
}

// ---------------------------------------------------------------- what the worker says
worker.onmessage = ({ data: d }) => {
  if (d.type === "loading") {
    S.loading = d;
    const part = Math.floor((100 * d.done) / d.all);
    $("ear-state").textContent =
      part < 100 ? `Getting the trained ear ready: ${part}%` : "Waking up the trained ear";
    if (!$("work").hidden) showWork();
    return;
  }
  if (d.type === "ready") {
    S.human = d.human;
    $("ear-state").textContent = "";
    $("ear-state").hidden = true;
    if (!$("work").hidden) showWork();
    S.limits = d.limits;
    $("version").textContent = d.version;
    $("judge-note").textContent =
      `One judge measures 4 kinds of voice clues and the background. The other is a trained ear. The ear counts for ${Math.round(100 - 100 * d.share)}% of the answer and the clues for ${Math.round(100 * d.share)}%.`;
    const s = $("scale").style;
    s.setProperty("--real", `${100 * d.limits.real}%`);
    s.setProperty("--fake", `${100 - 100 * d.limits.fake}%`);
    return;
  }
  if (d.type === "live") return heard(d);
  if (d.type === "problem") {
    if (d.say) console.error(d.say);
    if (d.id === S.id || d.code === "load") problem(d.code, d.facts);
    return;
  }
  if (d.id !== S.id) return;
  if (d.type === "prepared") {
    S.prepared = d;
    S.pieces = [];
    $("strip").hidden = false;
    chart.begin(d, S.limits);
    working(0.1, d.pieces.length > 1 ? `Checking piece 1 of ${d.pieces.length}` : "Measuring the clues");
  }
  if (d.type === "piece") {
    S.pieces[d.i] = d.piece;
    chart.add(d.i, d.piece);
    scale(d.so_far.p);
    const n = S.prepared.pieces.length;
    working(0.1 + (0.9 * (d.i + 1)) / n, d.i + 1 < n ? `Checking piece ${d.i + 2} of ${n}` : "Adding it up");
  }
  if (d.type === "answer") finish(d.answer);
};
worker.onerror = (e) => {
  console.error(e.message);
  problem(S.human ? "crash" : "load");
};

function finish(a) {
  S.result = a;
  working(null);
  scale(a.p);
  word(a.word, NAMES[a.word], sureness(a) + brief(a), ADVICE[a.word]);
  if (S.truth) {
    // only for the example clips, where we know what is right
    $("truth").textContent =
      `The truth: ${S.truth === "ai" ? "this voice is AI-made" : "this is a real person"}. SoundJudge ${
        a.word === "unsure"
          ? "was not sure"
          : (a.word === "fake") === (S.truth === "ai")
            ? "got it right"
            : "got it wrong"
      }.`;
    $("truth").hidden = false;
  }
  $("strip-title").textContent =
    `What SoundJudge heard: ${time(a.seconds)}${S.prepared.cut ? " (the first 10 minutes)" : ""}`;
  $("why").hidden = false;
  reasons(a);
  judges(a);
  legend();
  if (matchMedia("(max-width: 860px)").matches) $("answer").scrollIntoView({ block: "start" });
}

// ---------------------------------------------------------------- why
const toward = (v) => (v > 0 ? ["ai", "points to AI"] : ["human", "points to a person"]);
function range(c, v) {
  // the bar with the usual human range and this voice's value
  const [lo, a, , b, hi] = S.human[c],
    from = Math.min(lo, v),
    to = Math.max(hi, v),
    x = (q) => 2 + (96 * (q - from)) / (to - from || 1),
    box = el("div", { className: "range" }),
    i = el("i"),
    m = el("b");
  i.style.left = x(a) + "%";
  i.style.width = Math.max(1, x(b) - x(a)) + "%";
  m.style.left = x(v) + "%";
  box.append(i, m);
  box.setAttribute("aria-hidden", "true");
  return box;
}
/** One card for each of the 4 kinds of voice clues: the clue of that kind that counted most. */
function reasons(a) {
  const clear = (g) => Math.abs(a.group[g]) >= 0.005;
  $("clue-note").textContent =
    "SoundJudge looks at 4 kinds of voice clues. For each kind, you see the clue that counted most. The tall mark is this voice. The blue bar holds the middle 8 of 10 real people that we measured on the phone line. A mark inside the bar can still point to AI, because the trees look at several clues together.";
  $("clues").replaceChildren(
    ...KINDS.map((g) => {
      // the strongest clue in the direction of its whole kind, so this card and the bar beside it say the same
      const weight = (c) => (clear(g) ? Math.sign(a.group[g]) * a.push[c] : Math.abs(a.push[c])),
        c = Object.keys(WORDS)
          .filter((c) => KIND[c] === g && Number.isFinite(a.clues[c]))
          .sort((p, q) => weight(q) - weight(p))[0];
      if (!c)
        return el(
          "li",
          { className: "clue" },
          el("b", { textContent: GROUPS[g] }),
          el("span", { className: "to none", textContent: "not measured" }),
        );
      const [cls, say] = clear(g) ? toward(a.group[g]) : ["none", "no clear direction"];
      return el(
        "li",
        { className: "clue" },
        el("span", {}, el("b", { textContent: GROUPS[g] + ": " }), WORDS[c][0]),
        el("span", { className: "to " + cls, textContent: say }),
        range(c, a.clues[c]),
        el("p", {
          textContent: `${amount(c, a.clues[c])}. Most people: ${amount(c, S.human[c][1], false)} to ${amount(c, S.human[c][3])}. ${WORDS[c][3]}`,
        }),
      );
    }),
  );
  const say = (t) => $("clues").append(el("li", { textContent: t }));
  if (!KINDS.some(clear)) say("None of them stands out here. The trained ear decided.");
  else if (a.cluesSay >= 0.5 && a.earSays < 0.5)
    say("Together, the clues lean toward AI here. But the trained ear hears a person, and it counts more.");
  else if (a.cluesSay < 0.5 && a.earSays >= 0.5)
    say("Together, the clues lean toward a person here. But the trained ear hears AI, and it counts more.");
}
function meter(name, p) {
  const w = Math.round(100 * p),
    i = el("i"),
    box = el("div", {}, i);
  i.style.cssText = `left:0;width:${w}%;background:var(--${p >= 0.5 ? "ai" : "human"})`;
  return el(
    "div",
    { className: "meter" },
    el("p", {}, el("span", { textContent: name }), el("strong", { textContent: `${percent(p)}% AI` })),
    box,
  );
}
function judges(a) {
  $("judges").replaceChildren(
    meter("The clues say", a.cluesSay),
    meter("The trained ear says", a.earSays),
  );
  const most = Math.max(0.05, ...Object.values(a.group).map(Math.abs));
  $("groups").replaceChildren(
    ...Object.entries(GROUPS).map(([g, n]) => {
      const v = a.group[g],
        [cls, say] = Math.abs(v) < 0.005 ? ["none", "no clear direction"] : toward(v),
        i = el("i"),
        w = (50 * Math.abs(v)) / most;
      i.style.cssText = `left:${v > 0 ? 50 : 50 - w}%;width:${w}%;background:var(--${v > 0 ? "ai" : "human"})`;
      return el(
        "div",
        { className: "meter split" },
        el("p", {}, el("span", { textContent: n }), el("span", { className: "to " + cls, textContent: say })),
        el("div", {}, i),
      );
    }),
  );
  $("pieces").replaceChildren(
    ...a.pieces.map((q) => {
      const b = el(
        "button",
        { type: "button", className: q.word },
        `${stamp(q.from)} to ${stamp(q.to)}`,
        el("small", { textContent: `${NAMES[q.word]}, ${percent(q.p)}% AI` }),
      );
      b.onclick = () => play(q.from);
      b.title = "Play this piece";
      return el("li", {}, b);
    }),
  );
}
const stamp = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
function legend() {
  const sw = (css, t) => {
    const i = el("i");
    i.style.cssText = css;
    return el("li", {}, i, t);
  };
  $("legend").replaceChildren(
    sw("background:var(--line)", "pause"),
    el("li", {}, el("strong", { textContent: "\u2248" }), "breath"),
    sw("background:var(--ai)", "sounds like AI"),
    sw("background:var(--human)", "sounds like a person"),
    sw(
      "background:repeating-linear-gradient(-55deg,var(--maybe-soft) 0 4px,var(--maybe) 4px 6px)",
      "not sure",
    ),
  );
}

// ---------------------------------------------------------------- playing the sound
let ctx = null;
function session(type) {
  // iPhones only: without this, the silent switch also silences the web page
  try {
    navigator.audioSession.type = type;
  } catch {
    /* no such thing in other browsers */
  }
}
function play(from = 0) {
  if (!S.prepared) return;
  const again = S.sound;
  halt();
  if (again && from === undefined) return;
  ctx ||= new AudioContext();
  session("playback");
  ctx.resume();
  const phone = $("as-phone").checked && S.pieces.length === S.prepared.pieces.length,
    x = phone ? join(S.pieces.map((p) => p.phone)) : S.prepared.audio,
    rate = phone ? 8000 : 16000,
    b = ctx.createBuffer(1, x.length, rate);
  b.copyToChannel(x, 0);
  const s = ctx.createBufferSource(),
    v = ctx.createGain();
  v.gain.value = 2.2;
  s.buffer = b;
  s.connect(v).connect(ctx.destination);
  s.start(0, from);
  const t0 = ctx.currentTime - from;
  S.sound = s;
  $("play").textContent = "Stop";
  const tick = () => {
    if (S.sound !== s) return;
    const t = ctx.currentTime - t0;
    if (t >= S.prepared.seconds) return halt();
    chart.show(t);
    requestAnimationFrame(tick);
  };
  s.onended = () => {
    if (S.sound === s) halt();
  };
  tick();
}
function halt() {
  if (S.sound) {
    const s = S.sound;
    S.sound = null;
    try {
      s.stop();
    } catch {
      /* already over */
    }
  }
  $("play").textContent = "Play";
  if (S.prepared) chart.show(null);
}
function join(list) {
  const x = new Float32Array(list.reduce((s, q) => s + q.length, 0));
  let k = 0;
  for (const q of list) {
    x.set(q, k);
    k += q.length;
  }
  return x;
}

// ---------------------------------------------------------------- microphone
const LIVE = 5; // seconds: a new answer every five seconds while listening
async function listen(tab = false) {
  reset();
  let stream;
  session("auto");
  const plain = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  try {
    stream = tab
      ? await navigator.mediaDevices.getDisplayMedia({
          video: true, // the browser insists on it. The picture is thrown away at once
          audio: { ...plain, suppressLocalAudioPlayback: false },
          selfBrowserSurface: "exclude",
          systemAudio: "include",
        })
      : await navigator.mediaDevices.getUserMedia({ audio: plain });
  } catch {
    return problem(tab ? "no_tab" : "no_mic");
  }
  if (tab) {
    for (const t of stream.getVideoTracks()) t.stop();
    if (!stream.getAudioTracks().length) return problem("tab_silent");
    stream = new MediaStream(stream.getAudioTracks());
    stream.getAudioTracks()[0].onended = () => stopListening(true); // "Stop sharing" was pressed
  }
  let c, node;
  try {
    c = new AudioContext();
    c.resume().catch(() => {}); // some phones start it asleep
    await c.audioWorklet.addModule(new URL("recorder.js", import.meta.url));
    node = new AudioWorkletNode(c, "recorder", { numberOfOutputs: 0 });
    c.createMediaStreamSource(stream).connect(node);
  } catch (e) {
    console.error(e);
    stream.getTracks().forEach((t) => t.stop());
    return problem("no_sound");
  }
  const M = (S.mic = { stream, c, tab, list: [], n: 0, sent: 0, rate: c.sampleRate, level: [] });
  setTimeout(() => {
    if (S.mic !== M || M.n) return;
    stopListening(false); // five seconds and not one sample
    problem("no_sound");
  }, 5000);
  $("drop").hidden = $("hint").hidden = true;
  $("listen").hidden = false;
  word(
    "none",
    "Listening",
    `The first answer comes after ${LIVE} seconds.`,
    "Let one person talk. Longer is better.",
  );
  $("listen-hint").textContent = tab
    ? "Play the voice in the tab that you shared. Ask first if it is a private call: in some places everyone must agree."
    : "Hold the phone near this device on speaker. In some places everyone on a call must agree before you record it, so ask first.";
  $("listen-word").textContent = "Listening: 0 seconds";
  $("stop").focus();
  node.port.onmessage = ({ data }) => {
    if (S.mic !== M) return;
    M.list.push(data);
    M.n += data.length;
    let p = 0;
    for (const v of data) p = Math.max(p, Math.abs(v));
    M.level.push(p);
    const s = M.n / M.rate;
    $("listen-word").textContent = `Listening: ${Math.floor(s)} seconds`;
    if (s - M.sent >= LIVE) {
      const x = tail(M, LIVE);
      M.sent += LIVE;
      worker.postMessage({ type: "block", samples: x, rate: M.rate, first: M.sent === LIVE }, [x.buffer]);
    }
    if (s >= 600) stopListening(true);
  };
  const m = $("meter"),
    draw = () => {
      if (S.mic !== M) return;
      const D = devicePixelRatio || 1,
        W = m.clientWidth,
        H = 56;
      if (m.width !== W * D) {
        m.width = W * D;
        m.height = H * D;
      }
      const g = m.getContext("2d");
      g.setTransform(D, 0, 0, D, 0, 0);
      g.clearRect(0, 0, W, H);
      g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--ink");
      const n = Math.floor(W / 5),
        L = M.level.slice(-n);
      L.forEach((v, i) => {
        const h = Math.max(2, Math.min(1, Math.sqrt(v) * 1.1) * H);
        g.fillRect((n - L.length + i) * 5, (H - h) / 2, 3, h);
      });
      requestAnimationFrame(draw);
    };
  draw();
}
function tail(M, s) {
  const n = Math.round(s * M.rate),
    x = new Float32Array(n);
  let k = n;
  for (let i = M.list.length - 1; i >= 0 && k > 0; i--) {
    const q = M.list[i],
      a = Math.max(0, q.length - k);
    x.set(q.subarray(a), k - (q.length - a));
    k -= q.length - a;
  }
  return x;
}
function heard({ so_far, code }) {
  if (!S.mic) return;
  if (so_far) {
    scale(so_far.p);
    word(
      so_far.word,
      NAMES[so_far.word],
      `So far: ${sureness(so_far)}`,
      "Keep listening for a better answer, or press “Stop and check”.",
    );
  } else if (code)
    word(
      "none",
      "Listening",
      code === "silent" ? "No sound from the microphone yet." : "Not enough talking yet.",
      "Let one person talk. Longer is better.",
    );
}
function stopListening(check) {
  const M = S.mic;
  if (!M) return;
  S.mic = null;
  M.stream.getTracks().forEach((t) => t.stop());
  M.c.close();
  $("listen").hidden = true;
  $("drop").hidden = $("hint").hidden = false;
  reset();
  if (!check) return;
  S.name = M.tab ? "Browser tab" : "Microphone";
  word("none", "Listening", M.tab ? "Sound of the tab" : "Microphone recording", "This takes a few seconds.");
  const x = join(M.list);
  if (!x.length) return problem("empty");
  begin(x, M.rate);
}

// ---------------------------------------------------------------- saving the numbers, examples, buttons
function save() {
  const a = S.result;
  if (!a) return;
  const q = (v) => `"${String(v).replace(/"/g, '""')}"`,
    rows = [["recording", "part", "from_s", "to_s", "answer", "chance_ai", ...Object.keys(WORDS)].join(",")];
  rows.push(
    [
      q(S.name),
      "all",
      0,
      a.seconds.toFixed(2),
      q(NAMES[a.word]),
      a.p.toFixed(4),
      ...Object.keys(WORDS).map((c) => fix(a.clues[c])),
    ].join(","),
  );
  a.pieces.forEach((p, i) =>
    rows.push(
      [
        q(S.name),
        i + 1,
        p.from.toFixed(2),
        p.to.toFixed(2),
        q(NAMES[p.word]),
        p.p.toFixed(4),
        ...Object.keys(WORDS).map((c) => fix(S.pieces[i].clues[c])),
      ].join(","),
    ),
  );
  const u = URL.createObjectURL(new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv" })),
    l = el("a", { href: u, download: "soundjudge-numbers.csv" });
  l.click();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}
const fix = (v) => (Number.isFinite(v) ? Number(v.toPrecision(6)) : "");
$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) open(f, f.name);
};
$("mic").onclick = () => listen();
$("tab").onclick = () => listen(true);
$("tab").hidden = !(
  // only Chrome and Edge on a computer can share the sound of a tab
  (
    navigator.mediaDevices?.getDisplayMedia &&
    window.AudioWorkletNode &&
    navigator.userAgentData?.brands?.some((b) => /Chrom/.test(b.brand)) &&
    !navigator.userAgentData.mobile
  )
);
$("stop").onclick = () => stopListening(true);
$("cancel").onclick = () => stopListening(false);
$("again").onclick = () => {
  reset();
  $("check").scrollIntoView();
  $("pick").focus({ preventScroll: true });
};
$("save").onclick = save;
$("play").onclick = () => (S.sound ? halt() : play(0));
$("as-phone").onchange = () => {
  if (S.sound) {
    const t = chart.time || 0;
    play(t);
  }
};
$("paper").onkeydown = (e) => {
  if (e.key === " " || e.key === "Enter") {
    e.preventDefault();
    if (S.sound) halt();
    else play(0);
  }
};
const drop = $("drop");
for (const t of ["dragenter", "dragover"])
  document.addEventListener(t, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
for (const t of ["dragleave", "drop"])
  document.addEventListener(t, (e) => {
    e.preventDefault();
    if (t === "drop" || !e.relatedTarget) drop.classList.remove("over");
  });
document.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f && !S.mic) open(f, f.name);
});
if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) $("mic").hidden = true;
fetch("examples/examples.json")
  .then((r) => (r.ok ? r.json() : []))
  .then((list) => {
    if (!list.length) return;
    $("examples").replaceChildren(
      ...list.map((x) => {
        const b = el(
          "button",
          { type: "button", className: "key" },
          x.name,
          el("small", { textContent: x.about }),
        );
        b.onclick = async () => {
          reset();
          const id = S.id;
          working(0.01, "Getting the example");
          word("none", "Listening", x.name, "This takes a few seconds.");
          try {
            const r = await fetch("examples/" + x.file);
            if (!r.ok) throw 0;
            const sound = await r.blob();
            if (id === S.id) open(sound, x.name, x.truth);
          } catch {
            if (id === S.id) problem("load");
          }
        };
        return el("li", {}, b);
      }),
    );
    $("try").hidden = false;
  })
  .catch(() => {});

// ---------------------------------------------------------------- how often it is right: score.json is written by the final test
const hundred = (n) => {
  const f = n.map(Math.floor),
    rest = n.map((v, i) => [v - f[i], i]).sort((a, b) => b[0] - a[0]);
  let left = 100 - f.reduce((a, b) => a + b, 0);
  for (const [, i] of rest) if (left-- > 0) f[i]++;
  return f;
};
function score(d) {
  $("score-lead").textContent = d.lead;
  $("score-calls").textContent = d.calls;
  $("score-note").textContent = d.note;
  $("score-body").hidden = false;
  const draw = (k) => {
    for (const b of $("score-pick").children) b.setAttribute("aria-pressed", String(b.dataset.k === k));
    $("score-grids").replaceChildren(
      ...d.kinds[k].groups.map((g) => {
        const n = hundred([g.real, g.unsure, g.fake]),
          good = g.truth === "real" ? 0 : 2,
          order = good === 0 ? [0, 1, 2] : [2, 1, 0],
          names = ["real", "unsure", "fake"],
          grid = el("div", { className: "grid" });
        grid.setAttribute("aria-hidden", "true");
        for (const i of order) for (let j = 0; j < n[i]; j++) grid.append(el("i", { className: names[i] }));
        return el(
          "div",
          {},
          el("h3", { textContent: g.title }),
          grid,
          el(
            "p",
            {},
            el("strong", { textContent: `${n[good]} right` }),
            `, ${n[1]} “not sure”, ${n[2 - good]} wrong`,
          ),
          el("p", { className: "note", textContent: g.say }),
        );
      }),
    );
  };
  $("score-pick").replaceChildren(
    ...Object.entries(d.kinds).map(([k, v]) => {
      const b = el("button", { type: "button", textContent: v.name });
      b.dataset.k = k;
      b.onclick = () => draw(k);
      return b;
    }),
  );
  draw(Object.keys(d.kinds)[0]);
  $("score-table").replaceChildren(
    el("thead", {}, el("tr", {}, ...d.table.head.map((t) => el("th", { scope: "col", textContent: t })))),
    el("tbody", {}, ...d.table.rows.map((r) => el("tr", {}, ...r.map((t) => el("td", { textContent: t }))))),
  );
}
fetch("score.json")
  .then((r) => (r.ok ? r.json() : null))
  .then((d) => d && score(d))
  .catch(() => {});
if ("serviceWorker" in navigator && location.protocol === "https:") {
  // works without internet; when a newer version arrives, an unused page reloads itself
  const before = navigator.serviceWorker.controller;
  navigator.serviceWorker.register("sw.js").catch(() => {});
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (before && !S.busy && !S.result && !S.mic) location.reload();
  });
}
