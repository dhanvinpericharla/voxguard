// Tests of the finished website (version 3) in a real browser (Chrome).  usage: node site_tests3.mjs http://address/ [quick]
// Every file goes in the way a visitor would give it. Prints one line per test and writes site_tests.json.
import { createRequire } from "module";
import fs from "fs";
const require = createRequire("/opt/npm-tools/");
const { chromium } = require("playwright");
const URL_ = process.argv[2] || "http://localhost:8123/",
  T = "/voxguard/step5/testfiles/",
  out = [];
let bad = 0;
const quick = process.argv[3] === "quick";
const say = (name, ok, got) => {
  out.push({ name, ok, got });
  if (!ok) bad++;
  console.log(ok ? "PASS" : "FAIL", name, "|", got);
};
const args = [
    "--no-sandbox",
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${T}mic.wav`,
    "--autoplay-policy=no-user-gesture-required",
  ],
  b = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args });
const c = await b.newContext({ viewport: { width: 1280, height: 900 }, permissions: ["microphone"] }),
  p = await c.newPage(),
  errors = [],
  hosts = new Set();
p.on("pageerror", (e) => errors.push(e.message));
p.on("console", (m) => {
  if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text());
});
p.on("request", (r) => {
  const u = new URL(r.url());
  if (u.protocol.startsWith("http")) hosts.add(u.origin);
  if (r.method() !== "GET") hosts.add("SENDS " + r.method() + " " + r.url());
});
await p.goto(URL_);
await p.waitForFunction(() => document.getElementById("version").textContent !== "", null, {
  timeout: 300000,
});
say(
  "page and models load",
  true,
  `${await p.textContent("#version")} | ${Math.round(performance.now() / 1000)} s | cores for the ear: ${await p.evaluate(() => crossOriginIsolated)}`,
);
const ask = async (f, wait = 240000) => {
  const t = Date.now();
  await p.setInputFiles("#file", T + f);
  await p.waitForTimeout(120);
  await p.waitForFunction(
    () =>
      document.getElementById("work").hidden && document.getElementById("word").textContent !== "Listening",
    null,
    { timeout: wait },
  );
  return {
    word: (await p.textContent("#word")).trim(),
    sure: (await p.textContent("#sure")).trim(),
    ms: Date.now() - t,
  };
};
let first = null;
for (const f of [
  "good.flac",
  "good_44k_stereo.wav",
  "good_phone_mulaw.wav",
  "good_48k_24bit.wav",
  "good.mp3",
  "good.m4a",
  "good.ogg",
  "good.opus",
  "good.webm",
  "good_video.mp4",
  "loud_clipped.wav",
]) {
  const r = await ask(f);
  first ||= r.word;
  say(
    "opens " + f,
    ["Likely real", "Likely fake", "Not sure"].includes(r.word),
    `${r.word} | ${r.sure} | ${r.ms} ms`,
  );
}
for (const [f, want] of [
  ["short_1s.wav", "Too little talking"],
  ["silence.wav", "Only silence"],
  ["almost_silent.wav", "Only silence"],
  ["noise.wav", "No talking found"],
  ["empty.mp3", "Nothing to check"],
  ["broken.mp3", "Can’t open this file"],
  ["text.wav", "Can’t open this file"],
  ["header_only.wav", null],
  ["cut_off.mp3", null],
  ["tones.wav", null],
]) {
  const r = await ask(f);
  say(
    "explains " + f,
    want ? r.word === want : r.word.length > 0 && !/broke/.test(r.word),
    `${r.word} | ${r.sure}`,
  );
}
if (!quick) {
  const r = await ask("long_12min.mp3", 1500000);
  say(
    "12-minute recording",
    /Likely|Not sure/.test(r.word) && /first 10 minutes/.test(await p.textContent("#strip-title")),
    `${r.word} | ${Math.round(r.ms / 1000)} s of work`,
  );
}
{
  await p.setInputFiles("#file", T + "long_12min.mp3");
  await p.waitForTimeout(3500);
  const r = await ask("good.mp3");
  say(
    "a second file replaces the first",
    r.word === (await ask("good.mp3")).word && !/minutes/.test(await p.textContent("#strip-title")),
    r.word,
  );
}
{
  await p.click("#play");
  await p.waitForTimeout(900);
  const on = await p.textContent("#play");
  await p.click("#play");
  say("play and stop", on === "Stop" && (await p.textContent("#play")) === "Play", on);
  const kinds = await p.locator("#clues .clue b:first-child").allTextContents();
  say(
    "one card for each of the 4 kinds of voice clues",
    /^Frequency:? ?,Pitch:? ?,Timing:? ?,Breath:? ?$/.test(kinds.join(",")),
    kinds.join(" "),
  );
  const [d] = await Promise.all([p.waitForEvent("download"), p.click("#save")]);
  const s = fs.readFileSync(await d.path(), "utf8").split("\r\n");
  say(
    "saves the numbers",
    s[0].split(",").length === 119 && s.length >= 4,
    `${s.length - 1} lines, ${s[0].split(",").length} columns`,
  );
}
{
  await p.click("#again");
  say(
    "start again",
    (await p.textContent("#word")) === "Waiting for a voice" && (await p.isHidden("#why")),
    await p.textContent("#word"),
  );
}
{
  await p.click("#mic");
  await p.waitForTimeout(1500);
  const s = await p.textContent("#listen-word");
  await p.waitForFunction(() => /So far/.test(document.getElementById("sure").textContent), null, {
    timeout: 120000,
  });
  const live = await p.textContent("#word");
  await p.click("#stop");
  await p.waitForFunction(() => !document.getElementById("why").hidden, null, { timeout: 300000 });
  say(
    "microphone",
    /Likely|Not sure/.test(await p.textContent("#word")),
    `${s} | live: ${live} | final: ${await p.textContent("#word")}`,
  );
  await p.click("#again");
  await p.click("#mic");
  await p.waitForTimeout(700);
  await p.click("#cancel");
  say(
    "microphone cancel",
    (await p.isVisible("#pick")) && (await p.isHidden("#listen")),
    await p.textContent("#word"),
  );
}
{
  const n = await p.locator("#examples button").count();
  for (let i = 0; i < n; i++) {
    const e = p.locator("#examples button").nth(i),
      name = await e.innerText();
    await e.click();
    await p
      .waitForFunction(() => document.getElementById("word").textContent === "Listening", null, {
        timeout: 5000,
      })
      .catch(() => {});
    await p.waitForFunction(() => !document.getElementById("truth").hidden, null, { timeout: 300000 });
    say(
      "example: " + name.replace(/\n/g, ", "),
      true,
      `${await p.textContent("#word")} | ${await p.textContent("#sure")} | ${await p.textContent("#truth")}`,
    );
  }
}
say(
  "nothing leaves the device",
  ![...hosts].some((h) => h.startsWith("SENDS")) && hosts.size === 1,
  [...hosts].join(" "),
);
say("no program errors", errors.length === 0, errors.join(" / ") || "none");
await c.close();
for (const [w, h] of [
  [320, 640],
  [390, 844],
  [768, 1024],
  [1280, 900],
  [1920, 1080],
]) {
  const c = await b.newContext({ viewport: { width: w, height: h } }),
    q = await c.newPage();
  await q.goto(URL_);
  await q.waitForFunction(() => document.getElementById("version").textContent !== "", null, {
    timeout: 300000,
  });
  await q.setInputFiles("#file", T + "good.mp3");
  await q.waitForFunction(() => !document.getElementById("why").hidden, null, { timeout: 300000 });
  const over = await q.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  say(`screen ${w} wide`, over <= 0, over + " px too wide");
  await c.close();
}
await b.close();
fs.writeFileSync(
  "/voxguard/step5/site_tests3.json",
  JSON.stringify({ url: URL_, when: new Date().toISOString(), out }, null, 1),
);
console.log(bad ? bad + " FAILED" : "ALL " + out.length + " PASSED");
