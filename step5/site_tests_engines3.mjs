// The same website in two other browser engines: WebKit (inside Safari and every iPhone browser) and Firefox.
// usage: xvfb-run -a node site_tests_engines.mjs http://address/ webkit
//        node site_tests_engines.mjs http://address/ firefox /path/to/geckodriver /path/to/firefox
// Both have an official test driver that takes plain web requests (Ubuntu package webkit2gtk-driver; geckodriver by Mozilla).
import { spawn } from "child_process";
import fs from "fs";
const URL_ = process.argv[2] || "http://localhost:8123/",
  which = process.argv[3] || "webkit",
  fox = which === "firefox",
  T = "/voxguard/step5/testfiles/",
  PORT = 4517,
  D = `http://127.0.0.1:${PORT}`,
  KEY = "element-6066-11e4-a52e-4f735466cecf",
  out = [];
let bad = 0;
const say = (name, ok, got) => {
    out.push({ name, ok, got });
    if (!ok) bad++;
    console.log(ok ? "PASS" : "FAIL", name, "|", got);
  },
  nap = (ms) => new Promise((r) => setTimeout(r, ms));
const driver = spawn(fox ? process.argv[4] : "WebKitWebDriver", [`--port=${PORT}`], {
  stdio: "ignore",
  env: { ...process.env, WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS: "1", LIBGL_ALWAYS_SOFTWARE: "1" },
});
await nap(1500);
const call = async (method, path, body) => {
  const r = await fetch(D + path, {
      method,
      body: body ? JSON.stringify(body) : undefined,
      headers: { "content-type": "application/json" },
    }),
    j = await r.json();
  if (j.value && j.value.error) throw new Error(j.value.error + ": " + j.value.message);
  return j.value;
};
const s = await call("POST", "/session", {
    capabilities: {
      alwaysMatch: fox
        ? {
            browserName: "firefox",
            "moz:firefoxOptions": {
              binary: process.argv[5],
              args: ["-headless"],
              prefs: {
                "media.navigator.streams.fake": true,
                "media.navigator.permission.disabled": true,
                "media.autoplay.default": 0,
              },
            },
          }
        : {
            "webkitgtk:browserOptions": {
              binary: "/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser",
              args: ["--automation"],
            },
          },
    },
  }),
  S = "/session/" + s.sessionId;
const js = (code, ...args) => call("POST", S + "/execute/sync", { script: code, args }),
  one = async (css) => (await call("POST", S + "/element", { using: "css selector", value: css }))[KEY],
  until = async (code, ms = 300000) => {
    const t = Date.now();
    for (;;) {
      if (await js("return !!(" + code + ")")) return true;
      if (Date.now() - t > ms) return false;
      await nap(150);
    }
  },
  text = (id) => js("return document.getElementById(arguments[0]).textContent.trim()", id);
try {
  await call("POST", S + "/url", { url: URL_ });
  await js(
    "window.__bad = []; addEventListener('error', e => __bad.push(e.message)); addEventListener('unhandledrejection', e => __bad.push(String(e.reason)));",
  );
  say(
    "page and models load",
    await until('document.getElementById("version").textContent !== ""', 300000),
    (await text("version")) + " | " + (await js("return navigator.userAgent")),
  );
  const n = await js('return document.querySelectorAll("#examples button").length');
  for (let i = 0; i < n; i++) {
    const t = Date.now();
    await js('document.querySelectorAll("#examples button")[arguments[0]].click()', i);
    await nap(400);
    const ok = await until(
      '!document.getElementById("truth").hidden && document.getElementById("work").hidden',
      300000,
    );
    say(
      "example " + (i + 1),
      ok,
      `${await text("word")} | ${await text("sure")} | ${await text("truth")} | ${Date.now() - t} ms`,
    );
  }
  const file = await one("#file");
  await js(
    'document.getElementById("file").hidden = false; document.getElementById("file").style.cssText = "display:block;position:static;opacity:1;width:300px;height:40px;clip:auto"',
  );
  const ask = async (f) => {
    const t = Date.now();
    await call("POST", `${S}/element/${file}/value`, { text: T + f, value: [T + f] });
    await nap(250);
    const ok = await until(
      'document.getElementById("work").hidden && document.getElementById("word").textContent !== "Listening"',
      300000,
    );
    return { ok, word: await text("word"), sure: await text("sure"), ms: Date.now() - t };
  };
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
    say(
      "opens " + f,
      ["Likely real", "Likely fake", "Not sure"].includes(r.word),
      `${r.word} | ${r.sure} | ${r.ms} ms`,
    );
  }
  for (const [f, want] of [
    ["short_1s.wav", "Too little talking"],
    ["silence.wav", "Only silence"],
    ["noise.wav", "No talking found"],
    ["empty.mp3", "Nothing to check"],
    ["broken.mp3", "Can’t open this file"],
    ["text.wav", "Can’t open this file"],
  ]) {
    const r = await ask(f);
    say("explains " + f, r.word === want, `${r.word} | ${r.sure}`);
  }
  say(
    "no program errors",
    (await js("return __bad")).length === 0,
    (await js("return __bad")).join(" / ") || "none",
  );
  fs.writeFileSync(
    "/voxguard/step5/shots/v3_" + which + ".png",
    Buffer.from(await call("GET", S + "/screenshot"), "base64"),
  );
} catch (e) {
  say("test program", false, e.message);
}
await call("DELETE", S).catch(() => {});
driver.kill();
fs.writeFileSync(
  "/voxguard/step5/site_tests_" + which + ".json",
  JSON.stringify({ url: URL_, when: new Date().toISOString(), out }, null, 1),
);
console.log(bad ? bad + " FAILED" : "ALL " + out.length + " PASSED");
process.exit(0);
