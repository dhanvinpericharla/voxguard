// Does the page work without internet, and does it update itself politely?  usage: node offline_test.mjs
// Works on a copy of the finished website (repo/site): first visit, a new version arrives, a new version arrives while somebody reads a result, the server disappears.
import { createRequire } from "module";
import fs from "fs";
import http from "http";
import path from "path";
const require = createRequire("/opt/npm-tools/");
const { chromium } = require("playwright");
const R = "/tmp/voxguard_offline_test";
fs.rmSync(R, { recursive: true, force: true });
fs.cpSync("/voxguard/repo/site", R, { recursive: true, filter: (f) => !f.endsWith(".zip") });
const ed = (f, a, b) => {
  const s = fs.readFileSync(R + "/" + f, "utf8");
  if (!s.includes(a)) throw new Error("not found " + a);
  fs.writeFileSync(R + "/" + f, s.replace(a, b));
};
ed("app.js", 'location.protocol === "https:"', "true");
const T = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".mjs": "text/javascript",
  ".wav": "audio/wav",
  ".webmanifest": "application/manifest+json",
};
let on = true;
const srv = http
  .createServer((q, r) => {
    if (!on) return q.socket.destroy();
    let u = new URL(q.url, "http://x").pathname;
    if (u.endsWith("/")) u += "index.html";
    const f = R + u;
    if (!fs.existsSync(f)) {
      r.writeHead(404);
      return r.end();
    }
    r.writeHead(200, { "content-type": T[path.extname(f)] || "application/octet-stream" });
    r.end(fs.readFileSync(f));
  })
  .listen(8131);
const b = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"] }),
  c = await b.newContext(),
  p = await c.newPage();
let loads = 0;
p.on("load", () => loads++);
const U = "http://localhost:8131/",
  title = () => p.textContent("h1"),
  ready = () =>
    p.waitForFunction(() => document.getElementById("version").textContent !== "", null, { timeout: 300000 });
await p.goto(U);
await ready();
await p.waitForTimeout(12000);
console.log(
  "first visit: page loads",
  loads,
  "|",
  await title(),
  "| controlled:",
  await p.evaluate(() => !!navigator.serviceWorker.controller),
);
ed("index.html", "Is this voice real?</h1>", "NEW VERSION</h1>");
ed("sw.js", 'const NAME = "voxguard-', 'const NAME = "voxguard-x');
loads = 0;
await p.goto(U);
await p.waitForTimeout(7000);
console.log("after an update: page loads", loads, "|", await title());
loads = 0;
await p.waitForTimeout(6000);
console.log("later: extra loads", loads);
// an update while somebody looks at a result must not reload the page
ed("index.html", "NEW VERSION</h1>", "THIRD VERSION</h1>");
ed("sw.js", 'const NAME = "voxguard-x', 'const NAME = "voxguard-y');
await p.waitForFunction(() => document.querySelectorAll("#examples button").length >= 5);
loads = 0;
await p.locator("#examples button").nth(3).click();
await p.waitForFunction(() => !document.getElementById("truth").hidden, null, { timeout: 300000 });
await p.evaluate(async () => (await navigator.serviceWorker.getRegistration()).update());
await p.waitForTimeout(7000);
console.log(
  "update during a result: loads",
  loads,
  "|",
  await title(),
  "| answer still there:",
  await p.textContent("#word"),
);
on = false;
await p.goto(U).catch((e) => console.log("offline goto failed", e.message.slice(0, 80)));
await ready();
console.log("without internet:", await title());
await p.setInputFiles("#file", "/voxguard/step5/testfiles/good.mp3");
await p.waitForFunction(() => !document.getElementById("why").hidden, null, { timeout: 300000 });
console.log(
  "checks a voice without internet:",
  await p.textContent("#word"),
  "|",
  await p.textContent("#sure"),
);
await b.close();
srv.close();
process.exit(0);
