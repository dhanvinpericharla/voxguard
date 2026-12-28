// What if the browser still holds an older ear?  usage: node stale_test.mjs
// Works on a copy of the finished website. The server pretends to be a browser memory that is out of date: it hands out the ear of version 3, unless the page asks for a fresh copy.
import { createRequire } from "module";
import fs from "fs";
import http from "http";
import path from "path";
const require = createRequire("/opt/npm-tools/");
const { chromium } = require("playwright");
const B = "/voxguard",
  R = "/tmp/voxguard_stale_test",
  T = {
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
fs.rmSync(R, { recursive: true, force: true });
fs.cpSync(`${B}/repo/site`, R, { recursive: true, filter: (f) => !f.endsWith(".zip") });
fs.writeFileSync(
  R + "/app.js",
  fs.readFileSync(R + "/app.js", "utf8").replace('location.protocol === "https:"', "true"),
);
let old = 0,
  fresh = 0;
const srv = http
  .createServer((q, r) => {
    let u = new URL(q.url, "http://x").pathname;
    if (u.endsWith("/")) u += "index.html";
    let f = R + u;
    if (u.startsWith("/models/ear/")) {
      const anew = /no-cache/.test(q.headers["cache-control"] || "");
      anew ? fresh++ : old++;
      if (!anew) f = `${B}/site3${u}`;
    }
    if (!fs.existsSync(f)) {
      r.writeHead(404);
      return r.end();
    }
    r.writeHead(200, { "content-type": T[path.extname(f)] || "application/octet-stream" });
    r.end(fs.readFileSync(f));
  })
  .listen(8137);
const want = JSON.parse(fs.readFileSync(R + "/models/voxguard.json", "utf8")).ear.sha256,
  b = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"] }),
  c = await b.newContext(),
  p = await c.newPage(),
  U = "http://localhost:8137/",
  ready = () =>
    p.waitForFunction(() => document.getElementById("version").textContent !== "", null, { timeout: 300000 });
const ask = async () => {
  await p.locator("#examples button").nth(2).click();
  await p.waitForFunction(() => !document.getElementById("truth").hidden, null, { timeout: 300000 });
  return `${await p.textContent("#word")} | ${await p.textContent("#sure")}`;
};
const drawer = () =>
  p.evaluate(async () => {
    const n = (await caches.keys()).find((k) => k.startsWith("voxguard-ear-"));
    if (!n) return "no drawer";
    const d = await caches.open(n),
      all = [];
    for (let i = 0; i < 8; i++) {
      const r = await d.match(new URL(`models/ear/part${i}.bin`, location.href).href);
      if (!r) return "part missing";
      all.push(await r.arrayBuffer());
    }
    return [...new Uint8Array(await crypto.subtle.digest("SHA-256", await new Blob(all).arrayBuffer()))]
      .map((x) => x.toString(16).padStart(2, "0"))
      .join("");
  });
await p.goto(U);
await ready();
console.log("first visit, out-of-date memory: old files", old, "fresh files", fresh, "|", await ask());
await p.waitForTimeout(4000);
await p.goto(U);
await ready();
console.log("second visit: the drawer holds the right ear:", (await drawer()) === want, "|", await ask());
const spoiled = await p.evaluate(
  async (list) => {
    const d = await caches.open((await caches.keys()).find((k) => k.startsWith("voxguard-ear-")));
    for (const [i, s] of list)
      await d.put(
        new URL(`models/ear/part${i}.bin`, location.href).href,
        new Response(Uint8Array.from(atob(s), (x) => x.charCodeAt(0))),
      );
    return true;
  },
  [[7, fs.readFileSync(`${B}/site3/models/ear/part7.bin`).toString("base64")]],
);
console.log(
  "one part of the drawer replaced by an old one:",
  spoiled,
  "| right ear:",
  (await drawer()) === want,
);
await p.goto(U);
await ready();
console.log("next visit: repaired:", (await drawer()) === want, "|", await ask());
await b.close();
srv.close();
process.exit(0);
