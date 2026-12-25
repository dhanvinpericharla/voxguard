// Small web server for tests. It sends the two extra lines that let the browser use several processor cores (on the real website sw.js adds them).   usage: node serve3.mjs folder port
import http from "http";
import fs from "fs";
import path from "path";
const [, , dir, port] = process.argv,
  T = {
    html: "text/html",
    js: "text/javascript",
    mjs: "text/javascript",
    css: "text/css",
    json: "application/json",
    wasm: "application/wasm",
    wav: "audio/wav",
    svg: "image/svg+xml",
    png: "image/png",
    woff2: "font/woff2",
    webmanifest: "application/manifest+json",
    bin: "application/octet-stream",
  };
http
  .createServer((q, r) => {
    let f = path.join(dir, decodeURIComponent(new URL(q.url, "http://x").pathname));
    if (f.endsWith("/")) f += "index.html";
    if (!path.resolve(f).startsWith(path.resolve(dir)) || !fs.existsSync(f)) {
      r.writeHead(404);
      return r.end();
    }
    r.writeHead(200, {
      "content-type": T[f.split(".").pop()] || "application/octet-stream",
      "content-length": fs.statSync(f).size,
      "cross-origin-opener-policy": "same-origin",
      "cross-origin-embedder-policy": "require-corp",
      "cache-control": "no-store",
    });
    fs.createReadStream(f).pipe(r);
  })
  .listen(+port, () => console.log("ready on", port));
