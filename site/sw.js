// SoundJudge: keeps a copy of the website's own files on the device, so it also works without internet. It stores no recordings and no answers.
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
const NAME = "soundjudge-89c86fd1b642",
  FILES = ["./", "app.css", "app.js", "chart.js", "engine/clues.js", "engine/dsp.js", "engine/ear.js", "engine/models.js", "engine/more_clues.js", "engine/ort/LICENSE", "engine/ort/ort-wasm-simd-threaded.asyncify.mjs", "engine/ort/ort-wasm-simd-threaded.mjs", "engine/ort/ort.wasm.min.mjs", "engine/ort/ort.webgpu.min.mjs", "engine/phone.js", "engine/picture.js", "engine/pieces.js", "engine/pipeline.js", "engine/speech.js", "engine/voice.js", "fonts/OFL.txt", "fonts/atkinson-next.woff2", "icon-192.png", "icon-512.png", "icon.svg", "manifest.webmanifest", "models/speech-finder.bin", "models/speech-finder.json", "models/voxguard.bin", "models/voxguard.json", "recorder.js", "score.json", "words.js", "worker.js"],
  EAR = "soundjudge-ear-4fd96d8787c5", // the big files of the trained ear have their own drawer, so a new page does not download them again
  BIG = new Set(["engine/ort/ort-wasm-simd-threaded.asyncify.wasm", "engine/ort/ort-wasm-simd-threaded.wasm", "models/ear/part0.bin", "models/ear/part1.bin", "models/ear/part2.bin", "models/ear/part3.bin", "models/ear/part4.bin", "models/ear/part5.bin", "models/ear/part6.bin", "models/ear/part7.bin"].map((f) => new URL(f, self.location.href).href));

self.addEventListener("install", (e) =>
  e.waitUntil(
    caches
      .open(NAME)
      .then((c) => c.addAll(FILES.map((f) => new Request(f, { cache: "reload" }))))
      .then(() => self.skipWaiting()),
  ),
);
self.addEventListener("activate", (e) =>
  e.waitUntil(
    caches
      .keys()
      .then((k) =>
        Promise.all(
          k
            .filter((n) => /^(soundjudge|voxguard)-/.test(n) && n !== NAME && n !== EAR)
            .map((n) => caches.delete(n)),
        ),
      )
      .then(() => self.clients.claim()),
  ),
);
/** Two extra lines on every answer. They let the browser use several processor cores for the trained ear. */
function alone(r) {
  if (!r || r.status === 0 || r.type === "opaque") return r;
  const h = new Headers(r.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  h.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}
async function big(request) {
  const drawer = await caches.open(EAR),
    anew = request.cache === "reload", // the page asks for this when the file in the drawer is not the right one
    hit = !anew && (await drawer.match(request.url));
  if (hit) return hit;
  const r = await fetch(request.url, { cache: anew ? "reload" : "no-cache" }); // never an older copy that the browser still holds
  if (r.status === 200) {
    const copy = r.clone();
    drawer.put(request.url, copy).catch(() => {}); // a full disk is no reason to stop
  }
  return r;
}
async function answer(request) {
  if (BIG.has(request.url.split("?")[0])) return big(request);
  const hit = await caches.match(request, { ignoreSearch: true, cacheName: NAME });
  if (hit) return hit;
  try {
    return await fetch(request);
  } catch {
    return (request.mode === "navigate" && (await caches.match("./", { cacheName: NAME }))) || Response.error();
  }
}
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin) return;
  e.respondWith(answer(e.request).then(alone));
});
