// VoxGuard: keeps a copy of the website's own files on the device, so it also works without internet. It stores no recordings and no answers.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
const NAME = "voxguard-01a69aef6ea0",
  FILES = ["./", "app.css", "app.js", "chart.js", "engine/clues.js", "engine/dsp.js", "engine/ear.js", "engine/ear/ear.c", "engine/ear/ear.wasm", "engine/models.js", "engine/phone.js", "engine/pieces.js", "engine/pipeline.js", "engine/speech.js", "engine/voice.js", "fonts/OFL.txt", "fonts/atkinson-next.woff2", "icon-192.png", "icon-512.png", "icon.svg", "manifest.webmanifest", "models/ear.bin", "models/ear.json", "models/speech-finder.bin", "models/speech-finder.json", "models/voxguard.bin", "models/voxguard.json", "recorder.js", "score.json", "words.js", "worker.js"];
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
      .then((k) => Promise.all(k.filter((n) => n !== NAME).map((n) => caches.delete(n))))
      .then(() => self.clients.claim()),
  ),
);
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin) return;
  e.respondWith(
    caches
      .match(e.request, { ignoreSearch: true })
      .then(
        (hit) =>
          hit ||
          fetch(e.request).catch(() =>
            e.request.mode === "navigate" ? caches.match("./") : Response.error(),
          ),
      ),
  );
});
