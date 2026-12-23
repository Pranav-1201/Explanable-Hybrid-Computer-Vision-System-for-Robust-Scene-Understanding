// Offline support. The site itself is cached on install; model files are cached by
// the worker after their integrity check. Newest copy first, saved copy if offline.
const CACHE = "site-v1";
const SHELL = ["/app", "/icon.svg", "/css/site.css", "/vendor/zilla-slab-600.woff2", "/vendor/public-sans.woff2", "/js/app.mjs", "/js/engine.mjs", "/js/store.mjs", "/js/worker.mjs",
  "/js/core/batch.mjs", "/js/core/calibration.mjs", "/js/core/config.mjs", "/js/core/export.mjs", "/js/core/labels.mjs",
  "/js/core/score.mjs", "/js/core/stats.mjs", "/js/core/text.mjs", "/data/presets.json", "/data/presets.bin",
  "/vendor/ort.wasm.min.mjs", "/vendor/ort-wasm-simd-threaded.mjs", "/vendor/ort-wasm-simd-threaded.wasm", "/vendor/tokenizers.min.mjs"];

self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(caches.keys()
  .then((keys) => Promise.all(keys.filter((k) => k.startsWith("site-") && k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/__models/")) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const r = await fetch(e.request);
      if (r.ok && !r.redirected) await cache.put(url.pathname, r.clone());
      return r;
    } catch (err) {
      const hit = await cache.match(url.pathname);
      if (hit) return hit;
      throw err;
    }
  })());
});
