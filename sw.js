// Offline-Cache: App-Dateien und Modell werden beim ersten Besuch gespeichert.
const CACHE = 'riffleser-v10';
const FILES = ['./', 'index.html', 'app.js', 'music.js', 'bp/inference.js', 'bp/toMidi.js',
  'model/model.json', 'model/weights.json', 'lib/tf.min.js', 'lib/tfwasm/tf-backend-wasm.min.js', 'lib/tfwasm/tfjs-backend-wasm.wasm', 'lib/tfwasm/tfjs-backend-wasm-simd.wasm', 'manifest.webmanifest',
  'icons/icon-180.png', 'icons/icon-192.png', 'icons/icon-512.png'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE && k !== MODELS).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
// Netz zuerst (damit Updates ankommen), bei fehlendem Netz aus dem Cache
const MODELS = 'riffleser-models-v1';
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  // Großes Gitarren-Modell: einmal laden, dann immer aus dem Speicher
  if (e.request.url.startsWith('https://huggingface.co/')) {
    e.respondWith(caches.open(MODELS).then(async c => {
      const hit = await c.match(e.request);
      if (hit) return hit;
      const r = await fetch(e.request);
      if (r.ok) c.put(e.request, r.clone());
      return r;
    }));
    return;
  }
  e.respondWith(fetch(e.request).then(r => {
    if (r.ok && new URL(e.request.url).origin === location.origin) { const cp = r.clone(); caches.open(CACHE).then(c => c.put(e.request, cp)); }
    return r;
  }).catch(() => caches.match(e.request).then(r => r || caches.match('index.html'))));
});
