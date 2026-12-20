// Offline Service Worker for Kinesis DICOM PWA
// Caches the local app shell, hashed assets, WASM codecs, and lightweight MeshNet-18 weights
// so users can inspect personal DICOM records completely offline without network access.

const CACHE_NAME = 'kinesis-app-v1';
const CORE_PRECACHE = ['./', './index.html', './manifest.webmanifest', './icon.svg', './models/meshnet18.safetensors'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(CORE_PRECACHE).catch(() => undefined))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith('kinesis-app-') && k !== CACHE_NAME)
            .map((k) => caches.delete(k)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  // Never intercept cross-origin endpoints (DICOMweb, Ollama, NVIDIA NIM, etc.)
  if (url.origin !== self.location.origin) return;

  // Never eagerly cache large showcase sample ZIPs inside the app-shell cache
  if (url.pathname.includes('/samples/')) return;

  // Network-first for HTML navigations so deployments update immediately while working offline
  if (req.mode === 'navigate' || url.pathname.endsWith('.html') || url.pathname.endsWith('/')) {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            void caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match('./index.html'))),
    );
    return;
  }

  // Cache-first for versioned hashed assets, fonts, WASM codecs, and MeshNet-18 weights
  if (url.pathname.includes('/assets/') || url.pathname.endsWith('/models/meshnet18.safetensors') || url.pathname.endsWith('/icon.svg') || url.pathname.endsWith('/manifest.webmanifest')) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            void caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return resp;
        });
      }),
    );
  }
});
