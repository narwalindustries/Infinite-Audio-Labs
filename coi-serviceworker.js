/*! Cross-Origin Isolation Service Worker (credentialless COEP for multi-threaded WASM + external ONNX CORS fetches) */
'use strict';

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    return;
  }
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
    return;
  }

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }

  // Only inject COOP/COEP headers on same-origin documents/workers/assets so external
  // CDN/HuggingFace ONNX & WASM streams bypass the service worker completely.
  if (url.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    fetch(req)
      .then((res) => {
        if (!res || res.status === 0 || res.status === 206 || (res.status >= 300 && res.status < 400) || res.type === 'opaque' || res.type === 'opaqueredirect') {
          return res;
        }
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers
        });
      })
      .catch((err) => {
        throw err;
      })
  );
});
