/* NextTrack offline support.
   index.html and meta.json: served from the phone, then checked; the page reloads when a deploy lands.
   Everything with ?v= in its URL never changes, so it is served from the phone. */
const SHELL = "nt-shell", DATA = "nt-data";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

const keyOf = (url) => url.origin + url.pathname; // drop ?title=... from shared links

/** Answer from the phone at once, then check for a newer copy and tell the page if there is one. */
async function fresh(e, url) {
  const cache = await caches.open(SHELL), key = keyOf(url), saved = await cache.match(key);
  const net = fetch(url.href, { cache: "no-cache" }).then(async (r) => {
    if (!r.ok) return r;
    const body = await r.clone().text(), changed = saved && body !== await saved.clone().text();
    await cache.put(key, r.clone());
    if (changed) for (const c of await self.clients.matchAll({ type: "window" })) c.postMessage("updated");
    return r;
  });
  if (!saved) return net;
  e.waitUntil(net.catch(() => {}));
  return saved.clone();
}

async function fixed(req, url) {
  const cache = await caches.open(url.pathname.includes("/data/") ? DATA : SHELL);
  const hit = await cache.match(url.href);
  if (hit) return hit;
  const r = await fetch(req);
  if (r.ok) {
    await cache.put(url.href, r.clone());
    for (const k of await cache.keys()) { // one version of each file is enough
      const u = new URL(k.url);
      if (u.pathname === url.pathname && u.search && u.search !== url.search) await cache.delete(k);
    }
  }
  return r;
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  if (e.request.mode === "navigate" || url.pathname.endsWith("/meta.json")) e.respondWith(fresh(e, url));
  else if (url.searchParams.has("v")) e.respondWith(fixed(e.request, url));
});
