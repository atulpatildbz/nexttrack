/**
 * NextTrack browser runtime. Static files only: no backend, no build step.
 *
 *  1. Utilities + storage          5. Matching (search, history, cold start)
 *  2. LinTS contextual bandit      6. Playback (iTunes 30 s previews)
 *  3. Model loading + indexes      7. Rendering
 *  4. Recommender + clustering     8. Import, events, boot
 *
 * Embedding spaces: rows below meta.n_global carry Two-Tower vectors, rows above it
 * carry vectors fitted separately on Hindi/Marathi playlists. A cosine across the two
 * is meaningless, so nothing here compares vectors from different spaces. Crossing
 * scenes goes through shared artists or shared moods instead (see planAnchors).
 */
"use strict";

/* ------------------------------------------------------------------ 1. Utilities */

const $ = (id) => document.getElementById(id);
const icon = (name) => `<svg class="ic" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const plural = (n, one, many = one + "s") => `${n.toLocaleString()} ${n === 1 ? one : many}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

/** Lowercase, fold Latin accents, drop punctuation. Keeps Devanagari and other scripts. */
function fold(s) {
  return String(s ?? "")
    .normalize("NFKD").replace(/[̀-ͯ]/g, "").normalize("NFC")
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N}]+/gu, " ")
    .trim();
}

/** Canonical text key: fold() without bracketed suffixes or featured artists. */
function normStr(s) {
  const raw = String(s ?? "");
  const cut = raw
    .replace(/\s*[([{].*?[)\]}]/g, " ")
    .replace(/\s(feat\.?|ft\.?|featuring)\s.*$/i, "");
  return fold(cut) || fold(raw);
}

/** Loose sound key so romanised spellings meet: "yaad lagla" = "yad lagla", "jhingat" = "zingaat". */
function soundKey(s) {
  return s
    .replace(/aa/g, "a").replace(/ee/g, "i").replace(/oo|ou/g, "u")
    .replace(/w/g, "v").replace(/ph/g, "f").replace(/z/g, "j").replace(/y\b/g, "i")
    .replace(/([bcdgjkpst])h/g, "$1")
    .replace(/(.)\1+/g, "$1");
}

/** Spelling variants of one act, so the per-artist cap treats them as one artist. */
const ARTIST_ALIAS = {
  ajaygogavale: "ajayatul", ajaygogavle: "ajayatul", atulgogavale: "ajayatul", ajayatulgogavale: "ajayatul",
  avdhootgupte: "avadhootgupte", avdhutgupte: "avadhootgupte", avadhutgupte: "avadhootgupte",
  pritamchakraborty: "pritam", mohdrafi: "mohammedrafi", mohdrafihitsongs: "mohammedrafi", mohammadrafi: "mohammedrafi",
  latamangeshkarhitsongs: "latamangeshkar", vishalandsheykhar: "vishalshekhar", vishalandshekhar: "vishalshekhar",
};
function artistKey(name) {
  const k = normStr(name).replace(/ /g, "");
  return ARTIST_ALIAS[k] || k;
}

/** Small seeded PRNG so a list only changes when it is asked to. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashStr(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}
const today = () => new Date().toDateString();

/** localStorage that never throws (private mode, full quota). */
const store = {
  get(k, fallback = null) {
    try { const v = localStorage.getItem(k); return v === null ? fallback : JSON.parse(v); } catch { return fallback; }
  },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } },
  raw(k) { try { return localStorage.getItem(k) || ""; } catch { return ""; } },
  setRaw(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
  del(k) { try { localStorage.removeItem(k); } catch { /* storage unavailable */ } },
};

async function fetchJson(url, ms = 9000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(url, { signal: ctl.signal });
    if (!r.ok) { const e = new Error(`HTTP ${r.status}`); e.status = r.status; throw e; }
    return await r.json();
  } finally { clearTimeout(timer); }
}

/* ------------------------------------------------------------------ 2. LinTS bandit (d=6, g=0.995) */

const BANDIT_KEY = "vibeengine_lints_v1";
const BANDIT_LOG_KEY = "vibeengine_lints_log_v1";
const BANDIT_LOG_MAX = 400000; // characters; oldest lines are dropped first
const ARMS = [
  { id: 0, name: "Familiar", theta: 0.10 },
  { id: 1, name: "Balanced", theta: 0.45 },
  { id: 2, name: "Deep cuts", theta: 0.85 },
];

class LinTSBrowser {
  constructor(d = 6, sigma2 = 0.25, prior = 1.0, g = 0.995) {
    this.d = d; this.s2 = sigma2; this.prior = prior; this.g = g;
    this.load();
  }

  reset() {
    const d = this.d;
    this.A = Array.from({ length: d }, (_, i) =>
      Array.from({ length: d }, (_, j) => (i === j ? 1 / this.prior : 0)));
    this.b = new Array(d).fill(0);
    this.recentSkipRate = 0;
    this.nEvents = 0;
    store.del(BANDIT_LOG_KEY);
    this.save();
  }

  load() {
    const s = store.get(BANDIT_KEY);
    if (s && Array.isArray(s.A) && s.A.length === this.d && Array.isArray(s.b) && s.b.length === this.d) {
      this.A = s.A; this.b = s.b;
      this.recentSkipRate = s.recentSkipRate || 0;
      this.nEvents = s.nEvents || 0;
      return;
    }
    this.reset();
  }

  save() {
    store.set(BANDIT_KEY, { A: this.A, b: this.b, recentSkipRate: this.recentSkipRate, nEvents: this.nEvents });
  }

  armFeatures(armIdx) {
    const th = ARMS[armIdx].theta, sk = this.recentSkipRate;
    return [1.0, th, th * th, sk, th * sk, armIdx === 1 ? 1.0 : 0.0];
  }

  // Cholesky L such that A = L L^T
  cholesky(A) {
    const n = A.length;
    const L = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = A[i][j];
        for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
        L[i][j] = i === j ? Math.sqrt(Math.max(sum, 1e-8)) : sum / L[j][j];
      }
    }
    return L;
  }

  solveLower(L, y) {
    const n = L.length, x = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = y[i];
      for (let k = 0; k < i; k++) s -= L[i][k] * x[k];
      x[i] = s / L[i][i];
    }
    return x;
  }

  solveUpperT(L, y) {
    const n = L.length, x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i];
      for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
      x[i] = s / L[i][i];
    }
    return x;
  }

  meanWeights() {
    const L = this.cholesky(this.A);
    return this.solveUpperT(L, this.solveLower(L, this.b));
  }

  sampleWeights(L, mu) {
    const eps = this.solveUpperT(L, Array.from({ length: this.d }, () => gauss(Math.random)));
    return mu.map((m, i) => m + eps[i]);
  }

  choose(mc = 150) {
    const L = this.cholesky(this.A);
    const mu = this.solveUpperT(L, this.solveLower(L, this.b));
    const Phis = ARMS.map((_, i) => this.armFeatures(i));
    const best = () => {
      const w = this.sampleWeights(L, mu);
      const s = Phis.map((p) => p.reduce((acc, v, j) => acc + v * w[j], 0));
      return s.indexOf(Math.max(...s));
    };
    const chosen = best();
    const wins = new Array(ARMS.length).fill(0);
    for (let t = 0; t < mc; t++) wins[best()]++;
    return { arm: chosen, propensity: (wins[chosen] + 1) / (mc + ARMS.length) };
  }

  update(armIdx, reward, propensity, policy, track) {
    const phi = this.armFeatures(armIdx);
    for (let i = 0; i < this.d; i++) {
      for (let j = 0; j < this.d; j++) {
        const a0 = i === j ? 1 / this.prior : 0;
        this.A[i][j] = this.g * this.A[i][j] + (1 - this.g) * a0 + (phi[i] * phi[j]) / this.s2;
      }
      this.b[i] = this.g * this.b[i] + (phi[i] * reward) / this.s2;
    }
    this.nEvents++;
    this.recentSkipRate = 0.8 * this.recentSkipRate + (reward < 0 ? 0.2 : 0);
    this.save();

    // Propensity log for SNIPS off-policy evaluation. policy "manual" = the listener set θ
    // by hand, so those rows have propensity 1 and must be left out of SNIPS.
    let log = store.raw(BANDIT_LOG_KEY) + JSON.stringify({
      ts: new Date().toISOString(), arm: armIdx, theta: ARMS[armIdx].theta,
      propensity: Number(propensity.toFixed(4)), policy, reward,
      skip_rate: Number(this.recentSkipRate.toFixed(3)), track,
    }) + "\n";
    if (log.length > BANDIT_LOG_MAX) log = log.slice(log.indexOf("\n", log.length - BANDIT_LOG_MAX) + 1);
    store.setRaw(BANDIT_LOG_KEY, log);
  }
}

/** Box-Muller standard normal. */
function gauss(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
const nearestArm = (theta) => ARMS.reduce((b, a) => (Math.abs(a.theta - theta) < Math.abs(ARMS[b].theta - theta) ? a.id : b), 0);

const bandit = new LinTSBrowser();

/* ------------------------------------------------------------------ 3. State, loading, indexes */

const SCENES = [
  { id: -1, name: "All" }, { id: 0, name: "Global" }, { id: 1, name: "Hindi" }, { id: 2, name: "Marathi" },
];
const sceneName = (id) => SCENES.find((s) => s.id === id)?.name || "All";

const SETTINGS_KEY = "vibeengine_settings_v2";
const SEEDS_KEY = "vibeengine_seeds_v2";
const HISTORY_KEY = "vibeengine_history_v1";
const LB_USER_KEY = "vibeengine_lb_user";
const FRESH_NOISE = 0.15;

const STATE = {
  ready: false, meta: null, catalog: [], N: 0, nGlobal: 0,
  nbrIdx: null, nbrW: null, emb: null, embNorms: null, logPop: null,
  searchKeys: [], titleKeys: [], soundKeys: null, canon: null, moods: [],
  byArtist: new Map(), byTitle: new Map(), byVid: new Map(), byKey: new Map(), moodIdf: new Map(),
  langCount: [0, 0, 0],
  seeds: [],            // {t:"track", i} | {t:"cold", artist, title, art, anchors:[i], how, label}
  mode: "seeds",        // "seeds" | "weekly"
  noiseSeed: (Math.random() * 1e9) | 0,
  radio: null,          // {items, plan}
  settings: { theta: 0.45, cap: 2, fresh: true, scene: -1, blend: false, ...store.get(SETTINGS_KEY, {}) },
  policy: null,         // {arm, prop, by}
  history: { lb: [], takeout: [], paste: [], likes: [], ytm: [], ...store.get(HISTORY_KEY, {}) }, // source -> [[songKey, plays]]
  mixes: null, openMix: 0,
  steer: { votes: [], ban: new Set() },
};
STATE.policy = { arm: nearestArm(STATE.settings.theta), prop: 1, by: "manual" };

const NATIVE = window.NextTrackAndroid || null;
let pendingNativeShare = "";
let pendingNativeEvents = null;

/** Playable lists by id, so rows, skip and auto-advance share one source of truth. */
const LISTS = new Map();

const saveSettings = () => store.set(SETTINGS_KEY, STATE.settings);
const T = (i) => STATE.catalog[i];
const langOf = (i) => T(i)[7] || 0;
const vidOf = (i) => (/^[\w-]{11}$/.test(T(i)[8] || "") ? T(i)[8] : "");
const spaceOf = (i) => (i < STATE.nGlobal ? 0 : 1);
const sceneSpace = (scene) => (scene < 0 ? -1 : scene === 0 ? 0 : 1);
const songKey = (i) => `${artistKey(T(i)[0])}|${STATE.titleKeys[i]}`;
const ytmUrl = (i) => (vidOf(i)
  ? `https://music.youtube.com/watch?v=${vidOf(i)}`
  : `https://music.youtube.com/search?q=${encodeURIComponent(`${T(i)[0]} ${T(i)[1]}`)}`);
const songText = (i) => `${T(i)[0]} - ${T(i)[1]}`;

/** Catalog tags -> listener-facing moods. Tags outside this list (names, noise) are ignored. */
const MOODS = {
  Romantic: "romantic love romance", Sad: "sad melancholy heartbreak breakup emotional touching",
  Chill: "chill lofi lounge coffee relax", Party: "party dance club", Workout: "workout running energy gym",
  Upbeat: "upbeat happy", "Late night": "night driving evening drive", Nostalgic: "nostalgic nostalgia nostalgie old classic retro golden",
  "60s": "60s", "70s": "70s", "80s": "80s", "90s": "90s", "2000s": "2000s", "2010s": "2010s",
  Indie: "indie shoegaze alternative", Acoustic: "acoustic unplugged singer songwriter", "Hip-hop": "rap hip hop drill trap boom bap",
  Sufi: "sufi qawwali", Ghazal: "ghazal ghazals", Devotional: "devotional abhang vitthal bhakti ganesh", Folk: "folk lavani natyageet",
  Monsoon: "monsoon rain paus", Rock: "rock", Metal: "metal thrash death", Jazz: "jazz bossa nova", "Soul and R&B": "soul rnb",
  Electronic: "house techno trance dubstep electronic drum", Pop: "pop", Latin: "latin salsa cumbia reggaeton spanish mexican",
  Reggae: "reggae ska", Afrobeats: "afrobeats african afro", "K-pop": "kpop korean korea", Country: "country bluegrass americana",
  Blues: "blues", Funk: "funk", Punk: "punk hardcore", Bollywood: "bollywood film", French: "french musique",
  "Synth-pop": "synthpop wave", Brazilian: "brazilian", Classical: "classical piano",
};
const TAG_TO_MOOD = new Map(Object.entries(MOODS).flatMap(([m, tags]) => tags.split(" ").map((t) => [t, m])));

async function loadModel() {
  const bar = document.querySelector("#loadBar i");
  let done = 0;
  const step = (p) => p.then((v) => { bar.style.transform = `scaleX(${(++done / 6).toFixed(2)})`; return v; });
  const need = async (url, opts) => {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${url.split("?")[0]} returned ${r.status}`);
    return r;
  };

  $("status").textContent = "Loading songs";
  $("loadBar").classList.remove("done");
  try {
    const meta = await step(need("data/meta.json", { cache: "no-cache" }).then((r) => r.json()));
    // data_version is a hash of the files. Counts alone miss a retrain that keeps the same songs.
    const v = `?v=${meta.data_version || [meta.n_items, meta.n_hindi || 0, meta.n_marathi || 0].join("-")}`;
    const bin = (name) => step(need(`data/${name}${v}`).then((r) => r.arrayBuffer()));
    const [catalog, idxB, wB, embB] = await Promise.all([
      step(need(`data/catalog.json${v}`).then((r) => r.json())),
      bin("neighbors_idx.bin"), bin("neighbors_w.bin"), bin("emb_int8.bin"),
    ]);
    const N = meta.n_items, K = meta.top_k_neighbors, D = meta.emb_dim;
    const idxBytes = meta.idx_dtype === "uint32" ? 4 : 2;
    if (catalog.length !== N || idxB.byteLength !== N * K * idxBytes || wB.byteLength !== N * K || embB.byteLength !== N * D) {
      throw new Error("the song files do not match each other");
    }
    Object.assign(STATE, {
      meta, catalog, N, nGlobal: meta.n_global ?? N,
      nbrIdx: idxBytes === 4 ? new Uint32Array(idxB) : new Uint16Array(idxB), nbrW: new Uint8Array(wB), emb: new Int8Array(embB),
    });
    buildIndexes();
    bar.style.transform = "scaleX(1)";
    STATE.ready = true;
    $("loadBar").classList.add("done");
    $("status").textContent = `${N.toLocaleString()} songs`;
    onReady();
  } catch (err) {
    console.error(err);
    $("status").textContent = "Not loaded";
    $("radioBody").innerHTML = `<div class="start"><h1>The songs did not load</h1>
      <p class="lead">Check your connection and try again. Details: ${escapeHtml(err.message)}.</p>
      <div class="field-row"><button class="btn" data-act="reload">Try again</button></div></div>`;
  }
}

function buildIndexes() {
  const { N, catalog, emb } = STATE, D = STATE.meta.emb_dim;
  STATE.searchKeys = new Array(N);
  STATE.titleKeys = new Array(N);
  STATE.moods = new Array(N);
  STATE.canon = new Int32Array(N);
  STATE.logPop = new Float32Array(N);
  STATE.embNorms = new Float32Array(N);
  STATE.langCount = [0, 0, 0];
  const canonIds = new Map();
  const push = (map, k, i) => { const a = map.get(k); if (a) a.push(i); else map.set(k, [i]); };

  for (let i = 0; i < N; i++) {
    const tr = catalog[i];
    STATE.titleKeys[i] = normStr(tr[1]);
    STATE.searchKeys[i] = ` ${normStr(tr[0])} ${STATE.titleKeys[i]}`;
    const ak = artistKey(tr[0]);
    if (!canonIds.has(ak)) canonIds.set(ak, canonIds.size);
    STATE.canon[i] = canonIds.get(ak);
    push(STATE.byArtist, ak, i);
    push(STATE.byTitle, STATE.titleKeys[i], i);
    const key = `${ak}|${STATE.titleKeys[i]}`;
    if (!STATE.byKey.has(key)) STATE.byKey.set(key, i);
    if (vidOf(i)) STATE.byVid.set(vidOf(i), i);
    STATE.langCount[langOf(i)]++;
    STATE.logPop[i] = Math.log1p(tr[4]);

    const moods = new Set();
    for (const t of (tr[6] || "").split(" ")) { const m = TAG_TO_MOOD.get(t); if (m) moods.add(m); }
    STATE.moods[i] = [...moods];
    for (const m of moods) STATE.moodIdf.set(m, (STATE.moodIdf.get(m) || 0) + 1);

    let s = 0;
    for (let d = 0, o = i * D; d < D; d++) s += emb[o + d] * emb[o + d];
    STATE.embNorms[i] = Math.sqrt(Math.max(s, 1e-6));
  }
  for (const [m, n] of STATE.moodIdf) STATE.moodIdf.set(m, Math.log(N / n));
  for (const list of STATE.byArtist.values()) list.sort((a, b) => catalog[b][4] - catalog[a][4]);
}

/* ------------------------------------------------------------------ 4. Recommender */

function embCosine(i, j) {
  if (spaceOf(i) !== spaceOf(j)) return 0;
  const D = STATE.meta.emb_dim, E = STATE.emb, oi = i * D, oj = j * D;
  let dot = 0;
  for (let d = 0; d < D; d++) dot += E[oi + d] * E[oj + d];
  return dot / (STATE.embNorms[i] * STATE.embNorms[j]);
}

/**
 * Distilled neighbour graph + dense cosine -> Discovery Knob -> artist/album/gap-capped MMR.
 * anchors: [{i, w, keep}]  w = weight, keep = the anchor itself may be recommended.
 */
const UP = { hop2: 1.0, cos: 0.22, pool: 600, lam0: 7, lam0Multi: 5, floor: 0.92, kappa: 0.4, window: 5, likeHop: 0.45 };
const FATIGUE_KEY = "vibeengine_fatigue_v1";

function dialPos(i) {
  return Math.min(1, Math.max(0, (STATE.catalog[i][5] / 100 - 11.5) / 4.7));
}

function addHops(S, a, w) {
  const { nbrIdx, nbrW } = STATE, K = STATE.meta.top_k_neighbors, two = new Map();
  let mx = 1e-9;
  for (let j = a * K, end = a * K + K; j < end; j++) {
    const b = nbrIdx[j], w1 = nbrW[j] / 255;
    S[b] += w * w1;
    for (let l = b * K, end2 = b * K + K; l < end2; l++) {
      const c = nbrIdx[l];
      if (c === a) continue;
      const v = (two.get(c) || 0) + w1 * (nbrW[l] / 255);
      two.set(c, v);
      if (v > mx) mx = v;
    }
  }
  for (const [c, v] of two) S[c] += (UP.hop2 * w * v) / mx;
}

function applyDialRaw(scores, pool, lambda, noise) {
  const n = pool.length, sc = pool.map((i) => scores[i]);
  const mu = sc.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(sc.reduce((a, b) => a + (b - mu) ** 2, 0) / n) || 1;
  return sc.map((v, r) => {
    const x = 1 - (2 * r + 1) / n, ln = Math.log(Math.max(1 - x * x, 1e-12)), u = 2 / (Math.PI * 0.147) + ln / 2;
    const probit = Math.SQRT2 * Math.sign(x) * Math.sqrt(Math.max(0, Math.sqrt(u * u - ln / 0.147) - u));
    const t = 0.5 * ((v - mu) / sd) + 0.5 * probit;
    return t - lambda * Math.max(0, UP.floor - dialPos(pool[r])) + (noise ? noise[r] : 0);
  });
}

function smoothOrder(items, keep = 3, win = UP.window) {
  if (items.length <= keep + 1) return items;
  const out = items.slice(0, Math.max(keep, 1)), rest = items.slice(Math.max(keep, 1));
  while (rest.length) {
    const recent = new Set(out.slice(-4).map((i) => STATE.canon[i])), last = out[out.length - 1];
    let best = -1, bv = -2;
    for (const strict of [true, false]) {
      for (let j = 0; j < Math.min(win, rest.length); j++) {
        if (strict && recent.has(STATE.canon[rest[j]])) continue;
        const v = embCosine(last, rest[j]);
        if (v > bv) { bv = v; best = j; }
      }
      if (best >= 0) break;
    }
    out.push(rest.splice(best, 1)[0]);
  }
  return out;
}

function fatigueBoost() {
  const rec = store.get(FATIGUE_KEY, {}), nowDay = Math.floor(Date.now() / 86400000);
  return (i) => {
    const entry = rec[songKey(i)];
    if (!entry) return 1.0;
    const days = Math.max(0, nowDay - entry[1]);
    const str = entry[0] * Math.exp(-days / 3);
    return 1 - 0.5 * Math.min(1, str);
  };
}

function recordExposure(items) {
  const rec = store.get(FATIGUE_KEY, {}), nowDay = Math.floor(Date.now() / 86400000);
  for (const i of items) {
    const k = songKey(i), prev = rec[k];
    const str = prev ? prev[0] * Math.exp(-Math.max(0, nowDay - prev[1]) / 3) + 1 : 1;
    rec[k] = [Number(str.toFixed(3)), nowDay];
  }
  const entries = Object.entries(rec).filter(([, v]) => nowDay - v[1] <= 21);
  if (entries.length > 600) entries.sort((a, b) => b[1][1] - a[1][1]).splice(600);
  store.set(FATIGUE_KEY, Object.fromEntries(entries));
}

/**
 * NextTrack v2 engine: 2-hop distilled graph + dense cosine + Probit/Z Discovery Dial
 * + 3 safe openers ("Anchor-then-Drift") + live session steering + MMR + 5-song DJ flow.
 */
function recommendTracks(anchors, opts = {}) {
  const {
    k = 25, theta = 0.45, capArtist = 2, capAlbum = 1, gap = 4, capSeedArtist = 2,
    lam = 0.78, freshNoise = FRESH_NOISE,
    rng = Math.random, allow = null, exclude = null, head = [], steer = STATE.steer,
    open = head.length ? 0 : 3, smooth = true, boost = null,
  } = opts;
  if (!anchors.length) return [];
  const { N, emb, embNorms, catalog, canon, nGlobal, titleKeys } = STATE;
  const D = STATE.meta.emb_dim;
  const banned = new Set(exclude || []);
  const seedArtists = new Set(), usedTitles = new Set();
  for (const a of anchors) {
    seedArtists.add(canon[a.i]);
    if (!a.keep) { banned.add(a.i); usedTitles.add(titleKeys[a.i]); }
  }

  // 1. One-hop + max-normalised two-hop neighbour diffusion (plus positive-led steering hops)
  const scores = new Float32Array(N);
  for (const a of anchors) {
    addHops(scores, a.i, a.w);
    if (a.keep) scores[a.i] += 0.35 + a.w;
  }
  if (steer?.votes?.length) {
    for (const v of steer.votes) {
      if (v.w > 0) addHops(scores, v.i, UP.likeHop * v.w);
    }
  }

  // 2. Dense 64-d cosine, one query vector per embedding space
  const q = [null, null];
  for (const a of anchors) {
    const sp = spaceOf(a.i), v = (q[sp] ||= new Float32Array(D));
    for (let d = 0, o = a.i * D, inv = a.w / embNorms[a.i]; d < D; d++) v[d] += emb[o + d] * inv;
  }
  for (const v of q) {
    if (!v) continue;
    let n = 0;
    for (let d = 0; d < D; d++) n += v[d] * v[d];
    n = Math.sqrt(Math.max(n, 1e-8));
    for (let d = 0; d < D; d++) v[d] /= n;
  }
  for (let i = 0; i < N; i++) {
    const v = q[i < nGlobal ? 0 : 1];
    if (!v) continue;
    let dot = 0;
    for (let d = 0, o = i * D; d < D; d++) dot += emb[o + d] * v[d];
    if (dot > 0) scores[i] += (UP.cos * dot) / embNorms[i];
  }

  // 3. Top-600 candidate pool (with optional exposure fatigue damping)
  const ok = (i) => !banned.has(i) && !usedTitles.has(titleKeys[i]) && (!allow || allow(i));
  let pool = [];
  for (let i = 0; i < N; i++) {
    if (boost && scores[i] > 0) scores[i] *= boost(i);
    if (scores[i] > 0 && ok(i)) pool.push(i);
  }
  pool.sort((a, b) => scores[b] - scores[a]);
  pool.length = Math.min(pool.length, UP.pool);
  if (!pool.length) return [];

  // 4. Probit+Z Discovery Dial (handles hit outliers cleanly) + live session steering
  const slope = anchors.length > 1 ? UP.lam0Multi : UP.lam0;
  const noise = freshNoise > 0 ? pool.map(() => freshNoise * gauss(rng)) : null;
  const adj = applyDialRaw(scores, pool, slope * theta, noise);
  if (steer?.votes?.length) steerScores(pool, adj, steer);
  const aMin = Math.min(...adj), aMax = Math.max(...adj);
  const rel = adj.map((v) => (v - aMin) / (aMax - aMin + 1e-8));

  // Anchor-then-Drift openers: 3 safe high-confidence picks that still respect dial >= 0.4 * theta
  let first = rel;
  if (open > 0) {
    const openAdj = applyDialRaw(scores, pool, slope * 0.1, noise);
    if (steer?.votes?.length) steerScores(pool, openAdj, steer);
    const oMin = Math.min(...openAdj), oMax = Math.max(...openAdj);
    first = openAdj.map((v, idx) => (dialPos(pool[idx]) >= UP.kappa * theta ? (v - oMin) / (oMax - oMin + 1e-8) : -1));
  }

  // 5. Artist/album/gap-capped MMR
  const albumKey = (i) => `${canon[i]}|${(catalog[i][2] || "").toLowerCase()}`;
  const chosen = [], maxRed = new Float32Array(pool.length), live = new Uint8Array(pool.length).fill(1);
  const artCnt = new Map(), albCnt = new Map();
  pool.forEach((i, n) => { if (usedTitles.has(titleKeys[i]) || steer.ban.has(canon[i])) live[n] = 0; });

  const take = (item) => {
    const art = canon[item], alb = albumKey(item), title = titleKeys[item];
    chosen.push(item);
    const na = (artCnt.get(art) || 0) + 1, nb = (albCnt.get(alb) || 0) + 1;
    artCnt.set(art, na); albCnt.set(alb, nb);
    const artLimit = seedArtists.has(art) ? Math.min(capArtist, capSeedArtist) : capArtist;
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const c = pool[j];
      if (c === item || (na >= artLimit && canon[c] === art) || (nb >= capAlbum && albumKey(c) === alb) || titleKeys[c] === title) live[j] = 0;
      else { const sim = embCosine(c, item); if (sim > maxRed[j]) maxRed[j] = sim; }
    }
  };
  head.forEach(take); // songs already heard stay put and still count toward the caps

  const openCutoff = head.length + open;
  while (chosen.length < k) {
    const r = chosen.length < openCutoff ? first : rel;
    const recent = new Set(chosen.slice(-gap).map((i) => canon[i]));
    let best = -1, bestV = -1e9, fall = -1, fallV = -1e9;
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const v = lam * r[j] - (1 - lam) * maxRed[j];
      if (v > bestV && !recent.has(canon[pool[j]])) { bestV = v; best = j; }
      if (v > fallV) { fallV = v; fall = j; }
    }
    const pick = best !== -1 ? best : fall;
    if (pick === -1) break;

    take(pool[pick]);
  }
  return smooth ? smoothOrder(chosen, Math.max(head.length, openCutoff)) : chosen;
}

/* Session steering. Lives in memory only; a new radio starts clean. */
const freshSteer = () => ({ votes: [], ban: new Set() }); // votes: [{i, w}]  w > 0 liked, w < 0 skipped
const STEER_GAIN = 0.4, STEER_SKIP_ARTIST = 4, STEER_LIKE_ARTIST = 1.2, STEER_FADE = 0.85;

/**
 * Add session votes to the pool's z-scores. Similarity is standardised within the pool:
 * raw cosines run higher in the Hindi/Marathi space, where one skip would replace twice as many songs.
 */
function steerScores(pool, adj, { votes }) {
  const { canon } = STATE;
  votes.forEach(({ i: v, w }, n) => {
    const g = w * STEER_FADE ** (votes.length - 1 - n); // older votes count less
    const sim = pool.map((c) => embCosine(c, v)), mu = sim.reduce((s, z) => s + z, 0) / sim.length;
    const sd = Math.sqrt(sim.reduce((s, z) => s + (z - mu) ** 2, 0) / sim.length) || 1;
    pool.forEach((c, j) => {
      const same = canon[c] !== canon[v] ? 0 : w < 0 ? STEER_SKIP_ARTIST : STEER_LIKE_ARTIST;
      adj[j] += g * ((STEER_GAIN * (sim[j] - mu)) / sd + same);
    });
  });
}

/** Popular tracks that share the given moods. moods: Map(mood -> weight) */
function moodTracks(moods, allow, n = 10) {
  const hits = [];
  for (let i = 0; i < STATE.N; i++) {
    if (!allow(i)) continue;
    let s = 0;
    for (const m of STATE.moods[i]) s += (moods.get(m) || 0) * STATE.moodIdf.get(m);
    hits.push([i, s + 0.15 * STATE.logPop[i]]);
  }
  return hits.sort((a, b) => b[1] - a[1]).slice(0, n).map((h) => h[0]);
}

function moodProfile(items) {
  const m = new Map();
  for (const i of items) for (const x of STATE.moods[i]) m.set(x, (m.get(x) || 0) + 1 / items.length);
  return m;
}
const topMoods = (profile, n = 2) => [...profile].sort((a, b) => b[1] * STATE.moodIdf.get(b[0]) - a[1] * STATE.moodIdf.get(a[0])).slice(0, n).map((x) => x[0]);

function artistTracks(i, space, scene, n = 4) {
  const all = (STATE.byArtist.get(artistKey(T(i)[0])) || []).filter((j) => spaceOf(j) === space);
  const inScene = scene < 0 ? all : all.filter((j) => langOf(j) === scene);
  return (inScene.length ? inScene : all).slice(0, n);
}

/**
 * Make anchors usable for a target scene. Playlist data never links the Global and
 * Hindi/Marathi halves, so a crossing uses the same artist's songs, else shared moods.
 */
function planAnchors(anchors, scene) {
  const target = sceneSpace(scene);
  if (target === -1 || anchors.some((a) => spaceOf(a.i) === target)) {
    // A Hindi/Marathi song that only exists in the Global half still deserves its own scene.
    const extra = [];
    for (const a of anchors) {
      if (langOf(a.i) > 0 && spaceOf(a.i) === 0) {
        const near = artistTracks(a.i, 1, langOf(a.i));
        near.forEach((i) => extra.push({ i, w: a.w / near.length, keep: true }));
      }
    }
    // Hindi to Marathi (or back) has thin playlist overlap: steady it with the artist's own
    // songs in that scene, or songs of the same mood.
    if (scene > 0 && !anchors.some((a) => langOf(a.i) === scene)) {
      let near = [...new Set(anchors.flatMap((a) => artistTracks(a.i, 1, scene).filter((i) => langOf(i) === scene)))];
      if (!near.length) near = moodTracks(moodProfile(anchors.map((a) => a.i)), (i) => spaceOf(i) === 1 && langOf(i) === scene, 8);
      near.forEach((i) => extra.push({ i, w: 1 / near.length, keep: true }));
    }
    return { anchors: [...anchors, ...extra], how: null };
  }
  const near = [], names = new Set();
  for (const a of anchors) {
    const hits = artistTracks(a.i, target, scene);
    if (hits.length) names.add(T(a.i)[0]);
    hits.forEach((i) => near.push({ i, w: a.w / hits.length, keep: true }));
  }
  if (near.length) return { anchors: near, how: "artist", names: [...names] };
  const profile = moodProfile(anchors.map((a) => a.i));
  const hits = moodTracks(profile, (i) => spaceOf(i) === target && langOf(i) === scene);
  return { anchors: hits.map((i) => ({ i, w: 1 / hits.length, keep: true })), how: "mood", moods: topMoods(profile) };
}

/** Recommend for the current scene, optionally blending one guest from other scenes per four songs. */
function buildList(anchors, k, head = [], headGuests = new Set()) {
  const { theta, cap, fresh, scene, blend } = STATE.settings;
  const base = {
    theta, capArtist: cap, freshNoise: fresh ? FRESH_NOISE : 0,
    rng: mulberry32(STATE.noiseSeed),
  };
  const plan = planAnchors(anchors, scene);
  const all = (h) => recommendTracks(plan.anchors, { ...base, k, head: h, allow: scene < 0 ? null : (i) => langOf(i) === scene });
  if (!blend || scene >= 0 || !anchors.length) return { items: all(head), plan };

  const home = new Set(anchors.map((a) => langOf(a.i)));
  const homeHead = head.filter((i) => !headGuests.has(i));
  const main = all(homeHead);
  const others = [0, 1, 2].filter((l) => !home.has(l) && STATE.langCount[l] > 20);
  const per = Math.ceil(Math.floor(k / 4) / Math.max(others.length, 1));
  const lists = others.map((l) =>
    recommendTracks(planAnchors(anchors, l).anchors, { ...base, k: per, capArtist: 1, allow: (i) => langOf(i) === l }));
  const guests = [];
  for (let r = 0; r < per; r++) for (const l of lists) if (l[r] !== undefined && !main.includes(l[r]) && !head.includes(l[r])) guests.push(l[r]);
  const items = [...head];
  let m = homeHead.length, g = 0;
  while (items.length < k && (m < main.length || g < guests.length)) {
    if (((items.length + 1) % 4 === 0 && g < guests.length) || m >= main.length) items.push(guests[g++]);
    else items.push(main[m++]);
  }
  return { items, plan, guests: new Set([...headGuests, ...guests]) };
}

/** Split a listening history into mixes: by scene first (vectors only compare within one), then by taste. */
function clusterSeedsIntoMixes(seedIndices) {
  const byScene = new Map();
  for (const i of seedIndices) {
    const k = spaceOf(i) ? langOf(i) : 0;
    if (!byScene.has(k)) byScene.set(k, []);
    byScene.get(k).push(i);
  }
  let parts = [...byScene.values()];
  if (parts.some((p) => p.length > 1)) parts = parts.filter((p) => p.length > 1); // a lone song is not a mix
  const groups = parts.flatMap(tasteClusters).sort((a, b) => b.length - a.length).slice(0, 6);
  const total = groups.reduce((s, g) => s + g.length, 0);
  return groups.map((items) => ({ ...describeCluster(items), items, weight: items.length / total }));
}

/** K-Means++ with cosine silhouette model selection. All items must share one embedding space. */
function tasteClusters(seedIndices) {
  const n = seedIndices.length;
  if (n < 5) return [seedIndices];

  const D = STATE.meta.emb_dim;
  const vecs = seedIndices.map((i) => Float32Array.from(vecOf(i).v));
  const dot = (a, b) => { let s = 0; for (let d = 0; d < D; d++) s += a[d] * b[d]; return s; };
  const maxK = Math.min(5, Math.floor(n / 2));
  let bestK = 1, bestSil = 0.08, bestAssign = new Array(n).fill(0);

  for (let K = 2; K <= maxK; K++) {
    const cents = [vecs[0].slice()]; // deterministic farthest-first start
    while (cents.length < K) {
      let far = 0, farDist = -1;
      for (let i = 0; i < n; i++) {
        let m = 2;
        for (const c of cents) m = Math.min(m, 1 - dot(vecs[i], c));
        if (m > farDist) { farDist = m; far = i; }
      }
      cents.push(vecs[far].slice());
    }
    const assign = new Array(n).fill(0);
    for (let iter = 0; iter < 15; iter++) {
      let changed = false;
      for (let i = 0; i < n; i++) {
        let bc = 0, bs = -2;
        for (let c = 0; c < K; c++) { const s = dot(vecs[i], cents[c]); if (s > bs) { bs = s; bc = c; } }
        if (assign[i] !== bc) { assign[i] = bc; changed = true; }
      }
      if (!changed) break;
      for (let c = 0; c < K; c++) {
        const sum = new Float32Array(D);
        let cnt = 0;
        for (let i = 0; i < n; i++) if (assign[i] === c) { for (let d = 0; d < D; d++) sum[d] += vecs[i][d]; cnt++; }
        if (cnt) { const nm = Math.sqrt(dot(sum, sum)) || 1; for (let d = 0; d < D; d++) cents[c][d] = sum[d] / nm; }
      }
    }
    const sizes = new Array(K).fill(0);
    assign.forEach((c) => sizes[c]++);
    if (sizes.some((s) => s < 2)) continue;

    let silSum = 0;
    for (let i = 0; i < n; i++) {
      const ci = assign[i], sums = new Array(K).fill(0);
      for (let j = 0; j < n; j++) if (i !== j) sums[assign[j]] += 1 - dot(vecs[i], vecs[j]);
      const a = sums[ci] / Math.max(sizes[ci] - 1, 1);
      let b = 2;
      for (let c = 0; c < K; c++) if (c !== ci) b = Math.min(b, sums[c] / sizes[c]);
      silSum += (b - a) / Math.max(a, b, 1e-6);
    }
    if (silSum / n > bestSil) { bestSil = silSum / n; bestK = K; bestAssign = assign; }
  }

  const groups = Array.from({ length: bestK }, () => []);
  bestAssign.forEach((c, i) => groups[c].push(seedIndices[i]));
  return groups.filter((g) => g.length);
}

function describeCluster(items) {
  const langs = [0, 0, 0];
  items.forEach((i) => langs[langOf(i)]++);
  const lead = langs.indexOf(Math.max(...langs));
  const scene = lead > 0 && langs[lead] / items.length >= 0.6 ? sceneName(lead) : "";
  const profile = moodProfile(items);
  profile.delete("Bollywood");
  const moods = topMoods(new Map([...profile].filter(([, w]) => w >= 0.2)), scene ? 1 : 2);
  const artists = [...new Set(items.map((i) => T(i)[0]))];
  let name = moods.map((m, n) => (n || scene ? (/^[A-Z][a-z]/.test(m) && !/Latin|French|Sufi/.test(m) ? m[0].toLowerCase() + m.slice(1) : m) : m)).join(" and ");
  if (scene) name = name ? `${scene} ${name}` : `${scene} favourites`;
  return { name: name || `Around ${artists[0]}`, artists: artists.slice(0, 4) };
}

/* ------------------------------------------------------------------ 5. Matching */

/** Fast bounded Damerau-Levenshtein distance (returns > maxD immediately when exceeded). */
function editDistLeq(a, b, maxD) {
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > maxD) return maxD + 1;
  if (a === b) return 0;
  const prev2 = new Int16Array(lb + 1);
  let prev = new Int16Array(lb + 1), cur = new Int16Array(lb + 1);
  for (let j = 0; j <= lb; j++) prev[j] = j;
  for (let i = 1; i <= la; i++) {
    cur[0] = i;
    let rowMin = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= lb; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && ca === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === b.charCodeAt(j - 1)) {
        v = Math.min(v, prev2[j - 2] + 1);
      }
      cur[j] = v;
      if (v < rowMin) rowMin = v;
    }
    if (rowMin > maxD) return maxD + 1;
    prev2.set(prev);
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[lb];
}

function fuzzyScan(tokens) {
  const clean = tokens.filter((t) => t.length >= 3);
  if (!clean.length) return [];
  STATE.wordLists ||= STATE.searchKeys.map((k) => k.trim().split(" ").filter((w) => w.length >= 2));
  const out = [];
  for (let i = 0; i < STATE.N; i++) {
    const words = STATE.wordLists[i];
    let totalErr = 0, matched = 0;
    for (const tok of clean) {
      const maxD = tok.length >= 7 ? 2 : 1;
      let best = maxD + 1;
      for (const w of words) {
        if (w.indexOf(tok) >= 0) { best = 0; break; }
        if (Math.abs(w.length - tok.length) > maxD) continue;
        const d = editDistLeq(tok, w, Math.min(maxD, best - 1));
        if (d < best) { best = d; if (best === 0) break; }
      }
      if (best <= maxD) { matched++; totalErr += best; }
      else break;
    }
    if (matched === clean.length) {
      out.push([i, T(i)[4] * (spaceOf(i) ? 8 : 1) - 800 - totalErr * 250]);
    }
  }
  return out;
}

function searchCatalog(query, { limit = 8, scene = -1, quick = false } = {}) {
  const nq = normStr(query);
  if (!nq) return { hits: [], others: [] };
  const toks = nq.split(" ");
  const scan = (keys, tokens, bonusFn) => {
    const hits = [];
    for (let i = 0; i < STATE.N; i++) {
      const key = keys[i];
      let starts = 0, all = true;
      for (const t of tokens) {
        const at = key.indexOf(t);
        if (at < 0) { all = false; break; }
        if (key.includes(` ${t}`)) starts++;
      }
      if (all) hits.push([i, T(i)[4] * (spaceOf(i) ? 8 : 1) + (starts === tokens.length ? 400 : 0) + bonusFn(i)]);
    }
    return hits;
  };
  let hits = scan(STATE.searchKeys, toks, (i) => {
    const t = STATE.titleKeys[i];
    return t === nq ? 600 : t.startsWith(nq) || STATE.searchKeys[i].startsWith(` ${nq}`) ? 300 : 0;
  });
  if (quick && hits.length < 3) return null; // sound and typo passes wait for a pause in typing
  if (hits.length < 3 && nq.length > 2) { // nothing by spelling: try by sound
    STATE.soundKeys ||= STATE.searchKeys.map(soundKey);
    const seen = new Set(hits.map((h) => h[0]));
    hits = hits.concat(scan(STATE.soundKeys, soundKey(nq).split(" "), () => -500).filter((h) => !seen.has(h[0])));
  }
  if (hits.length < 3 && nq.length >= 3) { // still sparse: try Damerau-Levenshtein typo match
    const seen = new Set(hits.map((h) => h[0]));
    hits = hits.concat(fuzzyScan(toks).filter((h) => !seen.has(h[0])));
  }
  const ids = hits.sort((a, b) => b[1] - a[1]).map((h) => h[0]);
  const inScene = scene < 0 ? ids : ids.filter((i) => langOf(i) === scene);
  return {
    hits: inScene.slice(0, limit),
    others: scene < 0 || inScene.length >= 3 ? [] : ids.filter((i) => langOf(i) !== scene).slice(0, 4),
  };
}

function titleVariants(title) {
  const out = new Set();
  const add = (s) => { const n = normStr(s); if (n) out.add(n); };
  add(title);
  const head = String(title).split(/[|｜]/)[0];
  add(head);
  const parts = head.split(/\s[-–—]\s|:\s/);
  if (parts.length > 1) { add(parts[0]); add(parts[1]); }
  return [...out];
}

const LABEL_CHANNEL = /\b(music|records|official|entertainment|films?|movies|series|company|rajshri|saregama|zee|yrf|tips|channel|songs|lyrics|audio|video)\b/i;

/** Resolve an outside play (history entry, share link) to a catalog index, or null. */
function matchSong({ artist = "", title = "", vid = "" }) {
  if (vid && STATE.byVid.has(vid)) return STATE.byVid.get(vid);
  if (!title) return null;
  const ak = artistKey(artist), hay = ` ${fold(artist)} ${fold(title)} `;
  let best = null, bestS = 0;
  for (const v of titleVariants(title)) {
    const cands = STATE.byTitle.get(v) || [];
    for (const i of cands) {
      const toks = normStr(T(i)[0]).split(" ").filter((t) => t.length > 2);
      let s = 0;
      if (ak && artistKey(T(i)[0]) === ak) s = 3;
      else if (toks.length) s = (2 * toks.filter((t) => hay.includes(` ${t} `)).length) / toks.length;
      // Hindi/Marathi uploads often sit on a label's channel, where only the title can match.
      if (!s && spaceOf(i) === 1 && cands.length === 1 && v.length >= 8 && v.includes(" ")
        && (!artist || LABEL_CHANNEL.test(artist) || LABEL_CHANNEL.test(T(i)[0]))) s = 0.3;
      if (s > bestS) { bestS = s; best = i; }
    }
  }
  return best;
}

const LINK = /(?:[?&]v=|youtu\.be\/|\/(?:shorts|live|embed)\/)([\w-]{11})/;
/** Pasted text -> one entry per song, even when several links arrive on one line. */
const songLines = (text) => text.split(/\n+/).flatMap((l) => {
  const links = l.match(/https?:\/\/\S+/g) || [];
  return links.length > 1 ? links : [l];
}).map((s) => s.trim()).filter(Boolean);

/** What a YouTube link is called, for songs the catalog does not have. */
async function linkInfo(vid) {
  const u = encodeURIComponent(`https://www.youtube.com/watch?v=${vid}`);
  const d = await fetchJson(`https://www.youtube.com/oembed?url=${u}&format=json`);
  return { artist: (d.author_name || "").replace(/ - Topic$/, ""), title: d.title || "" };
}

/** One pasted line: "Artist - Title", a share sentence, a YouTube link, or loose words. */
async function matchLine(line) {
  const link = line.match(LINK);
  if (link) {
    if (STATE.byVid.has(link[1])) return STATE.byVid.get(link[1]);
    try { const i = matchSong(await linkInfo(link[1])); if (i !== null) return i; } catch { /* private or offline: try the words around the link */ }
  }
  const text = line.replace(/https?:\/\/\S+/g, "").replace(/^\s*(?:\d{1,3}[.)]|[-*•])\s+/, "").trim();
  if (!text) return null;
  const said = text.match(/["“](.+?)["”]\s+by\s+(.+)$/i) || text.match(/^(.+?)\s+by\s+(.+)$/i);
  if (said) {
    const hit = matchSong({ title: said[1], artist: said[2] }) ?? searchCatalog(`${said[2]} ${said[1]}`, { limit: 1 }).hits[0];
    if (hit !== undefined) return hit;
  }
  const parts = text.split(/\s[-–—]\s|\t/);
  if (parts.length > 1) {
    const [a, b] = [parts[0], parts.slice(1).join(" - ")];
    const hit = matchSong({ artist: a, title: b }) ?? matchSong({ artist: b, title: a });
    if (hit !== null) return hit;
  }
  return searchCatalog(text, { limit: 1 }).hits[0] ?? null;
}

const GENRE_MOODS = [
  [/hip-?hop|rap/i, ["Hip-hop"]], [/r&b|soul/i, ["Soul and R&B"]], [/alternative|indie/i, ["Indie", "Rock"]],
  [/singer/i, ["Acoustic"]], [/dance/i, ["Party", "Electronic"]], [/electronic|house|techno/i, ["Electronic"]],
  [/metal/i, ["Metal", "Rock"]], [/rock/i, ["Rock"]], [/k-?pop|korean/i, ["K-pop"]], [/latin|urbano|música/i, ["Latin"]],
  [/country/i, ["Country"]], [/jazz/i, ["Jazz"]], [/blues/i, ["Blues"]], [/reggae/i, ["Reggae"]], [/afro/i, ["Afrobeats"]],
  [/classical/i, ["Classical"]], [/devotional|spiritual/i, ["Devotional"]], [/ghazal/i, ["Ghazal"]], [/sufi/i, ["Sufi"]],
  [/bollywood|soundtrack|filmi/i, ["Bollywood"]], [/folk/i, ["Folk"]], [/french|fran/i, ["French"]], [/pop/i, ["Pop"]],
];

/** Turn an iTunes result into a seed: artist mean if we know the artist, else genre neighbours. */
function coldStartSeed(hit) {
  const base = { t: "cold", artist: hit.artistName, title: hit.trackName, art: hit.artworkUrl100 || "" };
  const names = [hit.artistName, ...hit.artistName.split(/\s*(?:,|&|\bfeat\.?|\bft\.?|\bx\b|\band\b)\s*/i)];
  for (const n of names) {
    const own = n && STATE.byArtist.get(artistKey(n));
    if (own?.length) {
      const anchors = own.slice(0, 8);
      return { ...base, anchors, how: "artist", label: `${plural(own.length, "song")} by ${T(own[0])[0]}` };
    }
  }
  const genre = hit.primaryGenreName || "";
  const moods = new Map((GENRE_MOODS.find(([re]) => re.test(genre))?.[1] || ["Pop"]).map((m) => [m, 1]));
  let lang = /marathi/i.test(genre) ? 2 : /bollywood|hindi|indian|ghazal|devotional|sufi/i.test(genre) ? 1 : 0;
  if (!lang && STATE.settings.scene > 0) lang = STATE.settings.scene;
  if (!STATE.langCount[lang]) lang = 0;
  const anchors = moodTracks(moods, (i) => langOf(i) === lang, 12);
  return { ...base, anchors, how: "genre", label: `popular ${genre || "pop"} songs` };
}

/* ------------------------------------------------------------------ 6. Playback */

const PREVIEWS = new Map();  // i -> {url, art}
const pending = new Map();   // i -> Promise
const audio = $("audio");
const P = { i: -1, listId: "", status: "idle", token: 0, misses: 0, live: false, liked: new Set() };

function itunes(term, country, limit) {
  return fetchJson(`https://itunes.apple.com/search?term=${encodeURIComponent(term)}&country=${country}&media=music&entity=song&limit=${limit}`)
    .then((d) => d.results || []);
}

function findPreview(i) {
  if (PREVIEWS.has(i)) return Promise.resolve(PREVIEWS.get(i));
  if (pending.has(i)) return pending.get(i);
  const [artist, title] = T(i);
  const cleanTitle = STATE.titleKeys[i], cleanArtist = normStr(artist), regional = langOf(i) > 0;
  const want = cleanTitle.split(" "), who = cleanArtist.split(" ").filter((t) => t.length > 2);
  const rate = (r) => {
    if (!r.previewUrl) return 0;
    const rt = normStr(r.trackName).split(" "), ra = ` ${fold(r.artistName)} `;
    const overlap = want.filter((t) => rt.includes(t)).length / Math.max(want.length, Math.min(rt.length, want.length + 2));
    const same = artistKey(r.artistName) === artistKey(artist) ? 1 : who.length ? who.filter((t) => ra.includes(` ${t} `)).length / who.length : 0;
    if (overlap < 0.6) return 0;
    if (!same && !(regional && overlap > 0.9)) return 0; // wrong singer is worse than no preview
    return overlap + same;
  };
  const job = (async () => {
    const tries = regional
      ? [[`${cleanArtist} ${cleanTitle}`, "in"], [cleanTitle, "in"]]
      : [[`${cleanArtist} ${cleanTitle}`, "us"], [`${artist} ${title}`, "fr"]];
    let info = { url: null, art: "" };
    for (const [term, country] of tries) {
      const best = (await itunes(term, country, 6)).map((r) => [rate(r), r]).sort((a, b) => b[0] - a[0])[0];
      if (best && best[0] > 0) { info = { url: best[1].previewUrl, art: best[1].artworkUrl100 || "" }; break; }
    }
    PREVIEWS.set(i, info);
    return info;
  })().finally(() => pending.delete(i));
  pending.set(i, job);
  return job;
}

/** iOS only lets an <audio> play after an async fetch if it already played inside a tap. */
const SILENCE = (() => {
  const n = 800, b = new Uint8Array(44 + n).fill(128), v = new DataView(b.buffer);
  const str = (o, s) => [...s].forEach((c, k) => { b[o + k] = c.charCodeAt(0); });
  str(0, "RIFF"); v.setUint32(4, 36 + n, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 8000, true); v.setUint32(28, 8000, true);
  v.setUint16(32, 1, true); v.setUint16(34, 8, true); str(36, "data"); v.setUint32(40, n, true);
  return URL.createObjectURL(new Blob([b], { type: "audio/wav" }));
})();
let unlocked = false;
function unlockAudio() {
  if (unlocked) return;
  audio.src = SILENCE;
  audio.play().then(() => { unlocked = true; }).catch(() => {});
}

async function playTrack(i, listId, { auto = false } = {}) {
  const token = ++P.token;
  P.live = false;
  audio.pause();
  if (!auto) { P.misses = 0; unlockAudio(); }
  Object.assign(P, { i, listId, status: "loading" });
  setProgress(0);
  renderPlayer();
  tintFor(i);
  let info;
  try { info = await findPreview(i); }
  catch {
    if (token !== P.token) return;
    P.status = "error"; renderPlayer();
    // iTunes refuses bursts, so wait longer each time before moving on.
    if (auto && ++P.misses < 5) { await sleep(3000 * P.misses); if (token === P.token) nextTrack(true); }
    return;
  }
  if (token !== P.token) return;
  refreshArt(i);
  if (!info.url) {
    P.status = "none";
    renderPlayer();
    // Keep a hands-free queue moving past songs without a preview.
    if (auto && ++P.misses < 5) { await sleep(1600); if (token === P.token) nextTrack(true); }
    return;
  }
  P.misses = 0;
  audio.src = info.url;
  P.live = true;
  P.status = "paused";
  renderPlayer();
  tintFor(i);
  audio.play().catch(() => { if (token === P.token) { P.status = "paused"; renderPlayer(); } });
}

function togglePlay() {
  if (P.i < 0) return;
  if (P.status === "error") playTrack(P.i, P.listId);
  else if (P.live) { if (audio.paused) audio.play().catch(() => {}); else audio.pause(); }
}

function peekNext() {
  const items = LISTS.get(P.listId)?.items || [];
  return items[items.indexOf(P.i) + 1];
}
function nextTrack(auto = false) {
  const n = peekNext();
  if (n !== undefined) playTrack(n, P.listId, { auto });
  else { audio.pause(); P.status = "paused"; renderPlayer(); toast("That was the last song in this list"); }
}

/** Like every music app: back restarts the song first, then goes to the one before. */
function prevTrack() {
  const items = LISTS.get(P.listId)?.items || [], at = items.indexOf(P.i);
  if (P.live && (audio.currentTime > 3 || at <= 0)) { audio.currentTime = 0; audio.play().catch(() => {}); }
  else if (at > 0) playTrack(items[at - 1], P.listId);
}

function feedback(evt, reward) {
  if (P.i < 0) return;
  const by = LISTS.get(P.listId)?.policy || STATE.policy;
  bandit.update(by.arm, reward, by.prop, by.by, { artist: T(P.i)[0], title: T(P.i)[1], evt });
  renderBandit();
}

function setLike(on) {
  const key = songKey(P.i);
  const likes = STATE.history.likes.filter(([k]) => k !== key);
  if (on) likes.push([key, 3]);
  STATE.history.likes = likes;
  saveHistory();
  if (on && !P.liked.has(key)) { P.liked.add(key); feedback("like", 1.0); } // one reward per song per visit
  const i = P.i, r = steerQueue({ i, w: on ? 1 : 0 });
  if (on && r?.swapped) steerToast(r, i, 1); else toast(on ? "Liked. Your mixes will use it." : "Like removed");
  renderPlayer();
}
const isLiked = (i) => STATE.history.likes.some(([k]) => k === songKey(i));

audio.addEventListener("play", () => {
  if (!P.live) return;
  P.status = "playing"; renderPlayer();
  const n = peekNext();
  if (n !== undefined) findPreview(n).catch(() => {}); // so skip feels instant
});
audio.addEventListener("pause", () => { if (P.live && !audio.ended) { P.status = "paused"; renderPlayer(); } });
audio.addEventListener("timeupdate", () => { if (P.live && audio.duration) setProgress(audio.currentTime / audio.duration); });
audio.addEventListener("error", () => { if (P.live) { P.live = false; P.status = "error"; PREVIEWS.delete(P.i); renderPlayer(); } });
audio.addEventListener("ended", () => {
  if (!P.live) return;
  if (document.visibilityState === "visible") feedback("complete", 0.6); // a pocketed phone is not a vote
  nextTrack(true);
});

function setProgress(f) {
  $("pBar").style.transform = `scaleX(${f.toFixed(4)})`;
  if (P.status === "playing" && audio.duration) {
    $("pState").textContent = `Preview ${Math.floor(audio.currentTime)} of ${Math.round(audio.duration)} s`;
  }
}

function renderPlayer() {
  if (P.i < 0) return;
  const [artist, title] = T(P.i);
  $("player").hidden = false;
  document.documentElement.classList.add("has-player");
  $("pTitle").textContent = title;
  $("pArtist").textContent = artist;
  if ($("pArt").dataset.i !== String(P.i) || PREVIEWS.get(P.i)?.art) {
    $("pArt").dataset.i = P.i;
    $("pArt").innerHTML = artHtml(P.i, true);
  }
  const on = P.status === "playing";
  $("pToggle").innerHTML = icon(on ? "pause" : "play");
  $("pToggle").setAttribute("aria-label", on ? "Pause" : "Play");
  $("pToggle").disabled = P.status === "none" || P.status === "loading";
  $("pToggle").style.opacity = P.status === "none" ? 0.35 : 1;
  $("pState").textContent = {
    loading: "Finding preview", none: "No preview for this one", error: "Preview failed, tap play to retry", paused: "Preview paused",
  }[P.status] || "Preview playing";
  const liked = isLiked(P.i);
  $("pLike").setAttribute("aria-pressed", liked);
  $("pLike").setAttribute("aria-label", liked ? "Remove like" : "Like");
  $("pYtm").href = ytmUrl(P.i);
  document.querySelectorAll(".tr").forEach((r) => r.classList.toggle("now", Number(r.dataset.i) === P.i && r.dataset.list === P.listId));
  document.querySelectorAll(".dial-stations i").forEach((s) => s.classList.toggle("on", Number(s.dataset.i) === P.i));

  if ("mediaSession" in navigator) navigator.mediaSession.playbackState = on ? "playing" : "paused";
  if ("mediaSession" in navigator && window.MediaMetadata) {
    const art = PREVIEWS.get(P.i)?.art;
    navigator.mediaSession.metadata = new MediaMetadata({
      title, artist, album: "NextTrack preview",
      artwork: art ? [{ src: art.replace("100x100", "512x512"), sizes: "512x512", type: "image/jpeg" }] : [],
    });
  }
}

/** Room glow: average colour of the cover when it can be read, else the song's own hue. */
async function tintFor(i) {
  const set = (c) => { if (P.i === i) document.documentElement.style.setProperty("--glow", c); };
  const src = PREVIEWS.get(i)?.art;
  if (!src) return set(`hsl(${hueOf(vecOf(i))} 45% 27%)`);
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = src.replace("100x100", "60x60");
    await img.decode();
    const c = Object.assign(document.createElement("canvas"), { width: 12, height: 12 }).getContext("2d");
    c.drawImage(img, 0, 0, 12, 12);
    const px = c.getImageData(0, 0, 12, 12).data;
    let r = 0, g = 0, b = 0, w = 1e-6;
    for (let p = 0; p < px.length; p += 4) {
      const sat = Math.max(px[p], px[p + 1], px[p + 2]) - Math.min(px[p], px[p + 1], px[p + 2]) + 8;
      r += px[p] * sat; g += px[p + 1] * sat; b += px[p + 2] * sat; w += sat;
    }
    const f = 105 / Math.max(r / w, g / w, b / w, 60);
    set(`rgb(${[r, g, b].map((x) => Math.round((x / w) * f)).join(" ")})`);
  } catch { /* keep the hue set at tap time */ }
}

/* ------------------------------------------------------------------ 7. Rendering */

/* Songs without a cover get a groove print drawn from their own embedding,
   so songs that sound alike look alike. */
function vecOf(i) {
  const D = STATE.meta.emb_dim, inv = 1 / STATE.embNorms[i];
  return { v: Array.from(STATE.emb.subarray(i * D, i * D + D), (x) => x * inv), sp: spaceOf(i) };
}
function meanVec(items) {
  const sp = spaceOf(items[0]), own = items.filter((i) => spaceOf(i) === sp).map((i) => vecOf(i).v);
  const v = own[0].map((_, d) => own.reduce((s, x) => s + x[d], 0));
  const n = Math.hypot(...v) || 1;
  return { v: v.map((x) => x / n), sp };
}
const hueOf = ({ v, sp }) => Math.round((Math.atan2(v[sp + 1], v[sp]) * 180) / Math.PI + 360) % 360;
/** With a class: white rings only, for use over a gradient. */
function grooves(vec, cls = "") {
  const { v } = vec, h = hueOf(vec), e = (d) => clamp(v[d] * 3.5, -1, 1);
  const cx = (24 + e(3) * 16).toFixed(1), cy = (24 + e(4) * 16).toFixed(1);
  let rings = "";
  for (let r = 0; r < 6; r++) {
    const a = e(5 + r), m = Math.abs(a);
    rings += `<circle cx="${cx}" cy="${cy}" r="${5 + r * 7}" stroke="${cls ? "#fff" : `hsl(${h + a * 50} 55% ${Math.round(34 + m * 34)}%)`}" stroke-width="${(1.2 + m * 4.6).toFixed(1)}"/>`;
  }
  return `<svg ${cls ? `class="${cls}"` : ""} viewBox="0 0 48 48" fill="none" aria-hidden="true">${cls ? "" : `<path fill="hsl(${h} 38% 17%)" d="M0 0h48v48H0z"/>`}${rings}</svg>`;
}

const imgTag = (src, eager) => `<img alt="" src="${escapeHtml(src)}" referrerpolicy="no-referrer" decoding="async"${eager ? "" : ' loading="lazy"'} />`;
function artHtml(i, eager = false) {
  const src = PREVIEWS.get(i)?.art || (vidOf(i) ? `https://i.ytimg.com/vi/${vidOf(i)}/mqdefault.jpg` : "");
  return grooves(vecOf(i)) + (src ? imgTag(src, eager) : "");
}
/** Once a preview brings a cover, use it in every row showing that song. */
function refreshArt(i) {
  if (PREVIEWS.get(i)?.art) document.querySelectorAll(`.tr[data-i="${i}"] .art`).forEach((el) => { el.innerHTML = artHtml(i, true); });
}
// Drop covers that fail, including YouTube's grey 120px "missing" image.
document.addEventListener("error", (e) => { if (e.target.matches?.(".art img")) e.target.remove(); }, true);
document.addEventListener("load", (e) => {
  if (e.target.matches?.(".art img") && e.target.naturalWidth === 120 && e.target.src.includes("ytimg")) e.target.remove();
}, true);

const rarity = (i) => clamp((T(i)[5] / 100 - 11.5) / 4.7, 0, 1); // 11.5 to 16.2 bits
const RARE_WORD = ["Very well known", "Well known", "Less known", "Rare"];
const rareWord = (i) => { const b = T(i)[5] / 100; return RARE_WORD[b < 13 ? 0 : b < 14.2 ? 1 : b < 15.2 ? 2 : 3]; };

function rowsHtml(items, listId) {
  return `<ol class="tracks">${items.map((i, n) => {
    const [artist, title] = T(i), now = P.i === i && P.listId === listId;
    return `<li class="tr${now ? " now" : ""}" data-i="${i}" data-list="${listId}">
      <button class="tr-main" type="button" data-act="play">
        <span class="rank num">${n + 1}</span><span class="art">${artHtml(i)}</span>
        <span class="txt"><b>${escapeHtml(title)}</b><span>${escapeHtml(artist)}</span></span>
      </button>
      <button class="icon-btn" type="button" data-act="more" aria-label="More for ${escapeHtml(title)}">${icon("more")}</button>
    </li>`;
  }).join("")}</ol>`;
}

const PRESETS = {
  0: [["Radiohead", "Weird Fishes"], ["Kendrick Lamar", "Money Trees"], ["Daft Punk", "Instant Crush"], ["Miles Davis", "So What"],
    ["Tame Impala", "Let It Happen"], ["Nujabes", "Feather"], ["Bad Bunny", "Tití Me Preguntó"], ["Fred again", "Delilah"]],
  1: [["Arijit Singh", "Channa Mereya"], ["A.R. Rahman", "Kun Faya Kun"], ["Anuv Jain", "Baarishein"], ["Kishore Kumar", "Raat Kali"],
    ["Prateek Kuhad", "Kasoor"], ["Pritam", "Tum Se Hi"], ["Seedhe Maut", ""], ["Jagjit Singh", ""], ["Mohammed Rafi", ""], ["Atif Aslam", ""]],
  2: [["Ajay-Atul", "Khel Mandala"], ["", "Sairat Jhala Ji"], ["Hrishikesh Ranade", ""], ["Ajay-Atul", "Jeev Rangla"],
    ["Bela Shende", "Apsara Aali"], ["Avadhoot Gupte", "Rani Majhya Malyamandi"], ["Shreya Ghoshal", "Adhir Man Jhale"], ["Ajay-Atul", "Zingaat"], ["Sanju Rathod", "Shaky"], ["Swapnil Bandodkar", ""]],
};

/** Presets always come from the loaded catalog; gaps are filled with its most-playlisted songs. */
function presetsFor(lang, n) {
  if (!STATE.langCount[lang]) return [];
  const out = [], seen = new Set();
  const add = (i) => { if (i !== undefined && !seen.has(i)) { seen.add(i); out.push(i); } };
  for (const [a, t] of PRESETS[lang]) {
    if (out.length >= n) break;
    const nt = normStr(t);
    const byArtist = (STATE.byArtist.get(artistKey(a)) || []).filter((i) => langOf(i) === lang);
    let hit = byArtist.find((i) => !nt || STATE.titleKeys[i].startsWith(nt));
    if (hit === undefined && nt) hit = searchCatalog(`${a} ${t}`, { scene: lang, limit: 1 }).hits[0];
    add(hit ?? byArtist[0]);
  }
  if (out.length < n) {
    const artists = new Set(out.map((i) => STATE.canon[i]));
    const top = [];
    for (let i = 0; i < STATE.N; i++) if (langOf(i) === lang && (lang === 0 || spaceOf(i) === 1)) top.push(i);
    for (const i of top.sort((x, y) => T(y)[4] - T(x)[4])) {
      if (out.length >= n) break;
      if (!artists.has(STATE.canon[i])) { artists.add(STATE.canon[i]); add(i); }
    }
  }
  return out;
}

function presetList() {
  const s = STATE.settings.scene;
  if (s >= 0) return presetsFor(s, 10);
  const lists = [presetsFor(2, 4), presetsFor(1, 4), presetsFor(0, 10)];
  const out = [];
  for (let r = 0; out.length < 12 && r < 10; r++) for (const l of lists) if (l[r] !== undefined && out.length < 12) out.push(l[r]);
  return out;
}

function renderPills() {
  const html = SCENES.filter((s) => s.id < 1 || !STATE.ready || STATE.langCount[s.id]).map((s) =>
    `<button class="pill" type="button" data-act="scene" data-v="${s.id}" aria-pressed="${STATE.settings.scene === s.id}">${s.name}</button>`).join("");
  $("scenePills").innerHTML = html;
  $("tunePills").innerHTML = html;
}

const thetaWord = (t) => (t < 0.25 ? "Familiar" : t < 0.65 ? "Balanced" : "Deep cuts");
const thetaExplain = (t) => (
  t < 0.25 ? "Sticks to popular, well-known hits closely matching your song(s)."
    : t < 0.65 ? "Mixes recognizable favorites with lesser-known gems."
    : "Pushes down mainstream hits to dig up rare, underrated tracks."
);
const stationMarks = (items) => items.map((i) => `<i data-i="${i}" class="${P.i === i ? "on" : ""}" style="left:${(rarity(i) * 100).toFixed(1)}%"></i>`).join("");

function seedTitle() {
  if (STATE.mode === "weekly") return { title: "Discover Weekly", by: `New to you, from ${plural(historyItems().length, "song")} you play` };
  const s = STATE.seeds.map((x) => (x.t === "track" ? { title: T(x.i)[1], by: T(x.i)[0] } : { title: x.title, by: x.artist }));
  if (s.length === 1) return s[0];
  return { title: `${s[0].title} + ${s.length - 1} more`, by: [...new Set(s.map((x) => x.by))].join(", ") };
}

function renderRadio() {
  const going = STATE.mode === "weekly" || STATE.seeds.length > 0, active = going && !STATE.home;
  const { theta, scene } = STATE.settings;
  if (!active) {
    if (!going) LISTS.delete("radio");
    $("station").innerHTML = $("radioNote").innerHTML = "";
    $("radioBody").innerHTML = `${going ? `<button class="btn quiet resume" type="button" data-act="resume">${icon("radio")}<span>Back to ${escapeHtml(seedTitle().title)}</span></button>` : ""}<div class="start"><h1>Pick a song to start a radio</h1><div class="tiles">${presetList().map((i) => `
      <button class="tile" type="button" data-act="start" data-i="${i}"><span class="art">${artHtml(i, true)}</span>
      <span class="txt"><b>${escapeHtml(T(i)[1])}</b><span>${escapeHtml(T(i)[0])}</span></span></button>`).join("")}</div></div>`;
    return;
  }

  const { items, plan } = STATE.radio;
  const { title, by } = seedTitle();
  const showSeeds = STATE.mode === "seeds" && STATE.seeds.length > 1;
  $("station").innerHTML = `
    <div class="glass">
      <h1 class="glass-title">${escapeHtml(title)}</h1><p class="by">${escapeHtml(by)}</p>
      <a class="dial-link" href="#tune" aria-label="Tuned to ${thetaWord(theta)}, ${theta.toFixed(2)}. Open Tune.">
        <div class="dial"><div class="dial-stations">${stationMarks(items)}</div><div class="dial-needle" style="left:${theta * 100}%"></div></div>
        <div class="dial-labels"><span>Familiar</span><span>Balanced</span><span>Deep cuts</span></div>
      </a>
    </div>
    ${showSeeds ? `<div class="chips" role="group" aria-label="Songs this radio starts from">${STATE.seeds.map((s, n) => {
      const name = s.t === "track" ? T(s.i)[1] : s.title;
      return `<button class="chip seed" type="button" data-act="drop-seed" data-n="${n}" aria-label="Remove ${escapeHtml(name)}"><span><em>${escapeHtml(name)}</em>${icon("close")}</span></button>`;
    }).join("")}</div>` : ""}`;

  const notes = STATE.mode === "seeds" ? STATE.seeds.filter((s) => s.t === "cold").map((s) =>
    `<div class="note"><b>${escapeHtml(s.title)}</b> is not in the catalog yet, so this radio starts from ${escapeHtml(s.label)}.${
      s.how === "genre" ? ` ${escapeHtml(s.artist)} is new here too.` : ""}</div>`) : [];
  if (plan?.how === "artist") notes.push(`<div class="note">Matched through ${escapeHtml(plan.names.join(" and "))}'s ${sceneName(scene)} songs.</div>`);
  if (plan?.how === "mood") {
    notes.push(`<div class="note">Playlists rarely mix this with ${sceneName(scene)} songs, so these match on mood${
      plan.moods.length ? ` (${plan.moods.join(", ").toLowerCase()})` : ""} only. A ${sceneName(scene)} starting song gives a closer radio.<br>
      <button class="link" type="button" data-act="start-over">Pick a ${sceneName(scene)} song</button></div>`);
  }
  $("radioNote").innerHTML = notes.join("");

  if (!items.length) {
    $("radioBody").innerHTML = `<div class="note"><b>No matches here.</b> Try another scene, or start from a different song.<br><button class="link" type="button" data-act="start-over">Start over</button></div>`;
    return;
  }
  const artists = new Set(items.map((i) => STATE.canon[i])).size;
  const vids = items.map(vidOf).filter(Boolean);
  $("radioBody").innerHTML = `
    <div class="acts">
      ${NATIVE && vids.length > 1
        ? `<button class="btn" type="button" data-act="play-ytm-queue" data-list="radio">${icon("out")}Play in YT Music</button>
           <button class="btn quiet" type="button" data-act="play-list" data-list="radio">${icon("play")}Previews</button>`
        : `<button class="btn" type="button" data-act="play-list" data-list="radio">${icon("play")}Play previews</button>`}
      <button class="btn quiet" type="button" data-act="reshuffle">New picks</button>
      <button class="icon-btn" type="button" data-act="list-more" data-list="radio" aria-label="Copy, share or open this list">${icon("more")}</button>
    </div>
    <p class="list-meta"><span>${plural(items.length, "song")}, ${plural(artists, "artist")}</span></p>
    ${rowsHtml(items, "radio")}`;
}

function computeRadio(head = []) {
  if (!STATE.ready) return;
  if (STATE.mode === "weekly") STATE.radio = { items: buildWeekly(head), plan: null };
  else if (STATE.seeds.length) {
    const anchors = STATE.seeds.flatMap((s) => (s.t === "track"
      ? [{ i: s.i, w: 1 }]
      : s.anchors.map((i) => ({ i, w: 1 / s.anchors.length, keep: true }))));
    STATE.radio = buildList(anchors, 25, head, new Set(head.filter((i) => STATE.radio?.guests?.has(i))));
  } else STATE.radio = null;
  if (STATE.radio) LISTS.set("radio", { items: STATE.radio.items, policy: { ...STATE.policy }, title: seedTitle().title });
}
/** Re-rank only what has not played yet. Returns how many upcoming songs changed. */
function steerQueue(vote, artistToBan) {
  if (P.listId !== "radio" || !STATE.radio) return null;
  const before = STATE.radio.items, at = before.indexOf(P.i);
  if (at < 0) return null;
  const undo = { votes: STATE.steer.votes, ban: STATE.steer.ban, radio: STATE.radio };
  STATE.steer = {
    votes: vote ? [...undo.votes.filter((v) => v.i !== vote.i), vote].slice(-12) : undo.votes,
    ban: artistToBan === undefined ? undo.ban : new Set([...undo.ban, artistToBan]),
  };
  computeRadio(before.slice(0, at + 1));
  const now = STATE.radio.items, was = new Set(before);
  const added = now.filter((i) => !was.has(i));
  patchRows(before, now, at + 1);
  refreshDials();
  return { swapped: added.length, before: before.slice(at + 1), after: now.slice(at + 1), undo };
}
function refreshDials() {
  renderTuneDial();
  const marks = document.querySelector("#station .dial-stations");
  if (marks) marks.innerHTML = stationMarks(STATE.radio.items);
}
function undoSteer(u) {
  const old = STATE.radio.items;
  Object.assign(STATE, { steer: { votes: u.votes, ban: u.ban }, radio: u.radio });
  LISTS.get("radio").items = u.radio.items;
  patchRows(old, u.radio.items, 0);
  refreshDials();
}
/** Swap only the changed tail rows; kept rows slide, new rows fade in. */
function patchRows(before, now, from) {
  const ol = document.querySelector("#radioBody .tracks");
  if (!ol) return;
  const top = new Map([...ol.children].map((r) => [Number(r.dataset.i), r.getBoundingClientRect().top]));
  const box = document.createElement("div");
  box.innerHTML = rowsHtml(now, "radio");
  const fresh = [...box.querySelectorAll(".tr")], keep = new Map([...ol.children].map((r) => [Number(r.dataset.i), r]));
  ol.replaceChildren(...now.map((i, n) => {
    const row = keep.get(i) || fresh[n];
    row.querySelector(".rank").textContent = n + 1;
    return row;
  }));
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  for (const r of [...ol.children].slice(from)) {
    const y = top.get(Number(r.dataset.i));
    if (y === undefined) r.animate([{ opacity: 0, transform: "translateX(24px)" }, { opacity: 1, transform: "none" }], { duration: 320, easing: "ease-out" });
    else { const d = y - r.getBoundingClientRect().top; if (d) r.animate([{ transform: `translateY(${d}px)` }, { transform: "none" }], { duration: 320, easing: "cubic-bezier(.2,.8,.2,1)" }); }
  }
}
/** Say only what really happened to the queue. */
function steerToast(r, i, dir) {
  if (!r || !r.swapped) return;
  const who = T(i)[0], c = STATE.canon[i], count = (l) => l.filter((x) => STATE.canon[x] === c).length;
  const lost = count(r.before) > 0 && count(r.after) === 0;
  toast(dir > 0 ? `More like this · ${r.swapped} new next`
    : lost ? `Less ${who} · ${r.swapped} new next`
    : `Changing direction · ${r.swapped} new next`, () => undoSteer(r.undo));
}
function runRadio() { computeRadio(); renderRadio(); renderTuneDial(); }

function renderTuneDial() {
  const { theta, cap, fresh, blend } = STATE.settings;
  $("theta").value = theta;
  $("theta").setAttribute("aria-valuetext", `${thetaWord(theta)}, ${theta.toFixed(2)}`);
  $("thetaName").textContent = thetaWord(theta);
  $("thetaNum").textContent = `θ ${theta.toFixed(2)}`;
  if ($("thetaHelp")) $("thetaHelp").textContent = thetaExplain(theta);
  document.querySelector("#tuneDial .dial-needle").style.left = `${theta * 100}%`;
  $("capVal").textContent = cap;
  document.querySelector('[data-act="cap"][data-d="-1"]').disabled = cap <= 1;
  document.querySelector('[data-act="cap"][data-d="1"]').disabled = cap >= 5;
  $("fresh").checked = fresh;
  $("blend").checked = blend;

  const box = document.querySelector("#tuneDial .dial-stations"), items = STATE.radio?.items || [];
  if (box.children.length !== items.length) box.innerHTML = stationMarks(items);
  else items.forEach((i, n) => { // move existing marks so the shift is visible
    const m = box.children[n];
    m.dataset.i = i; m.style.left = `${(rarity(i) * 100).toFixed(1)}%`; m.classList.toggle("on", P.i === i);
  });
  if (!items.length) { $("tuneReadout").textContent = "Start a radio and each recommended track appears as a mark on this dial — popular hits on the left, rare gems on the right."; return; }
  const artists = new Set(items.map((i) => STATE.canon[i])).size;
  const nov = items.reduce((s, i) => s + T(i)[5] / 100, 0) / items.length;
  const srcLabel = STATE.mode === "weekly" ? "your <b>Discover Weekly</b>" : `your radio based on <b>${escapeHtml(seedTitle().title)}</b>`;
  $("tuneReadout").innerHTML = `Each mark is a recommended track in ${srcLabel} (left = popular hits, right = hidden gems). <b>${artists}</b> artists across <b>${items.length}</b> tracks, avg rarity <b>${nov.toFixed(1)}</b> bits.`;
}

function renderBandit() {
  const w = bandit.meanWeights();
  $("banditArms").innerHTML = ARMS.map((arm, i) => {
    const est = bandit.armFeatures(i).reduce((a, v, j) => a + v * w[j], 0);
    const half = clamp(Math.abs(est), 0, 1) * 50;
    return `<div class="arm${i === STATE.policy.arm ? " on" : ""}"><b>${arm.name}</b>
      <div class="arm-track" role="img" aria-label="Estimated reward ${est.toFixed(2)}"><i style="left:${est >= 0 ? 50 : 50 - half}%;width:${half}%"></i></div>
      <span class="num">${est >= 0 ? "+" : "−"}${Math.abs(est).toFixed(2)}</span></div>`;
  }).join("");
  $("banditStats").innerHTML = `
    <div><dt>Reactions</dt><dd>${bandit.nEvents}</dd></div>
    <div><dt>Recent skips</dt><dd>${Math.round(100 * bandit.recentSkipRate)}%</dd></div>
    <div><dt>Set by</dt><dd>${STATE.policy.by === "bandit" ? "Bandit" : "You"}</dd></div>`;
}

function renderAbout() {
  const m = STATE.meta, s1 = m.distilled_test_seed1, s5 = m.distilled_test_seed5;
  const pct = (v) => (v === undefined ? "n/a" : `${(100 * v).toFixed(0)}%`), dec = (v) => (v === undefined ? "n/a" : v.toFixed(3));
  $("aboutBody").innerHTML = `
    ${s1 && s5 ? `<table><caption>Held-out test, ${s1.n_playlists ?? "unseen"} playlists</caption>
      <thead><tr><th>Measure</th><th>1 song</th><th>5 songs</th></tr></thead><tbody>
      <tr><th>A right song in the top 10</th><td>${pct(s1["HitRate@10"])}</td><td>${pct(s5["HitRate@10"])}</td></tr>
      <tr><th>NDCG@10</th><td>${dec(s1["NDCG@10"])}</td><td>${dec(s5["NDCG@10"])}</td></tr>
      <tr><th>Recall@50</th><td>${dec(s1["Recall@50"])}</td><td>${dec(s5["Recall@50"])}</td></tr></tbody></table>
      <p>This test covers the ${STATE.nGlobal.toLocaleString()} Global songs. Hindi and Marathi were added later and have no held-out test yet.</p>` : ""}
    <table><caption>Against YouTube Music radio, same 24 songs</caption>
      <thead><tr><th>Top 30</th><th>YT Music</th><th>Here</th></tr></thead><tbody>
      <tr><th>Songs by the starting artist</th><td>22.2%</td><td>6.5%</td></tr>
      <tr><th>Most from one artist</th><td>6.7</td><td>2.0</td></tr>
      <tr><th>Same songs on a second try</th><td>96.7%</td><td>77.3%</td></tr></tbody></table>
    <p>Songs are linked by how people place them together in public playlists. Four models (EASE, RP3beta, ItemKNN and SASRec) and a Two-Tower network are distilled into 48 neighbours and one 64-number fingerprint per song. Your browser scores the full catalog, applies the discovery setting, then limits repeats by artist and album.</p>
    <p>No Spotify data or API is used. Hindi and Marathi songs come from ${plural(m.n_regional_playlists || 0, "community playlist")}.</p>
    <p>Previews and live lookups ask Apple's iTunes service for the song name. Covers may load from YouTube or Apple.</p>
    <p><a href="https://github.com/atulpatildbz/nexttrack/blob/main/docs/ste100_project_log.md" target="_blank" rel="noopener">Read the plain-English guide</a></p>`;
}

/* ---- Mixes */

const MIX_COLORS = [["#c8571b", "#5d1d2c"], ["#12766f", "#123050"], ["#8a3a86", "#331a55"], ["#5c7a1e", "#17422f"], ["#2f62b5", "#241d5c"]];
const SAMPLE_MIX = [
  "Radiohead - Weird Fishes", "Tame Impala - Let It Happen", "Beach House - Space Song", "Mazzy Star - Fade Into You",
  "Ajay-Atul - Khel Mandala", "Ajay-Atul - Jeev Rangla", "Bela Shende - Apsara Aali", "Avadhoot Gupte - Rani Majhya Malyamandi",
  "Arijit Singh - Channa Mereya", "A.R. Rahman - Kun Faya Kun", "Anuv Jain - Baarishein", "Pritam - Tum Se Hi",
  "Kendrick Lamar - Money Trees", "MF DOOM - Rapp Snitch Knishes", "Nujabes - Feather",
  "Miles Davis - So What", "Dave Brubeck - Take Five", "Sade - Smooth Operator",
];

function buildMixes(indices, source, weights = new Map()) {
  for (const id of [...LISTS.keys()]) if (id.startsWith("mix")) LISTS.delete(id);
  STATE.mixes = {
    source, indices, weights, stale: false,
    cards: clusterSeedsIntoMixes(indices).map((c, n) => {
      const anchors = planAnchors(c.items.map((i) => ({ i, w: weights.get(i) || 1 })), -1).anchors;
      const boost = source === "history" ? fatigueBoost() : null;
      const items = recommendTracks(anchors, {
        k: 15, theta: STATE.settings.theta, capArtist: STATE.settings.cap,
        freshNoise: 0.1, rng: mulberry32(hashStr(today()) + n), boost, // same mix all day, new one tomorrow
      });
      if (source === "history" && items.length) recordExposure(items);
      LISTS.set(`mix${n}`, { items, policy: { ...STATE.policy }, title: c.name });
      return { ...c, id: `mix${n}` };
    }).filter((c) => LISTS.get(c.id).items.length),
  };
  STATE.openMix = -1;
}

function renderMixes() {
  if (!STATE.ready) return;
  const hist = historyItems();
  if (!STATE.mixes && hist.length >= 4) buildMixes(hist.map((h) => h.i), "history", new Map(hist.map((h) => [h.i, h.w])));
  if (STATE.mixes?.stale) buildMixes(STATE.mixes.indices, STATE.mixes.source, STATE.mixes.weights);
  if (!STATE.mixes) {
    $("mixesBody").innerHTML = `
      <div class="field-row" style="margin-top:20px"><a class="btn" href="#sync">Bring your listening</a>
      <button class="btn quiet" type="button" data-act="sample-mix">Try a sample</button></div>
      <p class="hint" style="margin-top:14px">${hist.length
        ? `You have ${plural(hist.length, "song")} so far. Mixes need at least 4.`
        : "Mixes need at least 4 songs. Likes you give here count too."}</p>`;
    return;
  }
  const { cards, source } = STATE.mixes;
  $("mixesBody").innerHTML = `
    <p class="list-meta" style="align-items:center"><span>${source === "sample" ? "Sample taste: indie, hip-hop, jazz, Hindi and Marathi" : `From ${plural(hist.length, "song")} you play. New every day.`}</span>
    <a href="#sync" style="white-space:nowrap;min-height:44px;display:flex;align-items:center">${source === "sample" ? "Use yours" : "Add songs"}</a></p>
    <div class="mixes">${cards.map((c, n) => {
      const [a, b] = MIX_COLORS[n % MIX_COLORS.length], items = LISTS.get(c.id).items, open = STATE.openMix === n;
      return `<article class="mix"${open ? " data-open" : ""} style="--a:${a};--b:${b}">
        <button class="mix-top" type="button" data-act="mix" data-n="${n}" aria-expanded="${open}">
          ${grooves(meanVec(c.items), "print")}
          <h2>${escapeHtml(c.name)}</h2><span class="who">${escapeHtml(c.artists.join(", "))}</span>
          <span class="foot"><span>${plural(items.length, "song")}</span>${icon("chev")}</span>
        </button>
        ${open ? `<div class="mix-in"><div class="acts">
          ${NATIVE && items.map(vidOf).filter(Boolean).length > 1
            ? `<button class="btn" type="button" data-act="play-ytm-queue" data-list="${c.id}">${icon("out")}Play in YT Music</button>
               <button class="btn quiet" type="button" data-act="play-list" data-list="${c.id}">${icon("play")}Previews</button>`
            : `<button class="btn" type="button" data-act="play-list" data-list="${c.id}">${icon("play")}Play previews</button>
               <button class="btn quiet" type="button" data-act="copy-list" data-list="${c.id}">${icon("copy")}Copy</button>`}
          <button class="icon-btn" type="button" data-act="list-more" data-list="${c.id}" aria-label="Share or open this mix">${icon("more")}</button>
        </div>${rowsHtml(items, c.id)}</div>` : ""}
      </article>`;
    }).join("")}</div>`;
}

/* ---- Sheets, toast */

function openSheet(html) {
  $("sheetBody").innerHTML = html;
  if (!$("sheet").open) $("sheet").showModal();
}
const closeSheet = () => { if ($("sheet").open) $("sheet").close(); };
const item = (act, ic, label, data = "") => `<button class="sheet-item" type="button" data-act="${act}" ${data}>${icon(ic)}${label}</button>`;

function trackSheet(i, listId) {
  const d = `data-i="${i}" data-list="${listId}"`;
  const isSeed = STATE.seeds.some((s) => s.i === i);
  openSheet(`
    <div class="sheet-head"><span class="art">${artHtml(i, true)}</span><span class="txt"><b id="sheetTitle">${escapeHtml(T(i)[1])}</b><span>${escapeHtml(T(i)[0])} · ${rareWord(i)}</span></span></div>
    <a class="sheet-item" href="${escapeHtml(ytmUrl(i))}" target="_blank" rel="noopener">${icon("out")}${vidOf(i) ? "Open in YouTube Music" : "Find in YouTube Music"}</a>
    ${item("start", "radio", "Start radio from this", d)}
    ${STATE.mode === "seeds" && STATE.seeds.length && !isSeed ? item("add-seed", "plus", "Add to current radio", d) : ""}
    ${item("artist", "search", "More from this artist", d)}
    ${item("copy-song", "copy", "Copy song name", d)}`);
}

function listSheet(listId) {
  const l = LISTS.get(listId);
  if (!l) return;
  const vids = l.items.map(vidOf).filter(Boolean).slice(0, 50), d = `data-list="${listId}"`;
  const playAllBtn = vids.length > 1
    ? (NATIVE
        ? item("play-ytm-queue", "out", `Play ${vids.length === l.items.length ? "all" : vids.length} in YouTube Music`, d)
        : `<a class="sheet-item" href="https://www.youtube.com/watch_videos?video_ids=${vids.join(",")}" target="_blank" rel="noopener">${icon("out")}Play ${vids.length === l.items.length ? "all" : vids.length} on YouTube</a>`)
    : "";
  openSheet(`
    <div class="sheet-head"><span class="txt"><b id="sheetTitle">${escapeHtml(l.title)}</b><span>${plural(l.items.length, "song")}</span></span></div>
    ${playAllBtn}
    ${item("copy-list", "copy", "Copy as text", d)}
    ${(navigator.share || NATIVE) ? item("share-list", "share", "Share", d) : ""}
    ${listId === "radio" ? item("start-over", "close", "Clear this radio") : ""}`);
}

let toastTimer;
function toast(msg, undo, label = "Undo") {
  $("toast").textContent = msg;
  $("toast").classList.toggle("act", !!undo);
  if (undo) {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: label });
    b.onclick = () => { undo(); $("toast").classList.remove("on"); };
    $("toast").append(b);
  }
  $("toast").classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("on"), undo ? 5000 : 2200);
}

async function copyText(text, ok) {
  if (NATIVE && NATIVE.copyText) { try { NATIVE.copyText(text); toast(ok); return; } catch {} }
  try { await navigator.clipboard.writeText(text); toast(ok); return; } catch { /* fall through */ }
  const ta = Object.assign(document.createElement("textarea"), { value: text, readOnly: true });
  ta.style.cssText = "position:fixed;top:0;left:0;opacity:0";
  ($("sheet").open ? $("sheet") : document.body).append(ta);
  ta.select();
  let done = false;
  try { done = document.execCommand("copy"); } catch { /* unsupported */ }
  ta.remove();
  toast(done ? ok : "Your browser blocked copying");
}
const listText = (id) => (LISTS.get(id)?.items || []).map((i, n) => `${n + 1}. ${songText(i)}`).join("\n");

/* ---- Search dropdown */

const Q = { live: 0 };
function resRow(i) {
  const [artist, title] = T(i), add = STATE.mode === "seeds" && STATE.seeds.length && !STATE.seeds.some((s) => s.i === i);
  return `<div class="res"><button class="res-main" type="button" data-act="start" data-i="${i}"><span class="art">${artHtml(i)}</span>
    <span class="txt"><b>${escapeHtml(title)}</b><span>${escapeHtml(artist)}</span></span></button>
    ${add ? `<button class="icon-btn" type="button" data-act="add-seed" data-i="${i}" aria-label="Add ${escapeHtml(title)} to current radio">${icon("plus")}</button>` : ""}</div>`;
}
const liveRow = (title, sub) => `<div class="live"><button class="res-main" type="button" data-act="cold">${icon("search")}<span class="txt"><b>${title}</b><span>${sub}</span></span></button></div>`;

function renderResults(quick = false) {
  const box = $("results"), q = $("q").value.trim();
  Q.live++;
  if (!STATE.ready || !q) { box.hidden = true; return; }
  if (LINK.test(q)) {
    box.innerHTML = `<div class="res"><button class="res-main" type="button" data-act="open-link">${icon("radio")}<span class="txt"><b>Start radio from this link</b><span>${escapeHtml(q)}</span></span></button></div>`;
    box.hidden = false;
    return;
  }
  const { scene } = STATE.settings, found = searchCatalog(q, { scene, quick });
  if (!found) return; // keep the last results on screen until the full search runs
  const { hits, others } = found;
  box.innerHTML = `
    ${hits.map(resRow).join("")}
    ${!hits.length ? `<p class="sub-h">No ${scene < 0 ? "" : `${sceneName(scene)} `}match in the catalog</p>` : ""}
    ${others.length ? `<p class="sub-h">In other scenes</p>${others.map(resRow).join("")}` : ""}
    ${q.length > 1 ? liveRow("Not listed? Look it up live", "Matches new songs by artist and mood") : ""}`;
  box.scrollTop = 0;
  box.hidden = false;
}

/** Link pasted into the main search or shared from another app: start its radio. */
async function openLink(text) {
  const vid = text.match(LINK)?.[1];
  if (!vid) return;
  goTab("radio");
  $("results").innerHTML = '<p class="sub-h">Reading the link</p>';
  $("results").hidden = false;
  const token = ++Q.live, i = await matchLine(text);
  if (token !== Q.live) return;
  if (i !== null) { closeSearch(); startRadio([{ t: "track", i }]); return; }
  try {
    const d = await linkInfo(vid);
    if (token !== Q.live) return;
    $("q").value = normStr(`${d.artist} ${d.title}`);
    coldSearch();
  } catch { $("results").innerHTML = '<p class="sub-h">That link could not be read. Search by song name instead.</p>'; }
}

let coldHits = [];
async function coldSearch() {
  const q = $("q").value.trim(), box = $("results"), token = ++Q.live;
  if (!q) return;
  box.innerHTML = `<p class="sub-h">Looking on iTunes</p>`;
  try {
    const order = STATE.settings.scene === 0 ? ["us", "in"] : ["in", "us"];
    let r = await itunes(q, order[0], 3);
    if (!r.length) r = await itunes(q, order[1], 3);
    if (token !== Q.live) return;
    coldHits = r.filter((h) => h.trackName && h.artistName);
    box.innerHTML = coldHits.length
      ? `<p class="sub-h">From iTunes. Which one?</p>${coldHits.map((h, n) => `<div class="res"><button class="res-main" type="button" data-act="cold-pick" data-n="${n}">
          <span class="art">${h.artworkUrl100 ? imgTag(h.artworkUrl100, true) : ""}</span><span class="txt"><b>${escapeHtml(h.trackName)}</b><span>${escapeHtml(h.artistName)}</span></span></button></div>`).join("")}`
      : `<p class="sub-h">iTunes has no match either. Check the spelling, or add the artist name.</p>`;
  } catch {
    if (token === Q.live) box.innerHTML = `<p class="sub-h">iTunes did not answer. It limits frequent lookups, so wait a minute.</p>${liveRow("Try again", "Search iTunes for this song")}`;
  }
}

function closeSearch(clear = true) {
  if (clear) $("q").value = "";
  Q.live++;
  $("results").hidden = true;
  $("q").blur();
}

/* ------------------------------------------------------------------ 8. Import, events, boot */

const SOURCES = { ytm: "YouTube Music auto-sync", lb: "ListenBrainz", takeout: "YouTube Music history", paste: "Pasted songs", likes: "Liked here" };

function saveHistory() {
  if (!store.set(HISTORY_KEY, STATE.history)) toast("Storage is full or blocked, so this will not be remembered");
  if (STATE.mixes?.source === "history" && currentTab() !== "mixes") STATE.mixes = null;
  if (STATE.ready) renderSummary();
}

/** All sources merged: [{i, w}] by weight, w = log1p(plays). */
function historyItems() {
  const plays = new Map();
  for (const src of Object.keys(SOURCES)) {
    for (const [key, n] of STATE.history[src] || []) {
      const i = STATE.byKey.get(key);
      if (i !== undefined) plays.set(i, (plays.get(i) || 0) + n);
    }
  }
  return [...plays].map(([i, n]) => ({ i, w: Math.log1p(n) })).sort((a, b) => b.w - a.w).slice(0, 150);
}

/** Per-mood recommendations dealt out in proportion, so one mood never drowns another. */
function buildWeekly(head = []) {
  const hist = historyItems(), { theta, cap, fresh, scene } = STATE.settings;
  if (!hist.length) return [];
  const w = new Map(hist.map((h) => [h.i, h.w])), target = sceneSpace(scene);
  let clusters = clusterSeedsIntoMixes(hist.map((h) => h.i));
  if (target >= 0) {
    const near = clusters.filter((c) => c.items.some((i) => spaceOf(i) === target));
    if (near.length) clusters = near;
  }
  const rng = mulberry32(STATE.noiseSeed);
  const boost = fatigueBoost();
  const lanes = clusters.map((c) => ({
    weight: c.weight, taken: 0,
    recs: recommendTracks(planAnchors(c.items.map((i) => ({ i, w: w.get(i) })), scene).anchors, {
      k: 30, theta, capArtist: cap, freshNoise: fresh ? FRESH_NOISE : 0, rng, boost,
      exclude: w.keys(), allow: scene < 0 ? null : (i) => langOf(i) === scene,
    }),
  }));
  const out = [...head], seen = new Set(head), perArtist = new Map();
  for (const i of head) perArtist.set(STATE.canon[i], (perArtist.get(STATE.canon[i]) || 0) + 1);
  for (const i of head) { // replay what was already dealt so each mood keeps its share
    const lane = lanes.find((l) => l.recs.includes(i));
    if (lane) { lane.recs.splice(lane.recs.indexOf(i), 1); lane.taken++; }
  }
  while (out.length < 30) {
    const lane = lanes.filter((l) => l.recs.length).sort((a, b) => (a.taken + 1) / a.weight - (b.taken + 1) / b.weight)[0];
    if (!lane) break;
    const i = lane.recs.shift(), a = STATE.canon[i];
    if (seen.has(i) || (perArtist.get(a) || 0) >= cap) continue;
    seen.add(i); perArtist.set(a, (perArtist.get(a) || 0) + 1);
    lane.taken++; out.push(i);
  }
  if (!head.length && out.length) recordExposure(out);
  return out;
}

/** plays: [{artist, title, vid, n}] -> stores the matches under a source, returns counts. */
function importPlays(source, plays) {
  const matched = new Map();
  for (const p of plays) {
    const i = matchSong(p);
    if (i !== null) matched.set(i, (matched.get(i) || 0) + p.n);
  }
  STATE.history[source] = [...matched].sort((a, b) => b[1] - a[1]).slice(0, 300).map(([i, n]) => [songKey(i), n]);
  saveHistory();
  return matched.size;
}

function groupPlays(entries) {
  const g = new Map();
  for (const e of entries) {
    const k = e.vid || `${fold(e.artist)}|${fold(e.title)}`, cur = g.get(k);
    if (cur) cur.n++; else g.set(k, { ...e, n: 1 });
  }
  return [...g.values()];
}

function setStatus(id, msg, kind = "") {
  $(id).textContent = msg;
  $(id).className = `status-line ${kind}`;
}

function renderPickedChips() {
  const el = $("pickedChips");
  if (!el || !STATE.ready) return;
  const rows = (STATE.history.paste || []).map(([k]) => STATE.byKey.get(k)).filter((i) => i !== undefined);
  if (!rows.length) { el.innerHTML = ""; return; }
  el.innerHTML = rows.slice(0, 24).map((i) => {
    const [artist, title] = T(i);
    return `<button class="chip seed" type="button" data-act="drop-pick" data-i="${i}" aria-label="Remove ${escapeHtml(title)}"><span><em>${escapeHtml(title)}</em> · ${escapeHtml(artist)}${icon("close")}</span></button>`;
  }).join("") + (rows.length > 24 ? `<span class="chip"><span>+${rows.length - 24} more</span></span>` : "");
}

function renderPickResults(quick = false) {
  const box = $("pickResults"), inp = $("pickQ");
  if (!box || !inp) return;
  const q = inp.value.trim();
  if (!STATE.ready || !q) { box.hidden = true; return; }
  if (LINK.test(q)) {
    box.innerHTML = `<div class="live"><button class="res-main" type="button" data-act="pick-link">${icon("plus")}<span class="txt"><b>Add from YouTube link</b><span>${escapeHtml(q.slice(0, 48))}</span></span></button></div>`;
    box.hidden = false;
    return;
  }
  const found = searchCatalog(q, { limit: 7, quick });
  if (!found) return;
  const { hits } = found;
  const existing = new Set((STATE.history.paste || []).map(([k]) => k));
  if (!hits.length) {
    box.innerHTML = `<div class="res"><span class="txt" style="padding:12px 14px;color:var(--muted)">No match for "${escapeHtml(q)}" — try fewer words or paste a YouTube link below.</span></div>`;
    box.hidden = false;
    return;
  }
  box.innerHTML = hits.map((i) => {
    const [artist, title] = T(i), added = existing.has(songKey(i));
    return `<div class="res"><button class="res-main" type="button" data-act="pick-add" data-i="${i}"${added ? " disabled" : ""}>
      <span class="art">${artHtml(i)}</span>
      <span class="txt"><b>${escapeHtml(title)}</b><span>${escapeHtml(artist)}${added ? " · Added" : ""}</span></span>
      ${added ? "" : icon("plus")}
    </button></div>`;
  }).join("");
  box.hidden = false;
}

function addPickedTrack(i) {
  const k = songKey(i);
  const cur = new Map(STATE.history.paste || []);
  if (!cur.has(k)) {
    cur.set(k, 2);
    STATE.history.paste = [...cur.entries()];
    saveHistory();
  }
  renderPickedChips();
  renderPickResults();             // the row turns into "Added", the list stays for the next tap
  $("pickQ").focus({ preventScroll: true });
}

function renderSummary() {
  renderPickedChips();
  const n = historyItems().length;
  if (!n) { $("syncSummary").innerHTML = ""; return; }
  $("syncSummary").innerHTML = `<div class="summary"><p class="count">${plural(n, "song")} matched</p>
    ${n < 3 ? `<p class="hint">Add ${3 - n} more for Discover Weekly, ${4 - n} for Daily Mixes.</p>` : `<div class="field-row">
      <button class="btn" type="button" data-act="weekly">Generate Discover Weekly</button>
      ${n >= 4 ? `<button class="btn quiet" type="button" data-act="daily">Build Daily Mixes</button>` : ""}</div>`}
    <ul style="margin-top:16px">${Object.entries(SOURCES).filter(([s]) => STATE.history[s]?.length).map(([s, name]) =>
      `<li><span>${name}: ${plural(STATE.history[s].length, "song")}</span><button type="button" data-act="forget" data-src="${s}" aria-label="Remove ${name}">Remove</button></li>`).join("")}</ul></div>`;
}

let lbBusy = false;
async function syncListenBrainz(user, quiet = false) {
  if (!user || lbBusy || !STATE.ready) return;
  lbBusy = true;
  $("lbBtn").disabled = true;
  if (!quiet) setStatus("lbStatus", "Fetching your last 100 plays");
  try {
    const d = await fetchJson(`https://api.listenbrainz.org/1/user/${encodeURIComponent(user)}/listens?count=100`, 15000);
    const plays = groupPlays((d.payload?.listens || []).map(({ track_metadata: t = {} }) => ({
      artist: t.artist_name || "", title: t.track_name || "",
      vid: (t.additional_info?.origin_url || "").match(/[?&]v=([\w-]{11})/)?.[1] || "",
    })));
    store.set(LB_USER_KEY, user);
    if (!plays.length) { setStatus("lbStatus", `${user} has no plays yet. Play something with your scrobbler on, then sync again.`); return; }
    const hit = importPlays("lb", plays);
    setStatus("lbStatus", hit
      ? `Matched ${hit} of ${plural(plays.length, "recent song")}. Syncs again each time you open the app.`
      : `None of your ${plural(plays.length, "recent song")} are in the catalog yet.`, "good");
  } catch (e) {
    if (e.status === 404) setStatus("lbStatus", `ListenBrainz has no user called ${user}. Check the spelling.`, "bad");
    else if (!quiet) setStatus("lbStatus", "ListenBrainz did not answer. Check your connection and sync again.", "bad");
  } finally { lbBusy = false; $("lbBtn").disabled = false; }
}

async function importTakeout(file) {
  if (!STATE.ready) { setStatus("tkStatus", "The songs are still loading. Choose the file again in a moment.", "bad"); return; }
  $("tkBtnText").textContent = "Reading file";
  setStatus("tkStatus", "");
  await sleep(30); // let the label paint before a long parse
  try {
    const text = await file.text();
    if (/^\s*<(!doctype|html)/i.test(text)) {
      setStatus("tkStatus", "This is the HTML version. Export again with History set to JSON.", "bad");
      return;
    }
    let rows;
    try { rows = JSON.parse(text); } catch { rows = null; }
    if (!Array.isArray(rows)) { setStatus("tkStatus", "This is not a watch history file. Look for watch-history.json inside the zip.", "bad"); return; }
    const plays = groupPlays(rows
      .filter((r) => r && r.title && r.titleUrl && (r.header === "YouTube Music" || r.titleUrl.includes("music.youtube.com")))
      .map((r) => ({
        title: r.title.replace(/^Watched\s+/, ""),
        artist: (r.subtitles?.[0]?.name || "").replace(/\s+-\s+Topic$/, ""),
        vid: r.titleUrl.match(/[?&]v=([\w-]{11})/)?.[1] || "",
      })));
    if (!plays.length) { setStatus("tkStatus", "No YouTube Music plays in this file. Check that the export was from the account you listen with.", "bad"); return; }
    const total = plays.reduce((s, p) => s + p.n, 0), hit = importPlays("takeout", plays);
    setStatus("tkStatus", `Read ${plural(total, "play")} of ${plural(plays.length, "song")}. ${hit.toLocaleString()} are in the catalog.`, "good");
    if (hit) scrollTo({ top: 0, behavior: "smooth" });
  } catch { setStatus("tkStatus", "The file could not be read. If it is very large, try on a computer.", "bad"); }
  finally { $("tkBtnText").textContent = "Choose watch-history.json"; }
}

async function importPaste() {
  if (!STATE.ready) return;
  const lines = [...new Set(songLines($("pasteBox").value))].slice(0, 300);
  if (!lines.length) { setStatus("pasteStatus", "Paste at least one song or YouTube link first.", "bad"); return; }
  setStatus("pasteStatus", "Matching");
  const cur = new Map(STATE.history.paste || []);
  let newlyMatched = 0;
  const missed = [];
  for (const l of lines) {
    const i = await matchLine(l);
    if (i !== null) { cur.set(songKey(i), 2); newlyMatched++; }
    else missed.push(l);
  }
  STATE.history.paste = [...cur.entries()];
  saveHistory();
  renderPickedChips();
  setStatus("pasteStatus", `Matched ${newlyMatched} of ${lines.length} (${cur.size} total in your list).${missed.length ? ` Not found: ${missed.slice(0, 3).join("; ")}${missed.length > 3 ? ` and ${missed.length - 3} more` : ""}.` : ""}`, newlyMatched ? "good" : "bad");
  if (newlyMatched) scrollTo({ top: 0, behavior: "smooth" });
}

/* ---- Seeds + settings */

function saveSeeds() {
  store.set(SEEDS_KEY, {
    mode: STATE.mode,
    seeds: STATE.seeds.map((s) => (s.t === "track" ? { t: "track", key: songKey(s.i) } : { ...s, anchors: s.anchors.map(songKey) })),
  });
}
function restoreSeeds() {
  const saved = store.get(SEEDS_KEY);
  if (!saved) return;
  const at = (k) => STATE.byKey.get(k);
  STATE.seeds = (saved.seeds || []).flatMap((s) => {
    if (s.t === "track") return at(s.key) === undefined ? [] : [{ t: "track", i: at(s.key) }];
    const anchors = (s.anchors || []).map(at).filter((i) => i !== undefined);
    return anchors.length ? [{ ...s, anchors }] : [];
  });
  STATE.mode = saved.mode === "weekly" && historyItems().length >= 3 ? "weekly" : "seeds";
}

function startRadio(seeds) {
  STATE.mode = "seeds";
  STATE.seeds = seeds;
  STATE.steer = freshSteer();
  STATE.home = false;
  STATE.noiseSeed = (Math.random() * 1e9) | 0;
  saveSeeds();
  runRadio();
  goTab("radio");
  scrollTo({ top: 0 });
}

let retuneTimer;
function setTheta(v, policy) {
  STATE.settings.theta = clamp(Math.round(v * 100) / 100, 0, 1);
  STATE.policy = policy || { arm: nearestArm(v), prop: 1, by: "manual" };
  settingsChanged();
}
function settingsChanged() {
  saveSettings();
  if (STATE.mixes) STATE.mixes.stale = true;
  renderTuneDial();
  renderBandit();
  clearTimeout(retuneTimer);
  retuneTimer = setTimeout(runRadio, 90);
}

/* ---- Tabs (hash based, so the phone's back gesture works) */

const TABS = ["radio", "mixes", "sync", "tune"];
const scrolls = {};
let tab = "";
const currentTab = () => tab;
function goTab(name) { if (tab !== name) location.hash = name; }
function showTab() {
  const next = TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "radio";
  if (next === tab) return;
  if (tab) scrolls[tab] = scrollY;
  tab = next;
  closeSheet();
  for (const t of TABS) {
    $(`view-${t}`).hidden = t !== tab;
    const a = document.querySelector(`nav [data-tab="${t}"]`);
    if (t === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  if (tab === "mixes") renderMixes();
  if (tab === "sync" && STATE.ready) renderSummary();
  scrollTo(0, scrolls[tab] || 0);
}

/* ---- One click handler for the whole app */

const ACTIONS = {
  reload: () => { renderSkeleton(); loadModel(); },
  play: (el) => {
    const row = el.closest(".tr"), i = Number(row.dataset.i);
    if (P.i === i && P.listId === row.dataset.list && P.status !== "none") togglePlay();
    else playTrack(i, row.dataset.list);
  },
  more: (el) => { const row = el.closest(".tr"); trackSheet(Number(row.dataset.i), row.dataset.list); },
  toggle: togglePlay,
  skip: () => {
    const i = P.i, live = P.live, last = peekNext() === undefined;
    if (live && !last) {
      feedback("skip", -0.5);
      // An early skip says "wrong song". A late one mostly says "heard enough".
      const early = audio.currentTime < 10, r = steerQueue({ i, w: early ? -1 : -0.4 });
      if (early) steerToast(r, i, -1);
    }
    nextTrack();
  },
  like: () => setLike(!isLiked(P.i)),
  start: (el) => { closeSheet(); closeSearch(); startRadio([{ t: "track", i: Number(el.dataset.i) }]); },
  "add-seed": (el) => {
    closeSheet(); closeSearch();
    STATE.seeds.push({ t: "track", i: Number(el.dataset.i) });
    STATE.home = false;
    saveSeeds(); runRadio(); goTab("radio");
    toast("Added to this radio");
  },
  "drop-seed": (el) => { STATE.seeds.splice(Number(el.dataset.n), 1); saveSeeds(); runRadio(); },
  "start-over": () => { closeSheet(); STATE.seeds = []; STATE.mode = "seeds"; saveSeeds(); runRadio(); scrollTo({ top: 0 }); },
  reshuffle: () => {
    if (!STATE.settings.fresh) { toast("Turn on Fresh picks in Tune to vary the list"); return; }
    STATE.noiseSeed = (Math.random() * 1e9) | 0;
    runRadio();
    toast("New picks ready");
  },
  "play-list": (el) => { const l = LISTS.get(el.dataset.list); if (l?.items.length) playTrack(l.items[0], el.dataset.list); },
  "play-ytm-queue": (el) => {
    const l = LISTS.get(el.dataset.list);
    if (!l || !NATIVE) return;
    const vids = l.items.map(vidOf).filter(Boolean).slice(0, 50);
    if (!vids.length) { toast("No YouTube IDs in this list"); return; }
    closeSheet();
    toast(`Opening ${vids.length} songs in YouTube Music...`);
    NATIVE.playAllInYouTubeMusic(vids.join(","));
  },
  "android-autosync": () => { if (NATIVE?.openNotificationAccessSettings) NATIVE.openNotificationAccessSettings(); },
  "list-more": (el) => listSheet(el.dataset.list),
  "copy-list": async (el) => { await copyText(listText(el.dataset.list), "List copied"); closeSheet(); },
  "copy-song": async (el) => { await copyText(songText(Number(el.dataset.i)), "Song name copied"); closeSheet(); },
  "share-list": (el) => {
    const l = LISTS.get(el.dataset.list);
    if (NATIVE?.shareText) NATIVE.shareText(l.title, listText(el.dataset.list));
    else navigator.share?.({ title: l.title, text: listText(el.dataset.list) }).catch(() => {});
    closeSheet();
  },
  artist: (el) => {
    closeSheet(); goTab("radio"); scrollTo({ top: 0 });
    STATE.settings.scene = -1; settingsChanged(); renderPills();
    $("q").value = T(Number(el.dataset.i))[0];
    setTimeout(renderResults, 30);
  },
  cold: coldSearch,
  "open-link": () => openLink($("q").value),
  resume: () => { STATE.home = false; renderRadio(); },
  "cold-pick": (el) => {
    const h = coldHits[Number(el.dataset.n)];
    if (!h) return;
    const known = matchSong({ artist: h.artistName, title: h.trackName });
    closeSearch();
    startRadio([known !== null ? { t: "track", i: known } : coldStartSeed(h)]);
    if (known !== null) toast("Found it in the catalog");
  },
  scene: (el) => {
    const sc = Number(el.dataset.v);
    STATE.settings.scene = sc;
    if (sc >= 0 && STATE.settings.blend) {
      STATE.settings.blend = false;
      if ($("blend")) $("blend").checked = false;
    }
    renderPills(); saveSettings(); runRadio();
    if (!$("results").hidden) renderResults();
  },
  theta: (el) => setTheta(Number(el.dataset.v)),
  cap: (el) => { STATE.settings.cap = clamp(STATE.settings.cap + Number(el.dataset.d), 1, 5); settingsChanged(); },
  "bandit-pick": () => {
    const pick = bandit.choose();
    setTheta(ARMS[pick.arm].theta, { arm: pick.arm, prop: pick.propensity, by: "bandit" });
    toast(`Bandit picked ${ARMS[pick.arm].name}`);
  },
  "bandit-export": () => {
    const log = store.raw(BANDIT_LOG_KEY);
    if (!log) { toast("Nothing logged yet. Like or skip a preview first."); return; }
    const url = URL.createObjectURL(new Blob([log], { type: "application/x-ndjson" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: "nexttrack_bandit_propensity_log.jsonl" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  },
  "bandit-reset": (el) => {
    if (el.dataset.sure) { bandit.reset(); renderBandit(); toast("Bandit reset"); }
    else { el.dataset.sure = 1; el.textContent = "Tap again to reset"; setTimeout(() => { delete el.dataset.sure; el.textContent = "Reset"; }, 3000); return; }
    delete el.dataset.sure; el.textContent = "Reset";
  },
  mix: (el) => {
    const n = Number(el.dataset.n);
    STATE.openMix = STATE.openMix === n ? -1 : n;
    renderMixes();
    const b = document.querySelector(`[data-act="mix"][data-n="${n}"]`);
    b?.focus({ preventScroll: true });
    if (STATE.openMix === n) b?.scrollIntoView({ block: "start", behavior: "smooth" });
  },
  "sample-mix": async () => {
    const hits = (await Promise.all(SAMPLE_MIX.map(matchLine))).filter((i) => i !== null);
    buildMixes([...new Set(hits)], "sample");
    renderMixes();
  },
  weekly: () => { STATE.mode = "weekly"; STATE.home = false; STATE.steer = freshSteer(); STATE.noiseSeed = (Math.random() * 1e9) | 0; saveSeeds(); runRadio(); goTab("radio"); scrolls.radio = 0; },
  daily: () => { STATE.mixes = null; scrolls.mixes = 0; goTab("mixes"); },
  forget: (el) => {
    const src = el.dataset.src;
    STATE.history[src] = [];
    if (src === "lb") { store.del(LB_USER_KEY); $("lbUser").value = ""; }
    setStatus({ lb: "lbStatus", takeout: "tkStatus" }[src] || "pasteStatus", "");
    if (STATE.mixes?.source === "history") STATE.mixes = null;
    saveHistory();
    toast(`${SOURCES[src]} removed`);
  },
  "paste-match": importPaste,
  "pick-add": (el) => addPickedTrack(Number(el.dataset.i)),
  "pick-link": async () => {
    const lines = songLines($("pickQ").value);
    let n = 0;
    for (const l of lines) { const i = await matchLine(l); if (i !== null) { addPickedTrack(i); n++; } }
    if (n) { $("pickQ").value = ""; $("pickResults").hidden = true; }
    toast(n ? `Added ${n} of ${lines.length}` : "That song is not in the catalog yet. Paste it in Radio to start from its artist.");
  },
  "drop-pick": (el) => {
    const k = songKey(Number(el.dataset.i));
    STATE.history.paste = (STATE.history.paste || []).filter(([key]) => key !== k);
    saveHistory();
    renderPickedChips();
  },
  "paste-clip": async () => {
    try {
      const t = NATIVE?.readClipboard ? NATIVE.readClipboard() : await navigator.clipboard.readText();
      if (!t || !t.trim()) { toast("Clipboard is empty"); return; }
      const box = $("pasteBox");
      box.value = (box.value.trim() ? `${box.value.trim()}\n` : "") + t.trim();
      importPaste();
    } catch { toast("Long-press the box and choose Paste"); $("pasteBox").focus(); }
  },
};

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-act]");
  if (el && !el.disabled) { if (STATE.ready || el.dataset.act === "reload") ACTIONS[el.dataset.act]?.(el); return; }
  if (e.target === $("sheet")) closeSheet();
  if (!e.target.closest("#searchBox")) $("results").hidden = true;
  if (!e.target.closest("#pickBox")) $("pickResults").hidden = true;
});

let searchTimer, pickTimer;
$("pickQ")?.addEventListener("input", () => {
  clearTimeout(pickTimer);
  pickTimer = setTimeout(() => { renderPickResults(true); pickTimer = setTimeout(renderPickResults, 180); }, 70);
});
$("pickQ")?.addEventListener("focus", () => { $("pickBox").scrollIntoView({ block: "start", behavior: "smooth" }); if ($("pickQ").value.trim()) renderPickResults(); });
$("pickQ")?.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { $("pickResults").hidden = true; return; }
  if (e.key !== "Enter") return;
  e.preventDefault();
  clearTimeout(pickTimer);
  if (!STATE.ready) return;
  renderPickResults();
  const first = $("pickResults").querySelector("button");
  if (first?.disabled) toast("Already in your list"); else first?.click();
});
$("q").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { renderResults(true); searchTimer = setTimeout(renderResults, 180); }, 70);
});
$("q").addEventListener("focus", () => { if ($("q").value.trim()) renderResults(); });
$("q").addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeSearch(false);
  if (e.key !== "Enter") return;
  e.preventDefault();
  clearTimeout(searchTimer);
  if (!STATE.ready) return;
  renderResults();
  $("results").querySelector('[data-act="open-link"], [data-act="start"], [data-act="cold"]')?.click();
});
$("theta").addEventListener("input", (e) => setTheta(Number(e.target.value)));
$("theta").addEventListener("pointerdown", () => $("tuneDial").classList.add("dragging"));
for (const ev of ["pointerup", "pointercancel"]) addEventListener(ev, () => $("tuneDial").classList.remove("dragging"));
for (const id of ["fresh", "blend"]) $(id).addEventListener("change", (e) => {
  STATE.settings[id] = e.target.checked;
  if (id === "blend" && e.target.checked && STATE.settings.scene >= 0) {
    STATE.settings.scene = -1;
    renderPills();
  }
  settingsChanged();
});
$("lbForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const user = $("lbUser").value.trim().replace(/^.*\/user\//, "").replace(/\/.*$/, "");
  if (!user) { setStatus("lbStatus", "Enter your ListenBrainz username first.", "bad"); return; }
  $("lbUser").blur();
  if (STATE.ready) syncListenBrainz(user); else setStatus("lbStatus", "The songs are still loading. Try again in a moment.");
});
$("tkFile").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) importTakeout(f).then(() => { e.target.value = ""; });
});
addEventListener("hashchange", showTab);
// Tapping Radio (or the name) again: first back to the top, then to the start screen.
for (const el of document.querySelectorAll('.mark, nav [data-tab="radio"]')) el.addEventListener("click", () => {
  if (tab !== "radio" || !STATE.ready) return;
  if (scrollY > 40) scrollTo({ top: 0, behavior: "smooth" });
  else if (STATE.radio) { STATE.home = true; renderRadio(); }
});
if ("mediaSession" in navigator) {
  const handlers = {
    play: () => { if (P.live) audio.play().catch(() => {}); else togglePlay(); },
    pause: () => audio.pause(),
    nexttrack: () => ACTIONS.skip(),
    previoustrack: () => prevTrack(),
    seekto: (d) => { if (P.live) audio.currentTime = d.seekTime; },
  };
  for (const [a, fn] of Object.entries(handlers)) {
    try { navigator.mediaSession.setActionHandler(a, fn); } catch { /* action not supported */ }
  }
}

function renderSkeleton() {
  $("radioBody").innerHTML = `<div class="start"><h1>Pick a song to start a radio</h1><div class="tiles">${'<div class="tile ghost"><span class="art"></span></div>'.repeat(8)}</div></div>`;
}

function onReady() {
  if (STATE.settings.scene > 0 && !STATE.langCount[STATE.settings.scene]) STATE.settings.scene = -1;
  if (STATE.settings.scene >= 0) STATE.settings.blend = false; // saved before v7
  $("q").placeholder = "Song or artist";
  restoreSeeds();
  renderPills();
  runRadio();
  renderBandit();
  renderAbout();
  renderSummary();
  if (tab === "mixes") renderMixes();
  if ($("q").value.trim()) renderResults();
  const user = store.get(LB_USER_KEY);
  if (user) { $("lbUser").value = user; syncListenBrainz(user, true); }
  const p = new URLSearchParams(location.search), shared = ["url", "text", "title"].map((k) => p.get(k) || "").join(" ").trim();
  if (shared) {
    history.replaceState(null, "", location.pathname + location.hash);
    if (LINK.test(shared)) openLink(shared); else { $("q").value = shared; renderResults(); }
  }
  if (NATIVE) {
    window.nextTrackRefreshNativeSync?.();
    if (pendingNativeShare) { const s = pendingNativeShare; pendingNativeShare = ""; window.nextTrackHandleShare(s); }
    if (pendingNativeEvents) { const ev = pendingNativeEvents; pendingNativeEvents = null; window.nextTrackIngestYtmEvents(ev); }
    try { const raw = NATIVE.consumeYtmEventsJson?.(); if (raw && raw !== "[]") window.nextTrackIngestYtmEvents(raw); } catch {}
  }
}

window.nextTrackRefreshNativeSync = () => {
  const blk = $("androidSyncBlock");
  if (!blk || !NATIVE) return;
  blk.hidden = false;
  const on = !!NATIVE.isAutoSyncEnabled?.();
  $("asBtn").textContent = on ? "Manage notification access" : "Enable auto-sync";
  $("asBtn").classList.toggle("quiet", on);
  setStatus("asStatus", on ? "Active — plays and early skips in YouTube Music sync automatically." : "Off — tap above and toggle NextTrack on under Notification Access.", on ? "good" : "");
};

window.nextTrackHandleShare = (text) => {
  const s = String(text || "").trim();
  if (!s) return;
  if (!STATE.ready) { pendingNativeShare = s; return; }
  goTab("radio");
  if (LINK.test(s)) openLink(s);
  else { $("q").value = s; renderResults(); }
};

window.nextTrackBack = () => {
  if ($("sheet")?.open) { closeSheet(); return true; }
  if (!$("results").hidden) { $("results").hidden = true; return true; }
  if (!$("pickResults").hidden) { $("pickResults").hidden = true; return true; }
  if (tab !== "radio") { goTab("radio"); return true; }
  return false;
};

window.nextTrackIngestYtmEvents = (jsonStr) => {
  if (!jsonStr || jsonStr === "[]") return;
  if (!STATE.ready) { pendingNativeEvents = jsonStr; return; }
  let evs;
  try { evs = JSON.parse(jsonStr); } catch { return; }
  if (!Array.isArray(evs) || !evs.length) return;
  const cur = new Map(STATE.history.ytm || []);
  let playsAdded = 0, skipsLogged = 0;
  for (const e of evs) {
    const i = matchSong({ artist: e.artist || "", title: e.title || "" });
    if (i === null) continue;
    const by = STATE.policy;
    if (e.kind === "play") {
      const k = songKey(i);
      cur.set(k, (cur.get(k) || 0) + 1);
      bandit.update(by.arm, 1.0, by.prop, "ytm-sync", { artist: T(i)[0], title: T(i)[1], evt: "ytm_play" });
      playsAdded++;
    } else if (e.kind === "skip") {
      bandit.update(by.arm, -0.8, by.prop, "ytm-sync", { artist: T(i)[0], title: T(i)[1], evt: "ytm_skip" });
      skipsLogged++;
    }
  }
  if (playsAdded) {
    STATE.history.ytm = [...cur].sort((a, b) => b[1] - a[1]).slice(0, 400);
    saveHistory();
  }
  if (playsAdded || skipsLogged) {
    renderBandit();
    const parts = [];
    if (playsAdded) parts.push(`${plural(playsAdded, "play")}`);
    if (skipsLogged) parts.push(`${plural(skipsLogged, "skip")}`);
    toast(`Synced ${parts.join(" & ")} from YouTube Music`);
  }
};

renderSkeleton();
renderPills();
renderTuneDial();
renderBandit();
showTab();
loadModel();

if (!NATIVE && "serviceWorker" in navigator) addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => {}));

let touched = false;
addEventListener("pointerdown", () => { touched = true; }, { once: true, capture: true });
navigator.serviceWorker?.addEventListener("message", (e) => {
  if (e.data !== "updated") return;
  if (!touched && performance.now() < 5000) location.reload();
  else toast("NextTrack was updated", () => location.reload(), "Reload");
});
