/**
 * VibeEngine Browser Runtime (100% Static, Zero Backend, Zero Spotify)
 * Runs the distilled Neon High + Claude 5.6 High 30,000-track hybrid recommender,
 * Stage 3 Discovery Knob + Artist/Album/Gap-capped MMR, K-Means++ Daily Mixes,
 * LinTS Contextual Bandit (localStorage), and live 30s iTunes CORS audio previews.
 */

const STATE = {
  ready: false,
  meta: null,
  catalog: [],      // [artist, title, album, artist_idx, train_count, nov_x100, tags]
  searchKeys: [],   // lowercase normalized search strings
  nbrIdx: null,     // Uint16Array (N * K)
  nbrW: null,       // Uint8Array (N * K)
  emb: null,        // Int8Array (N * D)
  embNorms: null,   // Float32Array (N)
  logPop: null,     // Float32Array (N)
  seeds: [],        // selected track indices
  queue: [],        // current radio track indices
  playingIdx: -1,
  playStartMs: 0,
  lastArm: 1,
  lastProp: 0.33,
  previewCache: new Map(),
};

const PRESETS = [
  ["Radiohead", "Weird Fishes"],
  ["Kendrick Lamar", "Money Trees"],
  ["Daft Punk", "Instant Crush"],
  ["Miles Davis", "So What"],
  ["Fred again..", "Delilah"],
  ["Tame Impala", "Let It Happen"],
  ["Nujabes", "Feather"],
  ["Bad Bunny", "Tití Me Preguntó"],
];

const SAMPLE_MIX = [
  "Radiohead - Weird Fishes",
  "Tame Impala - Let It Happen",
  "Beach House - Space Song",
  "Mazzy Star - Fade Into You",
  "Kendrick Lamar - Money Trees",
  "MF DOOM - Rapp Snitch Knishes",
  "Frank Ocean - Nights",
  "Nujabes - Feather",
  "Miles Davis - So What",
  "Sade - Smooth Operator",
  "Dave Brubeck - Take Five",
  "Erykah Badu - Didn't Cha Know",
];

// --- Utility ---
function normStr(s) {
  return String(s || "")
    .toLowerCase()
    .replace(/\s*[\(\[].*?[\)\]]/g, "")
    .replace(/\b(feat\.?|ft\.?|featuring)\b.*$/g, "")
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);
}

// --- LinTS Contextual Bandit (exact Stage 3 port, d=6, g=0.995) ---
const BANDIT_KEY = "vibeengine_lints_v1";
const BANDIT_LOG_KEY = "vibeengine_lints_log_v1";
const ARMS = [
  { id: 0, name: "Familiar", theta: 0.10, desc: "Comfort zone & close hits" },
  { id: 1, name: "Balanced", theta: 0.45, desc: "Spotify Discover Weekly vibe" },
  { id: 2, name: "Deep Cuts", theta: 0.85, desc: "High-novelty exploration" },
];

class LinTSBrowser {
  constructor(d = 6, sigma2 = 0.25, prior = 1.0, g = 0.995) {
    this.d = d;
    this.s2 = sigma2;
    this.prior = prior;
    this.g = g;
    this.recentSkipRate = 0.0;
    this.nEvents = 0;
    this.load();
  }

  reset() {
    const d = this.d;
    this.A = Array.from({ length: d }, (_, i) =>
      Array.from({ length: d }, (_, j) => (i === j ? 1 / this.prior : 0))
    );
    this.b = new Array(d).fill(0);
    this.recentSkipRate = 0.0;
    this.nEvents = 0;
    localStorage.removeItem(BANDIT_KEY);
    localStorage.removeItem(BANDIT_LOG_KEY);
    this.save();
  }

  load() {
    try {
      const raw = localStorage.getItem(BANDIT_KEY);
      if (raw) {
        const s = JSON.parse(raw);
        if (s.A && s.b && s.b.length === this.d) {
          this.A = s.A;
          this.b = s.b;
          this.recentSkipRate = s.recentSkipRate || 0;
          this.nEvents = s.nEvents || 0;
          return;
        }
      }
    } catch {}
    this.reset();
  }

  save() {
    localStorage.setItem(BANDIT_KEY, JSON.stringify({
      A: this.A, b: this.b, recentSkipRate: this.recentSkipRate, nEvents: this.nEvents
    }));
  }

  armFeatures(armIdx) {
    const th = ARMS[armIdx].theta;
    const sk = this.recentSkipRate;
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

  randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  meanWeights() {
    const L = this.cholesky(this.A);
    return this.solveUpperT(L, this.solveLower(L, this.b));
  }

  sampleWeights(L) {
    const mu = this.solveUpperT(L, this.solveLower(L, this.b));
    const z = Array.from({ length: this.d }, () => this.randn());
    const eps = this.solveUpperT(L, z);
    return mu.map((m, i) => m + eps[i]);
  }

  choose(mc = 150) {
    const L = this.cholesky(this.A);
    const Phis = ARMS.map((_, i) => this.armFeatures(i));
    const score = (w) => Phis.map(p => p.reduce((acc, v, j) => acc + v * w[j], 0));
    const argmax = (arr) => arr.reduce((best, v, i) => (v > arr[best] ? i : best), 0);

    const chosen = argmax(score(this.sampleWeights(L)));
    const wins = new Array(ARMS.length).fill(0);
    for (let t = 0; t < mc; t++) wins[argmax(score(this.sampleWeights(L)))]++;
    const prop = (wins[chosen] + 1) / (mc + ARMS.length);
    return { arm: chosen, propensity: prop, winProbs: wins.map(w => w / mc) };
  }

  update(armIdx, reward, propensity, trackMeta) {
    const phi = this.armFeatures(armIdx);
    const d = this.d;
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        const a0 = i === j ? 1 / this.prior : 0;
        this.A[i][j] = this.g * this.A[i][j] + (1 - this.g) * a0 + (phi[i] * phi[j]) / this.s2;
      }
      this.b[i] = this.g * this.b[i] + (phi[i] * reward) / this.s2;
    }
    this.nEvents++;
    this.recentSkipRate = 0.8 * this.recentSkipRate + (reward < 0 ? 0.2 : 0.0);
    this.save();

    // Append propensity log for SNIPS offline policy evaluation
    const rec = {
      ts: new Date().toISOString(),
      arm: armIdx,
      theta: ARMS[armIdx].theta,
      propensity: Number(propensity.toFixed(4)),
      reward,
      skip_rate: Number(this.recentSkipRate.toFixed(3)),
      track: trackMeta,
    };
    const prev = localStorage.getItem(BANDIT_LOG_KEY) || "";
    localStorage.setItem(BANDIT_LOG_KEY, prev + JSON.stringify(rec) + "\n");
  }
}

const bandit = new LinTSBrowser();

// --- Model Loading ---
async function loadModel() {
  const fill = document.getElementById("loaderFill");
  const txt = document.getElementById("loaderText");
  const pill = document.getElementById("loadStatus");

  try {
    txt.textContent = "1/4 Loading model metadata & 30,000-track catalog...";
    fill.style.width = "20%";
    const [metaRes, catRes] = await Promise.all([
      fetch("data/meta.json"),
      fetch("data/catalog.json"),
    ]);
    STATE.meta = await metaRes.json();
    STATE.catalog = await catRes.json();

    txt.textContent = "2/4 Loading distilled Neon + Claude hybrid neighbor graph...";
    fill.style.width = "55%";
    const [idxRes, wRes, embRes] = await Promise.all([
      fetch("data/neighbors_idx.bin"),
      fetch("data/neighbors_w.bin"),
      fetch("data/emb_int8.bin"),
    ]);
    STATE.nbrIdx = new Uint16Array(await idxRes.arrayBuffer());
    STATE.nbrW = new Uint8Array(await wRes.arrayBuffer());
    STATE.emb = new Int8Array(await embRes.arrayBuffer());

    txt.textContent = "3/4 Indexing 30,000 tracks & precomputing embedding norms...";
    fill.style.width = "85%";
    const N = STATE.meta.n_items;
    const D = STATE.meta.emb_dim;
    STATE.searchKeys = new Array(N);
    STATE.logPop = new Float32Array(N);
    STATE.embNorms = new Float32Array(N);

    for (let i = 0; i < N; i++) {
      const tr = STATE.catalog[i];
      STATE.searchKeys[i] = normStr(tr[0] + " " + tr[1]);
      STATE.logPop[i] = Math.log1p(tr[4]);
      let s = 0;
      const off = i * D;
      for (let d = 0; d < D; d++) {
        const v = STATE.emb[off + d];
        s += v * v;
      }
      STATE.embNorms[i] = Math.sqrt(Math.max(s, 1e-6));
    }

    STATE.ready = true;
    fill.style.width = "100%";
    document.getElementById("loaderCard").classList.add("hidden");
    pill.textContent = `Ready • ${N.toLocaleString()} tracks (0% Spotify)`;
    pill.classList.add("ready");

    if (STATE.meta.distilled_test_seed5) {
      document.getElementById("distillBench").textContent =
        `Distilled browser model verified on 922 untouched test playlists: Seed-1 NDCG@10 = ${STATE.meta.distilled_test_seed1.NDCG_10 || STATE.meta.distilled_test_seed1["NDCG@10"]}, Seed-5 NDCG@10 = ${STATE.meta.distilled_test_seed5["NDCG@10"]}`;
    }

    renderPresets();
    renderBanditPanel();

    // Auto-seed Radiohead - Weird Fishes on first load so user sees instant results!
    const initIdx = resolveQuery("Radiohead - Weird Fishes");
    if (initIdx !== null) {
      addSeed(initIdx);
      runRadio();
    }
  } catch (err) {
    txt.textContent = "Failed to load model data: " + err.message;
    pill.textContent = "Load error";
  }
}

// --- Core Browser Inference Engine ---
function embCosine(i, j) {
  const D = STATE.meta.emb_dim;
  const oi = i * D, oj = j * D;
  let dot = 0;
  for (let d = 0; d < D; d++) dot += STATE.emb[oi + d] * STATE.emb[oj + d];
  return dot / (STATE.embNorms[i] * STATE.embNorms[j]);
}

function recommendTracks(seedIndices, opts = {}) {
  const {
    k = 25,
    theta = 0.45,
    capArtist = 2,
    capAlbum = 1,
    gap = 4,
    capSeedArtist = 2,
    lam = 0.78,
    freshNoise = 0.15,
    gammaMax = 0.9,
  } = opts;

  const N = STATE.meta.n_items;
  const K_NBR = STATE.meta.top_k_neighbors;
  const D = STATE.meta.emb_dim;
  const seedSet = new Set(seedIndices);
  const seedArtists = new Set(seedIndices.map(s => STATE.catalog[s][3]));

  // 1. Accumulate distilled Neon+Claude hybrid neighbor scores
  const scores = new Float32Array(N);
  const touched = new Uint8Array(N);
  for (const s of seedIndices) {
    const off = s * K_NBR;
    for (let j = 0; j < K_NBR; j++) {
      const nb = STATE.nbrIdx[off + j];
      if (!seedSet.has(nb)) {
        scores[nb] += STATE.nbrW[off + j] / 255.0;
        touched[nb] = 1;
      }
    }
  }

  // 2. Add dense Two-Tower 64-d semantic score across all 30k tracks (handles sparse multi-seed unions)
  const q = new Float32Array(D);
  for (const s of seedIndices) {
    const off = s * D;
    const invN = 1.0 / STATE.embNorms[s];
    for (let d = 0; d < D; d++) q[d] += STATE.emb[off + d] * invN;
  }
  let qNorm = 0;
  for (let d = 0; d < D; d++) qNorm += q[d] * q[d];
  qNorm = Math.sqrt(Math.max(qNorm, 1e-8));
  for (let d = 0; d < D; d++) q[d] /= qNorm;

  for (let i = 0; i < N; i++) {
    if (seedSet.has(i)) {
      scores[i] = -1e9;
      continue;
    }
    const off = i * D;
    let dot = 0;
    for (let d = 0; d < D; d++) dot += STATE.emb[off + d] * q[d];
    const cos = dot / STATE.embNorms[i];
    if (cos > 0) scores[i] += 0.22 * cos;
  }

  // 3. Take top-300 candidate pool for Stage 3 Discovery Knob + MMR
  const poolSize = 300;
  const topPool = [];
  // Fast threshold pass to avoid full 30k sort
  let minCut = 0.05;
  for (let i = 0; i < N; i++) {
    if (scores[i] > minCut) topPool.push(i);
  }
  if (topPool.length < poolSize) {
    topPool.length = 0;
    for (let i = 0; i < N; i++) if (!seedSet.has(i)) topPool.push(i);
  }
  topPool.sort((a, b) => scores[b] - scores[a]);
  const pool = topPool.slice(0, poolSize);

  // 4. Discovery Knob: z(score) - (gammaMax * theta) * z(log_pop) + freshness noise
  const pScores = pool.map(i => scores[i]);
  const pLogs = pool.map(i => STATE.logPop[i]);
  const zNorm = (arr) => {
    const mu = arr.reduce((a, b) => a + b, 0) / arr.length;
    const sd = Math.sqrt(arr.reduce((a, b) => a + (b - mu) ** 2, 0) / arr.length) || 1;
    return arr.map(v => (v - mu) / sd);
  };
  const zS = zNorm(pScores);
  const zP = zNorm(pLogs);
  const gamma = gammaMax * theta;

  const adj = zS.map((v, idx) => {
    let val = v - gamma * zP[idx];
    if (freshNoise > 0) {
      // Box-Muller Gaussian exploration
      let u = 0, w = 0;
      while (u === 0) u = Math.random();
      while (w === 0) w = Math.random();
      val += freshNoise * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
    }
    return val;
  });

  // Min-max normalize adj to [0, 1] for MMR tradeoff
  const aMin = Math.min(...adj), aMax = Math.max(...adj);
  const sNorm = adj.map(v => (v - aMin) / (aMax - aMin + 1e-8));

  // 5. Artist/Album/Gap-Capped MMR (exact port of slate_and_bandit.py)
  const chosen = [];
  const chosenLocal = [];
  const maxRed = new Float32Array(pool.length);
  const live = new Uint8Array(pool.length).fill(1);
  const artCnt = new Map();
  const albCnt = new Map();

  while (chosen.length < k) {
    const recentArts = new Set(chosen.slice(-gap).map(idx => STATE.catalog[idx][3]));
    let bestLocal = -1, bestVal = -1e9;
    let fallbackLocal = -1, fallbackVal = -1e9;

    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const val = lam * sNorm[j] - (1 - lam) * maxRed[j];
      const art = STATE.catalog[pool[j]][3];
      if (!recentArts.has(art)) {
        if (val > bestVal) { bestVal = val; bestLocal = j; }
      }
      if (val > fallbackVal) { fallbackVal = val; fallbackLocal = j; }
    }

    const pick = bestLocal !== -1 ? bestLocal : fallbackLocal;
    if (pick === -1) break;

    const item = pool[pick];
    chosen.push(item);
    chosenLocal.push(pick);
    live[pick] = 0;

    const art = STATE.catalog[item][3];
    const albKey = art + "|" + (STATE.catalog[item][2] || "").toLowerCase();
    const na = (artCnt.get(art) || 0) + 1;
    const nb = (albCnt.get(albKey) || 0) + 1;
    artCnt.set(art, na);
    albCnt.set(albKey, nb);

    const artLimit = seedArtists.has(art) ? Math.min(capArtist, capSeedArtist) : capArtist;
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const cand = pool[j];
      const cArt = STATE.catalog[cand][3];
      const cAlb = cArt + "|" + (STATE.catalog[cand][2] || "").toLowerCase();
      if (na >= artLimit && cArt === art) live[j] = 0;
      else if (nb >= capAlbum && cAlb === albKey) live[j] = 0;
      else {
        const sim = embCosine(cand, item);
        if (sim > maxRed[j]) maxRed[j] = sim;
      }
    }
  }
  return chosen;
}

// --- Browser Taste-Cluster Decomposition (K-Means++ + Silhouette) ---
function clusterSeedsIntoMixes(seedIndices) {
  const n = seedIndices.length;
  if (n < 5) return [{ name: "All Seeds Mix", items: seedIndices, weight: 1.0 }];

  const D = STATE.meta.emb_dim;
  const vecs = seedIndices.map(idx => {
    const off = idx * D, inv = 1.0 / STATE.embNorms[idx];
    const v = new Float32Array(D);
    for (let d = 0; d < D; d++) v[d] = STATE.emb[off + d] * inv;
    return v;
  });

  const dot = (a, b) => { let s = 0; for (let d = 0; d < D; d++) s += a[d] * b[d]; return s; };
  const maxK = Math.min(5, Math.floor(n / 2));

  let bestK = 1, bestSil = 0.08, bestAssign = new Array(n).fill(0);

  for (let K = 2; K <= maxK; K++) {
    // Deterministic farthest-first K-Means++ initialization
    const cents = [vecs[0].slice()];
    while (cents.length < K) {
      let farIdx = 0, farDist = -1;
      for (let i = 0; i < n; i++) {
        let minD = 2.0;
        for (const c of cents) minD = Math.min(minD, 1.0 - dot(vecs[i], c));
        if (minD > farDist) { farDist = minD; farIdx = i; }
      }
      cents.push(vecs[farIdx].slice());
    }

    let assign = new Array(n).fill(0);
    for (let iter = 0; iter < 15; iter++) {
      let changed = false;
      for (let i = 0; i < n; i++) {
        let bestC = 0, bestSim = -2;
        for (let c = 0; c < K; c++) {
          const s = dot(vecs[i], cents[c]);
          if (s > bestSim) { bestSim = s; bestC = c; }
        }
        if (assign[i] !== bestC) { assign[i] = bestC; changed = true; }
      }
      if (!changed) break;
      for (let c = 0; c < K; c++) {
        const sum = new Float32Array(D);
        let cnt = 0;
        for (let i = 0; i < n; i++) {
          if (assign[i] === c) {
            for (let d = 0; d < D; d++) sum[d] += vecs[i][d];
            cnt++;
          }
        }
        if (cnt > 0) {
          let nm = Math.sqrt(dot(sum, sum)) || 1;
          for (let d = 0; d < D; d++) cents[c][d] = sum[d] / nm;
        }
      }
    }

    // Cosine silhouette score
    let silSum = 0;
    const sizes = new Array(K).fill(0);
    assign.forEach(c => sizes[c]++);
    if (sizes.some(sz => sz < 2)) continue;

    for (let i = 0; i < n; i++) {
      const ci = assign[i];
      let a = 0, aCnt = 0;
      const bSums = new Array(K).fill(0);
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const dist = 1.0 - dot(vecs[i], vecs[j]);
        if (assign[j] === ci) { a += dist; aCnt++; }
        else bSums[assign[j]] += dist;
      }
      a /= Math.max(aCnt, 1);
      let b = 2.0;
      for (let c = 0; c < K; c++) if (c !== ci) b = Math.min(b, bSums[c] / sizes[c]);
      silSum += (b - a) / Math.max(a, b, 1e-6);
    }
    const sil = silSum / n;
    if (sil > bestSil) { bestSil = sil; bestK = K; bestAssign = assign.slice(); }
  }

  const groups = Array.from({ length: bestK }, () => []);
  bestAssign.forEach((c, i) => groups[c].push(seedIndices[i]));

  return groups
    .filter(g => g.length > 0)
    .sort((a, b) => b.length - a.length)
    .map((items, idx) => {
      // Name cluster from most frequent cultural tags across its tracks
      const tagFreq = new Map();
      for (const it of items) {
        const tags = (STATE.catalog[it][6] || "").split(" ").filter(Boolean);
        for (const t of tags) tagFreq.set(t, (tagFreq.get(t) || 0) + 1);
      }
      const topTags = [...tagFreq.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 2)
        .map(([t]) => t[0].toUpperCase() + t.slice(1));
      const label = topTags.length ? `${topTags.join(" & ")} Mix` : `Daily Mix ${idx + 1}`;
      return { name: label, items, weight: items.length / n };
    });
}

// --- Search & Resolution ---
function searchCatalog(query, limit = 12) {
  const nq = normStr(query);
  if (!nq) return [];
  const toks = nq.split(" ").filter(Boolean);
  const hits = [];
  const N = STATE.catalog.length;
  for (let i = 0; i < N; i++) {
    const key = STATE.searchKeys[i];
    let ok = true;
    for (const t of toks) {
      if (!key.includes(t)) { ok = false; break; }
    }
    if (ok) {
      // Rank exact prefix & higher playlist count first
      const bonus = key.startsWith(nq) ? 500 : 0;
      hits.push([i, STATE.catalog[i][4] + bonus]);
    }
  }
  hits.sort((a, b) => b[1] - a[1]);
  return hits.slice(0, limit).map(x => x[0]);
}

function resolveQuery(line) {
  const clean = line.replace(/\s[-—]\s/, " ");
  const res = searchCatalog(clean, 1);
  return res.length ? res[0] : null;
}

// --- Live 30s iTunes Preview + YTM Playback ---
async function playPreview(trackIdx) {
  const tr = STATE.catalog[trackIdx];
  const [artist, title] = tr;
  const card = document.getElementById("nowPlayingCard");
  const audio = document.getElementById("audioPlayer");
  card.classList.remove("hidden");

  document.getElementById("npTitle").textContent = title;
  document.getElementById("npArtist").textContent = `${artist} • ${(tr[5] / 100).toFixed(2)} bits novelty`;
  const ytmUrl = `https://music.youtube.com/search?q=${encodeURIComponent(artist + " " + title)}`;
  document.getElementById("npYtm").href = ytmUrl;

  STATE.playingIdx = trackIdx;
  STATE.playStartMs = Date.now();
  highlightPlaying();

  if (STATE.previewCache.has(trackIdx)) {
    const cached = STATE.previewCache.get(trackIdx);
    document.getElementById("npArt").src = cached.art || "";
    if (cached.url) {
      audio.src = cached.url;
      audio.play().catch(() => {});
    }
    return;
  }

  try {
    const q = encodeURIComponent(`${artist} ${title}`);
    const r = await fetch(`https://itunes.apple.com/search?term=${q}&country=us&entity=song&limit=2`);
    const d = await r.json();
    const hit = (d.results || []).find(x => x.previewUrl);
    const info = { url: hit ? hit.previewUrl : null, art: hit ? hit.artworkUrl100 : "" };
    STATE.previewCache.set(trackIdx, info);
    document.getElementById("npArt").src = info.art || "";
    if (info.url) {
      audio.src = info.url;
      audio.play().catch(() => {});
    } else {
      audio.removeAttribute("src");
      audio.load();
    }
  } catch {
    audio.removeAttribute("src");
  }
}

function highlightPlaying() {
  document.querySelectorAll(".track-row").forEach(row => {
    row.classList.toggle("playing", Number(row.dataset.idx) === STATE.playingIdx);
  });
}

window.vibeFeedback = function (evt, reward) {
  if (STATE.playingIdx < 0) return;
  const tr = STATE.catalog[STATE.playingIdx];
  bandit.update(STATE.lastArm, reward, STATE.lastProp, { artist: tr[0], title: tr[1], evt });
  renderBanditPanel();
  if (evt === "skip" && STATE.queue.length) {
    const pos = STATE.queue.indexOf(STATE.playingIdx);
    if (pos >= 0 && pos + 1 < STATE.queue.length) playPreview(STATE.queue[pos + 1]);
  }
};

// --- UI Rendering ---
function addSeed(idx) {
  if (STATE.seeds.includes(idx)) return;
  STATE.seeds.push(idx);
  renderSeedChips();
}

function removeSeed(idx) {
  STATE.seeds = STATE.seeds.filter(x => x !== idx);
  renderSeedChips();
}

function renderSeedChips() {
  const el = document.getElementById("seedChips");
  el.innerHTML = STATE.seeds.map(i => {
    const tr = STATE.catalog[i];
    return `<span class="chip seed" data-rm="${i}">${escapeHtml(tr[0])} — ${escapeHtml(tr[1])} <span class="x">×</span></span>`;
  }).join("");
  el.querySelectorAll("[data-rm]").forEach(n => {
    n.onclick = () => removeSeed(Number(n.dataset.rm));
  });
}

function renderPresets() {
  const el = document.getElementById("presetChips");
  el.innerHTML = PRESETS.map(([a, t], i) =>
    `<span class="chip" data-preset="${i}">${escapeHtml(a)} — ${escapeHtml(t)}</span>`
  ).join("");
  el.querySelectorAll("[data-preset]").forEach(n => {
    n.onclick = () => {
      const [a, t] = PRESETS[Number(n.dataset.preset)];
      const idx = resolveQuery(`${a} ${t}`);
      if (idx !== null) {
        STATE.seeds = [idx];
        renderSeedChips();
        runRadio();
      }
    };
  });
}

function renderTrackRow(idx, rank) {
  const tr = STATE.catalog[idx];
  const nov = (tr[5] / 100).toFixed(2);
  const ytmUrl = `https://music.youtube.com/search?q=${encodeURIComponent(tr[0] + " " + tr[1])}`;
  const deepCls = Number(nov) >= 14.5 ? "badge deep" : "badge";
  return `
    <div class="track-row" data-idx="${idx}">
      <div class="tr-num">${rank}</div>
      <div class="tr-main">
        <div class="tr-title">${escapeHtml(tr[1])}</div>
        <div class="tr-sub">${escapeHtml(tr[0])} ${tr[2] ? "• " + escapeHtml(tr[2]) : ""}</div>
      </div>
      <div class="tr-actions">
        <span class="${deepCls} hide-sm">${nov} bits</span>
        <button class="btn sm sec" data-play="${idx}">▶ 30s</button>
        <a class="btn sm sec" href="${ytmUrl}" target="_blank" rel="noopener">YTM ↗</a>
        <button class="btn sm sec hide-sm" data-addseed="${idx}" title="Add as seed">+ Seed</button>
      </div>
    </div>`;
}

function bindTrackActions(container) {
  container.querySelectorAll("[data-play]").forEach(b => {
    b.onclick = () => playPreview(Number(b.dataset.play));
  });
  container.querySelectorAll("[data-addseed]").forEach(b => {
    b.onclick = () => {
      addSeed(Number(b.dataset.addseed));
      runRadio();
    };
  });
}

function runRadio() {
  if (!STATE.ready || !STATE.seeds.length) return;
  const t0 = performance.now();
  const theta = Number(document.getElementById("thetaSlider").value);
  const capArtist = Number(document.getElementById("capSlider").value);
  const freshNoise = Number(document.getElementById("freshSlider").value);

  const recs = recommendTracks(STATE.seeds, { k: 25, theta, capArtist, freshNoise });
  const ms = (performance.now() - t0).toFixed(1);
  STATE.queue = recs;

  const uniqArts = new Set(recs.map(i => STATE.catalog[i][3])).size;
  const meanNov = recs.reduce((s, i) => s + STATE.catalog[i][5] / 100, 0) / Math.max(recs.length, 1);

  document.getElementById("radioOutCard").classList.remove("hidden");
  document.getElementById("radioStats").innerHTML = `
    <span><strong>${recs.length}</strong> tracks in <strong>${ms} ms</strong></span>
    <span>Unique artists: <strong>${uniqArts}/${recs.length}</strong> (${Math.round(100 * uniqArts / recs.length)}%)</span>
    <span>Avg novelty: <strong>${meanNov.toFixed(2)} bits</strong></span>
    <span>Discovery θ: <strong>${theta.toFixed(2)}</strong></span>
  `;

  const list = document.getElementById("radioList");
  list.innerHTML = recs.map((idx, i) => renderTrackRow(idx, i + 1)).join("");
  bindTrackActions(list);
  highlightPlaying();
}

function renderBanditPanel() {
  const el = document.getElementById("banditArms");
  const w = bandit.meanWeights();
  el.innerHTML = ARMS.map((arm, i) => {
    const phi = bandit.armFeatures(i);
    const est = phi.reduce((acc, v, j) => acc + v * w[j], 0);
    const cls = i === STATE.lastArm ? "arm-box chosen" : "arm-box";
    return `
      <div class="${cls}">
        <div class="arm-title">${arm.name} (θ = ${arm.theta})</div>
        <div class="arm-val">${arm.desc}</div>
        <div class="arm-val" style="margin-top:6px;color:var(--text)">Est. reward: <strong>${est >= 0 ? "+" : ""}${est.toFixed(3)}</strong></div>
      </div>`;
  }).join("");
  document.getElementById("banditLogSummary").textContent =
    `Events logged: ${bandit.nEvents} | Recent skip rate: ${(100 * bandit.recentSkipRate).toFixed(0)}% | Last arm propensity: ${(100 * STATE.lastProp).toFixed(1)}%`;
}

// --- Event Listeners ---
document.addEventListener("DOMContentLoaded", () => {
  // Tabs
  document.querySelectorAll(".tab").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
      btn.classList.add("active");
      ["radio", "mixes", "bandit", "about"].forEach(id => {
        document.getElementById("tab-" + id).classList.toggle("hidden", btn.dataset.tab !== id);
      });
    };
  });

  // Search autocomplete
  const inp = document.getElementById("searchInput");
  const drop = document.getElementById("searchDrop");
  inp.oninput = () => {
    if (!STATE.ready) return;
    const hits = searchCatalog(inp.value, 10);
    if (!hits.length) { drop.classList.remove("open"); return; }
    drop.innerHTML = hits.map(i => {
      const tr = STATE.catalog[i];
      return `<div class="drop-item" data-pick="${i}">
        <span><strong>${escapeHtml(tr[0])}</strong> — ${escapeHtml(tr[1])}</span>
        <span class="drop-meta">${tr[4]} pl • ${(tr[5] / 100).toFixed(1)}b</span>
      </div>`;
    }).join("");
    drop.classList.add("open");
    drop.querySelectorAll("[data-pick]").forEach(n => {
      n.onclick = () => {
        addSeed(Number(n.dataset.pick));
        inp.value = "";
        drop.classList.remove("open");
        runRadio();
      };
    });
  };
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap")) drop.classList.remove("open");
  });

  // Sliders
  const thetaSl = document.getElementById("thetaSlider");
  thetaSl.oninput = () => {
    const v = Number(thetaSl.value);
    const lbl = v < 0.25 ? "Familiar" : v < 0.65 ? "Balanced" : "Deep Cuts";
    document.getElementById("thetaVal").textContent = `${v.toFixed(2)} • ${lbl}`;
  };
  document.getElementById("capSlider").oninput = (e) => {
    document.getElementById("capVal").textContent = e.target.value;
  };
  document.getElementById("freshSlider").oninput = (e) => {
    const v = Number(e.target.value);
    document.getElementById("freshVal").textContent = v === 0 ? "Off (deterministic)" : `On (${v.toFixed(2)})`;
  };

  // Radio buttons
  document.getElementById("genBtn").onclick = runRadio;
  document.getElementById("clearSeedsBtn").onclick = () => {
    STATE.seeds = [];
    renderSeedChips();
    document.getElementById("radioOutCard").classList.add("hidden");
  };
  document.getElementById("copyBtn").onclick = () => {
    if (!STATE.queue.length) return;
    const text = STATE.queue.map((i, r) => `${r + 1}. ${STATE.catalog[i][0]} — ${STATE.catalog[i][1]}`).join("\n");
    navigator.clipboard.writeText(text).then(() => {
      const b = document.getElementById("copyBtn");
      b.textContent = "Copied!";
      setTimeout(() => (b.textContent = "Copy Queue"), 1400);
    });
  };

  const triggerBandit = () => {
    const pick = bandit.choose();
    STATE.lastArm = pick.arm;
    STATE.lastProp = pick.propensity;
    thetaSl.value = ARMS[pick.arm].theta;
    thetaSl.oninput();
    renderBanditPanel();
    runRadio();
  };
  document.getElementById("banditPickBtn").onclick = triggerBandit;
  document.getElementById("banditSampleBtn").onclick = () => {
    triggerBandit();
    document.querySelector('[data-tab="radio"]').click();
  };
  document.getElementById("banditResetBtn").onclick = () => {
    bandit.reset();
    renderBanditPanel();
  };
  document.getElementById("banditExportBtn").onclick = () => {
    const log = localStorage.getItem(BANDIT_LOG_KEY) || "";
    const blob = new Blob([log], { type: "application/x-ndjson" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "vibeengine_bandit_propensity_log.jsonl";
    a.click();
  };

  // Auto-log completion when 30s preview finishes playing
  document.getElementById("audioPlayer").addEventListener("ended", () => {
    if (STATE.playingIdx >= 0) window.vibeFeedback("complete", 0.6);
  });

  // Daily Mixes
  document.getElementById("loadSampleMixBtn").onclick = () => {
    document.getElementById("mixPaste").value = SAMPLE_MIX.join("\n");
    document.getElementById("runMixBtn").click();
  };
  document.getElementById("runMixBtn").onclick = () => {
    if (!STATE.ready) return;
    const lines = document.getElementById("mixPaste").value
      .split("\n")
      .map(s => s.trim())
      .filter(Boolean);
    const matched = [];
    const seen = new Set();
    for (const ln of lines) {
      const idx = resolveQuery(ln);
      if (idx !== null && !seen.has(idx)) { seen.add(idx); matched.push(idx); }
    }
    document.getElementById("mixStatus").textContent =
      `Matched ${matched.length}/${lines.length} songs in 30k catalog.`;
    if (matched.length < 4) return;

    const clusters = clusterSeedsIntoMixes(matched);
    const grid = document.getElementById("mixGrid");
    grid.innerHTML = clusters.map((cl, ci) => {
      const recs = recommendTracks(cl.items, { k: 10, theta: 0.45, capArtist: 2, freshNoise: 0.1 });
      const seedNames = cl.items.slice(0, 4).map(i => `${STATE.catalog[i][0]} — ${STATE.catalog[i][1]}`).join(", ");
      return `
        <div class="mix-card">
          <h4>Daily Mix ${ci + 1}: ${escapeHtml(cl.name)} (${Math.round(cl.weight * 100)}%)</h4>
          <div class="mix-seeds">Seeds: ${escapeHtml(seedNames)}${cl.items.length > 4 ? "…" : ""}</div>
          <div class="track-list">${recs.map((idx, r) => renderTrackRow(idx, r + 1)).join("")}</div>
        </div>`;
    }).join("");
    bindTrackActions(grid);
  };

  loadModel();
});
