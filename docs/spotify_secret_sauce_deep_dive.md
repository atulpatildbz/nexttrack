# What makes Spotify feel better, and what NextTrack should take from it

Every number below comes from `src/algo_upgrades_experiment.py`, run on the binaries the browser loads (`web/data/`). Full results are in `results/algo_upgrades_report.json`.

## The short version

1. **Replace the Deep cuts math.** On a *Numb* radio at θ = 0.75, `In the End` is #1 today and drops out of the list with the new dial. The marks move from an average dial position of 0.20 to 0.54.
2. **Steer the queue live, mainly from songs the listener finishes or likes.** In a two-vibe test, sessions that locked onto the right vibe within three skips rose from 29% to 91%. Skips alone, summed the textbook way, made ordinary radios 35% worse.
3. **Open with three safe songs, then drift.** At Deep cuts, the share of the first three songs that belong in the hidden playlist rises from 20% to 30%.
4. **Add two-hop neighbours for relevance.** They do not find deep cuts by themselves. They pull toward hits, so they must ship with the new dial.
5. **Remember what was already shown.** Over seven daily refreshes, a listener meets 76% more distinct good songs, and each day's list is 9% less precise.

The complete radio change (items 1, 3 and 4, plus smoother ordering) compared with the app today, on 500 playlists that were not used for tuning:

| | One-song radio, θ 0.45 | One-song radio, θ 0.85 | Five-song radio, θ 0.45 | Five-song radio, θ 0.85 |
|---|---|---|---|---|
| NDCG@10 | 0.242 → **0.270** (+11%) | 0.210 → **0.232** (+10%) | 0.292 → 0.295 (n.s.) | 0.254 → 0.251 (n.s.) |
| Precision, first 3 songs | 0.265 → **0.323** (+22%) | 0.231 → **0.297** (+28%) | 0.320 → 0.326 (n.s.) | 0.276 → 0.297 (n.s.) |
| Precision, all 25 songs | 0.188 → **0.200** (+6%) | 0.173 → 0.157 (**−9%**) | 0.213 → **0.224** (+5%) | 0.184 → 0.185 (n.s.) |
| Long-tail hits per list | 2.49 → **2.57** (+3%) | 2.55 → **2.81** (+10%) | 2.45 → 2.47 (n.s.) | 2.61 → **2.77** (+6%) |
| Novelty (bits) | 14.70 → 14.68 (n.s.) | 14.90 → **15.31** | 14.59 → 14.50 (slightly lower) | 15.04 → **15.13** |
| Audio similarity to seed | 0.215 → 0.218 (n.s.) | 0.217 → 0.217 (n.s.) | 0.192 → 0.199 (n.s.) | 0.192 → 0.194 (n.s.) |
| Song-to-song smoothness | 0.149 → **0.191** (+28%) | 0.150 → **0.178** (+19%) | 0.145 → **0.192** (+33%) | 0.145 → **0.185** (+28%) |

"n.s." means the 95% interval includes zero. The one real cost is the −9% at Deep cuts on one-song radios: the dial now moves 0.41 bits further, and rarer songs are harder to hit. At equal novelty the new scoring wins (section A).

At Familiar (θ = 0.10) the new radio is more precise over 25 songs (+4% to +6%) and leans further toward hits (long-tail hits down 5% to 7%).

## How it was tested

- **Data:** only `val_eval.parquet`. `test_eval.parquet` was never opened. The 1,033 playlists were split in two by a hash: 533 to choose parameters, 500 to report. Three late choices came after I had seen reporting-half results: dropping a minimum-shift rule, a gentler dial for several seeds, and a sequencing window of 5 instead of 8. I checked each on the tuning half, but the reporting half is not perfectly blind.
- **Baseline:** a Python copy of `recommendTracks()`. It returns the same list as the live `app.js` on 99% of 200 random Global radios, and the same tracks on all of them.
- **Audio judge:** 768-dimension MAEST embeddings, mean-centred, so unrelated songs score about 0. Real curators' songs score 0.158 against their first song. The recommender never sees this space.
- **Not covered by the audio judge:** MAEST covers 34% of Global songs and none of the 3,152 Hindi and Marathi songs. There is also no held-out relevance test for the shipped Hindi/Marathi graph, because it was trained on all of those playlists. For Arijit Singh and Ajay Gogavale I can report novelty and same-language share, not quality.
- **Simulated listeners** (section B) are not real listeners. Expect the direction to hold and the sizes to shrink.

---

## A. Deep cuts: why the dial was stuck, and the fix

### The cause

The app computes `z(score) − 0.9·θ·z(log popularity)`. For *Numb* at θ = 0.75:

| | Value for `In the End` |
|---|---|
| Relevance z-score | +4.96 |
| Popularity penalty | −1.33 |
| Result | +3.63, still #1 |

Neighbour scores are very skewed, so a top neighbour sits about five standard deviations up. Popularity inside the same pool only spans about two. No θ on the slider can close that gap. The pool makes it worse: 79% of the neighbours of *Numb* sit left of 0.35 on the dial.

It is not only *Numb*. From Familiar to Deep cuts, 56% of one-song radios move less than 0.10 on the dial.

### Two-hop diffusion is a relevance tool, not a deep-cut tool

I expected `w1·w2 / deg^β` to surface deep cuts. It does the opposite unless β is large, and a large β removes the benefit (tuning half, θ = 0.45, app dial):

| Two-hop setting | NDCG@10 | Novelty (bits) | Tail ratio |
|---|---|---|---|
| none (today) | 0.239 | 14.59 | 0.57 |
| **β = 0** | **0.287** | 14.34 | 0.48 |
| β = 0.5 | 0.261 | 14.49 | 0.54 |
| β = 1 | 0.229 | 14.71 | 0.61 |

Two short paths usually meet at a hit. Use β = 0 for relevance and let the dial handle popularity. On *Numb*, two-hop with today's dial still gives `In the End` at #1.

### The new dial

```
t    = 0.5·z(score) + 0.5·probit(rank)              outliers can no longer run away
adj  = t − λ·θ·max(0, 0.92 − dialPosition)          λ = 7 for one seed, 5 for several
pool = 600 (today 300)
```

The penalty uses the same dial position the marks are drawn at. Songs at 0.92 or rarer pay nothing, so the slider asks for "not a hit" instead of "as obscure as possible".

Any debiasing rule looks worse when it moves further, so the fair comparison is **relevance at the same novelty** (reporting half, change against the app today):

| Novelty | One seed: NDCG@10 | One seed: long-tail hits | Five seeds: NDCG@10 | Five seeds: precision@25 |
|---|---|---|---|---|
| 14.4 bits | **+4.6%** | +1.1% (n.s.) | +0.4% (n.s.) | **+3.4%** |
| 14.8 bits | **+10.6%** | **+5.0%** | +0.3% (n.s.) | **+4.8%** |
| 15.2 bits | **+14.2%** | **+11.0%** | −0.9% (n.s.) | **+4.4%** |

With five seeds, two-hop adds nothing to the top 10, because five seeds already cover the neighbourhood.

**Dial movement from Familiar to Deep cuts, one-song radios:**

| | App today | Two-hop only | New dial + two-hop |
|---|---|---|---|
| Average movement | 0.10 | 0.11 | **0.23** |
| Radios that barely move (< 0.10) | 56% | 52% | **24%** |
| Same, for hit seeds such as *Numb* (66 seeds) | 38% | 56% | **0%** |

Most of the remaining 24% start from obscure songs, whose marks are already on the right.

### The four songs you named

App today → full new radio. "Spread" is the lowest and highest mark.

| Seed | θ | Novelty (bits) | Tail ratio | Average dial | Spread | Audio similarity |
|---|---|---|---|---|---|---|
| Linkin Park, *Numb* | 0.10 | 12.25 → 12.21 | 0 → 0 | 0.16 → 0.15 | 0–0.49 → 0–0.34 | 0.114 → 0.094 |
| | 0.45 | 12.28 → 12.57 | 0 → 0.08 | 0.17 → 0.23 | 0–0.57 → 0–0.73 | 0.115 → 0.123 |
| | **0.75** | 12.43 → **14.05** | 0 → **0.40** | 0.20 → **0.54** | 0–0.57 → **0.10–0.94** | 0.119 → 0.112 |
| | 0.85 | 12.78 → 14.13 | 0 → 0.44 | 0.27 → 0.56 | 0–0.58 → 0.12–0.94 | 0.136 → 0.093 |
| Radiohead, *Weird Fishes* | 0.10 | 13.90 → 13.89 | 0.28 → 0.28 | 0.51 → 0.51 | 0.12–0.89 → 0.10–0.89 | 0.163 → 0.177 |
| | 0.45 | 14.23 → 14.87 | 0.40 → 0.64 | 0.58 → 0.72 | 0.14–1 → 0.30–1 | 0.165 → 0.175 |
| | 0.85 | 15.24 → 15.38 | 0.72 → 0.84 | 0.79 → 0.82 | 0.37–1 → 0.35–1 | 0.131 → 0.155 |
| Arijit Singh, *Agar Tum Saath Ho* | 0.10 | 14.63 → 14.45 | 0.52 → 0.44 | 0.67 → 0.63 | 0.41–0.93, unchanged | no audio |
| | 0.45 | 14.96 → 15.00 | 0.68 → 0.72 | 0.74 → 0.74 | 0.41–0.93 → 0.44–0.93 | no audio |
| | 0.85 | 15.03 → 15.32 | 0.72 → 0.88 | 0.75 → 0.81 | 0.44–0.93, unchanged | no audio |
| Ajay Gogavale, *Khel Mandala* | 0.10 | 14.23 → 14.22 | 0.28 → 0.28 | 0.58 → 0.58 | 0.21–0.93, unchanged | no audio |
| | 0.45 | 14.45 → 14.85 | 0.40 → 0.60 | 0.63 → 0.71 | 0.21–0.93, unchanged | no audio |
| | 0.85 | 14.87 → 15.51 | 0.60 → 0.88 | 0.72 → 0.85 | 0.21–0.93 → 0.36–0.93 | no audio |

*Weird Fishes* has no audio embedding, so its similarity is measured against 22 other Radiohead songs. Tail ratio is judged separately inside the Global and Hindi/Marathi halves.

*Numb* at θ = 0.75 now opens: Linkin Park *Papercut*, Three Days Grace *I Hate Everything About You*, Evanescence *Going Under*, Papa Roach *Last Resort*, Limp Bizkit *Take A Look Around*.

**What it costs:** on the 25 validation playlists that contain *Numb*, precision@25 at θ = 0.75 falls from 0.28 to 0.12. Those playlists are full of hits, so this is what asking for deep cuts means. Audio similarity barely changes at 0.75 and drops at 0.85.

**A catalog problem this exposes:** *Khel Mandala* at Deep cuts now brings up weak uploads, such as "Marathi Celebrity Acappella", "Malvat Official Song" and a MusicDotAI track, plus *Deva Tujhya Gabharyala* under two different uploaders. In that half of the catalog, rare often means badly labelled. Clean those rows before pushing Hindi/Marathi Deep cuts harder.

---

## B. Live steering: likes do the work, skips refine it

**What Spotify has published.** CoSeRNN models a session as an offset from long-term taste, with separate paths for played and skipped songs. Its ablation is telling: mixing both gives mAP 0.1442, plays only 0.1567, plays plus skips 0.1574 ([Table 4](https://mounia-lalmas.blog/wp-content/uploads/2020/08/recsys2020.pdf)). Nearly all the gain comes from the plays.

**What NextTrack does today.** A skip updates the bandit. The songs already queued do not change.

I replayed two kinds of listener:

- **One vibe:** the listener wants the songs in one real hidden playlist. This checks that steering does no harm (500 playlists).
- **Two vibes:** the radio starts from one song of playlist A and one of B, but tonight the listener only wants A. MAEST audio decides what is on-vibe, so the steering space does not mark its own work (400 pairs). "Locked" means at least 7 of the next 8 songs are on-vibe.

| Steering rule | One vibe: good songs in 25 | Two vibes: locked within 3 skips | Two vibes: locked within 30 songs | Off-vibe songs in 30 |
|---|---|---|---|---|
| None | 4.96 | 29% | 43% | 15.0 |
| `q ← q − 0.6·skipped` | 4.95 | 36% | 50% | 13.9 |
| Subtract every skipped song's neighbours | **3.22** (−35%) | 64% | 80% | 9.2 |
| Subtract the average skipped direction | 4.34 (−13%) | 51% | 63% | 12.0 |
| Add finished/liked songs' neighbours | 5.59 (+13%) | 84% | 94% | 4.7 |
| **Add good neighbours + (good − skipped) direction** | **5.53** (+11%) | **91%** | **97%** | **3.5** |
| Same + demote the skipped artist | 5.67 (+14%) | 91% | 97% | 3.5 |

With messy feedback (10% wrong skips, 30% of bad songs left playing, only half of good songs finished) the bold row still gives 5.22 good songs (+5%), 84% locked within three skips and 93% within 30 songs.

Why skip-only rules fail: on a good radio, a skipped song is usually a near miss. Its neighbourhood is the neighbourhood the listener came for. Subtracting it repeatedly empties the queue of good songs. The one-vibe test exaggerates this, because a song the curator would have liked but never added counts as a skip.

Why the textbook formula does so little here: cosine carries a weight of only 0.22 next to the graph score, so moving the query vector barely moves the queue.

```
S += 0.5·hops(x)                               for each finished or liked song x
S += 0.5·cos(track, mean(good) − mean(skipped))
S[same artist as a skipped song] −= 0.3        optional
```

---

## C. Openers and ordering

### Three safe openers, then drift

I found no Spotify publication describing "anchor then drift" pacing. Treat it as a design idea that our data supports.

The first three picks use the θ = 0.10 score. The rest use the listener's θ. Without a guard this puts `In the End` straight back at #1 on Deep cuts, so an opener must sit at or to the right of `0.4·θ` on the dial.

| One-song radio | Precision, first 3 | NDCG@10 | Novelty |
|---|---|---|---|
| θ 0.45: none → guarded | 0.297 → **0.323** | 0.262 → **0.275** | 14.69 → 14.68 |
| θ 0.85: none → guarded | 0.203 → **0.297** | 0.189 → **0.230** | 15.36 → 15.31 |
| θ 0.85: unguarded | 0.327 | 0.244 | 15.27 |

With five seeds the gain is smaller: +0.029 on the first three at θ 0.85, and nothing significant at 0.45.

### Smooth ordering

Spotify has published this one: [Automatic Playlist Sequencing and Transitions](https://archives.ismir.net/ismir2017/paper/000086.pdf) (ISMIR 2017) orders songs as a shortest path through audio features. Curators marked 2.4 abrupt transitions per 30-song playlist after sequencing and 4.2 before. That was a pilot with six playlists.

I tested greedy nearest-neighbour ordering in the app's 64-dimension space and measured it in MAEST audio. "Jarring" means below the worst 10% of transitions in human playlists. θ = 0.45, openers fixed:

| Ordering | Smoothness, 1 seed / 5 seeds | Jarring transitions | NDCG@10 change |
|---|---|---|---|
| Score order | 0.164 / 0.158 | 10.7% / 11.4% | |
| **Greedy, next 5 songs** | **0.191 / 0.192** | **8.2% / 8.4%** | −1.7% / −1.6% |
| Greedy, next 8 songs | 0.196 / 0.197 | 7.8% / 7.8% | −2.2% / −3.8% |
| Greedy, whole list | 0.204 / 0.202 | 7.9% / 7.7% | −2.4% (n.s.) / −5.8% |

A window of 5 gets most of the benefit cheaply. The NDCG cost comes from songs crossing the top-10 line; the set of 25 songs is the same.

**A caution:** the Deezer curators in our data hardly do this. Adjacent songs by different artists score 0.153, against 0.146 for any two songs in the same playlist. So smooth ordering is supported by Spotify's small study, not by our playlists.

---

## D. Time scales and fatigue

**What Spotify has published.** Its shared user representation combines listening over [one week, one month and six months](https://arxiv.org/pdf/2403.00584). Its default shuffle, [Fewer Repeats](https://newsroom.spotify.com/2025-11-13/shuffle-update-fewer-repeats/), makes recently heard songs less likely to return soon. How Discover Weekly handles fatigue internally is not public.

**Recent songs count slightly more.** With up to 20 songs of context, half equal weight plus half with a four-song half-life raises the chance of hitting one of the next five songs from 44% to 48%. NDCG does not change. Pure fast decay hurts: a one-song half-life costs 13% NDCG.

**The current session beats long-term taste.** 34 validation creators have two or more playlists, 227 predictions in all. I used their older playlists as long-term taste:

| Share of long-term taste | NDCG@10, 1-song session | NDCG@10, 3-song session |
|---|---|---|
| 0 | 0.290 | 0.314 |
| 0.2 | 0.294 (n.s.) | 0.311 (n.s.) |
| 0.5 | 0.238 (−18%) | 0.241 (−23%) |
| 1.0 | 0.080 (−72%) | 0.076 (−76%) |

So keep long-term taste at 0.2 or less inside a radio, and use it to choose *which* mixes to offer. Playlists are organised by theme, so this test favours the session. Real listening logs may give long-term taste more credit.

**Fatigue beats random shuffling.** Five seeds, θ = 0.45, refreshed daily for seven days:

| Refresh rule | Overlap with yesterday | Distinct good songs in 7 days | Daily precision@25 |
|---|---|---|---|
| Light noise | 78% | 7.7 | 0.220 |
| Heavy noise | 37% | 11.9 | 0.188 |
| Fatigue 0.3, 3-day fade | 42% | 11.2 | 0.212 |
| **Fatigue 0.5, 3-day fade** | **19%** | **13.5** | 0.200 |
| Fatigue 0.8, 3-day fade | 1% | 15.9 | 0.174 |

Fatigue 0.5 finds more good songs than heavy noise and is also more precise each day.

---

## E. What to ship, in order

| # | Upgrade | Evidence | Work | Ship? |
|---|---|---|---|---|
| 1 | New dial, pool of 600 | Fixes the *Numb* case; relevance up at equal novelty | ~15 lines in one function | **Yes** |
| 2 | Live steering from finishes, likes and skips | Locked within 3 skips: 29% → 91% (simulated) | ~25 lines plus session state and queue refresh | **Yes** |
| 3 | Three guarded openers | First-three precision +46% at Deep cuts, one seed | ~4 lines | **Yes** |
| 4 | Two-hop row, β = 0 | +20% NDCG@10 at θ 0.45 with one seed (tuning half); part of that is a shift toward hits | ~12 lines, no new data | **Yes, with #1 only** |
| 5 | Exposure fatigue | +76% distinct good songs per week, −9% daily precision | ~10 lines plus localStorage | **Yes, for Discover Weekly and Mixes** |
| 6 | Smooth ordering, window 5 | About a quarter fewer jarring transitions, −2% NDCG@10 | ~15 lines | **Yes, low risk** |
| 7 | Recency weights on seeds | +4 points on the next-five hit rate only | 1 line | Optional |
| 8 | Long-term taste inside a radio | No gain at any weight | | **No** |
| 9 | Skip-only steering | Harms ordinary radios | | **No** |

**Speed**, Node on this Mac, median and 95th percentile over 240 radios: today 2.5 / 2.8 ms, new radio **4.7 / 5.4 ms**, queue refresh after 10 feedback events **7.0 / 7.6 ms**. All are under 10 ms here. I did not test on a phone, which will be slower.

### Parameters

| Name | Value | Meaning |
|---|---|---|
| `hop2` | 1.0 | Two-hop row, scaled so its maximum is 1 |
| `cos` | 0.22 | Unchanged |
| `pool` | 600 | Candidates before the dial |
| `lam0` / `lam0Multi` | 7 / 5 | Dial strength for one / several anchors |
| `floor` | 0.92 | Dial position that pays no penalty |
| `kappa` | 0.4 | An opener must sit at or right of `kappa·θ` |
| `window` | 5 | Reordering window |
| `like` / `steer` | 0.5 / 0.5 | Live steering strength |
| fatigue | 0.5, 3 days | `score × (1 − 0.5·min(1, shown))` |

### Where it plugs in

`recommendV2(anchors, opts)` below takes the same anchors and options as `recommendTracks()`, so all four call sites in `web/app.js` can switch by name. On 200 random Global radios it returned exactly the same lists as the Python version. Hindi/Marathi lists can differ in order, because songs seen in only one playlist have exactly tied scores. I also checked `allow`, `exclude`, `keep`, `boost`, artist caps, the artist gap and mixed scenes.

Three things to wire up. I have not tested this glue:

1. **Session steering.** Keep `session = { good: [], bad: [] }` for each radio. In `feedback()`, push the song to `good` on `complete` or `like`, and to `bad` on `skip`. Then rebuild only the unplayed part with `recommendV2(anchors, { ...opts, open: 0, good, bad, exclude: played })`. Clear it when a new radio starts.
2. **Fatigue.** Store `{songKey: [strength, day]}`. When a list is shown, set `strength = strength·exp(−days/3) + 1`. Pass `boost: (i) => 1 − 0.5·Math.min(1, strength·Math.exp(−days/3))`.
3. **Recency.** For anchors in play order, use `w = 0.5·2^(−age/4)/Σ + 0.5/n`, multiplied by `min(n, 5)`.

The optional artist demotion is one line inside `relevanceV2` and is not in the code below.

### The code

This is the exact source the experiment script runs.

```js
// Uses what app.js already has: gauss, FRESH_NOISE, STATE {N, nGlobal, nbrIdx, nbrW, emb, embNorms, catalog, canon, titleKeys}, spaceOf, embCosine
const UP = { hop2: 1.0, cos: 0.22, pool: 600, lam0: 7, lam0Multi: 5, floor: 0.92, kappa: 0.4, window: 5, like: 0.5, steer: 0.5 };
const dialPos = (i) => Math.min(1, Math.max(0, (STATE.catalog[i][5] / 100 - 11.5) / 4.7));

/** A1. One-hop + max-normalised two-hop row of one anchor, added into S with weight w. */
function addHops(S, a, w) {
  const { nbrIdx, nbrW } = STATE, K = 48, two = new Map();
  let mx = 1e-9;
  for (let j = a * K; j < a * K + K; j++) {
    const b = nbrIdx[j], w1 = nbrW[j] / 255;
    S[b] += w * w1;
    for (let l = b * K; l < b * K + K; l++) {
      const c = nbrIdx[l];
      if (c === a) continue;
      const v = (two.get(c) || 0) + w1 * nbrW[l] / 255;
      two.set(c, v);
      if (v > mx) mx = v;
    }
  }
  for (const [c, v] of two) S[c] += UP.hop2 * w * v / mx;
}

/** S += scale * max(cos(track, dir), clip) for every track in the same embedding space as dir. */
function addDirection(S, dir, scale, space, clip) {
  const { N, nGlobal, emb, embNorms } = STATE, D = 64;
  for (let i = space ? nGlobal : 0, end = space ? N : nGlobal; i < end; i++) {
    let dot = 0;
    for (let d = 0, o = i * D; d < D; d++) dot += emb[o + d] * dir[d];
    S[i] += scale * Math.max(dot / embNorms[i], clip);
  }
}
function meanDir(items, weights, space, unit) {
  const D = 64, v = new Float32Array(D);
  let n = 0;
  items.forEach((i, k) => {
    if (spaceOf(i) !== space) return;
    const w = weights ? weights[k] : 1;
    n++;
    for (let d = 0; d < D; d++) v[d] += w * STATE.emb[i * D + d] / STATE.embNorms[i];
  });
  const s = unit ? Math.max(Math.hypot(...v), 1e-6) : Math.max(n, 1);
  for (let d = 0; d < D; d++) v[d] /= s;
  return n ? v : null;
}

/** B. Relevance of every track: anchors, then this session's completed/liked (good) and skipped (bad) tracks. */
function relevanceV2(anchors, good = [], bad = []) {
  const S = new Float32Array(STATE.N), ids = anchors.map((a) => a.i), ws = anchors.map((a) => a.w);
  for (const a of anchors) addHops(S, a.i, a.w);
  for (const x of good) addHops(S, x, UP.like);
  for (const sp of [0, 1]) {
    const q = meanDir(ids, ws, sp, true);
    if (q) addDirection(S, q, UP.cos, sp, 0);
    const g = meanDir(good, null, sp, false), b = meanDir(bad, null, sp, false);
    if (g || b) {
      const d = new Float32Array(64);
      for (let k = 0; k < 64; k++) d[k] = (g ? g[k] : 0) - (b ? b[k] : 0);
      addDirection(S, d, UP.steer, sp, -Infinity);
    }
  }
  return S;
}

/** A2. Discovery dial: half z-score, half normal score of the rank, minus a rarity shortfall. noise: per-pool jitter. */
function applyDial(S, pool, lambda, noise) {
  const n = pool.length, sc = pool.map((i) => S[i]);
  const mu = sc.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(sc.reduce((a, b) => a + (b - mu) ** 2, 0) / n) || 1;
  const t = sc.map((v, r) => { // pool is sorted by S, so r is the rank
    const x = 1 - (2 * r + 1) / n, ln = Math.log(1 - x * x), u = 2 / (Math.PI * 0.147) + ln / 2;
    return 0.5 * (v - mu) / sd + 0.5 * Math.SQRT2 * Math.sign(x) * Math.sqrt(Math.max(0, Math.sqrt(u * u - ln / 0.147) - u));
  });
  const a = t.map((v, i) => v - lambda * Math.max(0, UP.floor - dialPos(pool[i])) + (noise ? noise[i] : 0));
  const lo = Math.min(...a), hi = Math.max(...a);
  return a.map((v) => (v - lo) / (hi - lo + 1e-8));
}

/**
 * Drop-in for recommendTracks(): same anchors [{i, w, keep}] and options, plus
 * good / bad = tracks completed or liked / skipped in this session, boost = (i) => multiplier (fatigue).
 */
function recommendV2(anchors, opts = {}) {
  const { k = 25, theta = 0.45, capArtist = 2, capAlbum = 1, gap = 4, capSeedArtist = 2, lam = 0.78, freshNoise = FRESH_NOISE,
    rng = Math.random, allow = null, exclude = null, open = 3, smooth = true, good = [], bad = [], boost = null } = opts;
  if (!anchors.length) return [];
  const { N, canon, titleKeys, catalog } = STATE, S = relevanceV2(anchors, good, bad);
  const ban = new Set([...(exclude || []), ...good, ...bad]), titles = new Set(), seedArtists = new Set();
  for (const a of anchors) {
    seedArtists.add(canon[a.i]);
    if (a.keep) S[a.i] += 0.35 + a.w; else { ban.add(a.i); titles.add(titleKeys[a.i]); }
  }
  let pool = [];
  for (let i = 0; i < N; i++) {
    if (boost && S[i] > 0) S[i] *= boost(i);
    if (S[i] > 0 && !ban.has(i) && !titles.has(titleKeys[i]) && (!allow || allow(i))) pool.push(i);
  }
  pool.sort((a, b) => S[b] - S[a]);
  pool.length = Math.min(pool.length, UP.pool);
  if (!pool.length) return [];
  const slope = anchors.length > 1 ? UP.lam0Multi : UP.lam0;
  const noise = freshNoise > 0 ? pool.map(() => freshNoise * gauss(rng)) : null;
  const rel = applyDial(S, pool, slope * theta, noise);
  const first = open ? applyDial(S, pool, slope * 0.1, noise).map((v, i) => (dialPos(pool[i]) >= UP.kappa * theta ? v : -1)) : rel;
  const album = pool.map((i) => `${canon[i]}|${(catalog[i][2] || "").toLowerCase()}`);
  const live = new Uint8Array(pool.length).fill(1), red = new Float32Array(pool.length), out = [], cnt = new Map(), albCnt = new Map();
  while (out.length < k) {
    const r = out.length < open ? first : rel, recent = new Set(out.slice(-gap).map((i) => canon[i]));
    let best = -1, bv = -1e9, any = -1, av = -1e9;
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const v = lam * r[j] - (1 - lam) * red[j];
      if (v > av) { av = v; any = j; }
      if (v > bv && !recent.has(canon[pool[j]])) { bv = v; best = j; }
    }
    const p = best >= 0 ? best : any;
    if (p < 0) break;
    const x = pool[p], n = (cnt.get(canon[x]) || 0) + 1, m = (albCnt.get(album[p]) || 0) + 1;
    const cap = seedArtists.has(canon[x]) ? Math.min(capArtist, capSeedArtist) : capArtist;
    out.push(x); cnt.set(canon[x], n); albCnt.set(album[p], m);
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      if (j === p || (m >= capAlbum && album[j] === album[p]) || titleKeys[pool[j]] === titleKeys[x] || (n >= cap && canon[pool[j]] === canon[x])) live[j] = 0;
      else red[j] = Math.max(red[j], embCosine(pool[j], x));
    }
  }
  return smooth ? smoothOrder(out, open) : out;
}

/** C. Greedy nearest neighbour inside a sliding window. Keeps the opening picks and the artist gap. */
function smoothOrder(items, keep = 3, win = UP.window) {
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
```

---

## What Spotify has that this cannot copy

- **Volume of behaviour.** Billions of plays and skips teach its models what follows what. NextTrack learned from about 10,600 playlists.
- **Graph learning at scale.** The closest published relative of the two-hop idea is [2T-HGNN](https://arxiv.org/pdf/2403.05185), for audiobooks. In a test with 11.5 million users, new-audiobook starts rose 46% and the stream rate rose more than 20%.
- **Live testing.** Offline wins do not always survive it. In Spotify's [reinforcement-learning playlist paper](https://arxiv.org/pdf/2310.09123), the online agent's change in completed songs was +10% with p = 0.59, which is not distinguishable from zero.

For the last one, NextTrack already has a small version: the bandit log. Record which version made each list, and your own skips and finishes can confirm or overturn these results.
