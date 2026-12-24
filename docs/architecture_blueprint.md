# VibeEngine: Architecture Blueprint and Experimental Protocol

Phase 1 design, 2026-12-24. Target machine: Apple M4, 16 GB unified memory, about 113 GB free disk.

## 0. Read this first

### 0.1 Verdict

- **Can we run Spotify's algorithm without Spotify?** We can run the published *class* of algorithm: multi-channel retrieval, a learned ranker, slate shaping and a bandit. We cannot run Spotify's weights or its production system, because neither is public.
- **Can we match Spotify's quality?** Not across its whole catalogue and user base. The gap is data, not code. A realistic goal is to **beat YouTube Music (YTM) radio for one listener, in genres where open data is dense**. Section 4 tests exactly that.
- **What decides success?** In order: identity resolution, open-data coverage of the listener's genres, a leak-free split, and owning the player so skips can be observed. Model choice comes after all four.

### 0.2 Evidence labels

| Label | Meaning |
|---|---|
| **[M]** | Measured on this machine or against live endpoints on 2026-12-24 |
| **[P]** | Published source consulted during this work. Appendix C separates those read directly from those seen only as an abstract or search summary |
| **[R]** | Recalled from the literature, not re-checked. Verify before quoting |
| **[I]** | Inference or design judgement |

### 0.3 Four corrections to the project brief

1. **"Video bleed" did not show up in song-seeded radio [M].** 584 of 588 tracks (99.3%) across 12 radios were official audio (`MUSIC_VIDEO_TYPE_ATV`). It may still affect personalised or video-seeded surfaces.
2. **The Million Playlist Dataset (MPD) is not an open option.** AIcrowd no longer distributes it, and its licence limits use to preparing a challenge result [P]. LFM-2b has also been withdrawn [P]. The plan below uses neither.
3. **There is no public evidence that Spotify runs EASE^R or RP3beta.** They are strong open substitutes for the *co-occurrence* function, not Spotify components.
4. **"Spotify-grade embeddings for unseen songs" is not achievable by an audio mapper.** Published cold-start numbers are low (Section 3.1E). Treat audio as a way to make cold tracks eligible, not as equal to collaborative signal.

### 0.4 Measurements that shaped this design [M]

**YTM radio.** 12 seeds, `ytmusicapi` 1.12.5, unauthenticated, `get_watch_playlist(radio=True, limit=50)`, 49 tracks scored per seed:

| Property | Result |
|---|---|
| Seed artist's share of the radio | mean 23.8%, range 14–29% |
| Unique primary artists in the first 10 | mean 7.75 |
| Unique primary artists in 49 | mean 34.3 |
| Same artist back to back | 2 cases, both in one radio |
| Overlap between two calls one second apart | 86–100% |
| Tracks appearing in two or more of the 12 radios | 20 of 573 |

The seed artist gets about a quarter of the radio, and repeat calls are nearly identical. There is little sign of the same hits appearing under every seed. Twelve seeds is a smoke test, not a finding about YTM overall.

**Compute.**

| Job | Result |
|---|---|
| EASE inverse, 10K items, float32 Cholesky on CPU | 1.8 s, 1.1 GB peak RSS |
| EASE inverse, 20K items | 11.6 s, 3.0 GB peak RSS |
| SASRec d=256, 2 layers, T=100, batch 256, 100K items, 2,048 negatives | 353 ms/step, 5.0 GB MPS |
| SASRec d=256, 4 layers, T=200, batch 128, 200K items, 4,096 negatives | 743 ms/step, 10.4 GB MPS |

**ListenBrainz similarity coverage.** Coverage depends on picking the right recording ID:

| Track | Neighbours returned |
|---|---|
| Fred again.. "Delilah", studio recording | 50 |
| Fred again.. "Delilah", three live or alternate recordings | 0, 0, 0 |
| Taylor Swift "Cruel Summer" | 100 |
| Gojira "Flying Whales" | 79 |
| Fela Kuti "Zombie", best of four IDs | 5 |
| A.R. Rahman "Kun Faya Kun" | 1 |
| Prateek Kuhad "cold/mess", only the edit was found | 0 |

This shows two separate problems: an identity bug we can fix, and thin coverage of South Asian and Afrobeat music that we cannot fix with modelling.

---

## 1. Spotify vs YouTube Music: algorithmic autopsy

### 1.1 What plausibly makes Spotify feel better

| Mechanism | What it does | Evidence | Our equivalent |
|---|---|---|---|
| Playlist co-occurrence | A playlist is a human statement that tracks belong together. A watch sequence mixes intent, autoplay and interruption | Playlist continuation was the RecSys 2018 task, on Spotify data [P]. Its weight in production is [I] | Sessions plus whatever open playlists we can get, in one weighted matrix |
| Session and context modelling | User vector = long-term taste + a session offset | CoSeRNN reports gains above 10% on session and track ranking, with both sequence and context mattering [P] | Channel 1C |
| Cultural vectors | Tags and text describe scene, era and mood | Echo Nest, acquired in 2014 [R] | Channel 1D |
| Audio to CF mapping | Places tracks that have no listening data | van den Oord et al. 2013 [R] | Channel 1E |
| Several tastes per user | One mix per taste region | Daily Mix product behaviour [I] | Section 3.3.1 |
| Calibration and bandits | Chooses the slate mix by context | Contextual-bandit calibration is deployed on Spotify Home [P]; BaRT [R] | Section 3.3.4 |

**Do not assume Spotify's recommender increases diversity.** Anderson et al. (WWW 2020), using Spotify data, found that algorithm-driven listening is associated with *reduced* consumption diversity, while high diversity is associated with conversion and retention [P]. Diversity has to be an explicit constraint in our system. Copying Spotify will not supply it.

### 1.2 Why a single centroid fails

Suppose a user splits evenly between two unrelated tastes with unit vectors $a \perp b$. The normalised centroid is $c=(a+b)/\sqrt2$, so:

$$\cos(c,a)=\cos(c,b)=0.707, \qquad \cos(c,m)=1 \text{ for a blended item } m=(a+b)/\sqrt2$$

The top result is a track between the two tastes that belongs to neither. With $K$ equal orthogonal tastes, cosine to each real taste falls to $1/\sqrt K$. Scoring each cluster separately and then allocating slots avoids this.

### 1.3 Why YTM can feel worse: hypotheses, not facts

YTM's modelling is not primitive. Google describes a transformer in the ranking stage that weighs actions such as skips by context [P]. The more likely causes are the objective, the data and the slate policy.

| Hypothesis | Mechanism | Status |
|---|---|---|
| H-Y1 Artist repetition | Weak cap on the seed artist | **Partly supported**: 23.8% seed-artist share, but almost no back-to-back repeats [M] |
| H-Y2 Staleness | Radio is close to deterministic per seed | **Supported for anonymous radio**: 86–100% overlap [M] |
| H-Y3 Popularity trap | Engagement training amplifies popularity | **Untested.** Needs popularity joined through MBIDs. Low cross-seed overlap is weak evidence against it |
| H-Y4 Video bleed | Video co-watch graph leaks into music | **Not supported** for song seeds [M] |
| H-Y5 Short-term overfitting | Recent plays dominate the profile | **Untested.** Needs the listener's authenticated session |

H-Y3 and H-Y5 concern personalised surfaces. If the user's complaint is about "My Supermix" or autoplay, an anonymous radio audit cannot confirm or refute it. Section 4.5 therefore has an authenticated arm.

---

## 2. Running it without Spotify: feasibility

### 2.1 Algorithm versus data moat

| Layer | Reproducible? | Reason |
|---|---|---|
| Retrieval, ranking, slate and bandit code | Yes | Published methods |
| Trained weights | No | Never released |
| Billions of private playlists | No | Proprietary, with no open equivalent |
| Large-scale skip logs | Partly | Yambda offers played ratio, likes and dislikes, with anonymous items |
| One listener's feedback | Yes, and better | We can log every event with propensities |

Spotify's advantage is largest for rare tracks. The noise in an item-pair estimate scales as $1/\sqrt{n_{ij}}$. With 1,000 times fewer listeners, a pair Spotify has seen 1,000 times is one we have seen about once. Dense genres may come close to parity. The long tail will not.

### 2.2 Spotify Web API status [P]

| Date | Change |
|---|---|
| 2024-11-27 | New apps lose Related Artists, Recommendations, Audio Features, Audio Analysis, 30-second previews in multi-get responses, and algorithmic and editorial playlists |
| 2026-02-06 | Development Mode requires Premium, allows 5 users, and has fewer endpoints. The endpoint cut for *existing* apps was later postponed |
| 2026-12-08 | Personal, Business and Partner tiers replace the old modes. The 250K monthly-user requirement is dropped, and Business requires business verification |

The Developer Policy also prohibits using Spotify content to train a machine-learning model [P]. **Do not scrape Spotify playlists or features for training**, even where an endpoint still responds.

### 2.3 Open data stack

| Source | Size | Licence | IDs usable for serving? | Role |
|---|---|---|---|---|
| **ListenBrainz full dump** | 107 GB listens, 111 GB Spark tar [M] | CC0 [P] | Yes, MBIDs | **Primary CF data** |
| **MLHD+** | 16 shards of 15 GB, plus 16 partial shards of 2 GB [M] | Confirm before use | Yes, MBIDs | Older co-occurrence depth |
| **MusicBrainz** | Core dump | CC0 core, CC BY-NC-SA supplementary [P] | Yes | Identity, artists, dates, tags |
| **Music4All-Onion** | 109,269 tracks, 253M listens, 119K users, precomputed audio features [P] | CC BY 4.0 [P] | Only with the base Music4All metadata, which is on request [R] | **Fast development and cold-start benchmark** |
| **Yambda-50M** | 10K users, 934K items, 46M listens, played ratio, organic flag, audio embeddings [P] | Apache 2.0; card says research use [P] | **No**, anonymous | Skip modelling, sequence benchmark, bandit priors |
| Melon Playlist | 148,826 playlists, 649,091 songs, titles, tags, mel-spectrograms [P] | Check terms | Partly, by title and artist | Best MPD substitute, but the host was offline and access is by contacting the authors [P] |
| Last.fm API tags | Per request | API terms | Yes | Optional tag enrichment |

**Disk pitfall.** The ListenBrainz dump will not fit beside working files in 113 GB. Read the tar as a stream, keep `(user, recording_mbid, timestamp)`, and discard the rest. Sketch, not run:

```python
import io, tarfile, urllib.request, polars as pl
with urllib.request.urlopen(SPARK_DUMP_URL) as r, tarfile.open(fileobj=r, mode="r|") as tar:
    for i, m in enumerate(tar):
        if not m.name.endswith(".parquet"): continue
        df = pl.read_parquet(io.BytesIO(tar.extractfile(m).read()))   # check the schema on member 0
        (df.select("user_id", "recording_mbid", "listened_at")
           .drop_nulls("recording_mbid")
           .filter(pl.col("listened_at") >= T_MIN)
           .write_parquet(f"data/lb/part-{i:05d}.parquet"))
```

**ListenBrainz similarity API.** It is good for serving and prototyping. It is **banned from offline evaluation**, because its neighbours are computed from listens that include our test period.

### 2.4 Audio access

| Route | Status | Constraint |
|---|---|---|
| Precomputed features (Onion, Yambda) | Available | **Use these for all Phase 2 training** |
| iTunes Search previews | Returned preview URLs in a test query [M] | Check Apple's preview terms |
| `yt-dlp` audio stream | Resolved an Opus format without a login in simulation. It warned that extraction without a JavaScript runtime is deprecated [M] | YouTube's terms restrict downloading. This is the user's decision, not a default |

Put these behind one `AudioProvider` interface, store only embeddings, and delete audio after extraction. Keep the clip length and position the same in training and serving.

**Encoder licences [P]:** LAION-CLAP checkpoints are Apache 2.0. MERT-v1 (95M and 330M) and MuQ are CC BY-NC 4.0, which is fine for personal research but blocks commercial use.

### 2.5 YouTube Music as playback only

- `ytmusicapi` handles search and ID resolution. It is unofficial and can break without notice.
- **YTM radio must never be a candidate source or feature.** Otherwise the head-to-head test compares YTM with itself.
- Resolve `recording_mbid -> videoId` by normalised title and artist plus a duration check ($|\Delta t|\le 3$ s). Prefer `MUSIC_VIDEO_TYPE_ATV`, and cache each match with its confidence.

### 2.6 Identity resolution comes first

Studio, live, remaster and edit versions split co-occurrence counts and create fake "discoveries". Build this table before training anything:

```text
canonical_track(
  track_id, recording_mbid_canonical, member_mbids[], artist_mbid, release_group_mbid,
  title_norm, version_class {studio|live|remix|cover|edit}, duration_ms,
  yt_video_id, yt_match_conf, first_release_date, first_seen_ts)
```

Merge remasters and edits into the studio track. Keep live versions, remixes and covers separate, but link them so the slate shows only one. **Gate G0:** at least 95% precision on 200 hand-checked matches, and a reported match rate per genre bucket.

---

## 3. VibeEngine architecture

```text
history -> taste clusters -> per-cluster query
   |-- 1A EASE^R          300 --|
   |-- 1B RP3beta         300   |
   |-- 1C SASRec/2-tower  300   |-> union (~700-900) -> LambdaMART -> calibrate, MMR, caps -> slate
   |-- 1D text/tags       150   |                                          ^
   |-- 1E audio->CF       150 --|                     bandit picks (cluster, discovery level)
                                                       player events ------|
```

**Interaction weight.** For user or playlist $u$ and item $i$:

$$x_{ui}=\log(1+n_{ui})\cdot 2^{-\Delta t_{ui}/h}\cdot \omega_{src}$$

Use $h=180$ days for long-term channels. Set $\omega$ to 1.0 for playlists, 0.6 for sessions and 0.3 for user-level histories, then tune on validation. Split sessions at a 30-minute gap.

### 3.1 Stage 1: candidate retrieval

#### 1A. Popularity-debiased EASE^R

EASE^R minimises $\|X-XB\|_F^2+\lambda\|B\|_F^2$ subject to $\mathrm{diag}(B)=0$, with this closed form:

$$P=(X^\top W X+\Lambda)^{-1},\qquad B=I-P\,\mathrm{diagMat}(1\oslash \mathrm{diag}(P))$$

- **Row weight** $W_{uu}=|u|^{-\rho}$ stops very long histories from dominating. Start at $\rho=0.5$.
- **Item ridge** $\Lambda=\lambda I+\delta\,\mathrm{diag}(X^\top WX)$ regularises popular source items more.

**Useful identity, checked numerically to 1e-16 [M].** Solving on column-scaled data $\tilde X=XD^{-a}$ with plain ridge gives $\tilde B=D^{a}BD^{-a}$, where $B$ is the solution on $X$ with ridge $\lambda D^{2a}$. BM25 or IPS-style column weighting is therefore *an item-specific ridge plus an output rescale*. It follows that:

1. Implement column debiasing once, as $\Lambda$. Do not also reweight the columns.
2. Apply the output discount $s_{uj}\leftarrow s_{uj}\,p_j^{-\gamma}$ at serving, where it stays tunable without a refit.

```python
def ease(X, lam=500., delta=0.3, user_pow=0.5):
    n_u = np.maximum(np.asarray((X > 0).sum(1)).ravel(), 1)
    Xw = sp.diags(n_u ** (-user_pow / 2)).dot(X).astype(np.float32).tocsr()
    G = np.asfortranarray((Xw.T @ Xw).toarray(), dtype=np.float32)
    d = np.diag(G).copy()
    G[np.diag_indices_from(G)] = d * (1 + delta) + lam
    c, info = lapack.spotrf(G, lower=1, overwrite_a=1); assert info == 0, info
    P, info = lapack.spotri(c, lower=1, overwrite_c=1); assert info == 0, info
    P = np.tril(P); P += np.tril(P, -1).T
    B = P / -np.diag(P)[None, :]
    np.fill_diagonal(B, 0.)
    return B
```

**Limits.** Time grows as $n^3$ and memory as $n^2$. Extrapolating from 20K items, 30K needs about 40 s. Dense storage is 3.6 GB per copy at 30K and 6.4 GB at 40K. **Cap EASE at the top 30K items**, keep the top 500 weights per row, and leave the tail to 1B, 1D and 1E.

**Tuning:** $\lambda\in\{50,150,500,1500,5000\}$, $\delta\in\{0,.1,.3,1\}$, $\rho\in\{0,.5,1\}$, $\gamma\in[0,.5]$.

#### 1B. RP3beta

A three-step random walk with a popularity penalty on the destination:

$$W_{ij}=\frac{1}{d_j^{\beta}}\sum_u\left(\frac{x_{ui}}{d_i}\right)^{\alpha}\left(\frac{x_{uj}}{d_u}\right)^{\alpha}$$

It stays sparse, so it covers the full catalogue. Store the top 200 neighbours per item. Search $\alpha\in[0.4,1.2]$ and $\beta\in[0,1]$.

Each serving profile uses its own $\beta$: the value with the best NDCG for "familiar", and the largest value that keeps at least 90% of that NDCG for "discovery".

```python
def rp3beta(X, alpha=0.8, beta=0.6, topk=200, block=2000):
    X = X.astype(np.float32).tocsr()
    pop = np.maximum(np.asarray(X.sum(0)).ravel(), 1)
    Pui = sp.diags(1 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)).dot(X).tocsr()
    Piu = sp.diags(1 / pop).dot(X.T).tocsr()
    Pui.data **= alpha; Piu.data **= alpha
    pen, rows = pop ** -beta, []
    for s in range(0, X.shape[1], block):
        W = (Piu[s:s+block] @ Pui).toarray() * pen
        W[np.arange(W.shape[0]), np.arange(s, s + W.shape[0])] = 0
        k = min(topk, W.shape[1] - 1)
        idx = np.argpartition(-W, k, axis=1)[:, :k]
        v = np.take_along_axis(W, idx, 1)
        r = np.repeat(np.arange(W.shape[0]), k)
        rows.append(sp.csr_matrix((v.ravel(), (r, idx.ravel())), shape=W.shape))
    W = sp.vstack(rows).tocsr(); W.eliminate_zeros(); return W
```

For 200K items, use `block=500`. A 2,000-row dense block needs 1.6 GB, and `argpartition` adds an int64 index array twice that size.

#### 1C. Neural sequential and collaborative models

**Primary model: causal SASRec**

| Setting | Value |
|---|---|
| Item vocabulary | 100K, with a tail bucket per artist |
| Width, layers, heads, FFN | 256, 2, 4, 1024, pre-norm, GELU |
| Sequence length | 100 events, with learned positions |
| Extra inputs | Time-gap bucket (16), action type (complete, partial, skip, like), hour of day |
| Output | L2-normalised, tied item embeddings, $\tau=0.07$ |
| Dropout | 0.2 |
| Optimiser | AdamW 1e-3, weight decay 0.01, 1K warm-up steps, cosine decay, gradient clip 1.0 |
| Negatives | 2,048 shared per batch: 50% in-batch unigram, 50% uniform |
| Budget | 20K steps, about 2 hours at the measured 353 ms/step |

**Loss: sampled softmax with a tunable logQ coefficient**

$$\mathcal L=-\log\frac{e^{s_+-c\log q_+}}{e^{s_+-c\log q_+}+\sum_{k}e^{s_k-c\log q_k}},\qquad s=\frac{\cos(z,e)}{\tau}$$

With negatives drawn from $q$, the optimum is

$$s^*_i=\log p(i\mid h)-(1-c)\log q_i+\text{const}$$

So **$c$ is a popularity control**. $c=1$ learns the true next-item probability, popularity included. $c=0$ learns a PMI-like score that favours the long tail. A simulation recovered this optimum with correlation above 0.99 at $c=0$, 0.5 and 1 [M].

Train with $c=1$ and debias at serving. Using $c=0$ *and* a serving penalty removes popularity twice.

```python
def sampled_softmax(z, pos, neg, emb, logq, tau=0.07, c=1.0):
    z = F.normalize(z, dim=-1)
    ep, en = F.normalize(emb(pos), dim=-1), F.normalize(emb(neg), dim=-1)
    lp = (z * ep).sum(-1, keepdim=True) / tau - c * logq[pos][:, None]
    ln = z @ en.T / tau - c * logq[neg][None]
    ln = ln.masked_fill(pos[:, None] == neg[None], -1e9)      # accidental hits
    y = torch.zeros(len(z), dtype=torch.long, device=z.device)
    return F.cross_entropy(torch.cat([lp, ln], 1), y)
```

`logq` must be the log-probability under the *actual mixture* ($0.5\,q_{uni}+0.5/|I|$), not raw popularity.

**Skips.** Feed skipped tracks as inputs with a skip action, but do not use them as positive targets. Once skip data exists, add $0.1\cdot\mathrm{softplus}(s_{skip}-s_+)$.

**Ablation: gSASRec.** Negative sampling makes SASRec overconfident, which gSASRec corrects with a generalised BCE loss [P]. For $k$ negatives, $\alpha=k/(|I|-1)$ and $\beta=\alpha\left(t(1-1/\alpha)+1/\alpha\right)$. Start at $t=0.75$ with 256 negatives.

**Other collaborative models**

| Model | Specification | Decision |
|---|---|---|
| Two-tower | User: attention-pooled history, 512→256→128. Item: ID 128 + artist 64 + tag SVD 128 + audio 128, →384→128. ID dropout 0.2 | **Build.** It gives the shared 128-d space, and ID dropout trains the cold path |
| iALS | d=128–256, tuned $\alpha_0$ and $\lambda$ | **Build as a baseline.** Tuned iALS is highly competitive [P] |
| Mult-VAE | 30K→600→200→600→30K, multinomial likelihood, KL annealed to 0.2, input dropout 0.5 | Optional. Likely redundant with EASE |
| LightGCN | 3 layers, d=64 | **Skip in Phase 2.** Overlaps with RP3beta, and sparse operations on MPS are a known risk |

**Expect no automatic win from neural models.** On Yambda-50M Listen+ [P] (BPR and MostPop rows omitted):

| Model | NDCG@10 | Recall@100 | Coverage@100 |
|---|---|---|---|
| ItemKNN | **0.0781** | **0.1297** | **0.0874** |
| SASRec | 0.0748 | 0.1026 | 0.0310 |
| iALS | 0.0407 | 0.0808 | 0.0156 |
| Recency-weighted popularity | 0.0260 | 0.0479 | 0.0002 |
| SANSA (sparse approximation of EASE) | 0.0069 | 0.0137 | 0.0730 |

SASRec leads ItemKNN on Recall@100 at 500M interactions (0.1240 vs 0.1049). For *likes*, recency-weighted popularity had the best NDCG@10 at every scale. **ItemKNN and DecayPop are therefore mandatory baselines.** SANSA's poor score is a warning about approximating EASE over a large catalogue.

#### 1D. Cultural and metadata retriever

One document per track: artist tags (weight 3), track tags (2), playlist titles containing it (2), related-artist names (1), and decade, country and label (1).

- TF-IDF with sublinear term frequency and `min_df=5`, then truncated SVD to 128 dimensions, then L2 normalisation.
- Query with the cluster's weighted mean vector. A prompt such as "rainy late-night drive" uses the same path.
- Build titles and tags from the training period only.
- CLAP's text encoder is an optional second route for free-text prompts.

#### 1E. Audio-to-CF cold-start mapper

Let $a_i$ be the audio embedding and $v_i$ the two-tower or iALS item vector.

**Baseline, always run first:** ridge regression, $M=(A^\top A+\lambda I)^{-1}A^\top V$.

**Neural mapper:** LayerNorm → 512 → GELU → dropout 0.2 → 256 → GELU → 128 → L2 normalise.

$$\mathcal L=\underbrace{1-\cos(f(a_i),v_i)}_{\text{alignment}}+0.5\underbrace{\left(-\log\frac{e^{\cos(f(a_i),v_i)/\tau}}{\sum_{j}e^{\cos(f(a_i),v_j)/\tau}}\right)}_{\text{InfoNCE, }\tau=0.07},\qquad \text{weight}_i=\min(1,\ n_i/50)$$

Train only on items with at least 20 interactions, because rarer CF targets are mostly noise. Predict direction only, since vector *norm* mainly carries popularity, which audio cannot know.

**Blend from warm to cold:**

$$\hat v_i=\kappa_i\,v_i+(1-\kappa_i)\,f(a_i),\qquad \kappa_i=\frac{n_i}{n_i+k_0},\ k_0\approx 20$$

EASE has no row for a new item. Give it one through its nearest warm neighbours in mapped space: $s_{u,new}=\sum_{k\in N(new)}w_k\,s_{u,k}$.

**Set expectations from published results [P].** In a 2026 comparison on natural cold items, using KNN over pretrained audio:

| Embedding | HitRate@20 | NDCG@20 |
|---|---|---|
| MusiCNN | 0.2662 | **0.0496** |
| MERT | **0.2829** | 0.0320 |
| MFCC | 0.2423 | 0.0247 |
| MuQ | 0.1726 | 0.0191 |

Candidates were only 589 cold items, and the authors note the results are unstable. MFCC lands close to several foundation models, so **start with the cheap Onion MusiCNN features** and add a large encoder only if it wins.

**The baseline to beat is the artist mean.** For a new track by a known artist, the average CF vector of that artist's other tracks is hard to beat. Report *new track, known artist* and *new artist* separately. Audio should earn its place on the second.

### 3.2 Stage 2: learned hybrid ranker

**Model:** LightGBM LambdaMART, `lambdarank_truncation_level=50`, 63 leaves, learning rate 0.05, `min_data_in_leaf=100`, early stopping on validation NDCG@10. Fall back to reciprocal rank fusion, $\sum_c 1/(60+r_c)$, which is also the baseline the ranker must beat.

| Feature group | Features |
|---|---|
| Channel | Per-channel within-query rank and z-score, retrieved flag, number of channels agreeing |
| Affinity | Cosine to cluster centroid and medoid, maximum cosine to the last 5 tracks |
| Popularity | $\log p_i$ at cutoff, 30-day trend, gap from the user's usual popularity |
| Artist | Artist plays, days since last play, new-artist flag |
| Content | Tag cosine, audio cosine, tempo, key and energy difference, release year gap |
| Reliability | $\log(1+n_i)$, $\kappa_i$, missing-feature flags |

**Leak-free stacking**

```text
fit A: base models on [t0, t1)      -> score candidates for targets in [t1, t2)
fit R: ranker on those scores       -> 80% of val users train, 20% early-stop
fit B: refit base models on [t0, t2), same hyperparameters -> score test [t2, t3)
eval : ranker R on fit-B scores, once
```

Training the ranker on scores from base models that already saw the targets makes EASE look near-perfect, and its weight then collapses in production. Use ranks and per-query z-scores as features, because raw scores shift between fit A and fit B.

**Serving warm and cold items with one model.** On 20% of training rows, blank every CF feature and set the missing flags. The ranker then learns how to score from content alone. Labels are still biased towards warm items, so also **reserve 1–2 of 30 slots for cold or uncertain tracks**. Otherwise they never collect feedback.

### 3.3 Stage 3: slate construction

#### 3.3.1 Taste-cluster decomposition

1. Take the user's top 500 items by $x_{ui}$, as L2-normalised two-tower vectors.
2. Run Ward clustering for $K\in[2,8]$.
3. Choose the $K$ with the best silhouette whose bootstrap stability (adjusted Rand index over 20 resamples) is at least 0.6. If none qualifies, use $K=1$.
4. Fold clusters holding under 5% of listening weight into an "explore" pool.
5. Represent each cluster by its **three medoids** plus its centroid, and name it by its top TF-IDF tags.
6. Run Stage 1 once per cluster, with the profile restricted to that cluster.

For a blended mix, allocate slots with Steck-style calibration. Let $p$ be the user's cluster distribution and $q(S)$ the slate's, smoothed as $\tilde q=0.99q+0.01p$. Then maximise greedily:

$$(1-\mu)\sum_{i\in S}s_i-\mu\,\mathrm{KL}(p\,\|\,\tilde q(S))$$

#### 3.3.2 Discovery knob

One control, $\theta\in[0,1]$, sets everything:

| Parameter | $\theta=0$ familiar | $\theta=0.5$ | $\theta=1$ discovery |
|---|---|---|---|
| Popularity exponent $\gamma$ | 0 | 0.2 | 0.4 |
| Maximum share already heard | 70% | 35% | 0% |
| Minimum share of new artists | 0% | 30% | 70% |
| Reserved cold slots per 30 | 0 | 1 | 3 |

$$s'_i=\mathrm{z}(s_i)-\gamma\,\mathrm{z}(\log p_i)$$

**Debias in one place.** Popularity can be removed in EASE's ridge, RP3beta's $\beta$, the logQ coefficient, the ranker and this knob. Tune the retrieval settings for recall, then make this the only user-facing control.

#### 3.3.3 Diversity

$$i^*=\arg\max_{i\notin S}\ \lambda s_i-(1-\lambda)\max_{j\in S}\cos(e_i,e_j),\qquad \lambda=0.75$$

Hard limits per 30 tracks: at most 2 per artist, 1 per album and 1 version of a song, with at least 4 tracks between repeats of an artist. For seeded radio, allow 3 tracks (10%) from the seed artist, against the 23.8% measured on YTM. **Relax the gap before the caps** if candidates run out.

```python
def mmr(score, emb, artist, album, K=30, lam=0.75, cap_artist=2, cap_album=1, gap=4):
    s = (score - score.min()) / (np.ptp(score) + 1e-9)
    E = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    chosen, red, live, na, nb = [], np.zeros(len(s)), np.ones(len(s), bool), {}, {}
    while len(chosen) < K and live.any():
        recent = {artist[j] for j in chosen[-gap:]}
        ok = live & np.array([a not in recent for a in artist])
        if not ok.any(): ok = live
        i = int(np.argmax(np.where(ok, lam * s - (1 - lam) * red, -np.inf)))
        chosen.append(i); live[i] = False
        na[artist[i]] = na.get(artist[i], 0) + 1; nb[album[i]] = nb.get(album[i], 0) + 1
        if na[artist[i]] >= cap_artist: live &= np.array([a != artist[i] for a in artist])
        if nb[album[i]] >= cap_album: live &= np.array([b != album[i] for b in album])
        red = np.maximum(red, E @ E[i])
    return chosen
```

#### 3.3.4 Contextual bandit

**Keep the action space small.** One listener might produce 50 events a day, so a bandit over tracks will never converge. The arms are *(taste cluster, discovery level)* with $\theta\in\{0,.5,1\}$, giving at most 24 arms. They share one linear model with $d\le 20$ features: cluster mass, $\theta$, hour as sine and cosine, weekend, time since the last session, recent skip rate, and $\theta\times$ skip rate.

**Reward per track**

| Event | Reward |
|---|---|
| Like, save or add to playlist | +1.0 |
| Played at least 80% | +0.6 |
| Played at least 30 s, under 80% | +0.2 |
| Skipped before 30 s | −0.5 |
| Dislike | −1.0 |
| Session ended or app closed mid-track | Censored, not counted |

These weights are starting values [I]. Fit them later so that per-session reward predicts returning the next day. Audit "played 80%" separately, because background listening inflates it.

**Thompson sampling with forgetting.** $\theta_t\sim\mathcal N(A^{-1}b,\,A^{-1})$, with:

$$A\leftarrow gA+(1-g)A_0+\sigma^{-2}\phi\phi^\top,\qquad b\leftarrow gb+\sigma^{-2}r\phi,\qquad g=0.995$$

```python
class LinTS:
    def __init__(s, d, sigma2=0.25, prior=1.0, decay=0.995):
        s.A0 = np.eye(d) / prior; s.A = s.A0.copy(); s.b = np.zeros(d); s.s2, s.g = sigma2, decay
    def sample(s, rng):
        L = np.linalg.cholesky(s.A)
        return np.linalg.solve(s.A, s.b) + np.linalg.solve(L.T, rng.standard_normal(len(s.b)))
    def choose(s, Phi, rng, mc=200):                      # returns arm and its propensity
        a = int(np.argmax(Phi @ s.sample(rng)))
        wins = np.bincount([int(np.argmax(Phi @ s.sample(rng))) for _ in range(mc)], minlength=len(Phi))
        return a, (wins[a] + 1) / (mc + len(Phi))
    def update(s, phi, r):
        s.A = s.g * s.A + (1 - s.g) * s.A0 + np.outer(phi, phi) / s.s2
        s.b = s.g * s.b + phi * r / s.s2
```

LinUCB ($\phi^\top\hat\theta+\alpha\sqrt{\phi^\top A^{-1}\phi}$) is an ablation only. It is deterministic, so its logs have no usable propensities.

**Log from the first play:** context, eligible arms, chosen arm, propensity, slate, position and model version. New policies can then be scored offline with self-normalised IPS:

$$\hat V=\frac{\sum_t w_t r_t}{\sum_t w_t},\qquad w_t=\frac{\pi_{new}(a_t\mid x_t)}{\pi_{log}(a_t\mid x_t)}$$

**We must own the player.** YTM history through `ytmusicapi` does not, as far as I know, expose played duration or skips [R]. Use a small local web page with the YouTube IFrame player and log its events. Without it there is no bandit.

### 3.4 Memory plan for 16 GB

| Process | Budget | Rule |
|---|---|---|
| EASE fit | 8 GB peak | Run alone, never beside MPS training |
| SASRec training | 5 GB MPS | Keep the total under 10 GB to avoid swap |
| Audio embedding | 3 GB | Batch job, cached to disk |
| Serving | under 2 GB | Sparse EASE, sparse RP3beta, float16 embeddings, brute-force top-K |

At 200K × 128 dimensions, brute-force search is one 25.6M-weight matrix product, so **no vector database is needed**. MPS has no float64. The base environment has a November 2024 PyTorch nightly, so pin a stable release in a project `uv` environment.

---

## 4. Benchmark protocol

### 4.1 Splits

**Primary: global temporal split on ListenBrainz**

| Period | Dates | Use |
|---|---|---|
| Train | 2024-09-01 to 2026-09-14 | Base models, fit A |
| Gap | 1 day | Prevents a session from spanning the boundary |
| Validation | 2026-09-16 to 2026-10-30 | Hyperparameters and ranker |
| Gap | 1 day | |
| Test | 2026-11-01 to 2026-12-14 | **Opened once per frozen system** |

Leave-one-out splits are not allowed, because they let a model learn from other users' future.

**Tasks**

| Task | Input | Target |
|---|---|---|
| T1 Next session | History before the cutoff | Tracks in the first test session |
| T2 Discovery | History before the cutoff | Test tracks the user had **never** played |
| T3 Continuation | First $k\in\{1,5,10\}$ tracks of a held-out playlist or session | The rest |
| T4a Cold track | Same as T2 | Tracks with no training plays, by a known artist |
| T4b Cold artist | Same as T2 | Tracks whose artist has no training plays |

**T2 is the headline task.** T1 is dominated by replays, so "play it again" scores well. Because natural cold items may be scarce, also hold out all tracks from a random 5% of artists.

### 4.2 Leakage checklist

- [ ] Versions merged *before* splitting
- [ ] Popularity, tags, playlist titles and TF-IDF vocabulary built from training data only
- [ ] No ListenBrainz similarity API output in any offline feature
- [ ] Ranker trained on out-of-time base scores
- [ ] Cold items absent from the Gram matrix, item embeddings and mapper targets
- [ ] Held-out playlists de-duplicated against training (Jaccard similarity above 0.8 removed)
- [ ] **Canary:** shuffled training labels must fall to the random baseline
- [ ] **Canary:** any model at more than twice ItemKNN's NDCG is treated as a leak until explained

### 4.3 Metrics

Rank against the **full catalogue**. Sampled metrics can reverse model order [R].

| Metric | Definition |
|---|---|
| NDCG@K | $\frac{1}{IDCG}\sum_{r\le K}\frac{rel_r}{\log_2(r+1)}$, for K = 10 and 50 |
| Recall@K | $\lvert top_K\cap T\rvert/\min(K,\lvert T\rvert)$ |
| R-Precision | $\lvert top_{\lvert T\rvert}\cap T\rvert/\lvert T\rvert$. Report MPD's artist-credit variant separately |
| Artist diversity | Unique artists / K |
| Novelty | $\frac1K\sum -\log_2 p(i)$, with $p$ from training |
| Vibe coherence | Mean pairwise cosine in an **independent** embedding |
| Coverage@50 | Share of the catalogue recommended to anyone |
| Cold Recall@50 | On T4a and T4b, against the full catalogue and among cold items only |
| Popularity lift | Mean $\log p$ of the slate minus that of the user's history |

- **Coherence must not use an embedding the ranker also uses**, or the system grades itself. If the mapper uses MusiCNN, measure with CLAP.
- Higher coherence is not always better. Compare it with real held-out playlists and aim for their interquartile range.
- Novelty is only meaningful at matched accuracy. Random recommendations score very well on it.

**Statistics.** Use a paired bootstrap over users (10,000 resamples) with 95% intervals, and Benjamini–Hochberg correction across models. Run three seeds for neural models. Report every metric by genre bucket and item-popularity decile.

### 4.4 Baselines and ablations

Baselines: Pop, DecayPop, ItemKNN (cosine and BM25), iALS, same-artist popular tracks, and reciprocal rank fusion.

Ablations: leave out one channel at a time, ranker vs fusion, one centroid vs clusters, and MMR on vs off. **Remove any channel whose absence costs less than 1% relative on both T2 NDCG and cold recall.**

### 4.5 Live head-to-head with YouTube Music

**Do not score YTM on our ListenBrainz holdout as the main result.** Our models trained on that population and YTM did not. The fair judge is the listener.

**Arms**

| Arm | Description |
|---|---|
| A | VibeEngine |
| B | YTM radio, anonymous |
| C | YTM radio, signed in as the listener. Needs their consent and is **the comparison that matches the complaint** |
| D | ItemKNN plus artist caps, to show whether the full system earns its complexity |

**Seeds.** 60 in total: 10 buckets of 6, each with 2 popular, 2 mid-tail and 2 long-tail tracks. Buckets: indie and alternative, hip-hop, electronic, pop, jazz, metal, South Asian film and indie, Afrobeat and African, Latin, and classical or ambient. Weight the final result by the listener's real genre mix.

**Procedure**

1. Fetch 50 tracks per seed twice, at least 24 hours apart. Store the raw JSON, library version, region and time.
2. Remove the seed and duplicates. Keep only tracks resolvable on YTM, and apply that filter to **every** arm.
3. **Automatic audit:** seed-artist share, unique artists, novelty, coherence, day-to-day overlap and non-ATV share. Report match rate too, since unmatched tracks are probably the obscure ones.
4. **Blind listening test:** play team-draft interleaved slates with source labels hidden, and log plays, skips and likes. Normalise loudness and hide any cue to the source.
5. Freeze both systems during the test, and randomise seed order.

**Sample size.** Comparing two arms needs **194 independent judgements** to detect a 60% win rate, or 85 to detect 65% (two-sided $\alpha=0.05$, 80% power). Tracks in one session are correlated, so bootstrap by session and count *sessions*, not tracks.

**Success criteria, fixed in advance**

- *Win:* A beats C with the lower 95% bound above 50%.
- *And:* A's skip-before-30 s rate is no more than 2 points worse.
- *And:* A beats D. If it does not, ship D.

A result from one listener shows it works for that listener. It does not show that VibeEngine is better than YTM in general.

---

## 5. Model split and hypotheses

### 5.1 Make the comparison clean

If each agent builds different models, a win could come from the model family, the implementation or the tuning effort. To separate them:

1. **One shared harness**, frozen before modelling, with hashed splits.
2. **Calibration:** both agents implement ItemKNN independently and must agree on NDCG@10 to within 1e-4.
3. **Equal budget:** 40 trials or 6 compute-hours per family, whichever comes first, on validation only.
4. **One test run** per frozen system, started by the harness.
5. **Cross-check:** each agent re-runs the other's best configuration from its config file.

Report results as "family X vs family Y", never as "agent X vs agent Y".

### 5.2 Assignment

| Gemini Neon (High): shallow, graph and cultural | Claude 5.6 (High): neural, cross-modal and policy |
|---|---|
| ItemKNN, DecayPop, iALS baselines | ItemKNN calibration copy |
| 1A EASE^R | 1C SASRec, gSASRec ablation |
| 1B RP3beta | 1C two-tower with ID dropout |
| 1D TF-IDF/SVD retriever | 1E ridge and MLP audio mapper |
| Identity table and data stream | Taste clusters, MMR, bandit, player events |

Shared: the evaluation harness, written by one and reviewed by the other, and the Stage 2 ranker, built only after both sets of channel scores are frozen.

### 5.3 Pre-registered hypotheses

| ID | Hypothesis | Confidence | Rejected if |
|---|---|---|---|
| H1 Warm accuracy | EASE^R or ItemKNN matches or beats SASRec on T2 NDCG@10 within the top 30K items | 70% | SASRec is more than 3% better and the interval excludes 0 |
| H2 Discovery | RP3beta has the best novelty and coverage among models within 10% of the best T2 NDCG | 75% | Another model in that band beats it on both |
| H3 Sequential flow | SASRec wins T1 and T3 when $k\ge5$, by at least 5% NDCG@10 | 65% | The gain is under 5% |
| H4 Short seeds | At $k=1$, item-to-item models beat SASRec | 70% | SASRec wins at $k=1$ |
| H5 Cold track, known artist | The artist mean is within 5% of the audio mapper | 65% | Audio is more than 5% better |
| H6 Cold artist | Audio plus tags beats tags alone by at least 10% on Recall@50 | 60% | The gain is under 10% |
| H7 Ensemble | LambdaMART beats the best single channel by 5–12% on T2 NDCG@10 | 80% | The gain is under 3% |
| H8 Clusters | For users with $K\ge3$, clustering improves T2 Recall@50 by at least 5% | 55% | No significant gain |

Confidence values are judgement [I].

H7 has support from the RecSys 2018 challenge: its winner used a two-stage architecture and reached 0.2241 R-precision and 0.3946 NDCG. The runner-up did not use two stages and scored 0.2234 and 0.3932 [P]. **Ensembling helps, but the margins at the top are small.**

### 5.4 Choosing the ensemble

1. Compute the overlap of *correct* hits between channels. Low overlap at similar recall is what makes a useful partner.
2. Start with the best single channel and add greedily while validation T2 Recall@500 rises by at least 1%.
3. Train the ranker on the surviving channels only.

Expected survivors: EASE^R, RP3beta, SASRec, and 1D plus 1E for cold items.

---

## 6. Build order and gates

| Gate | Deliverable | Pass condition | If it fails |
|---|---|---|---|
| G0 | Identity table | ≥95% match precision on 200 samples | Fix it before any modelling |
| G1 | Harness on Music4All-Onion | Calibration agrees to 1e-4, canaries pass | Stop |
| G2 | **Coverage check** | At least 70% of the listener's top 200 tracks have ≥20 ListenBrainz users | Lean on 1D and 1E, seek regional data, narrow the claim |
| G3 | Channels 1A–1E | EASE or RP3beta beats DecayPop on T2 | Check data and weights |
| G4 | Ranker | Beats rank fusion by ≥3% | Ship fusion |
| G5 | Slate and player | Caps hold, all events logged with propensities | No bandit |
| G6 | Live test | Section 4.5 criteria | Ship arm D or report the loss |

**Run G2 early.** It needs only the listener's history and popularity counts, and it predicts whether the project can succeed for them.

**Listener history.** Accept any of: a YTM library export, Google Takeout, Last.fm or ListenBrainz scrobbles, or the listener's own Spotify data export. The last includes milliseconds played, which gives real skip signal [R].

**Layout**

```text
vibe/ids.py          canonical_track, YTM resolution
vibe/data.py         streaming ingest, weights, sessions, splits
vibe/channels/       ease.py rp3beta.py sasrec.py two_tower.py text.py audio.py
vibe/rank.py         features, LambdaMART, rank fusion
vibe/slate.py        clusters, calibration, mmr, caps
vibe/bandit.py       LinTS, propensity log, SNIPS
vibe/eval.py         metrics, bootstrap, canaries
vibe/audit_ytm.py    live radio capture
vibe/player/         local IFrame page and event endpoint
```

**Channel contract**

```python
class Channel(Protocol):
    name: str
    def fit(self, train: Interactions, items: ItemTable, cutoff_ts: int) -> None: ...
    def retrieve(self, q: Query, k: int) -> list[tuple[int, float]]: ...   # track_id, score
```

`Query` holds the weighted profile, recent sequence, cluster ID, text and context. `fit` must raise an error if any row is later than `cutoff_ts`.

---

## Appendix A. Critical pitfalls

1. **Unmerged versions** hide coverage and create fake discoveries.
2. **Popularity removed several times** across EASE, RP3beta, logQ and the ranker.
3. **ListenBrainz API neighbours in offline evaluation** leak the test period.
4. **Ranker trained on in-sample base scores.**
5. **YTM radio used as a candidate source**, which invalidates the live test.
6. **Coherence scored with the ranker's own embedding.**
7. **T1 as the headline metric**, which rewards replaying known songs.
8. **A track-level bandit** for one user, or a bandit without logged propensities.
9. **Weak baselines.** Leaving out ItemKNN and DecayPop makes everything look good.
10. **The 107 GB dump saved to a disk with 113 GB free.**
11. **Claiming "as good as Spotify".** We have no Spotify arm. Claim only what the test measures.

## Appendix B. What was tested

The EASE, RP3beta, MMR and LinTS code above ran on synthetic data (3,000 users, 600 items, 12 clusters) [M]. The code blocks were then extracted from this document, run, and matched against the tested versions. The logQ optimum was checked separately in a 200-item simulation.

- EASE matched a per-column constrained ridge solution to 1.6e-7.
- On 500 held-out users, NDCG@10 was 0.389 for EASE, 0.363 for RP3beta and 0.112 for popularity.
- RP3beta had the highest novelty at 8.38 bits, against 8.17 for EASE.
- MMR respected all caps and the artist gap in the test case.
- LinTS (without decay) chose the best of four arms in 98% of its last 100 rounds.

These confirm that the code is correct. They say nothing about performance on real music data.

**Not tested:** the dump-streaming sketch, any training on real data, audio extraction, the two-tower model, the mapper, the ranker and the player.

## Appendix C. Sources

**Read during this work**

- Spotify Web API changes, Nov 2024: https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api
- Spotify developer access update, Feb 2026: https://developer.spotify.com/blog/2026-02-06-update-on-developer-access-and-platform-security
- Spotify for Developers update, Dec 2026: https://developer.spotify.com/blog/2026-12-08-updates-to-spotify-for-developers
- Spotify Developer Policy: https://developer.spotify.com/policy
- MetaBrainz datasets and licences: https://metabrainz.org/datasets/postgres-dumps
- ListenBrainz dumps and MLHD+: https://data.metabrainz.org/pub/musicbrainz/listenbrainz/
- Music4All-Onion: https://zenodo.org/records/15394646
- Yambda-5B: https://arxiv.org/abs/2505.22238 and https://huggingface.co/datasets/yandex/yambda
- Melon Playlist Dataset: https://mtg.github.io/melon-playlist-dataset/
- RecSys Challenge 2018 analysis: https://arxiv.org/abs/1810.01520
- Pretrained audio for music recommendation: https://arxiv.org/abs/2604.23077

**Abstract or search summary only**

- EASE^R: https://arxiv.org/abs/1905.03375
- Revisiting iALS: https://arxiv.org/abs/2110.14037
- gSASRec: https://arxiv.org/abs/2308.07192
- CoSeRNN: https://doi.org/10.1145/3383313.3412248
- Calibrated recommendations with contextual bandits, Spotify: https://arxiv.org/abs/2509.05460
- Algorithmic effects on diversity, Spotify: https://www.cs.utoronto.ca/~ashton/pubs/alg-effects-spotify-www2020.pdf
- Transformers in music recommendation, Google: https://research.google/blog/transformers-in-music-recommendation/
- MPD availability: https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge
- LFM-2b withdrawal: https://www.cp.jku.at/datasets/LFM-2b/
