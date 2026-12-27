# Project Log: Open Music Recommendation Engine (ASD-STE100)

This document explains what we did and how we did it. We write it in Simplified Technical English (ASD-STE100). We append new sections as we finish each stage of the work.

---

## 1. Goal of This Project

You want to know two things:

1. Can we run the recommendation algorithm of Spotify without Spotify?
2. Can we train our own model that works as well as Spotify and beats YouTube Music?

Both Gemini Neon (High) and Claude Opus 5.6 (High) work together on this project. We run all code on this Apple M4 computer with 16 GB of memory.

---

## 2. Phase 1: Architecture Design and Reality Check

Claude Opus 5.6 (High) wrote the technical design in `docs/architecture_blueprint.md`. We also checked public APIs and music datasets.

### What we found about Spotify

- We can run the same class of algorithms that Spotify uses. These methods are public.
- We cannot copy the trained weights or private user playlists of Spotify. Spotify does not share them.
- Since late 2024, Spotify blocked new apps from its recommendation and audio feature endpoints. Its rules also ban training models on Spotify data.
- Because of these rules, we do not use Spotify APIs or train on Spotify data.

### How our system works without Spotify

Our system uses three stages. We call this system **VibeEngine**.

1. **Stage 1 (Candidate Search):** Five models search 30,000 songs and select the best matches for a seed song or playlist.
   - **EASE^R:** A closed-form linear model that learns which songs appear together in playlists.
   - **RP3beta:** A graph walk model that finds songs three steps away in the playlist graph. It lowers the score of very popular songs to help discovery.
   - **Neural models (SASRec, Mult-VAE, Two-Tower):** Deep networks trained on the Apple M4 GPU. They learn song order and hidden taste patterns.
   - **Cultural text model:** A text search model that reads playlist titles, genres, and artist names.
   - **Audio cold-start model:** A network that maps raw audio embeddings into the playlist space for brand-new songs.
2. **Stage 2 (Ranker):** A hybrid ranker combines the scores from all Stage 1 models into one ranked list.
3. **Stage 3 (Slate and Bandit):**
   - **Taste clusters:** The system splits a mixed listening history into separate moods, like Daily Mixes.
   - **Discovery knob:** One slider controls the balance between familiar songs and deep cuts.
   - **Diversity filter (MMR):** Hard rules stop one artist from filling the queue.
   - **Contextual bandit (LinTS):** A simple online learner chooses the best mood and discovery level from user skips and likes.

---

## 3. Phase 2: Open Dataset and Leakage Check

We built a clean dataset in `data/processed/` with zero Spotify training data.

### How we built the dataset

1. We downloaded 16,732 public CC0 playlists from Deezer (`LeData/media-metadata-deezer-playlists`).
2. We removed duplicate playlists by ID and by track list. This left 16,136 unique playlists.
3. We normalized artist names and song titles. We stripped text in brackets, such as `(Remaster)` or `(feat. ...)`, so duplicate versions merge into one song.
4. We grouped all playlists by creator ID before splitting. One creator never appears in both training and test splits.
   - **Train split:** 10,642 playlists (30,000 catalog songs, 8,995 artists, 791,462 playlist-song pairs).
   - **Validation split:** 1,076 playlists for tuning models.
   - **Test split:** 959 playlists kept locked for the final test.
5. We also kept 3,165 external playlists from the public MPD dataset for a zero-shot check only. No model trains on them.

### Leakage check and fix

We wrote `src/check_leakage.py` to test for hidden data leaks.

- First, we checked a random model on the validation split. It scored `0.0035` on `NDCG@10` (near zero, as expected).
- Second, we checked if any validation or test playlist copied more than 80% of a training playlist.
- We found 43 near-duplicate playlists in validation and 37 in test.
- We wrote `src/filter_neardups.py` and removed all 80 near-duplicates. The strict splits now have 1,033 validation playlists and 922 test playlists.
- After this fix, our `ItemKNN` score dropped from `0.3328` to `0.3117`. Removing those duplicates prevented a false 2.1-point gain.

---

## 4. Phase 3: Live Audit of YouTube Music Radio

Before we judge our models, we measured the real YouTube Music radio algorithm. We ran `src/audit_ytm_live.py` on 24 diverse seed songs across 8 genres (Indie, Hip-Hop, Electronic, Rock/Metal, Pop, Jazz/Soul, Global/Latin, and Acoustic/Chill).

For each seed song, we called the live YouTube Music radio twice and recorded 30 tracks each time.

### What we measured on live YouTube Music

- **No video bleed:** 98.1% of returned tracks were official audio tracks (`ATV`), not random videos.
- **High artist repetition:** The seed artist took **26.3%** of the first 10 songs. On average, the most repeated artist appeared **6.67 times** in 30 songs.
- **Very high staleness:** Two calls on the same seed song returned **96.7%** identical songs.
- **Mainstream bias:** The average novelty score was **13.56 bits**. This is about 1 bit lower (roughly 2x more mainstream) than our discovery-tuned models.

This audit proves that the main problems of YouTube Music radio are repetition, staleness, and mainstream bias.

---

## 5. Phase 4: Classical, Graph, and Text Models (Gemini Neon High)

Gemini Neon (High) trained and tuned Model Family A in `src/models_neon.py` and `src/fix_ease_and_ials.py`. All models ran on the strict 1,033-playlist validation split.

We test two tasks on each playlist:
- **Seed 5:** Given the first 5 songs of a playlist, predict the remaining songs.
- **Seed 1 (Song Radio):** Given only 1 song, predict the rest of the playlist.

### Bug we caught and fixed

In our first `EASE^R` run, the score was `0.0223` (worse than Popularity). We checked the matrix solve and found a NumPy indexing bug. `rhs[s:e, np.arange(bs)] = 1.0` filled an entire square block with ones instead of only the diagonal. We fixed it to `rhs[np.arange(s, e), np.arange(bs)] = 1.0`. After the fix, `EASE^R` jumped from `0.0223` to **`0.3376`** and became our best single model.

### Validation results for Model Family A (Strict Val, 1,033 playlists)

| Model | Seed-5 NDCG@10 | Seed-5 Recall@50 | R-Precision | Artist Div@10 | Novelty@10 (bits) | Coverage@50 | Seed-1 Hit@10 |
|---|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0316 | 0.0143 | 0.0111 | 1.000 | 11.24 | 0.002 | 17.8% |
| Cultural Text TF-IDF | 0.2737 | 0.2131 | 0.1409 | 0.740 | 14.48 | 0.526 | 64.5% |
| BM25-SVD (256-dim) | 0.2796 | 0.2255 | 0.1455 | 0.729 | 14.73 | 0.676 | 65.9% |
| iALS (128-dim) | 0.2862 | 0.2260 | 0.1493 | 0.746 | 14.57 | 0.598 | 68.5% |
| ItemKNN-BM25 | 0.3117 | 0.2414 | 0.1644 | 0.715 | 14.46 | 0.588 | 67.3% |
| RP3beta (a=0.75, b=0.15) | 0.3300 | 0.2509 | 0.1704 | **0.768** | 14.03 | 0.493 | 71.1% |
| **EASE^R (rho=0.5, lam=50, d=0.3)** | **0.3376** | **0.2513** | **0.1734** | 0.734 | 13.64 | 0.481 | **73.6%** |

Key lessons from Phase 4:
- **EASE^R** with playlist-length weighting and item-specific ridge (from the design of Claude 5.6) beat `ItemKNN-BM25` by **8.3%** on `NDCG@10`.
- **RP3beta** came very close (`0.3300`) with higher artist diversity (`0.768`) and higher novelty (`14.03` bits).
- **BM25-SVD** reached the highest catalog coverage (`67.6%`) and gave us a dense 256-dim taste space.

---

## 6. Phase 5: Real-Audio Cold-Start Experiment

New songs have zero playlist history. Collaborative models cannot recommend them. To solve this without Spotify, we tested a cross-modal audio mapper in `src/audio_coldstart.py`.

### How we got open audio embeddings

1. We tried fetching 30-second previews from the iTunes API first, but parallel requests hit a rate limit (`HTTP 429`).
2. Instead, we used **Music4All-Onion** (open CC BY 4.0 license). It gives precomputed 768-dim **MAEST** audio-transformer embeddings.
3. We matched **10,252 songs** from Music4All-Onion directly to our 30,000-song catalog.
4. We kept 8,727 songs with strong playlist history (`>= 12` playlists) and split them strictly:
   - **Warm Train / Val:** 6,889 / 765 songs to train the audio-to-playlist mapper.
   - **Cold Track, Known Artist (350 songs):** New songs by artists already in training.
   - **Cold New Artist (723 songs across 250 artists):** Songs by artists that the model never saw in training.

### Results of the cold-start experiment

We trained Ridge and neural MLP (Cosine + InfoNCE loss) models to project raw audio embeddings and genre tags into our 256-dim playlist space.

**Task A: Cold Track, Known Artist (350 unseen songs)**
- Random guess: `Playlist Cold R@10 = 3.2%`, `R@50 = 14.8%`
- Pure MAEST Audio MLP (sound only, zero metadata): **`R@10 = 37.0%`** (11.6x random), `R@50 = 65.5%`
- Artist-Mean baseline (average of that artist's other songs): **`R@10 = 49.3%`**, `R@50 = 77.6%`
- **Artist-Mean + Audio MLP blend:** **`R@10 = 50.7%`**, **`R@50 = 80.1%`**, `NDCG@10 = 0.3145` (best overall)

**Task B: Cold New Artist (723 songs from 250 unseen artists)**
- Random guess: `Playlist Cold R@10 = 1.6%`, `R@50 = 8.0%`
- Pure MAEST Audio Ridge (sound only): **`R@10 = 19.9%`** (12.3x random), `R@50 = 47.3%`
- Tags-Only MLP: `R@10 = 27.7%`, `R@50 = 56.8%`
- **Audio + Tags MLP:** **`R@10 = 28.4%`**, **`R@50 = 60.3%`** (+6.0% relative over tags alone)

Key lessons from Phase 5:
- For a known artist, the artist mean beats raw audio alone. Blending audio with the artist mean works even better.
- For a brand-new artist with no history, raw audio alone achieves **12.3x random recall**, and adding audio to genre tags improves `Recall@50` by **6.0%**.

---

## 7. Next Steps (In Progress)

Right now, **Claude Opus 5.6 (High)** is training three deep neural models on the Apple M4 GPU (`SASRec`, `Mult-VAE`, and `Two-Tower`) and writing the Stage 3 taste-clustering, MMR diversity, and LinTS bandit code. We will append those results next.

---

## 7. Phase 6: Deep Neural Models and Slate Policy (Claude Opus 5.6 High)

Claude Opus 5.6 (High) trained three deep neural models on the Apple M4 GPU (`src/models_claude.py`) and built the Stage 3 slate and bandit engine (`src/slate_and_bandit.py`).

### Calibration check

First, Claude re-ran `ItemKNN-BM25` on the shared evaluation harness. It matched Neon's score to four decimals (`0.3117` on Seed-5 `NDCG@10`). This proved both model families used the exact same benchmark.

### Validation results for Model Family B (Strict Val, 1,033 playlists)

Claude ran two full rounds of neural training on the M4 GPU.

| Model (Best Validation Run) | Seed-1 NDCG@10 | Seed-5 NDCG@10 | Seed-5 Recall@50 | Seed-Half NDCG@10 | Next-5 Hit@10 (S5) | Artist Div@10 (S5) |
|---|---|---|---|---|---|---|
| **SASRec** (SVD-init, last+mean) | **0.3057** | 0.3339 | 0.2528 | 0.2894 | **0.4598** | 0.752 |
| **Mult-VAE** (seed-input, row norm) | 0.2752 | 0.3221 | 0.2397 | 0.2768 | 0.4124 | **0.791** |
| **Two-Tower** (ID+artist+text, drop 0.3) | 0.3005 | **0.3349** | **0.2559** | **0.2987** | 0.4434 | 0.762 |
| *Neon EASE^R (reference)* | *0.2969* | *0.3376* | *0.2513* | *0.2963* | *0.4560* | *0.734* |
| *Neon RP3beta (reference)* | *0.2900* | *0.3300* | *0.2509* | *0.2946* | *0.4511* | *0.768* |

Key lessons from Phase 6:
- **No single model wins every task:** `SASRec` beat `EASE^R` on single-song radio (`Seed-1`: `0.3057` vs `0.2969`) and on immediate next-5 hit rate. `Two-Tower` beat `EASE^R` on `Seed-Half` (`0.2987` vs `0.2963`) and `Seed-5 Recall@50` (`0.2559` vs `0.2513`). `EASE^R` led slightly on `Seed-5 NDCG@10` (`0.3376`). `Mult-VAE` gave the highest artist diversity (`0.791`).
- **Combining Neon and Claude models creates a big jump:** A simple Reciprocal Rank Fusion (RRF) of Neon (`EASE^R`, `RP3beta`) and Claude (`SASRec`, `Mult-VAE`, `Two-Tower`) jumped to **`0.3555`** on Seed-5 `NDCG@10` (+5.3% over `EASE^R`) and **`0.3223`** on Seed-1 `NDCG@10` (+8.6% over `EASE^R`).

### Stage 3 Slate and Bandit Self-Tests (`src/slate_and_bandit.py`)

Claude implemented and verified all four Stage 3 components:
1. **Taste-cluster decomposition:** On 12 random 3-genre users, Ward clustering recovered the true genres with a mean Adjusted Rand Index of **0.834** (and **1.000** on a Salsa / Black Metal / K-Pop test user). It auto-named each cluster into mixes like *Salsa & Cumbia Mix* and *Black Metal & Thrash Mix*.
2. **KL-calibrated slate:** Blended mixes matched the listener's true taste split within `0.013` total variation distance.
3. **MMR diversity filter:** Ran in **2 ms** per radio and held all hard caps (max 2 songs per artist, max 1 per album, min gap of 4 songs between repeats).
4. **LinTS contextual bandit:** Cut regret per step from `0.161` to `0.045` (against `0.341` for uniform random). With forgetting (`g = 0.995`), it adapted 3x faster after a sudden taste shift. Offline SNIPS evaluation recovered true policy values from the JSONL propensity log.

---

## 8. Phase 7: Hybrid Ranker and Locked Test Results

We built `src/hybrid_ranker.py` to combine all seven Stage 1 models into one Stage 2 ranker.

- **Neon models (4):** `EASE^R`, `RP3beta`, `ItemKNN-BM25`, and `Cultural-Text`.
- **Claude 5.6 models (3):** `SASRec` (Round 2 SVD-init), `Two-Tower` (Round 2), and `Mult-VAE`.

### How we trained Stage 2 without leakage

1. We split the strict validation set into 80% for ranker training (826 playlists) and 20% for early stopping (207 playlists).
2. For each query, we took the union of the top 180 candidates from all 7 models.
3. We computed 28 features per candidate: z-scores, rank scores, model agreement counts, artist match, track popularity, and embedding cosines.
4. We trained a **LightGBM LambdaMART** ranker (`artifacts/vibe_lambdamart.txt`, stopped at tree 79). Its top gain features came from both families (`sasrec_rrf30`, `sasrec_z`, `twotower_z`, `ease_z`, `ease_rrf30`, `svd_cos_mean`, `multvae_z`).
5. On macOS, multi-threaded LightGBM deadlocked with PyTorch OpenMP threads. We fixed this by setting `num_threads=1` and `OMP_NUM_THREADS=1`.

### Locked Test Results (922 unseen playlists, opened once)

We tested all models once on the untouched test split and ran 10,000-resample paired bootstrap confidence intervals.

| Model | Seed-1 NDCG@10 | Seed-5 NDCG@10 | Seed-5 Recall@50 | Seed-Half NDCG@10 | Artist Div@10 (S5) | Max Same Artist@10 (S5) |
|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0386 | 0.0362 | 0.0141 | 0.0312 | 1.000 | 1.00 |
| ItemKNN-BM25 | 0.2684 | 0.3315 | 0.2659 | 0.2942 | 0.705 | 3.30 |
| Mult-VAE (Claude) | 0.2757 | 0.3401 | 0.2671 | 0.2782 | 0.772 | 2.72 |
| RP3beta (Neon) | 0.2968 | 0.3520 | 0.2740 | 0.3130 | 0.752 | 2.91 |
| Two-Tower (Claude) | 0.3018 | 0.3438 | 0.2692 | 0.3062 | 0.744 | 2.94 |
| EASE^R (Neon) | 0.3069 | 0.3608 | 0.2723 | 0.3124 | 0.728 | 3.11 |
| SASRec (Claude) | 0.3099 | 0.3525 | 0.2762 | 0.3004 | 0.737 | 3.03 |
| Hybrid-RRF (Neon+Claude) | 0.3235 | 0.3752 | 0.2874 | 0.3211 | 0.739 | 3.01 |
| Hybrid-Blend (Neon+Claude) | 0.3174 | **0.3756** | 0.2878 | **0.3278** | 0.723 | 3.13 |
| **VibeEngine-LambdaMART** | **0.3281** | 0.3730 | **0.2896** | 0.3238 | 0.686 | 3.45 |
| **VibeEngine-MMR (theta=0.35)** | 0.2990 | 0.3519 | 0.2425 | 0.3076 | **0.846** | **1.82** |

Statistical gains (95% bootstrap CI):
- On **Seed-1 Radio**, `VibeEngine-LambdaMART` beat `EASE^R` by **+6.91%** (significant) and `ItemKNN-BM25` by **+22.24%** (significant).
- On **Seed-5** and **Seed-Half**, Neon+Claude hybrids beat `EASE^R` by **+4.1% to +4.9%** (significant).
- Adding **Stage 3 MMR** raised artist diversity from `0.686` to **`0.846`** and cut max artist repeats from `3.45` to **`1.82`**, with only a small accuracy trade-off.

### Zero-Shot Cross-Platform Test on Real Spotify Playlists (1,000 MPD playlists)

No model trained on Spotify data. We evaluated our frozen zero-Spotify models directly on 1,000 real Spotify playlists matched by normalized artist and title.

- **Spotify Seed-1 Radio (`NDCG@10`):** Popularity `0.0103` -> ItemKNN `0.1109` -> EASE^R `0.1279` -> Hybrid-RRF `0.1350` -> **VibeEngine-LambdaMART `0.1485`** (**+16.1%** over EASE^R, **+10.0%** over RRF, significant).
- **Spotify Seed-5 Continuation (`NDCG@10`):** Popularity `0.0103` -> ItemKNN `0.1245` -> EASE^R `0.1403` -> SASRec `0.1422` -> **Hybrid-RRF `0.1568`**, **VibeEngine-LambdaMART `0.1548`** (**+10.3%** over EASE^R, significant). Even with **Stage 3 MMR (`0.1484`)**, VibeEngine still beat raw `EASE^R` by **+5.8%** (significant) while keeping artist diversity at **`0.861`**.

---

## 9. Phase 8: Head-to-Head Showdown vs Live YouTube Music

We ran `src/head_to_head_ytm.py` on the exact same 24 diverse seed songs we audited on YouTube Music. We also measured unbiased acoustic coherence in the independent 768-dim MAEST audio space (real human-curated playlists fall in the interquartile range **`0.6788` to `0.7468`**, median `0.7148`).

| Metric (24 Identical Seeds) | Live YouTube Music Radio | VibeEngine (Zero-Spotify) |
|---|---|---|
| Seed Artist Share in Top 30 | 22.2% (high repetition) | **6.5%** (capped) |
| Max Same Artist in Top 30 | 6.67 tracks | **2.00 tracks** (hard cap) |
| Artist Diversity in Top 30 | 76.8% | **84.4%** (+7.6 pts) |
| Repeat-Call Overlap (20 tracks) | 96.7% (nearly frozen) | **76.9%** (fresh every spin) |
| Novelty in Top 20 (higher = deeper cuts) | 13.56 bits | **13.69 bits** (tunable via theta) |
| Independent MAEST Acoustic Coherence | 0.7221 (in human IQR) | **0.7013** (in human IQR) |
| Playable on YouTube Music | 100% | **100%** (30/30 matched via search) |

---

## 10. Phase 9: How to Run VibeEngine Yourself

We packaged the full zero-Spotify system into `src/vibe_cli.py`. You can run three commands from the project folder:

1. **Generate a Spotify-style Song Radio (with optional playable YouTube Music links):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/python src/vibe_cli.py radio "Radiohead - Weird Fishes" --k 15 --theta 0.45 --ytm-links
   ```
2. **Generate Spotify-style Daily Mixes from a mixed list of songs:**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/python src/vibe_cli.py mixes "Radiohead - Weird Fishes" "Tame Impala - Let It Happen" "Kendrick Lamar - Money Trees" "MF DOOM - Rapp Snitch Knishes" "Miles Davis - So What" "Sade - Smooth Operator"
   ```
3. **Start the local web player (YouTube IFrame playback + live LinTS bandit learning from skips and likes):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/python src/vibe_cli.py player --seed "Radiohead - Weird Fishes" --port 8765
   ```

---

## 11. Final Update: Claude Round 3 SASRec Upgrade and Re-Ranked Results

Claude Opus 5.6 (High) finished its final Round 3 neural runs and shipped an upgraded `SASRec` model (`artifacts/claude/sasrec.pt`).

### What changed in Round 3

- **Half-shuffled training windows:** Shuffling half of the training playlist windows, starting from `cf_svd_256` embeddings, setting `tau = 0.10`, and training for 80 epochs raised `SASRec` validation mean `NDCG@10` from `0.2868` to **`0.3204`**.
- **Stronger discovery knob (`gamma_max = 0.9`):** Claude found that `gamma_max = 0.4` moved novelty by only `0.2` bits. Raising `gamma_max` to `0.9` pushed live 24-seed novelty from `13.69` bits to **`14.00` bits** (against `13.56` bits on live YouTube Music) and raised unique tracks across 24 radios from `437` to **`458`**.

### Final Upgraded Test and Spotify MPD Results (after Stage 2 refit)

We re-trained Stage 2 LightGBM LambdaMART on validation with Claude's final checkpoints and re-evaluated on the locked test and Spotify MPD benchmarks.

- **Locked Test Seed-1 Radio (`NDCG@10`):** `SASRec` rose to **`0.3177`** (beating `EASE^R` at `0.3069`). `VibeEngine-LambdaMART` rose to **`0.3304`** (**+7.67%** over `EASE^R`, significant).
- **Locked Test Seed-5 (`NDCG@10`):** `SASRec` rose to **`0.3593`** (`Recall@50 = 0.2831`). `Hybrid-RRF` reached **`0.3774`** and `VibeEngine-LambdaMART` reached **`0.3745`** (`Recall@50 = 0.2912`, **+3.81%** over `EASE^R`, significant).
- **Locked Test Seed-Half (`NDCG@10`):** `SASRec` rose to **`0.3159`** (beating both `EASE^R` `0.3124` and `RP3beta` `0.3130`). `Hybrid-Blend` reached **`0.3319`** and `VibeEngine-LambdaMART` reached **`0.3300`** (`Recall@50 = 0.3149`, **+5.62%** over `EASE^R`, significant).
- **Zero-Shot Spotify MPD Seed-5 (`NDCG@10`, 0% Spotify training data):** `SASRec` jumped to **`0.1507`**, `VibeEngine-LambdaMART` jumped to **`0.1585`** (**+12.94%** over `EASE^R`, significant), and `VibeEngine-MMR` jumped to **`0.1539`** (**+9.71%** over `EASE^R`, significant) with **`86.8%`** artist diversity.

---

## 12. Phase 10: Static Web App and GitHub Pages Deployment

You wanted to use VibeEngine from any device without your Mac. We distilled the trained Neon + Claude model into static files and deployed a browser-native web app to GitHub Pages.

### How we fit the 30,000-track model into a browser

1. We ran `src/export_web_model.py` to combine five Stage 1 channels (`SASRec`, `EASE^R`, `Two-Tower`, `RP3beta`, and `ItemKNN-BM25`) for all 30,000 tracks.
2. We saved the top 48 hybrid neighbors per track into two small binary files (`neighbors_idx.bin` = 2.88 MB, `neighbors_w.bin` = 1.44 MB).
3. We compressed the 128-dim Two-Tower embeddings to 64-dim `int8` vectors (`emb_int8.bin` = 1.92 MB). This kept **96.0%** of the variance.
4. We wrote a compact track index (`catalog.json` = 2.94 MB) with artist, title, album, novelty bits, and short genre tags.
5. The total static payload is **9.18 MB** uncompressed (about 4.5 MB gzipped over GitHub Pages). It needs zero backend server.

### Verified accuracy of the browser model (922 untouched test playlists)

- **Seed-1 Radio:** `NDCG@10 = 0.3180`, `Recall@50 = 0.2191` (beats standalone full-size `EASE^R`, `RP3beta`, `Two-Tower`, and `SASRec`).
- **Seed-5 Continuation:** `NDCG@10 = 0.3615`, `Recall@50 = 0.2736` (beats every standalone full Python model).

### What runs live in your browser

- **Song Radio:** Search 30,000 songs, adjust the Discovery Knob (`theta`), artist cap, and freshness slider, and generate a 25-track queue in under 15 ms.
- **Daily Mixes:** Paste 6 or more songs (`Artist - Title`, one per line). The browser clusters them in 64-dim embedding space into separate coherent mixes.
- **Bandit DJ (LinTS):** A real Linear Thompson Sampling bandit runs in JavaScript and saves state in `localStorage`.
- **Playback:** Tap `▶ 30s` to play a live 30-second audio preview via the Apple iTunes CORS API, or tap `YTM ↗` to open the full track directly in YouTube Music.
- **Live URL:** `https://atulpatildbz.github.io/vibe-engine/`

---

## 13. Phase 11: Hindi and Marathi Catalog + Phone-First UI Redesign (Claude Opus 5.6 High)

You asked for two upgrades: add missing Hindi and Marathi songs, and redesign the web app for phone use with Claude Opus 5.6 (High).

### How we added Hindi and Marathi songs

1. The CC0 Deezer dataset had almost zero Hindi or Marathi songs because Deezer does not serve India.
2. We wrote `src/ingest_hindi_marathi.py` to collect **596 human-curated Hindi and Marathi community playlists** across 36 mood, era, and artist queries (zero Spotify data and zero YouTube Music radio calls).
3. We filtered out upload dates that appeared as artist names (`0` date-artists remain) and used strict playlist-vote rules so Bollywood party songs do not leak into the Marathi filter (`>= 65%` Marathi playlist share required).
4. We trained exact `EASE^R`, `RP3beta`, `ItemKNN-BM25`, and 64-dim `BM25-SVD` on the Hindi and Marathi playlist graph.
5. We merged **3,152 new songs** (`2,391` Hindi and `761` Marathi, each with a direct YouTube Music `videoId`) with the 30,000 Global songs. The unified browser catalog now holds **33,152 songs** (`10.34 MB` uncompressed).

### Phone-first UI redesign by Claude Opus 5.6 (High)

Claude Opus 5.6 (High) rebuilt `web/index.html`, `web/style.css`, and `web/app.js` for one-handed phone use and tested it at 360 px, 390 px, and desktop widths with zero JavaScript errors or horizontal scroll:

- **Radio tuner design:** Warm dark charcoal surfaces with an amber radio tuner dial. The needle shows the Discovery Knob (`theta`), and each tick mark shows a recommended song placed by rarity.
- **Scene pills and spelling-tolerant search:** Switch between `All`, `Global`, `Hindi`, and `Marathi` in one tap. Search handles spelling variants (for example, `zhingat` finds `Zingaat`).
- **Fixed bottom nav and sticky mini-player:** Four phone tabs (`Radio`, `Mixes`, `Sync`, `Tune`) plus a sticky bottom preview bar with Like, Play/Pause, Skip, auto-advance, next-track prefetch, and direct `Full song in YT Music` links.
- **Phone-friendly history sync and new songs:**
  - **ListenBrainz Sync:** Enter your username to pull recent plays (works with Pano Scrobbler on Android).
  - **Google Takeout Import:** Pick `watch-history.json` from your phone files; parsed locally in the browser.
  - **Paste / Share:** Paste song titles or YouTube links straight from your clipboard.
  - **Live iTunes cold-start:** Search songs released today that are not in the 33k catalog; the app matches by artist or genre via Apple iTunes CORS.
- **Scoring fixes:** Prevents noisy cross-scene cosine mixing between the Global and Hindi/Marathi embedding spaces, splits Daily Mixes by scene before clustering, merges artist spelling variants in caps (`Ajay-Atul` / `Ajay Gogavale`, `A.R.` / `A. R. Rahman`), and tags manual `theta` choices separately in the bandit propensity log.

---

## 14. Rename to NextTrack

We renamed the app and GitHub repository from `VibeEngine` (`vibe-engine`) to **NextTrack** (`nexttrack`) so the name clearly states what the app does.

- **New Live URL:** `https://atulpatildbz.github.io/nexttrack/`
- **New GitHub Repo:** `https://github.com/atulpatildbz/nexttrack`

---

## 15. Phase 12: NextTrack v2 — Spotify Deep Dive, Live Queue Steering, and Offline PWA

Two Claude Opus 5.6 (High) sub-agents and Gemini Neon (High) ran deep audits of both the recommendation engine and the mobile app. We shipped every winning upgrade into NextTrack v2.

### Algorithm upgrades shipped (tested on 500 unseen validation playlists)

1. **Two-hop neighbour diffusion + Probit/Z Discovery Dial (`pool = 600`):** Fixed the stuck Deep Cuts dial where mega-hits like *In the End* stayed at #1 even at `theta = 0.75`. On a *Numb* radio at `theta = 0.75`, average dial position moved from `0.20` to **`0.54`** and *In the End* stepped aside for deeper rock picks.
2. **Three safe openers, then drift ("Anchor-then-Drift"):** Opens every radio with three high-confidence songs that still respect your discovery setting (`dial >= 0.4 * theta`). First-3 precision at Deep Cuts rose from `0.203` to **`0.297`**.
3. **Smooth DJ ordering (5-song window):** Reorders tracks inside a 5-song sliding window to reduce jarring mood jumps (**+28%** smoother song-to-song transitions in independent 768-dim MAEST audio space).
4. **Combined radio gain:** At `theta = 0.45`, one-song radios gained **+11% NDCG@10** and **+22% first-3 precision** at the same novelty.
5. **Live session steering (with Undo):** Tapping **Skip** (in the first 10 seconds) or **Like** now immediately reshapes the unplayed queue while keeping played songs fixed. Positive likes and completions add two-hop boosts; skips push away from the skipped artist and cluster.
6. **Exposure fatigue (3-day decay):** Discover Weekly and Daily Mixes remember recently shown songs in `localStorage`, delivering **+76%** more distinct good songs across 7 daily refreshes.
7. **Cleaner Hindi & Marathi graph:** Our first author-disjoint Hindi and Marathi holdout test (`results/hindi_marathi_eval.json`) showed `EASE^R` reached `0.2473` Seed-1 and `0.2897` Seed-5 `NDCG@10` (5.8x popularity), and removing weak `ItemKNN` improved Marathi accuracy. We switched the regional blend to `0.65 EASE^R + 0.35 RP3beta` and filtered out junk kids/compilation uploads.

### Phone app & PWA upgrades shipped

- **Fixed mobile song picker in Sync:** Results now render inline above the tab bar (5 of 5 taps work on a 360 px screen) and stay open while adding multiple songs.
- **Installable Home-Screen PWA + Offline Service Worker (`sw.js`, `manifest.webmanifest`):** Repeat opens paint in **~56 ms** and work completely offline with all 33k songs cached. On Android, installing NextTrack also enables **Share from YouTube Music → NextTrack** (`share_target`).
- **YouTube links in main Radio search:** Pasting any YouTube or YouTube Music link into the main search bar now starts a radio directly.
- **Playback & lock-screen fixes:** Auto-recovers from failed iTunes preview lookups, fixes lock-screen Pause/Previous/Seek controls, and debounces typo search to stop typing stalls on phones.
- **Content-hashed deploys (`src/stamp_release.py`):** Stamps a `data_version` SHA into `meta.json` and `?v=<sha>` into `index.html` so cached phones update cleanly without mixing old and new binary files.

---

## 16. Phase 13: Fast YouTube Music IDs for Global Songs (42 Minutes Cut to 4.8 Minutes)

Global songs in NextTrack came from Deezer playlists, so they had no YouTube `videoId`. Without a `videoId`, Global radios could not show real cover art, direct YouTube Music links, or the **Play all on YouTube** button.

### Why the first approach was too slow

1. Our first script (`src/resolve_global_vids.py`) searched YouTube Music one song at a time with 6 threads. That ran at 11 songs per second and needed **42 minutes** for all 30,000 Global songs.
2. You asked us to finish in **less than 5 minutes**.
3. Raising live search to 100 concurrent requests triggered YouTube rate limits (`HTTP 403`). We stopped live search immediately.

### How we finished in 4.8 minutes with zero YouTube search calls

1. We found two open YouTube Music metadata indices on HuggingFace:
   - `LeData/media-metadata-ytmusic-playlists` (3,683 YouTube Music playlists, 50 MB).
   - `maicomputer/yt-music-indexonly` (**155 million** official YouTube Music tracks across 155 Parquet files).
2. We wrote `src/resolve_global_vids_bulk.py` to stream **only 4 columns** (`ytid`, `title`, `views`, and `artists.name`) from each Parquet file using HTTP Range reads. This cut each file from `107 MB` to `38 MB` and used **zero disk space**.
3. Twelve parallel workers filtered 1 million rows per file in C++ (`pyarrow.compute`), matched normalized artist and title pairs, rejected unwanted live, remix, or cover versions, and selected the highest-view official studio track.
4. All 155 files finished in **4.80 minutes (`287.9 seconds`)**.

### Final live coverage (`data_version = a77b24caf2`)

- **Global songs matched:** `27,579 / 30,000` (`91.9%`).
- **Full NextTrack catalog matched:** `30,620 / 33,041` (`92.7%`, including all `3,041` Hindi and Marathi songs).
- **Top-25 radio slot coverage:** `94.5%` across all 30,000 Global seeds, and **`98.3%`** across the top 5,000 popular Global seeds.
- **Live on phone:** `src/stamp_release.py` updated `data_version` and pushed to GitHub Pages so **Play all on YouTube**, direct YouTube Music song links, and real cover art now work on Global radios.

---

## 17. Phase 14: Native Android App Installed on Pixel 9 (`NextTrack.apk`)

You asked to install NextTrack as a native Android app on your Pixel 9 over Wi-Fi debugging.

### What we built (`android/`)

1. **Offline-first APK (`6.9 MB`):** Bundled the full NextTrack web app and all `33,041` songs (`web/data/`) inside `android/assets/www/`. `MainActivity.java` serves these files locally inside a dark edge-to-edge WebView with zero network delay.
2. **One-tap Play all in YouTube Music:** Static web pages cannot read YouTube's `303` queue redirect because of browser CORS limits. `MainActivity.java` resolves `https://www.youtube.com/watch_videos?video_ids=...` natively on a background thread, rewrites the `Location` URL to `music.youtube.com`, and opens the full 25-song queue directly inside the YouTube Music app.
3. **Android Share receiver:** Sharing any song from YouTube Music to **NextTrack** starts a radio from that song right away.
4. **Optional YouTube Music auto-sync (`YtmPlaybackListenerService.java`):** If you enable Notification Access in the **Sync** tab, NextTrack passively logs completed plays (`>= 30 s`) and early skips (`3 s` to `15 s`) from YouTube Music on-device to update your Daily Mixes and contextual bandit.
5. **Fast repeatable build (`android/build_and_install.sh`):** Stamps `web/`, compiles with Android SDK 35 tools (`aapt2`, `javac`, `d8`, `zipalign`, `apksigner`), installs via `adb install -r`, and launches on the phone in seconds.

---

## 18. Phase 15: NextTrack v3 — 121,371-Song Catalog Scale-Up

You noted that `33,041` songs felt too small, especially for recent releases, Hindi, and Marathi music. We scaled the offline catalog up **3.7×** to **`121,371` songs** and installed NextTrack v3 (`26 MB` APK) on your Pixel 9.

### How we expanded the data (zero Spotify data)

1. **Global (`112,768` songs, up from `30,000`):** Combined `16,110` deduplicated CC0 Deezer playlists with `1,676` fresh YouTube Music playlists from `LeData/media-metadata-ytmusic-playlists`, adding **`27,323` fresh 2024–2026 tracks** (such as *Laufey — From The Start*).
2. **Hindi & Marathi (`8,603` songs, up from `3,041`):** Politely fetched `999` additional human-curated Hindi and Marathi playlists (`src/expand_hindi_marathi_playlists.py`) for `1,594` clean regional playlists total (`6,756` Hindi and `1,847` Marathi songs). Kept Indian LeData playlists cleanly in the regional graph so Marathi classics like *Zingaat* stay in Marathi instead of leaking into Global.

### How we trained 121K songs on Apple M4 in 3 minutes

1. Exact closed-form `EASE^R` (`25,000 × 25,000` Cholesky solve in `31 s`) covers the top `25,000` Global head songs (`src/build_v3_catalog.py`).
2. Sparse `RP3beta` + `ItemKNN-BM25` scale across all `112,768` Global songs and fuse cleanly with the `EASE^R` head (`0.50 EASE^R + 0.35 RP3beta + 0.15 ItemKNN` on the head; `0.72 RP3beta + 0.28 ItemKNN` on the tail), sharing one unified 64-dim `BM25-SVD` embedding space.
3. Exact `EASE^R` (`0.65`) + `RP3beta` (`0.35`) + 64-dim `BM25-SVD` solved the `8,603`-song Hindi and Marathi graph in `3.1 s`.
4. Upgraded `neighbors_idx.bin` and `web/app.js` from `uint16` (max `65,535` songs) to `uint32`.

### YouTube `videoId` coverage and phone install

- Streamed the 155M-song HuggingFace YouTube Music Parquet index (`src/resolve_global_vids_bulk.py`) in `5.7 min` with zero YouTube API calls, matching **`96,541 / 112,768` (`85.6%`)** Global songs plus **100%** of Hindi and Marathi (`8,603 / 8,603`).
- **Total verified YouTube IDs:** **`105,144 / 121,371` (`86.6%`)** — giving **`97.8%`** Play-all slot coverage on top-10K Global radios and **`88.4%`** across all `121,371` seeds.
- Rebuilt `NextTrack.apk` (`v3.0.0`, `26 MB`), installed over Wi-Fi ADB on your Pixel 9, and synced GitHub Pages (`data_version = 8689411996`).
