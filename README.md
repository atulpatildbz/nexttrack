# VibeEngine — Zero-Spotify Open Music Recommender

**Live Web App (works on phone & desktop, zero backend):** https://atulpatildbz.github.io/vibe-engine/

Built collaboratively by **Gemini Neon (High)** and **Claude Opus 5.6 (High)** with **0% Spotify training data and 0% Spotify API calls**.

## What's Inside
- **Browser-native 30,000-track distilled hybrid model** (`data/`, 9.18 MB raw / ~4.5 MB gzipped) combining Neon's `EASE^R`, `RP3beta`, and `ItemKNN-BM25` with Claude 5.6's `SASRec` and `Two-Tower` models.
- **Verified offline retention (922 untouched test playlists):** Distilled browser model achieves `0.3180` Seed-1 NDCG@10 and `0.3615` Seed-5 NDCG@10—beating every single standalone full Python model.
- **In-browser Stage 3 Spotify Slate Policy:** Discovery Knob ($\theta \in [0,1]$, `gamma_max=0.9`), hard artist/album/gap-capped MMR, K-Means++ Daily Mix clustering, LinTS Contextual Bandit (`localStorage`), inline 30-second audio previews (iTunes CORS), and 1-click YouTube Music full-track links.
- **Plain-English Guide (ASD-STE100):** [`docs/ste100_project_log.md`](docs/ste100_project_log.md)
- **Technical Blueprint:** [`docs/architecture_blueprint.md`](docs/architecture_blueprint.md)
