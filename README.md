# NextTrack — Open Song Radio & Daily Mixes

**Live Web App (works on phone & desktop, zero backend):** https://atulpatildbz.github.io/nexttrack/

Built collaboratively by **Gemini Neon (High)** and **Claude Opus 5.6 (High)** with **0% Spotify training data and 0% Spotify API calls**.

## What's Inside
- **33,152-track browser-native hybrid model** (`30,000` Global + `2,391` Hindi + `761` Marathi) combining `EASE^R`, `RP3beta`, `ItemKNN-BM25`, `SASRec`, and `Two-Tower` models (`10.3 MB` raw / ~`5 MB` gzipped).
- **Phone-first radio tuner UI:** Discovery Knob ($\theta$) dial, artist/album/gap-capped MMR, scene filters (`All / Global / Hindi / Marathi`), spelling-tolerant search, live iTunes cold-start lookup for brand-new songs, inline 30s previews, direct YouTube Music playback links, ListenBrainz & Google Takeout sync, Daily Mixes, and a `localStorage` LinTS contextual bandit.
- **Plain-English Guide (ASD-STE100):** [`docs/ste100_project_log.md`](docs/ste100_project_log.md)
- **Technical Blueprint:** [`docs/architecture_blueprint.md`](docs/architecture_blueprint.md)
