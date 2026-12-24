"""
Real Zero-Spotify Audio Feature Extractor (for Cold-Start Channel 1E & Hypotheses H5/H6).

Fetches official 30-second public preview clips via the iTunes Search API (zero auth, zero Spotify,
zero YouTube downloading), extracts a rich 128-dim acoustic MIR feature vector via librosa
(MFCC mean/std/delta, mel-band log-energies, chroma CQT, spectral centroid/bandwidth/contrast/
rolloff/flatness, tonnetz, onset strength, tempo, RMS, ZCR), and IMMEDIATELY deletes the temporary
audio clip — storing ONLY numeric embeddings to `data/processed/audio_features.parquet`.

Creates a stratified real-audio benchmark subset of catalog tracks:
  - ~450 warm training tracks (train_count >= 25, for training the Audio-to-CF Ridge/MLP mapper)
  - ~100 cold_known_artist tracks (artists with >= 4 tracks in catalog; these tracks are masked out
    of CF targets during cold-start evaluation to test H5: Audio vs Artist Mean)
  - ~100 cold_new_artist tracks (artists held out entirely from cold-start CF targets to test H6:
    Audio+Tags vs Tags Alone)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUT_PATH = DATA_DIR / "audio_features.parquet"

SEED = 42


def lookup_itunes_preview(artist: str, title: str) -> tuple[str | None, str | None]:
    term = urllib.parse.quote(f"{artist} {title}")
    url = f"https://itunes.apple.com/search?term={term}&entity=song&limit=3"
    req = urllib.request.Request(url, headers={"User-Agent": "VibeEngineResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
        for item in data.get("results", []):
            prev = item.get("previewUrl")
            if prev:
                return prev, item.get("primaryGenreName", "")
    except Exception:
        return None, None
    return None, None


def extract_mir_vector(audio_path: str) -> np.ndarray:
    """Extract a 128-dim rich MIR acoustic descriptor from a 30s audio clip."""
    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=28.0)
    if len(y) < sr * 2:
        raise ValueError("Audio clip too short")

    feats = []
    # 1. MFCCs (20 mean + 20 std + 20 delta-mean = 60 dims)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_d = librosa.feature.delta(mfcc)
    feats.extend(mfcc.mean(axis=1))
    feats.extend(mfcc.std(axis=1))
    feats.extend(mfcc_d.mean(axis=1))

    # 2. Mel spectrogram summary (16 coarse bands log-energy mean = 16 dims)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=16)
    mel_db = librosa.power_to_db(mel + 1e-9)
    feats.extend(mel_db.mean(axis=1))

    # 3. Chroma CQT (12 mean + 12 std = 24 dims)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    feats.extend(chroma.mean(axis=1))
    feats.extend(chroma.std(axis=1))

    # 4. Spectral contrast (7 mean + 7 std = 14 dims)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    feats.extend(contrast.mean(axis=1))
    feats.extend(contrast.std(axis=1))

    # 5. Tonnetz (6 mean = 6 dims)
    y_harm = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
    feats.extend(tonnetz.mean(axis=1))

    # 6. Scalar spectral + rhythm descriptors (8 dims -> total 128 dims!)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr)
    flat = librosa.feature.spectral_flatness(y=y)
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo_val = float(np.atleast_1d(tempo)[0])

    feats.extend(
        [
            float(cent.mean()),
            float(bw.mean()),
            float(roll.mean()),
            float(flat.mean()),
            float(rms.mean()),
            float(zcr.mean()),
            float(onset_env.mean()),
            tempo_val,
        ]
    )
    vec = np.array(feats, dtype=np.float32)
    assert vec.shape == (128,), f"Expected 128 dims, got {vec.shape}"
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def process_one(row: dict) -> dict | None:
    prev_url, itunes_genre = lookup_itunes_preview(row["artist"], row["title"])
    if not prev_url:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp:
            tmp_path = tmp.name
        req = urllib.request.Request(prev_url, headers={"User-Agent": "VibeEngineResearch/1.0"})
        with urllib.request.urlopen(req, timeout=12) as r, open(tmp_path, "wb") as f:
            f.write(r.read())
        vec = extract_mir_vector(tmp_path)
        return {
            "track_idx": int(row["track_idx"]),
            "artist": row["artist"],
            "title": row["title"],
            "artist_idx": int(row["artist_idx"]),
            "train_count": int(row["train_count"]),
            "role": row["role"],
            "itunes_genre": itunes_genre or "",
            "audio_vec": vec.tolist(),
        }
    except Exception:
        return None
    finally:
        # Immediately delete temp audio clip (store ONLY embeddings!)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main():
    t0 = time.time()
    catalog = pd.read_parquet(DATA_DIR / "catalog.parquet")
    rng = np.random.default_rng(SEED)

    # Select stratified tracks with high-quality CF signal (train_count >= 20)
    dense = catalog[catalog["train_count"] >= 20].copy()
    art_counts = dense["artist_idx"].value_counts()

    # 1. Cold-new-artist pool: artists with 2-5 dense tracks -> hold out ALL tracks of 60 artists
    mid_artists = art_counts[(art_counts >= 2) & (art_counts <= 5)].index.to_numpy(copy=True)
    rng.shuffle(mid_artists)
    cold_artist_ids = set(mid_artists[:55])
    cold_new_art = dense[dense["artist_idx"].isin(cold_artist_ids)].copy()
    if len(cold_new_art) > 130:
        cold_new_art = cold_new_art.sample(130, random_state=SEED)
    cold_new_art["role"] = "cold_new_artist"

    # 2. Cold-known-artist pool: artists with >= 6 dense tracks -> hold out 1 track per artist (120 tracks)
    rich_artists = art_counts[art_counts >= 6].index.to_numpy(copy=True)
    rng.shuffle(rich_artists)
    known_rows = []
    used_idx = set(cold_new_art["track_idx"].tolist())
    for aid in rich_artists[:130]:
        sub = dense[(dense["artist_idx"] == aid) & (~dense["track_idx"].isin(used_idx))]
        if len(sub) >= 2:
            pick = sub.sample(1, random_state=SEED + int(aid))
            known_rows.append(pick)
            used_idx.update(pick["track_idx"].tolist())
    cold_known_art = pd.concat(known_rows, ignore_index=True)
    cold_known_art["role"] = "cold_known_artist"

    # 3. Warm training pool: remaining dense tracks NOT from cold_artist_ids (600 candidates -> ~500+ hits)
    warm_pool = dense[
        (~dense["artist_idx"].isin(cold_artist_ids)) & (~dense["track_idx"].isin(used_idx))
    ].sample(min(600, len(dense) - len(used_idx)), random_state=SEED)
    warm_pool["role"] = "warm_train"

    targets = pd.concat([warm_pool, cold_known_art, cold_new_art], ignore_index=True)
    records = targets[["track_idx", "artist", "title", "artist_idx", "train_count", "role"]].to_dict("records")
    print(f"Extracting real 128-dim MIR audio vectors for {len(records)} tracks (parallel workers=6)...")

    out_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(process_one, records), 1):
            if res is not None:
                out_rows.append(res)
            if i % 100 == 0:
                print(f"  processed {i}/{len(records)} | extracted={len(out_rows)} | elapsed={time.time()-t0:.1f}s")

    out_df = pd.DataFrame(out_rows)
    out_df.to_parquet(OUT_PATH, index=False)
    print(f"\nDone in {time.time()-t0:.1f}s! Saved {len(out_df)} real audio embeddings to {OUT_PATH}")
    print(out_df["role"].value_counts().to_dict())


if __name__ == "__main__":
    main()
