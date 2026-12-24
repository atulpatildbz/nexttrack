"""
Zero-Spotify Canonical Dataset & Anti-Leakage Benchmark Builder.

Builds:
1. Deduplicated, creator-grouped Train/Val/Test split from CC0 Deezer Playlists
   (LeData/media-metadata-deezer-playlists) — 100% ZERO Spotify training data.
2. Core warm catalog (top tracks by train-set occurrence) + sparse CSR matrices
   + ordered playlist sequences + train-only track text/cultural corpus.
3. External zero-shot cross-platform benchmark mapped from Spotify MPD slices
   (NEVER used in training — purely for measuring cross-platform generalization).
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
RAW_DEEZER = ROOT / "data" / "raw" / "deezer"
RAW_MPD = ROOT / "data" / "raw" / "mpd_eval"
OUT_DIR = ROOT / "data" / "processed"

SEED = 42
MAX_CATALOG_TRACKS = 30_000  # Exact EASE^R + full neural/graph catalog sweet spot
MIN_TRAIN_PLAYLISTS = 8
MIN_EVAL_TRACKS = 10


def normalize_text(s: str) -> str:
    s = str(s or "").lower().strip()
    # Strip parenthetical remaster/feat/version tags for robust cross-platform matching
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canonical_key(artist: str, title: str) -> str:
    na = normalize_text(artist)
    nt = normalize_text(title)
    if not na or not nt:
        return ""
    return f"{na} ||| {nt}"


def parse_deezer_playlists() -> list[dict]:
    t0 = time.time()
    df = pd.concat(
        [
            pd.read_parquet(RAW_DEEZER / "train-00000.parquet"),
            pd.read_parquet(RAW_DEEZER / "train-00001.parquet"),
        ],
        ignore_index=True,
    )
    print(f"Loaded {len(df):,} raw Deezer rows in {time.time() - t0:.1f}s")

    # 1. Deduplicate by deezer_id
    df = df.drop_duplicates(subset=["deezer_id"]).reset_index(drop=True)
    print(f"After deezer_id dedup: {len(df):,} playlists")

    playlists = []
    seen_hashes = set()
    dup_content = 0

    for row in df.itertuples(index=False):
        tracks_raw = row.tracks
        if tracks_raw is None or len(tracks_raw) < 5:
            continue

        # Parse and preserve playlist order while deduplicating within-playlist repeats
        ordered_tracks = []
        seen_in_pl = set()
        for item in tracks_raw:
            d = ast.literal_eval(item) if isinstance(item, str) else item
            artist = str(d.get("artist", "")).strip()
            title = str(d.get("title", "")).strip()
            key = canonical_key(artist, title)
            if not key or key in seen_in_pl:
                continue
            seen_in_pl.add(key)
            ordered_tracks.append(
                {
                    "key": key,
                    "artist": artist,
                    "title": title,
                    "album": str(d.get("album", "")).strip(),
                    "artist_id": str(d.get("artist_id", "")),
                    "duration_s": int(d.get("duration_seconds") or 0),
                    "rank": int(d.get("rank") or 0),
                }
            )

        if len(ordered_tracks) < 5:
            continue

        # Content hash dedup (prevents exact-copy playlists across creators from leaking!)
        content_sig = hashlib.md5(
            "|".join(sorted(t["key"] for t in ordered_tracks)).encode("utf-8")
        ).hexdigest()
        if content_sig in seen_hashes:
            dup_content += 1
            continue
        seen_hashes.add(content_sig)

        creator_id = str(row.creator_id) if pd.notna(row.creator_id) else f"anon_{row.deezer_id}"
        src_genre = str(row.source_genre or "").replace("search:", "").strip()
        genres_list = list(row.genres) if hasattr(row, "genres") and row.genres is not None else []
        genre_str = " ".join([src_genre] + [str(g) for g in genres_list]).strip()

        playlists.append(
            {
                "playlist_id": str(row.deezer_id),
                "creator_id": creator_id,
                "title": str(row.title or "").strip(),
                "description": str(row.description or "").strip(),
                "genre": genre_str,
                "fans": int(row.fans or 0),
                "tracks": ordered_tracks,
            }
        )

    print(
        f"Parsed {len(playlists):,} unique non-empty playlists "
        f"(dropped {dup_content} duplicate-content playlists) in {time.time() - t0:.1f}s"
    )
    return playlists


def split_by_creator(playlists: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(SEED)
    by_creator: dict[str, list[dict]] = defaultdict(list)
    for pl in playlists:
        by_creator[pl["creator_id"]].append(pl)

    creators = sorted(by_creator.keys())
    rng.shuffle(creators)

    n = len(creators)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)

    train_c = set(creators[:n_train])
    val_c = set(creators[n_train : n_train + n_val])
    test_c = set(creators[n_train + n_val :])

    train_pl = [pl for c in train_c for pl in by_creator[c]]
    val_pl = [pl for c in val_c for pl in by_creator[c]]
    test_pl = [pl for c in test_c for pl in by_creator[c]]

    assert len(train_c & val_c) == 0 and len(train_c & test_c) == 0 and len(val_c & test_c) == 0
    print(
        f"Creator-grouped split: Train={len(train_pl):,} ({len(train_c):,} creators) | "
        f"Val={len(val_pl):,} ({len(val_c):,} creators) | "
        f"Test={len(test_pl):,} ({len(test_c):,} creators)"
    )
    return train_pl, val_pl, test_pl


def build_catalog(train_pl: list[dict]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build catalog STRICTLY from training playlists (zero val/test leakage)."""
    track_counts = Counter()
    meta_best: dict[str, dict] = {}
    track_tags: dict[str, list[str]] = defaultdict(list)
    track_ranks: dict[str, list[int]] = defaultdict(list)

    for pl in train_pl:
        pl_text = f"{pl['title']} {pl['genre']}".strip()
        for tr in pl["tracks"]:
            k = tr["key"]
            track_counts[k] += 1
            if tr["rank"] > 0:
                track_ranks[k].append(tr["rank"])
            if k not in meta_best:
                meta_best[k] = tr
            if pl_text and len(track_tags[k]) < 40:
                track_tags[k].append(pl_text)

    # Filter to tracks with >= MIN_TRAIN_PLAYLISTS, capped at MAX_CATALOG_TRACKS
    eligible = [(k, c) for k, c in track_counts.items() if c >= MIN_TRAIN_PLAYLISTS]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    if len(eligible) > MAX_CATALOG_TRACKS:
        eligible = eligible[:MAX_CATALOG_TRACKS]

    key_to_idx = {k: i for i, (k, _) in enumerate(eligible)}

    # Build artist index
    artist_norm_to_id: dict[str, int] = {}
    rows = []
    for idx, (k, count) in enumerate(eligible):
        m = meta_best[k]
        anorm = normalize_text(m["artist"])
        if anorm not in artist_norm_to_id:
            artist_norm_to_id[anorm] = len(artist_norm_to_id)
        median_rank = int(np.median(track_ranks[k])) if track_ranks[k] else 0
        # Cultural text document strictly from train playlists + track metadata
        cultural_doc = " | ".join(
            [m["artist"], m["title"], m["album"]] + track_tags[k]
        )
        rows.append(
            {
                "track_idx": idx,
                "canonical_key": k,
                "artist": m["artist"],
                "title": m["title"],
                "album": m["album"],
                "artist_norm": anorm,
                "artist_idx": artist_norm_to_id[anorm],
                "duration_s": m["duration_s"],
                "deezer_rank": median_rank,
                "train_count": count,
                "cultural_text": cultural_doc,
            }
        )

    catalog_df = pd.DataFrame(rows)
    print(
        f"Built Train-Only Catalog: {len(catalog_df):,} tracks, "
        f"{catalog_df['artist_idx'].nunique():,} unique artists, "
        f"min_count={catalog_df['train_count'].min()}, max_count={catalog_df['train_count'].max()}"
    )
    return catalog_df, key_to_idx


def encode_playlists(
    playlists: list[dict], key_to_idx: dict[str, int], min_len: int
) -> list[dict]:
    encoded = []
    for pl in playlists:
        seq = [key_to_idx[tr["key"]] for tr in pl["tracks"] if tr["key"] in key_to_idx]
        if len(seq) < min_len:
            continue
        encoded.append(
            {
                "playlist_id": pl["playlist_id"],
                "creator_id": pl["creator_id"],
                "title": pl["title"],
                "genre": pl["genre"],
                "track_indices": seq,
            }
        )
    return encoded


def build_csr(encoded_pl: list[dict], n_items: int) -> sparse.csr_matrix:
    rows, cols = [], []
    for r, pl in enumerate(encoded_pl):
        for c in pl["track_indices"]:
            rows.append(r)
            cols.append(c)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(encoded_pl), n_items))


def build_eval_tasks(encoded_pl: list[dict], split_name: str) -> pd.DataFrame:
    """
    Create standardized held-out evaluation tasks per playlist:
    - seed_1: first 1 track -> predict rest (Song Radio task)
    - seed_5: first 5 tracks -> predict rest (Mini-Playlist / Taste Seed task)
    - seed_half: first 50% (capped at 20) -> predict second half (Sequential Playlist Continuation)
    """
    rows = []
    for pl in encoded_pl:
        seq = pl["track_indices"]
        if len(seq) < MIN_EVAL_TRACKS:
            continue
        k_half = min(20, max(5, len(seq) // 2))
        rows.append(
            {
                "playlist_id": pl["playlist_id"],
                "title": pl["title"],
                "genre": pl["genre"],
                "n_tracks": len(seq),
                "seed_1": seq[:1],
                "target_1": seq[1:],
                "seed_5": seq[:5],
                "target_5": seq[5:],
                "seed_half": seq[:k_half],
                "target_half": seq[k_half:],
                "full_seq": seq,
            }
        )
    df = pd.DataFrame(rows)
    print(f"Built {split_name} eval tasks: {len(df):,} playlists (avg {df['n_tracks'].mean():.1f} warm tracks)")
    return df


def build_mpd_zeroshot_eval(key_to_idx: dict[str, int]) -> pd.DataFrame:
    """Parse external Spotify MPD slices purely as a ZERO-SHOT cross-platform benchmark."""
    mpd_files = sorted(glob.glob(str(RAW_MPD / "mpd.slice.*.json")))
    rows = []
    total_pl = 0
    total_tracks = 0
    matched_tracks = 0

    for fp in mpd_files:
        with open(fp) as f:
            d = json.load(f)
        for pl in d["playlists"]:
            total_pl += 1
            seq = []
            seen = set()
            for tr in pl["tracks"]:
                total_tracks += 1
                k = canonical_key(tr["artist_name"], tr["track_name"])
                if k in key_to_idx:
                    matched_tracks += 1
                    idx = key_to_idx[k]
                    if idx not in seen:
                        seen.add(idx)
                        seq.append(idx)
            if len(seq) >= MIN_EVAL_TRACKS:
                k_half = min(20, max(5, len(seq) // 2))
                rows.append(
                    {
                        "playlist_id": f"mpd_{pl['pid']}",
                        "title": str(pl.get("name", "")),
                        "genre": "spotify_mpd",
                        "n_tracks": len(seq),
                        "seed_1": seq[:1],
                        "target_1": seq[1:],
                        "seed_5": seq[:5],
                        "target_5": seq[5:],
                        "seed_half": seq[:k_half],
                        "target_half": seq[k_half:],
                        "full_seq": seq,
                    }
                )

    df = pd.DataFrame(rows)
    print(
        f"External Spotify MPD Zero-Shot Eval: {len(df):,}/{total_pl:,} playlists with >={MIN_EVAL_TRACKS} matched tracks "
        f"({matched_tracks:,}/{total_tracks:,} = {100*matched_tracks/max(1,total_tracks):.1f}% track coverage in 30k catalog)"
    )
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    playlists = parse_deezer_playlists()
    train_pl, val_pl, test_pl = split_by_creator(playlists)

    catalog_df, key_to_idx = build_catalog(train_pl)
    n_items = len(catalog_df)

    # Encode train playlists (min 3 catalog tracks so co-occurrence is meaningful)
    train_enc = encode_playlists(train_pl, key_to_idx, min_len=3)
    val_enc = encode_playlists(val_pl, key_to_idx, min_len=MIN_EVAL_TRACKS)
    test_enc = encode_playlists(test_pl, key_to_idx, min_len=MIN_EVAL_TRACKS)

    X_train = build_csr(train_enc, n_items)
    print(
        f"Train CSR matrix: shape={X_train.shape}, nnz={X_train.nnz:,}, "
        f"density={100*X_train.nnz/(X_train.shape[0]*X_train.shape[1]):.4f}%"
    )

    val_eval_df = build_eval_tasks(val_enc, "val")
    test_eval_df = build_eval_tasks(test_enc, "test")
    mpd_eval_df = build_mpd_zeroshot_eval(key_to_idx)

    # Save everything cleanly
    catalog_df.to_parquet(OUT_DIR / "catalog.parquet", index=False)
    sparse.save_npz(OUT_DIR / "X_train.npz", X_train)
    pd.DataFrame(train_enc).to_parquet(OUT_DIR / "train_playlists.parquet", index=False)
    val_eval_df.to_parquet(OUT_DIR / "val_eval.parquet", index=False)
    test_eval_df.to_parquet(OUT_DIR / "test_eval.parquet", index=False)
    mpd_eval_df.to_parquet(OUT_DIR / "mpd_zeroshot_eval.parquet", index=False)

    summary = {
        "n_raw_unique_playlists": len(playlists),
        "n_train_playlists": len(train_enc),
        "n_val_eval_playlists": len(val_eval_df),
        "n_test_eval_playlists": len(test_eval_df),
        "n_mpd_zeroshot_playlists": len(mpd_eval_df),
        "n_catalog_tracks": n_items,
        "n_catalog_artists": int(catalog_df["artist_idx"].nunique()),
        "train_nnz": int(X_train.nnz),
        "min_train_playlists": MIN_TRAIN_PLAYLISTS,
        "seed": SEED,
    }
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved canonical dataset to", OUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
