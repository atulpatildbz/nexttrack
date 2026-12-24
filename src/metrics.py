"""
Shared, strictly standardized evaluation harness for VibeEngine (Zero-Spotify RecSys).
Used identically across ALL models trained by Gemini Neon (High) and Claude Opus 5.6 (High).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd


class EvalContext:
    def __init__(self, processed_dir: Path | str = "data/processed"):
        self.dir = Path(processed_dir)
        self.catalog = pd.read_parquet(self.dir / "catalog.parquet")
        self.n_items = len(self.catalog)
        self.artist_idx = self.catalog["artist_idx"].to_numpy(dtype=np.int32)
        self.train_counts = self.catalog["train_count"].to_numpy(dtype=np.float64)
        total_occ = self.train_counts.sum()
        self.item_prob = np.clip(self.train_counts / total_occ, 1e-12, 1.0)
        self.item_self_info = -np.log2(self.item_prob)  # bits (higher = more novel/deep cut)

        # Long tail = tracks below the 80th percentile of train_count (bottom 80% by popularity)
        p80 = np.percentile(self.train_counts, 80)
        self.is_tail = self.train_counts <= p80

        # Precompute discount weights for NDCG up to K=100
        self.discounts = 1.0 / np.log2(np.arange(2, 102, dtype=np.float64))

    def load_eval_df(self, split: str = "val") -> pd.DataFrame:
        mapping = {
            "val": "val_eval.parquet",
            "test": "test_eval.parquet",
            "mpd": "mpd_zeroshot_eval.parquet",
        }
        return pd.read_parquet(self.dir / mapping[split])


def evaluate_predictions(
    ctx: EvalContext,
    eval_df: pd.DataFrame,
    seed_col: str,
    target_col: str,
    recommend_fn: Callable[[list[int], int], list[int] | np.ndarray],
    ks: tuple[int, ...] = (10, 50),
    max_playlists: int | None = None,
) -> dict[str, float]:
    """
    Evaluate a recommender function `recommend_fn(seed_indices, top_k) -> ranked item indices`.
    Strictly masks out seed items before computing metrics (even if model forgot, we assert/filter).
    """
    max_k = max(max(ks), 50)
    rows = eval_df if max_playlists is None else eval_df.iloc[:max_playlists]

    sums: dict[str, float] = {}
    def add(name: str, val: float):
        sums[name] = sums.get(name, 0.0) + val

    unique_recommended_50: set[int] = set()
    n_eval = 0

    for row in rows.itertuples(index=False):
        seeds = [int(x) for x in getattr(row, seed_col)]
        targets = [int(x) for x in getattr(row, target_col)]
        if not seeds or not targets:
            continue
        seed_set = set(seeds)
        target_set = set(targets)
        seed_artists = {int(ctx.artist_idx[s]) for s in seeds}

        # Ask for extra in case any seed leaked into output, then filter cleanly
        raw_recs = list(recommend_fn(seeds, max_k + len(seed_set)))
        recs = []
        seen = set()
        for item in raw_recs:
            idx = int(item)
            if idx in seed_set or idx in seen or idx < 0 or idx >= ctx.n_items:
                continue
            seen.add(idx)
            recs.append(idx)
            if len(recs) >= max_k:
                break

        if not recs:
            continue

        n_eval += 1
        hits = np.array([1.0 if r in target_set else 0.0 for r in recs], dtype=np.float64)
        n_rel = len(target_set)

        # R-Precision (official Spotify MPD metric): precision at R = |targets|
        r_len = min(n_rel, len(recs))
        r_prec = float(hits[:r_len].sum() / n_rel) if n_rel > 0 else 0.0
        add("R-Precision", r_prec)

        # Exact-next-track hit (for sequential flow): first 5 target tracks
        next5 = set(targets[:5])
        next5_hit10 = 1.0 if any(r in next5 for r in recs[:10]) else 0.0
        add("Next5_Hit@10", next5_hit10)

        for k in ks:
            top_k = recs[:k]
            hk = hits[:k]
            k_eff = len(top_k)
            if k_eff == 0:
                continue

            # Recall@K
            add(f"Recall@{k}", float(hk.sum() / n_rel))

            # HitRate@K
            add(f"HitRate@{k}", 1.0 if hk.sum() > 0 else 0.0)

            # NDCG@K
            dcg = float((hk * ctx.discounts[:k_eff]).sum())
            ideal_len = min(n_rel, k)
            idcg = float(ctx.discounts[:ideal_len].sum())
            add(f"NDCG@{k}", dcg / idcg if idcg > 0 else 0.0)

            # Artist Diversity@K
            arts = ctx.artist_idx[top_k]
            uniq_arts, counts = np.unique(arts, return_counts=True)
            add(f"ArtistDiv@{k}", float(len(uniq_arts) / k_eff))
            add(f"MaxSameArtist@{k}", float(counts.max()))
            add(
                f"SeedArtistRatio@{k}",
                float(sum(1 for a in arts if int(a) in seed_artists) / k_eff),
            )

            # Novelty@K (mean self-information in bits)
            add(f"Novelty@{k}", float(ctx.item_self_info[top_k].mean()))
            add(f"TailRatio@{k}", float(ctx.is_tail[top_k].mean()))

        unique_recommended_50.update(recs[:50])

    if n_eval == 0:
        return {}

    metrics = {k: round(v / n_eval, 5) for k, v in sums.items()}
    metrics["CatalogCoverage@50"] = round(len(unique_recommended_50) / ctx.n_items, 5)
    metrics["n_playlists"] = n_eval
    return metrics


def score_matrix_to_topk(scores: np.ndarray, seed_indices: list[int], top_k: int) -> np.ndarray:
    """Fast argpartition top-K extractor that strictly masks seed indices."""
    s = scores.copy()
    s[seed_indices] = -np.inf
    k = min(top_k, len(s) - len(seed_indices))
    if k <= 0:
        return np.array([], dtype=np.int32)
    idx = np.argpartition(-s, k - 1)[:k]
    idx = idx[np.argsort(-s[idx])]
    return idx.astype(np.int32)
