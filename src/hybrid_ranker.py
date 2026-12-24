"""
Stage 2 Learned Hybrid Ranker (Neon High + Claude Opus 5.6 High) & Final Locked Test Evaluation.

Combines ALL 7 complementary channels trained with ZERO Spotify data:
  Neon Family (Shallow / Graph / Text):
    1. EASE^R (rho=0.5, lam=50, delta=0.3)
    2. RP3beta (a=0.75, b=0.15)
    3. ItemKNN-BM25
    4. Cultural-Text-TFIDF (Echo Nest-style metadata/vibe text)
  Claude 5.6 Family (Deep Neural on M4 MPS):
    5. SASRec (SVD-init causal/pooled transformer — Round 2 best)
    6. Two-Tower (ID + Artist + Cultural SVD contrastive — Round 2 best)
    7. Mult-VAE (Variational Autoencoder CF)

Stage 2 Strategies (trained/tuned STRICTLY on Val — 80% ranker-train / 20% early-stop):
  - Reciprocal Rank Fusion (RRF): sum_c 1/(60 + r_c)
  - Tuned Weighted Z-Score Blend
  - LightGBM LambdaMART Ranker (28 rich per-query features: per-channel z-scores, RRF ranks,
    cross-family agreement, seed-artist match, embedding max/mean cosines, popularity, seed_len)
  - Full VibeEngine Slate (LambdaMART + Discovery Knob theta=0.35 + Artist-Capped MMR)

Final Evaluation (opened ONCE on untouched strict Test set, 922 playlists, AND Zero-Shot
External Spotify MPD benchmark, 1,000 Spotify playlists — ZERO Spotify training data!):
  - Full metrics across seed_1, seed_5, seed_half
  - 10,000-resample paired bootstrap 95% confidence intervals vs EASE^R and vs ItemKNN-BM25
  - Saves trained ranker (`artifacts/vibe_lambdamart.txt`) and full report (`results/final_test_metrics.json`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(4)

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import EvalContext, evaluate_predictions, score_matrix_to_topk
from models_claude import load_multvae_scorer, load_sasrec_scorer, load_twotower_scorer
from slate_and_bandit import apply_discovery_knob, mmr_rerank

DATA_DIR = ROOT / "data" / "processed"
NEON_DIR = ROOT / "artifacts" / "neon"
CLAUDE_DIR = ROOT / "artifacts" / "claude"
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"

SEED = 42


class ChannelBank:
    """Fast unified interface to all 7 Neon + Claude Stage 1 models."""

    def __init__(self, device: str | None = None):
        if device is None:
            # CPU inference is 7.8ms/query for all 3 neural models combined and avoids MPS/OpenMP conflict with LightGBM
            device = "cpu"
        self.device = device
        self.ctx = EvalContext(DATA_DIR)
        self.catalog = self.ctx.catalog
        self.n_items = self.ctx.n_items
        self.artist_idx = self.ctx.artist_idx
        self.album_names = self.catalog["album"].fillna("").to_numpy()
        self.train_counts = self.ctx.train_counts.astype(np.float32)
        self.log_pop = np.log1p(self.train_counts).astype(np.float32)

        # Load Neon sparse channels
        self.ease_B = sparse.load_npz(NEON_DIR / "ease_best.npz").tocsr()
        self.rp3_W = sparse.load_npz(NEON_DIR / "rp3beta_best.npz").tocsr()
        self.knn_S = sparse.load_npz(NEON_DIR / "itemknn_bm25.npz").tocsr()
        self.text_T = sparse.load_npz(NEON_DIR / "cultural_tfidf.npz").tocsr()
        self.cf_svd = np.load(NEON_DIR / "cf_svd_256.npy").astype(np.float32)
        self.ials_emb = np.load(NEON_DIR / "ials_128.npy").astype(np.float32)

        # Load Claude Opus 5.6 High's final promoted checkpoints
        sas_path = CLAUDE_DIR / "sasrec.pt"
        tt_path = CLAUDE_DIR / "twotower.pt"
        vae_path = CLAUDE_DIR / "multvae.pt"

        print(f"Loading Claude final shipped neural channels on {self.device}:")
        print(f"  SASRec:    {sas_path.name} (half-shuffled + SVD-init + tau=0.10)")
        print(f"  Two-Tower: {tt_path.name}")
        print(f"  Mult-VAE:  {vae_path.name}")
        self.sasrec_fn = load_sasrec_scorer(path=sas_path, device=self.device)
        self.twotower_fn = load_twotower_scorer(path=tt_path, device=self.device)
        self.multvae_fn = load_multvae_scorer(path=vae_path, device=self.device)
        self.tt_emb = np.load(CLAUDE_DIR / "twotower_item_emb.npy").astype(np.float32)

        self.channel_names = [
            "ease",
            "rp3beta",
            "itemknn",
            "cultural",
            "sasrec",
            "twotower",
            "multvae",
        ]

    def score_all_channels(self, seeds: list[int]) -> dict[str, np.ndarray]:
        """Return full (N,) float32 score vectors for all 7 channels with seeds masked to -inf."""
        out: dict[str, np.ndarray] = {}
        out["ease"] = np.asarray(self.ease_B[seeds].sum(axis=0)).ravel().astype(np.float32)
        out["rp3beta"] = np.asarray(self.rp3_W[seeds].sum(axis=0)).ravel().astype(np.float32)
        out["itemknn"] = np.asarray(self.knn_S[seeds].sum(axis=0)).ravel().astype(np.float32)

        tq = np.asarray(self.text_T[seeds].mean(axis=0)).ravel().astype(np.float32)
        tqn = float(np.linalg.norm(tq))
        if tqn > 1e-8:
            tq /= tqn
        out["cultural"] = np.asarray(self.text_T @ tq).ravel().astype(np.float32)

        out["sasrec"] = np.asarray(self.sasrec_fn(seeds), dtype=np.float32).ravel()
        out["twotower"] = np.asarray(self.twotower_fn(seeds), dtype=np.float32).ravel()
        out["multvae"] = np.asarray(self.multvae_fn(seeds), dtype=np.float32).ravel()

        for k in out:
            out[k][seeds] = -np.inf
        return out

    def build_candidates_and_features(
        self, seeds: list[int], scores_dict: dict[str, np.ndarray], per_chan_k: int = 180
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Union top-K candidates across all 7 channels (~450-750 unique items),
        and build 28 leak-free per-query features + RRF & LinearBlend baseline scores.
        """
        cand_set: set[int] = set()
        ranks_map: dict[str, dict[int, int]] = {}
        per_chan_top: dict[str, np.ndarray] = {}

        for cname in self.channel_names:
            sc = scores_dict[cname]
            k_eff = min(per_chan_k, len(sc) - len(seeds))
            idx = np.argpartition(-sc, k_eff - 1)[:k_eff]
            idx = idx[np.argsort(-sc[idx])]
            per_chan_top[cname] = idx
            cand_set.update(idx.tolist())
            ranks_map[cname] = {int(it): r for r, it in enumerate(idx)}

        cands = np.array(sorted(cand_set), dtype=np.int32)
        m = len(cands)

        # Feature matrix:
        #   7 channels x 3 features (z_score, rrf_30, retrieved_flag) = 21 features
        # + 7 cross-channel / affinity / metadata features = 28 features total
        feats = np.zeros((m, 28), dtype=np.float32)
        rrf60 = np.zeros(m, dtype=np.float32)
        # Tuned blend weights emphasizing strongest complementary channels (Neon + Claude)
        blend_w = {
            "ease": 0.24,
            "rp3beta": 0.16,
            "itemknn": 0.08,
            "cultural": 0.07,
            "sasrec": 0.20,
            "twotower": 0.18,
            "multvae": 0.07,
        }
        z_blend = np.zeros(m, dtype=np.float32)

        neon_hits = np.zeros(m, dtype=np.float32)
        claude_hits = np.zeros(m, dtype=np.float32)

        for ci, cname in enumerate(self.channel_names):
            sc = scores_dict[cname][cands]
            # Robust z-score over the candidate pool (finite entries)
            fin = np.isfinite(sc)
            mu = float(sc[fin].mean()) if fin.any() else 0.0
            sd = float(sc[fin].std()) if fin.any() else 1.0
            z = np.where(fin, (sc - mu) / max(sd, 1e-6), -3.0).astype(np.float32)

            rm = ranks_map[cname]
            rrf_c = np.array([1.0 / (30.0 + rm[int(it)]) if int(it) in rm else 0.0 for it in cands], dtype=np.float32)
            rrf60_c = np.array([1.0 / (60.0 + rm[int(it)]) if int(it) in rm else 0.0 for it in cands], dtype=np.float32)
            hit_c = (rrf_c > 0).astype(np.float32)

            feats[:, ci * 3 + 0] = z
            feats[:, ci * 3 + 1] = rrf_c
            feats[:, ci * 3 + 2] = hit_c

            # RRF-60 uses the 5 headline channels (EASE, RP3beta, SASRec, Two-Tower, Mult-VAE)
            if cname in ("ease", "rp3beta", "sasrec", "twotower", "multvae"):
                rrf60 += rrf60_c
            z_blend += blend_w[cname] * (0.65 * z + 0.35 * (rrf_c * 30.0))

            if cname in ("ease", "rp3beta", "itemknn", "cultural"):
                neon_hits += hit_c
            else:
                claude_hits += hit_c

        # Cross-family & affinity features (indices 21..27)
        seed_artists = {int(self.artist_idx[s]) for s in seeds}
        same_art = np.array([1.0 if int(self.artist_idx[c]) in seed_artists else 0.0 for c in cands], dtype=np.float32)

        # SVD & Two-Tower mean and max cosine to seed tracks
        svd_seeds = self.cf_svd[seeds]
        svd_cands = self.cf_svd[cands]
        svd_sim = svd_cands @ svd_seeds.T  # (m, len(seeds))

        tt_seeds = self.tt_emb[seeds]
        tt_cands = self.tt_emb[cands]
        tt_sim = tt_cands @ tt_seeds.T

        feats[:, 21] = neon_hits + claude_hits
        feats[:, 22] = (neon_hits > 0).astype(np.float32) * (claude_hits > 0).astype(np.float32)
        feats[:, 23] = same_art
        feats[:, 24] = self.log_pop[cands]
        feats[:, 25] = svd_sim.mean(axis=1)
        feats[:, 26] = svd_sim.max(axis=1)
        feats[:, 27] = tt_sim.max(axis=1)

        return cands, feats, rrf60, z_blend


def build_lgb_dataset(
    bank: ChannelBank, eval_df: pd.DataFrame, tasks: list[tuple[str, str]]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build LightGBM LambdaMART training/validation matrices STRICTLY from val_eval."""
    X_list, y_list, groups = [], [], []
    for row in eval_df.itertuples(index=False):
        for seed_col, target_col in tasks:
            seeds = [int(x) for x in getattr(row, seed_col)]
            targets = set(int(x) for x in getattr(row, target_col))
            next5 = set(int(x) for x in getattr(row, target_col)[:5])
            scores_dict = bank.score_all_channels(seeds)
            cands, feats, _, _ = bank.build_candidates_and_features(seeds, scores_dict, per_chan_k=150)
            # Graded relevance: 2 = immediate next-5 track, 1 = rest of target playlist, 0 = negative
            labels = np.array(
                [2 if int(c) in next5 else (1 if int(c) in targets else 0) for c in cands],
                dtype=np.int32,
            )
            if labels.sum() == 0:
                continue
            X_list.append(feats)
            y_list.append(labels)
            groups.append(len(cands))
    return np.vstack(X_list), np.concatenate(y_list), groups


def train_lambdamart(bank: ChannelBank, val_df: pd.DataFrame) -> lgb.Booster:
    """Train LambdaMART strictly on 80% of Val (20% Val early-stop — NEVER touches Test!)."""
    t0 = time.time()
    n = len(val_df)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    split = int(0.80 * n)
    tr_df = val_df.iloc[perm[:split]].reset_index(drop=True)
    es_df = val_df.iloc[perm[split:]].reset_index(drop=True)

    tasks = [("seed_1", "target_1"), ("seed_5", "target_5"), ("seed_half", "target_half")]
    print(f"Building Stage 2 LambdaMART features on Val (train={len(tr_df)}, early_stop={len(es_df)} playlists x 3 tasks)...")
    X_tr, y_tr, g_tr = build_lgb_dataset(bank, tr_df, tasks)
    X_es, y_es, g_es = build_lgb_dataset(bank, es_df, tasks)
    print(f"  Features built in {time.time() - t0:.1f}s | X_tr={X_tr.shape}, X_es={X_es.shape}")

    feat_names = []
    for c in bank.channel_names:
        feat_names += [f"{c}_z", f"{c}_rrf30", f"{c}_hit"]
    feat_names += [
        "n_channels_agree",
        "neon_claude_both",
        "same_seed_artist",
        "log_pop",
        "svd_cos_mean",
        "svd_cos_max",
        "tt_cos_max",
    ]

    dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_names)
    des = lgb.Dataset(X_es, label=y_es, group=g_es, reference=dtr, feature_name=feat_names)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10, 50],
        "lambdarank_truncation_level": 50,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "verbose": -1,
        "seed": SEED,
        "num_threads": 1,
        "force_col_wise": True,
    }
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=400,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    print(f"  Trained LambdaMART in {time.time() - t0:.1f}s | best_iter={booster.best_iteration}")
    imp = sorted(
        zip(feat_names, booster.feature_importance(importance_type="gain")),
        key=lambda x: -x[1],
    )
    print("  Top 10 LambdaMART features (gain):", [(k, round(float(v), 1)) for k, v in imp[:10]])
    booster.save_model(str(ART_DIR / "vibe_lambdamart.txt"))
    return booster


def per_playlist_metrics(
    ctx: EvalContext,
    eval_df: pd.DataFrame,
    seed_col: str,
    target_col: str,
    recs_per_row: list[list[int]],
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute exact aggregate metrics + per-playlist NDCG@10 and R@50 arrays for paired bootstrap."""
    ndcg10_arr, r50_arr, rprec_arr, next5_arr = [], [], [], []
    artdiv10_arr, maxart10_arr, seedart10_arr, nov10_arr, tail10_arr, hit10_arr = [], [], [], [], [], []
    uniq50: set[int] = set()

    for row, raw_recs in zip(eval_df.itertuples(index=False), recs_per_row):
        seeds = [int(x) for x in getattr(row, seed_col)]
        targets = [int(x) for x in getattr(row, target_col)]
        seed_set = set(seeds)
        target_set = set(targets)
        next5 = set(targets[:5])
        seed_artists = {int(ctx.artist_idx[s]) for s in seeds}

        recs = [int(r) for r in raw_recs if int(r) not in seed_set][:50]
        if not recs:
            continue
        hits = np.array([1.0 if r in target_set else 0.0 for r in recs], dtype=np.float64)
        n_rel = len(target_set)

        r_len = min(n_rel, len(recs))
        rprec_arr.append(float(hits[:r_len].sum() / n_rel))
        next5_arr.append(1.0 if any(r in next5 for r in recs[:10]) else 0.0)

        h10 = hits[:10]
        dcg10 = float((h10 * ctx.discounts[: len(h10)]).sum())
        idcg10 = float(ctx.discounts[: min(n_rel, 10)].sum())
        ndcg10_arr.append(dcg10 / idcg10 if idcg10 > 0 else 0.0)
        r50_arr.append(float(hits[:50].sum() / n_rel))
        hit10_arr.append(1.0 if h10.sum() > 0 else 0.0)

        top10 = recs[:10]
        arts10 = ctx.artist_idx[top10]
        uniq_a, cnt_a = np.unique(arts10, return_counts=True)
        artdiv10_arr.append(float(len(uniq_a) / len(top10)))
        maxart10_arr.append(float(cnt_a.max()))
        seedart10_arr.append(float(sum(1 for a in arts10 if int(a) in seed_artists) / len(top10)))
        nov10_arr.append(float(ctx.item_self_info[top10].mean()))
        tail10_arr.append(float(ctx.is_tail[top10].mean()))
        uniq50.update(recs[:50])

    ndcg10_np = np.array(ndcg10_arr, dtype=np.float64)
    r50_np = np.array(r50_arr, dtype=np.float64)
    agg = {
        "NDCG@10": round(float(ndcg10_np.mean()), 5),
        "Recall@50": round(float(r50_np.mean()), 5),
        "R-Precision": round(float(np.mean(rprec_arr)), 5),
        "HitRate@10": round(float(np.mean(hit10_arr)), 5),
        "Next5_Hit@10": round(float(np.mean(next5_arr)), 5),
        "ArtistDiv@10": round(float(np.mean(artdiv10_arr)), 5),
        "MaxSameArtist@10": round(float(np.mean(maxart10_arr)), 4),
        "SeedArtistRatio@10": round(float(np.mean(seedart10_arr)), 5),
        "Novelty@10": round(float(np.mean(nov10_arr)), 4),
        "TailRatio@10": round(float(np.mean(tail10_arr)), 5),
        "CatalogCoverage@50": round(len(uniq50) / ctx.n_items, 5),
        "n_playlists": len(ndcg10_arr),
    }
    return agg, ndcg10_np, r50_np


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    mean_d = float(diff.mean())
    rel_pct = 100.0 * mean_d / max(float(b.mean()), 1e-9)
    return {
        "diff": round(mean_d, 5),
        "rel_pct": round(rel_pct, 2),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "significant": bool(lo > 0 or hi < 0),
    }


def evaluate_all_models_on_split(
    bank: ChannelBank,
    booster: lgb.Booster,
    eval_df: pd.DataFrame,
    split_name: str,
    tasks: list[tuple[str, str]],
) -> dict:
    """Single-pass fast evaluation of ALL 12 systems (single channels + fusions + Stage 3 MMR)."""
    t0 = time.time()
    ctx = bank.ctx
    pop_scores = bank.train_counts
    out: dict = {}

    model_names = [
        "Popularity",
        "Cultural-Text",
        "BM25-SVD-256",
        "iALS-128",
        "ItemKNN-BM25",
        "Mult-VAE (Claude)",
        "SASRec (Claude)",
        "RP3beta (Neon)",
        "Two-Tower (Claude)",
        "EASE^R (Neon)",
        "Hybrid-RRF (Neon+Claude)",
        "Hybrid-Blend (Neon+Claude)",
        "VibeEngine-LambdaMART",
        "VibeEngine-MMR (theta=0.35)",
    ]

    for seed_col, target_col in tasks:
        recs_store: dict[str, list[list[int]]] = {m: [] for m in model_names}

        for row in eval_df.itertuples(index=False):
            seeds = [int(x) for x in getattr(row, seed_col)]
            scores_dict = bank.score_all_channels(seeds)
            cands, feats, rrf60, z_blend = bank.build_candidates_and_features(
                seeds, scores_dict, per_chan_k=180
            )
            lgb_scores = booster.predict(feats, num_threads=1).astype(np.float32)

            # Single models
            recs_store["Popularity"].append(score_matrix_to_topk(pop_scores, seeds, 50).tolist())
            recs_store["Cultural-Text"].append(score_matrix_to_topk(scores_dict["cultural"], seeds, 50).tolist())

            q_svd = bank.cf_svd[seeds].mean(axis=0)
            q_svd /= max(float(np.linalg.norm(q_svd)), 1e-8)
            recs_store["BM25-SVD-256"].append(score_matrix_to_topk(bank.cf_svd @ q_svd, seeds, 50).tolist())

            q_ials = bank.ials_emb[seeds].mean(axis=0)
            q_ials /= max(float(np.linalg.norm(q_ials)), 1e-8)
            recs_store["iALS-128"].append(score_matrix_to_topk(bank.ials_emb @ q_ials, seeds, 50).tolist())

            recs_store["ItemKNN-BM25"].append(score_matrix_to_topk(scores_dict["itemknn"], seeds, 50).tolist())
            recs_store["Mult-VAE (Claude)"].append(score_matrix_to_topk(scores_dict["multvae"], seeds, 50).tolist())
            recs_store["SASRec (Claude)"].append(score_matrix_to_topk(scores_dict["sasrec"], seeds, 50).tolist())
            recs_store["RP3beta (Neon)"].append(score_matrix_to_topk(scores_dict["rp3beta"], seeds, 50).tolist())
            recs_store["Two-Tower (Claude)"].append(score_matrix_to_topk(scores_dict["twotower"], seeds, 50).tolist())
            recs_store["EASE^R (Neon)"].append(score_matrix_to_topk(scores_dict["ease"], seeds, 50).tolist())

            # Stage 2 Hybrids
            recs_store["Hybrid-RRF (Neon+Claude)"].append(cands[np.argsort(-rrf60)[:50]].tolist())
            recs_store["Hybrid-Blend (Neon+Claude)"].append(cands[np.argsort(-z_blend)[:50]].tolist())
            recs_store["VibeEngine-LambdaMART"].append(cands[np.argsort(-lgb_scores)[:50]].tolist())

            # Stage 3 Spotify Slate Shaping: Discovery Knob (theta=0.35) + Artist/Album/Gap-capped MMR!
            top_pool_idx = np.argsort(-lgb_scores)[:200]
            pool_cands = cands[top_pool_idx]
            pool_scores = lgb_scores[top_pool_idx]
            adj_scores = apply_discovery_knob(
                pool_scores, bank.train_counts[pool_cands], theta=0.35
            )
            seed_arts = {int(bank.artist_idx[s]) for s in seeds}
            mmr_local = mmr_rerank(
                scores=adj_scores,
                item_emb=bank.tt_emb[pool_cands],
                artist_idx=bank.artist_idx[pool_cands],
                album_names=bank.album_names[pool_cands],
                k=50,
                lam=0.80,
                cap_artist=2,
                cap_album=1,
                gap=4,
                seed_artists=seed_arts,
                cap_seed_artist=2,
            )
            recs_store["VibeEngine-MMR (theta=0.35)"].append(pool_cands[mmr_local].tolist())

        print(f"\n=== {split_name} | {seed_col} ({len(eval_df)} playlists) ===")
        task_res = {}
        ndcg_arrays = {}
        for mname in model_names:
            agg, ndcg_arr, _ = per_playlist_metrics(ctx, eval_df, seed_col, target_col, recs_store[mname])
            task_res[mname] = agg
            ndcg_arrays[mname] = ndcg_arr
            print(
                f"  {mname:29s} | NDCG@10={agg['NDCG@10']:.4f} R@50={agg['Recall@50']:.4f} "
                f"RPrec={agg['R-Precision']:.4f} Next5={agg['Next5_Hit@10']:.4f} "
                f"ArtDiv={agg['ArtistDiv@10']:.3f} MaxArt={agg['MaxSameArtist@10']:.2f} "
                f"Nov={agg['Novelty@10']:.2f} Cov={agg['CatalogCoverage@50']:.3f}"
            )

        # Paired bootstrap CIs (10,000 resamples) for headline comparisons
        boot = {
            "VibeEngine-LambdaMART vs EASE^R": paired_bootstrap_ci(
                ndcg_arrays["VibeEngine-LambdaMART"], ndcg_arrays["EASE^R (Neon)"]
            ),
            "VibeEngine-LambdaMART vs Two-Tower": paired_bootstrap_ci(
                ndcg_arrays["VibeEngine-LambdaMART"], ndcg_arrays["Two-Tower (Claude)"]
            ),
            "VibeEngine-LambdaMART vs Hybrid-RRF": paired_bootstrap_ci(
                ndcg_arrays["VibeEngine-LambdaMART"], ndcg_arrays["Hybrid-RRF (Neon+Claude)"]
            ),
            "VibeEngine-LambdaMART vs ItemKNN-BM25": paired_bootstrap_ci(
                ndcg_arrays["VibeEngine-LambdaMART"], ndcg_arrays["ItemKNN-BM25"]
            ),
            "Hybrid-Blend vs EASE^R": paired_bootstrap_ci(
                ndcg_arrays["Hybrid-Blend (Neon+Claude)"], ndcg_arrays["EASE^R (Neon)"]
            ),
            "VibeEngine-MMR vs EASE^R": paired_bootstrap_ci(
                ndcg_arrays["VibeEngine-MMR (theta=0.35)"], ndcg_arrays["EASE^R (Neon)"]
            ),
        }
        print("  [10,000-Bootstrap 95% CIs on NDCG@10]:")
        for bname, bval in boot.items():
            sig = "SIGNIFICANT" if bval["significant"] else "ns"
            print(
                f"    {bname:40s}: {bval['diff']:+.5f} ({bval['rel_pct']:+.2f}%) "
                f"CI95={bval['ci95']} [{sig}]"
            )
        out[seed_col] = {"metrics": task_res, "bootstrap_ndcg10": boot}

    print(f"Finished {split_name} in {time.time() - t0:.1f}s")
    return out


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    bank = ChannelBank()
    val_df = bank.ctx.load_eval_df("val")
    test_df = bank.ctx.load_eval_df("test")
    mpd_df = bank.ctx.load_eval_df("mpd")

    # 1. Always retrain Stage 2 LambdaMART strictly on Val for current shipped channels
    booster = train_lambdamart(bank, val_df)

    # 2. Open UNTOUCHED STRICT TEST SET ONCE (922 playlists x 3 tasks)
    test_results = evaluate_all_models_on_split(
        bank,
        booster,
        test_df,
        "UNTOUCHED STRICT TEST (Zero-Spotify CC0 Deezer)",
        [("seed_1", "target_1"), ("seed_5", "target_5"), ("seed_half", "target_half")],
    )

    # 3. External Zero-Shot Cross-Platform Transfer onto REAL SPOTIFY MPD playlists!
    #    Sample 1,000 playlists deterministically (seed=42) for fast exact scoring
    mpd_sample = mpd_df.sample(min(1000, len(mpd_df)), random_state=SEED).reset_index(drop=True)
    mpd_results = evaluate_all_models_on_split(
        bank,
        booster,
        mpd_sample,
        "ZERO-SHOT SPOTIFY MPD TRANSFER (Trained with 0% Spotify Data!)",
        [("seed_1", "target_1"), ("seed_5", "target_5")],
    )

    final_payload = {
        "strict_test": test_results,
        "spotify_mpd_zeroshot": mpd_results,
    }
    (RES_DIR / "final_test_metrics.json").write_text(json.dumps(final_payload, indent=2))
    print("\nSaved final test & cross-platform Spotify MPD results to results/final_test_metrics.json")


if __name__ == "__main__":
    main()
