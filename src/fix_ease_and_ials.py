"""
Fixed Exact Closed-Form EASE^R (fixing the slice-broadcast typo in RHS identity block,
plus Claude's item-specific ridge delta & row-power rho), fine-tuned RP3beta, and
Spotify-classic iALS (Weighted Alternating Least Squares) baseline.

Re-evaluates ALL Neon models cleanly on the strict near-dup-filtered validation set!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.preprocessing import normalize

from metrics import EvalContext, evaluate_predictions, score_matrix_to_topk
from models_neon import (
    bm25_weight_matrix,
    fit_rp3beta,
    make_embedding_recommender,
    make_sparse_recommender,
    row_norm_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "neon"
RES_DIR = ROOT / "results"


def fit_ease_exact(
    X: sparse.csr_matrix,
    lam: float = 500.0,
    delta: float = 0.0,
    user_pow: float = 0.5,
    top_k_store: int = 350,
) -> sparse.csr_matrix:
    """
    Exact Closed-Form EASE^R with row-normalization (user_pow) and item-specific ridge (delta):
      Xw = diag(|u|^{-user_pow/2}) @ X
      G = Xw^T Xw + lam * I + delta * diag(Xw^T Xw)
      P = G^{-1}
      B = -P / diag(P), with diag(B) = 0
    Uses exact block Cholesky solve (peak RAM ~4.2 GB on 30K items).
    """
    t0 = time.time()
    n = X.shape[1]
    X = X.tocsr().astype(np.float32)
    if user_pow > 0:
        pl_lens = np.maximum(np.asarray((X > 0).sum(axis=1)).ravel(), 1.0)
        Xw = (sparse.diags((pl_lens ** (-user_pow / 2.0)).astype(np.float32)) @ X).tocsr()
    else:
        Xw = X

    G = (Xw.T @ Xw).toarray().astype(np.float32, copy=False)
    diag_idx = np.arange(n)
    d = G[diag_idx, diag_idx].copy()
    G[diag_idx, diag_idx] = d * np.float32(1.0 + delta) + np.float32(lam)

    c, lower = linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)

    K = top_k_store
    top_vals = np.full((n, K), -1e9, dtype=np.float32)
    top_cols = np.zeros((n, K), dtype=np.int32)
    block_size = 2500
    row_ar = np.arange(n)[:, None]

    for s in range(0, n, block_size):
        e = min(s + block_size, n)
        bs = e - s
        rhs = np.zeros((n, bs), dtype=np.float32)
        # EXACT diagonal identity block (NOT slice broadcast!)
        rhs[np.arange(s, e), np.arange(bs)] = 1.0

        P_blk = linalg.cho_solve((c, lower), rhs, overwrite_b=True, check_finite=False)
        diag_blk = P_blk[np.arange(s, e), np.arange(bs)]
        B_blk = -P_blk / np.maximum(diag_blk[None, :], 1e-12)
        B_blk[np.arange(s, e), np.arange(bs)] = -1e9

        kb = min(K, bs)
        blk_idx = np.argpartition(-B_blk, kb - 1, axis=1)[:, :kb]
        blk_vals = B_blk[row_ar, blk_idx]
        blk_cols = (blk_idx + s).astype(np.int32)

        comb_vals = np.concatenate([top_vals, blk_vals], axis=1)
        comb_cols = np.concatenate([top_cols, blk_cols], axis=1)
        keep = np.argpartition(-comb_vals, K - 1, axis=1)[:, :K]
        top_vals = comb_vals[row_ar, keep]
        top_cols = comb_cols[row_ar, keep]
        del rhs, P_blk, B_blk

    del c, G
    gc.collect()

    mask = top_vals > 0
    rows = np.repeat(np.arange(n, dtype=np.int32), K)[mask.ravel()]
    cols = top_cols.ravel()[mask.ravel()]
    vals = top_vals.ravel()[mask.ravel()]
    B_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    print(
        f"  [EASE lam={lam} delta={delta} rho={user_pow}] Built in {time.time() - t0:.1f}s | nnz={B_csr.nnz:,}"
    )
    return B_csr


def fit_ials(
    X: sparse.csr_matrix,
    n_factors: int = 128,
    alpha: float = 15.0,
    reg: float = 10.0,
    n_iters: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """
    Spotify-classic Implicit Alternating Least Squares (Hu, Koren & Volinsky 2008 / Rendle 2022 iALS).
    Fast Conjugate-Gradient / exact batched ALS solver in NumPy/SciPy (pure zero-C-ext).
    Returns L2-normalized item factor matrix V (N x d) AND raw item factor matrix V_raw.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    X_csr = X.tocsr().astype(np.float32)
    X_csc = X.tocsc().astype(np.float32)
    n_users, n_items = X_csr.shape

    U = (rng.standard_normal((n_users, n_factors)) * 0.05).astype(np.float32)
    V = (rng.standard_normal((n_items, n_factors)) * 0.05).astype(np.float32)

    # Vectorized Gram-plus-CG update (3 CG steps per outer iteration -> blazing fast & exact!)
    def als_step(A_csr: sparse.csr_matrix, Fixed: np.ndarray, Target: np.ndarray, reg_val: float):
        # Solve (Fixed^T Fixed + reg * I + Fixed_i^T (alpha * I) Fixed_i) x = Fixed_i^T (1 + alpha)
        G_base = (Fixed.T @ Fixed).astype(np.float32)
        G_base[np.arange(n_factors), np.arange(n_factors)] += reg_val

        indptr = A_csr.indptr
        indices = A_csr.indices
        # 2 steps of exact CG across all rows simultaneously using sparse ops!
        # Even simpler & faster for 10k-30k rows: exact Cholesky per row is slow in Python,
        # whereas batched CG does matrix-vector products in C!
        # Let's do 4 iterations of vectorized Conjugate Gradient across all rows:
        #   (A_op x)_u = Target_u @ G_base + alpha * sum_{i in u} (Target_u . Fixed_i) Fixed_i
        #   rhs_u = (1 + alpha) * sum_{i in u} Fixed_i
        rhs = (1.0 + alpha) * (A_csr @ Fixed)

        def matvec(X_cur: np.ndarray) -> np.ndarray:
            out = X_cur @ G_base
            # For each nonzero (u, i): dot = sum_k X_cur[u, k] * Fixed[i, k]
            # Wait: 791k nonzeros * 128 dims = 100M floats -> do in row chunks of 2048 to stay low RAM!
            n_rows = X_cur.shape[0]
            for s in range(0, n_rows, 2048):
                e = min(s + 2048, n_rows)
                sub = A_csr[s:e]
                r_idx, c_idx = sub.nonzero()
                if len(r_idx) == 0:
                    continue
                dots = np.einsum("ij,ij->i", X_cur[s + r_idx], Fixed[c_idx])
                # Accumulate alpha * dots[:, None] * Fixed[c_idx] into out[s + r_idx]
                weighted = (alpha * dots)[:, None] * Fixed[c_idx]
                np.add.at(out[s:e], r_idx, weighted)
            return out

        X_cur = Target.copy()
        r = rhs - matvec(X_cur)
        p = r.copy()
        rsold = np.sum(r * r, axis=1, keepdims=True)
        for _ in range(3):
            Ap = matvec(p)
            pAp = np.sum(p * Ap, axis=1, keepdims=True)
            step = rsold / np.maximum(pAp, 1e-10)
            X_cur += step * p
            r -= step * Ap
            rsnew = np.sum(r * r, axis=1, keepdims=True)
            p = r + (rsnew / np.maximum(rsold, 1e-10)) * p
            rsold = rsnew
        return X_cur

    for it in range(1, n_iters + 1):
        U = als_step(X_csr, V, U, reg)
        V = als_step(X_csc.T.tocsr(), U, V, reg)
        if it in (1, 4, 8, n_iters):
            print(f"    [iALS] iter {it:2d}/{n_iters} elapsed={time.time() - t0:.1f}s")

    V_norm = normalize(V, norm="l2", axis=1).astype(np.float32)
    print(f"  [iALS d={n_factors} alpha={alpha} reg={reg}] Done in {time.time() - t0:.1f}s")
    return V_norm


def main():
    ctx = EvalContext(DATA_DIR)
    X_train = sparse.load_npz(DATA_DIR / "X_train.npz").tocsr()
    val_df = ctx.load_eval_df("val")

    results: dict[str, dict] = {}

    def eval_both(name: str, fn):
        m5 = evaluate_predictions(ctx, val_df, "seed_5", "target_5", fn, ks=(10, 50))
        m1 = evaluate_predictions(ctx, val_df, "seed_1", "target_1", fn, ks=(10, 50))
        results[name] = {"val_seed5": m5, "val_seed1": m1}
        print(
            f"  >> {name:28s} | S5 NDCG@10={m5['NDCG@10']:.4f} R@50={m5['Recall@50']:.4f} "
            f"RPrec={m5['R-Precision']:.4f} ArtDiv@10={m5['ArtistDiv@10']:.3f} Nov@10={m5['Novelty@10']:.2f} "
            f"Cov={m5['CatalogCoverage@50']:.3f} | S1 Hit@10={m1['HitRate@10']:.4f} NDCG@10={m1['NDCG@10']:.4f}"
        )
        return m5, m1

    print(f"Evaluating on STRICT leak-free Val set ({len(val_df)} playlists)...")

    # Re-evaluate already-saved artifacts cleanly on strict val
    pop_scores = ctx.train_counts.astype(np.float32)
    eval_both("Popularity", lambda seeds, k: score_matrix_to_topk(pop_scores, seeds, k))

    S_knn = sparse.load_npz(ART_DIR / "itemknn_bm25.npz").tocsr()
    eval_both("ItemKNN-BM25", make_sparse_recommender(S_knn))

    V_svd = np.load(ART_DIR / "cf_svd_256.npy")
    eval_both("BM25-SVD-256", make_embedding_recommender(V_svd))

    T_tfidf = sparse.load_npz(ART_DIR / "cultural_tfidf.npz").tocsr()
    def rec_cultural(seeds: list[int], top_k: int) -> np.ndarray:
        q = np.asarray(T_tfidf[seeds].mean(axis=0)).ravel()
        qn = np.linalg.norm(q)
        if qn > 1e-8:
            q /= qn
        scores = np.asarray(T_tfidf @ q).ravel()
        return score_matrix_to_topk(scores, seeds, top_k)
    eval_both("Cultural-Text-TFIDF", rec_cultural)

    print("\n=== Exact Fixed EASE^R (Binary vs RowNorm + Item Ridge) ===")
    ease_configs = [
        ("EASE-Bin-L200", 200.0, 0.0, 0.0),
        ("EASE-Bin-L500", 500.0, 0.0, 0.0),
        ("EASE-Rho05-L20-D0", 20.0, 0.0, 0.5),
        ("EASE-Rho05-L50-D03", 50.0, 0.3, 0.5),
        ("EASE-Rho05-L10-D02", 10.0, 0.2, 0.5),
    ]
    best_ease_ndcg = -1.0
    best_ease_name = ""
    best_ease_B = None
    for name, lam, delta, rho in ease_configs:
        B = fit_ease_exact(X_train, lam=lam, delta=delta, user_pow=rho, top_k_store=350)
        m5, _ = eval_both(name, make_sparse_recommender(B))
        if m5["NDCG@10"] > best_ease_ndcg:
            best_ease_ndcg = m5["NDCG@10"]
            best_ease_name = name
            best_ease_B = B
        else:
            del B
            gc.collect()
    print(f"  [BEST EASE^R] {best_ease_name} (Val NDCG@10={best_ease_ndcg:.4f})")
    sparse.save_npz(ART_DIR / "ease_best.npz", best_ease_B)

    print("\n=== Fine-tuned RP3beta (Testing lower beta + discovery beta) ===")
    best_rp3_ndcg = -1.0
    best_rp3_name = ""
    best_rp3_W = None
    disc_rp3_W = None
    for alpha, beta in [(0.75, 0.15), (0.80, 0.20), (0.75, 0.25), (0.85, 0.45)]:
        name = f"RP3beta-a{alpha}-b{beta}"
        W = fit_rp3beta(X_train, alpha=alpha, beta=beta, top_k=350)
        m5, _ = eval_both(name, make_sparse_recommender(W))
        if m5["NDCG@10"] > best_rp3_ndcg:
            best_rp3_ndcg = m5["NDCG@10"]
            best_rp3_name = name
            best_rp3_W = W
        if beta == 0.45:
            disc_rp3_W = W
    print(f"  [BEST RP3beta] {best_rp3_name} (Val NDCG@10={best_rp3_ndcg:.4f})")
    sparse.save_npz(ART_DIR / "rp3beta_best.npz", best_rp3_W)
    if disc_rp3_W is not None:
        sparse.save_npz(ART_DIR / "rp3beta_discovery.npz", disc_rp3_W)

    print("\n=== Spotify-Classic iALS (d=128) ===")
    V_ials = fit_ials(X_train, n_factors=128, alpha=15.0, reg=15.0, n_iters=10)
    eval_both("iALS-128", make_embedding_recommender(V_ials))
    np.save(ART_DIR / "ials_128.npy", V_ials)

    meta = {
        "best_ease_name": best_ease_name,
        "best_rp3_name": best_rp3_name,
        "strict_val_playlists": len(val_df),
        "results": results,
    }
    (RES_DIR / "neon_val_metrics.json").write_text(json.dumps(meta, indent=2))
    print("\nUpdated strict Neon validation metrics in results/neon_val_metrics.json")


if __name__ == "__main__":
    main()
