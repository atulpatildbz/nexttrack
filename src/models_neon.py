"""
Model Family A (Gemini Neon High):
Spotify-grade Classical, Graph, Matrix-Factorization, and Cultural-Text Retrievers.
Trained 100% on Zero-Spotify CC0 Deezer Playlists (`data/processed/`).

Models implemented & tuned on Validation:
1. Popularity Baseline (sanity benchmark)
2. ItemKNN-BM25 (classic Spotify collaborative co-occurrence)
3. Exact Closed-Form EASE^R (both Binary and Playlist-Length-Normalized / BM25-weighted)
4. RP3beta (3-hop Bipartite Graph Random Walk with popularity debiasing)
5. BM25-SVD Latent Factors (Spotify WMF/Discover-Weekly dense embedding space V: 30000 x 256)
6. Cultural-Vibe Text Retriever (Echo Nest-style TF-IDF over train-only playlist titles/genres/metadata)

Saves compact, fast-inference artifacts to `artifacts/neon/` and validation metrics to `results/neon_val_metrics.json`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from metrics import EvalContext, evaluate_predictions, score_matrix_to_topk

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "neon"
RES_DIR = ROOT / "results"


def bm25_weight_matrix(X: sparse.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sparse.csr_matrix:
    """Apply BM25 weighting to playlist-track CSR matrix (playlists=docs, tracks=terms)."""
    X = X.tocsr().astype(np.float32)
    n_pl, n_items = X.shape
    pl_lens = np.asarray(X.sum(axis=1)).ravel()
    avg_len = float(pl_lens.mean())
    item_df = np.asarray(X.sum(axis=0)).ravel()
    idf = np.log((n_pl - item_df + 0.5) / (item_df + 0.5) + 1.0).astype(np.float32)

    # Row-normalize length factor
    row_denom = (1.0 - b + b * (pl_lens / max(avg_len, 1e-6))).astype(np.float32)
    row_scale = ((k1 + 1.0) / (1.0 + k1 * row_denom)).astype(np.float32)

    # W = diag(row_scale) @ X @ diag(idf)
    W = sparse.diags(row_scale) @ X @ sparse.diags(idf)
    return W.tocsr().astype(np.float32)


def row_norm_matrix(X: sparse.csr_matrix, power: float = 0.5) -> sparse.csr_matrix:
    """Weight each playlist by |P|^{-power} so 500-track dumps don't drown out tight 15-track vibe playlists."""
    X = X.tocsr().astype(np.float32)
    pl_lens = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    scales = (pl_lens ** (-power)).astype(np.float32)
    return (sparse.diags(scales) @ X).tocsr().astype(np.float32)


def sparsify_topk_rows(M: np.ndarray, top_k: int = 300) -> sparse.csr_matrix:
    """Keep top-K positive entries per row of a dense (N x N) matrix -> compact ~36MB CSR!"""
    n = M.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), top_k)
    cols = np.empty(n * top_k, dtype=np.int32)
    vals = np.empty(n * top_k, dtype=np.float32)
    chunk = 1000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sub = M[start:end]
        idx = np.argpartition(-sub, top_k - 1, axis=1)[:, :top_k]
        row_arange = np.arange(end - start)[:, None]
        v = sub[row_arange, idx]
        # Zero out non-positive weights so CSR stays clean
        v = np.maximum(v, 0.0)
        cols[start * top_k : end * top_k] = idx.ravel()
        vals[start * top_k : end * top_k] = v.ravel()
    csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    csr.eliminate_zeros()
    return csr


def fit_ease(X_weighted: sparse.csr_matrix, l2_reg: float, top_k_store: int = 300) -> sparse.csr_matrix:
    """
    Exact closed-form EASE^R (Steck, WWW 2019):
      G = X^T X + lambda * I
      P = G^{-1}  (via float32 Cholesky on Apple Accelerate BLAS!)
      B = -P / diag(P), with diag(B) = 0
    Returns sparsified top-K B^T (row i = neighbors of seed item i) for <1ms inference!
    Note: for scoring seed vector u, score = u @ B, so row i of B contains B[i, j] = contribution of seed i to candidate j.
    """
    t0 = time.time()
    n = X_weighted.shape[1]
    print(f"  [EASE] Computing Gram matrix G ({n}x{n}) with l2={l2_reg}...")
    G = (X_weighted.T @ X_weighted).toarray().astype(np.float32, copy=False)
    diag_idx = np.arange(n)
    G[diag_idx, diag_idx] += np.float32(l2_reg)
    print(f"  [EASE] Gram built in {time.time() - t0:.1f}s; running Cholesky inverse...")

    t1 = time.time()
    # Cholesky factorization in-place (low memory ~3.6GB)
    c, lower = linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    # Invert via cho_solve against identity in chunks? Wait: cho_solve(eye) allocates another 3.6GB (total 7.2GB, safe on 16GB!).
    # Even safer & faster: solve in column blocks of 2500 -> peak RAM stays ~4.2GB!
    inv_diag = np.empty(n, dtype=np.float32)
    # Wait: to compute B[i, j] = -P[i, j] / P[j, j], we need P[j, j] (diagonal of inverse) first,
    # OR since P is symmetric, B_col_j = -P[:, j] / P[j, j], which IS column j of B!
    # We want top_k_store per ROW of B (seed i -> candidates j), OR we can keep top_k_store per COLUMN of B (candidate j <- seeds i)
    # and transpose! Let's check: keeping top-K per column of B (or solving chunks of P) is super memory-efficient!
    # Actually, let's compute column chunks of P: for chunk J = [s:e], P[:, J] = cho_solve(I[:, J]).
    # Then diag(P)[J] = P[J, J], and B[:, J] = -P[:, J] / diag(P)[J] with B[j, j] = 0!
    # Wait: if we store top-K per COLUMN of B (best 300 seeds for each candidate) vs top-K per ROW of B (best 300 candidates for each seed):
    # Top-K per ROW of B is what we want for retrieval (given seed i, what are the top 300 candidates j?).
    # To get top-K per ROW of B without storing full 3.6GB twice:
    # Step A: compute P_diag (just 1D array) while doing block cho_solve? Even simpler:
    # We have 16GB unified RAM! Let's compute P in float32 block-by-block into a float16 or chunked top-K accumulator,
    # OR just allocate P_col blocks and maintain row-wise top-K? No, computing P_diag takes one pass or wait:
    # If we solve in blocks of 3000 cols:
    #   L is stored in `c` (3.6GB).
    #   Actually L^{-1} has the property: P[j, j] = || L^{-1}[:, j] ||^2 !
    #   Even simpler: solve `L Y = I_block` -> `P_block = L^{-T} Y`. Wait: if we do 2 passes or just keep top-350 per row dynamically:
    #   Pass 1 (needs P[j, j] for col j): for each col block J of size 2500:
    #     P_block = cho_solve((c, lower), I_J)  # shape (N, 2500) = 300 MB!
    #     d_J = P_block[J, np.arange(len(J))]   # exact P[j, j] for j in J!
    #     B_block = -P_block / d_J[None, :]     # exact B[:, J]!
    #     B_block[J, np.arange(len(J))] = 0.0
    #     For each row i, keep top-K across blocks (merge current top-K with top-K of B_block)!
    #   HOLD ON! THAT USES ONLY ~4.0 GB PEAK RAM AND IS 100% EXACT FOR ALL 30,000 ITEMS!!
    K = top_k_store
    top_vals = np.full((n, K), -1e9, dtype=np.float32)
    top_cols = np.zeros((n, K), dtype=np.int32)
    block_size = 2500

    for s in range(0, n, block_size):
        e = min(s + block_size, n)
        bs = e - s
        rhs = np.zeros((n, bs), dtype=np.float32)
        rhs[s:e, np.arange(bs)] = 1.0
        P_blk = linalg.cho_solve((c, lower), rhs, overwrite_b=True, check_finite=False)
        diag_blk = P_blk[np.arange(s, e), np.arange(bs)]
        B_blk = -P_blk / np.maximum(diag_blk[None, :], 1e-12)
        B_blk[np.arange(s, e), np.arange(bs)] = -1e9  # zero diagonal

        # Take top-K within this block per row (or all bs if bs < K)
        kb = min(K, bs)
        blk_idx = np.argpartition(-B_blk, kb - 1, axis=1)[:, :kb]
        row_ar = np.arange(n)[:, None]
        blk_vals = B_blk[row_ar, blk_idx]
        blk_cols = (blk_idx + s).astype(np.int32)

        # Merge with running top-K
        comb_vals = np.concatenate([top_vals, blk_vals], axis=1)
        comb_cols = np.concatenate([top_cols, blk_cols], axis=1)
        keep = np.argpartition(-comb_vals, K - 1, axis=1)[:, :K]
        top_vals = comb_vals[row_ar, keep]
        top_cols = comb_cols[row_ar, keep]

        del rhs, P_blk, B_blk

    del c, G
    gc.collect()

    # Keep only positive weights in final CSR
    mask = top_vals > 0
    rows = np.repeat(np.arange(n, dtype=np.int32), K)[mask.ravel()]
    cols = top_cols.ravel()[mask.ravel()]
    vals = top_vals.ravel()[mask.ravel()]
    B_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    print(
        f"  [EASE] Done in {time.time() - t1:.1f}s (total {time.time() - t0:.1f}s)! "
        f"Sparse B nnz={B_csr.nnz:,}"
    )
    return B_csr


def fit_rp3beta(
    X: sparse.csr_matrix, alpha: float = 0.85, beta: float = 0.35, top_k: int = 300
) -> sparse.csr_matrix:
    """
    RP3beta (Paudel et al., RecSys 2017 — top performer on Spotify MPD!):
    3-hop random walk on bipartite playlist-track graph:
      P_ui = row-normalized X
      P_iu = col-normalized X^T
      W_ij = (P_iu @ P_ui)^alpha / (pop_j^beta)
    Computes sparse W in chunks and retains top-K per item row!
    """
    t0 = time.time()
    X = X.tocsr().astype(np.float32)
    n_pl, n_items = X.shape

    pl_deg = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    item_deg = np.maximum(np.asarray(X.sum(axis=0)).ravel(), 1.0)

    P_ui = sparse.diags(1.0 / pl_deg) @ X  # (P, N)
    P_iu = (sparse.diags(1.0 / item_deg) @ X.T).tocsr()  # (N, P)
    pop_penalty = (item_deg ** (-beta)).astype(np.float32)

    rows_all, cols_all, vals_all = [], [], []
    chunk = 1500
    for s in range(0, n_items, chunk):
        e = min(s + chunk, n_items)
        # Sparse x Sparse -> CSR chunk of shape (chunk, N)
        blk = (P_iu[s:e] @ P_ui).toarray().astype(np.float32)
        if alpha != 1.0:
            np.power(np.maximum(blk, 0.0), alpha, out=blk)
        blk *= pop_penalty[None, :]
        blk[np.arange(e - s), np.arange(s, e)] = 0.0

        idx = np.argpartition(-blk, top_k - 1, axis=1)[:, :top_k]
        ar = np.arange(e - s)[:, None]
        v = blk[ar, idx]
        mask = v > 1e-8
        r_local = np.repeat(np.arange(s, e, dtype=np.int32), top_k)[mask.ravel()]
        rows_all.append(r_local)
        cols_all.append(idx.ravel()[mask.ravel()].astype(np.int32))
        vals_all.append(v.ravel()[mask.ravel()].astype(np.float32))

    W = sparse.csr_matrix(
        (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n_items, n_items),
        dtype=np.float32,
    )
    print(f"  [RP3beta alpha={alpha} beta={beta}] Built in {time.time() - t0:.1f}s | nnz={W.nnz:,}")
    return W


def fit_itemknn_bm25(X: sparse.csr_matrix, top_k: int = 300) -> sparse.csr_matrix:
    """BM25-weighted cosine Item-Item KNN."""
    t0 = time.time()
    W_bm25 = bm25_weight_matrix(X)
    # Column-normalize items to unit L2 norm
    item_mat = normalize(W_bm25.T.tocsr(), norm="l2", axis=1)  # (N, P)
    n_items = item_mat.shape[0]
    item_mat_T = item_mat.T.tocsr()

    rows_all, cols_all, vals_all = [], [], []
    chunk = 1500
    for s in range(0, n_items, chunk):
        e = min(s + chunk, n_items)
        blk = (item_mat[s:e] @ item_mat_T).toarray().astype(np.float32)
        blk[np.arange(e - s), np.arange(s, e)] = 0.0
        idx = np.argpartition(-blk, top_k - 1, axis=1)[:, :top_k]
        ar = np.arange(e - s)[:, None]
        v = blk[ar, idx]
        mask = v > 1e-6
        r_local = np.repeat(np.arange(s, e, dtype=np.int32), top_k)[mask.ravel()]
        rows_all.append(r_local)
        cols_all.append(idx.ravel()[mask.ravel()].astype(np.int32))
        vals_all.append(v.ravel()[mask.ravel()].astype(np.float32))

    S = sparse.csr_matrix(
        (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n_items, n_items),
        dtype=np.float32,
    )
    print(f"  [ItemKNN-BM25] Built in {time.time() - t0:.1f}s | nnz={S.nnz:,}")
    return S


def fit_bm25_svd(X: sparse.csr_matrix, n_components: int = 256) -> np.ndarray:
    """
    Spotify WMF/SVD Latent Collaborative Space V (N x d), L2-normalized.
    Also serves as the target embedding space for Audio-to-CF Cold-Start & Daily Mix Taste Clustering!
    """
    t0 = time.time()
    W = bm25_weight_matrix(X)
    svd = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)
    svd.fit(W)
    # Item embeddings = V * sqrt(Sigma) -> unit normalized
    V = (svd.components_.T * np.sqrt(np.maximum(svd.singular_values_, 1e-8))[None, :]).astype(
        np.float32
    )
    V = normalize(V, norm="l2", axis=1).astype(np.float32)
    print(
        f"  [BM25-SVD d={n_components}] Built in {time.time() - t0:.1f}s | "
        f"explained_var={svd.explained_variance_ratio_.sum():.3f}"
    )
    return V


def fit_cultural_text(catalog_df: pd.DataFrame, n_components: int = 256) -> tuple[sparse.csr_matrix, np.ndarray]:
    """
    Echo Nest-style Cultural/Vibe Text Retriever (strictly from train-only cultural_text).
    """
    t0 = time.time()
    vec = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.4,
        sublinear_tf=True,
        dtype=np.float32,
    )
    T = vec.fit_transform(catalog_df["cultural_text"].fillna("").tolist())
    T = normalize(T, norm="l2", axis=1).astype(np.float32)
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=42)
    T_emb = normalize(svd.fit_transform(T), norm="l2", axis=1).astype(np.float32)
    print(f"  [Cultural-Text TF-IDF + SVD] shape={T.shape}, emb={T_emb.shape} in {time.time() - t0:.1f}s")
    return T, T_emb


def make_sparse_recommender(W: sparse.csr_matrix, pop_debias: np.ndarray | None = None):
    """Given item-item CSR W (row i = neighbors of seed i), score seeds -> top_k."""
    def rec(seeds: list[int], top_k: int) -> np.ndarray:
        # Sum rows corresponding to seed tracks
        scores = np.asarray(W[seeds].sum(axis=0)).ravel()
        if pop_debias is not None:
            scores = scores * pop_debias
        return score_matrix_to_topk(scores, seeds, top_k)
    return rec


def make_embedding_recommender(E: np.ndarray):
    """Given L2-normalized item embeddings E (N x d), score by mean seed centroid cosine."""
    def rec(seeds: list[int], top_k: int) -> np.ndarray:
        q = E[seeds].mean(axis=0)
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-8:
            q = q / q_norm
        scores = E @ q
        return score_matrix_to_topk(scores, seeds, top_k)
    return rec


def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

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

    print("\n=== 1. Popularity Baseline ===")
    pop_scores = ctx.train_counts.astype(np.float32)
    eval_both("Popularity", lambda seeds, k: score_matrix_to_topk(pop_scores, seeds, k))

    print("\n=== 2. ItemKNN-BM25 ===")
    S_knn = fit_itemknn_bm25(X_train, top_k=300)
    eval_both("ItemKNN-BM25", make_sparse_recommender(S_knn))
    sparse.save_npz(ART_DIR / "itemknn_bm25.npz", S_knn)

    print("\n=== 3. Exact Closed-Form EASE^R (Tuning Normalization & L2) ===")
    X_norm = row_norm_matrix(X_train, power=0.5)
    X_bm25 = bm25_weight_matrix(X_train)
    best_ease_score = -1.0
    best_ease_name = ""
    best_ease_B = None

    ease_configs = [
        ("EASE-Binary-L500", X_train, 500.0),
        ("EASE-RowNorm-L50", X_norm, 50.0),
        ("EASE-RowNorm-L150", X_norm, 150.0),
        ("EASE-BM25-L300", X_bm25, 300.0),
        ("EASE-BM25-L800", X_bm25, 800.0),
    ]
    for name, X_in, lam in ease_configs:
        B = fit_ease(X_in, l2_reg=lam, top_k_store=300)
        m5, _ = eval_both(name, make_sparse_recommender(B))
        if m5["NDCG@10"] > best_ease_score:
            best_ease_score = m5["NDCG@10"]
            best_ease_name = name
            best_ease_B = B
        else:
            del B
            gc.collect()

    print(f"  [Best EASE] {best_ease_name} (NDCG@10={best_ease_score:.4f})")
    sparse.save_npz(ART_DIR / "ease_best.npz", best_ease_B)

    print("\n=== 4. RP3beta Graph Random Walk (Tuning alpha & beta) ===")
    best_rp3_score = -1.0
    best_rp3_W = None
    best_rp3_name = ""
    for alpha, beta in [(0.75, 0.25), (0.85, 0.35), (0.85, 0.50), (0.65, 0.40)]:
        name = f"RP3beta-a{alpha}-b{beta}"
        W = fit_rp3beta(X_train, alpha=alpha, beta=beta, top_k=300)
        m5, _ = eval_both(name, make_sparse_recommender(W))
        if m5["NDCG@10"] > best_rp3_score:
            best_rp3_score = m5["NDCG@10"]
            best_rp3_W = W
            best_rp3_name = name
        else:
            del W
    print(f"  [Best RP3beta] {best_rp3_name} (NDCG@10={best_rp3_score:.4f})")
    sparse.save_npz(ART_DIR / "rp3beta_best.npz", best_rp3_W)

    print("\n=== 5. BM25-SVD Latent Factors (d=256) ===")
    V_svd = fit_bm25_svd(X_train, n_components=256)
    eval_both("BM25-SVD-256", make_embedding_recommender(V_svd))
    np.save(ART_DIR / "cf_svd_256.npy", V_svd)

    print("\n=== 6. Echo Nest-style Cultural Text Retriever ===")
    T_tfidf, T_emb = fit_cultural_text(ctx.catalog, n_components=256)
    # Score via exact sparse TF-IDF cosine!
    def rec_cultural(seeds: list[int], top_k: int) -> np.ndarray:
        q = np.asarray(T_tfidf[seeds].mean(axis=0)).ravel()
        qn = np.linalg.norm(q)
        if qn > 1e-8:
            q /= qn
        scores = np.asarray(T_tfidf @ q).ravel()
        return score_matrix_to_topk(scores, seeds, top_k)

    eval_both("Cultural-Text-TFIDF", rec_cultural)
    eval_both("Cultural-Text-SVD256", make_embedding_recommender(T_emb))
    sparse.save_npz(ART_DIR / "cultural_tfidf.npz", T_tfidf)
    np.save(ART_DIR / "cultural_svd_256.npy", T_emb)

    meta = {
        "best_ease_name": best_ease_name,
        "best_rp3_name": best_rp3_name,
        "results": results,
    }
    (RES_DIR / "neon_val_metrics.json").write_text(json.dumps(meta, indent=2))
    print("\nSaved Neon model artifacts to", ART_DIR, "and metrics to results/neon_val_metrics.json")


if __name__ == "__main__":
    main()
