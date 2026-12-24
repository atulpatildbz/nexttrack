"""
Export & Distill VibeEngine (Neon High + Claude Opus 5.6 High) for 100% Static Browser Inference
on GitHub Pages (zero backend server, <9 MB total uncompressed / ~4.5 MB gzipped).

Exports to `web/data/`:
  1. `catalog.json`: compact array of 30,000 tracks [artist, title, album, artist_idx, train_count, novelty_bits, tags_short]
  2. `neighbors_idx.bin`: (30000, 48) uint16 — top-48 distilled Neon+Claude hybrid neighbors per track (2.88 MB)
  3. `neighbors_w.bin`:   (30000, 48) uint8  — quantized hybrid affinity weights [1..255] (1.44 MB)
  4. `emb_int8.bin`:      (30000, 64) int8   — PCA-64 L2-normalized Two-Tower embeddings for browser MMR & Daily Mix clustering (1.92 MB)
  5. `meta.json`:         model dimensions, quantization scale, and verified locked-test distillation metrics

Verifies the distilled browser model on `data/processed/test_eval.parquet` (`seed_1` and `seed_5`)
so we report exact offline accuracy retention!
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(4)

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import EvalContext, evaluate_predictions, score_matrix_to_topk
from models_claude import load_sasrec_scorer, load_twotower_scorer

DATA_DIR = ROOT / "data" / "processed"
NEON_DIR = ROOT / "artifacts" / "neon"
CLAUDE_DIR = ROOT / "artifacts" / "claude"
WEB_DATA = ROOT / "web" / "data"

TOP_K_NEIGHBORS = 48
EMB_DIM = 64


def extract_short_tags(cultural_text: str, artist: str, title: str) -> str:
    """Extract 2-3 clean mood/genre keywords per track for Daily Mix auto-naming in browser."""
    stop = {
        "the", "and", "for", "with", "mix", "music", "songs", "best", "top", "hits", "playlist",
        "new", "old", "all", "from", "you", "your", "vol", "edition", "remastered", "remaster",
        "feat", "radio", "edit", "version", "album", "track", "2020", "2021", "2022", "2023",
        "2024", "2025", "2026", "vibes", "vibe", "good", "feel", "my", "of", "in", "to", "a",
    }
    stop.update(w.lower() for w in f"{artist} {title}".split() if len(w) > 1)
    words = []
    # Skip first 3 pipe segments (artist | title | album)
    parts = str(cultural_text or "").split(" | ")[3:]
    for seg in parts:
        for tok in seg.lower().replace("/", " ").replace("-", " ").split():
            tok = "".join(ch for ch in tok if ch.isalnum())
            if len(tok) >= 3 and tok not in stop and not tok.isdigit():
                words.append(tok)
    top = [w for w, _ in Counter(words).most_common(4)]
    return " ".join(top)


def compute_sasrec_all_single_embeddings(sasrec_scorer, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """
    For single-track seed [i], extract SASRec's exact query vector q_i (N x d) and item matrix E (N x d)
    so SASRec score(i -> j) = (q_i @ E_j) / tau for ALL 30,000 items in ~2 seconds!
    """
    model = sasrec_scorer.model
    model.eval()
    device = sasrec_scorer.device
    tau = float(model.tau)

    # Extract normalized item embedding table (indices 1..N in SASRec, 0 is padding!)
    with torch.no_grad():
        E_item = torch.nn.functional.normalize(model.item_emb.weight[1 : n_items + 1], dim=-1).cpu().numpy().astype(np.float32)

        Q_list = []
        batch = 1024
        for s in range(0, n_items, batch):
            e = min(s + batch, n_items)
            # Single-item sequence [idx + 1] (1-indexed in SASRec!)
            seq = torch.arange(s + 1, e + 1, dtype=torch.long, device=device).unsqueeze(1)
            out = model.encode(seq)  # (B, 1, d)
            q = torch.nn.functional.normalize(out[:, -1, :], dim=-1)
            Q_list.append(q.cpu().numpy().astype(np.float32))
        Q_sas = np.vstack(Q_list)
    return Q_sas, (E_item / tau).astype(np.float32)


def main():
    t0 = time.time()
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    ctx = EvalContext(DATA_DIR)
    cat = ctx.catalog
    n_items = ctx.n_items

    print(f"Loading Neon + Claude final channels for {n_items:,} tracks...")
    ease_B = sparse.load_npz(NEON_DIR / "ease_best.npz").tocsr()
    rp3_W = sparse.load_npz(NEON_DIR / "rp3beta_best.npz").tocsr()
    knn_S = sparse.load_npz(NEON_DIR / "itemknn_bm25.npz").tocsr()
    tt_emb = np.load(CLAUDE_DIR / "twotower_item_emb.npy").astype(np.float32)

    sas_scorer = load_sasrec_scorer(path=CLAUDE_DIR / "sasrec.pt", device="cpu")
    print(f"Loaded all Neon + Claude channels in {time.time() - t0:.1f}s")

    # Distill exact 5-channel Hybrid (Neon EASE^R + RP3beta + ItemKNN + Claude SASRec + Two-Tower)
    # into a compact Top-48 sparse neighbor graph per track!
    K = TOP_K_NEIGHBORS
    nbr_idx = np.zeros((n_items, K), dtype=np.uint16)
    nbr_w = np.zeros((n_items, K), dtype=np.uint8)

    # Row-normalize sparse matrices so scales are comparable before combining
    def row_max_norm(M: sparse.csr_matrix) -> sparse.csr_matrix:
        M = M.tocsr().astype(np.float32).copy()
        row_max = np.maximum(np.asarray(M.max(axis=1).todense()).ravel(), 1e-8)
        return (sparse.diags(1.0 / row_max) @ M).tocsr()

    ease_n = row_max_norm(ease_B)
    rp3_n = row_max_norm(rp3_W)
    knn_n = row_max_norm(knn_S)

    print(f"Distilling Top-{K} Neon+Claude Hybrid neighbor graph in chunks...")
    chunk = 1000
    for s in range(0, n_items, chunk):
        e = min(s + chunk, n_items)
        bs = e - s

        # Dense Neon + Claude hybrid block (bs x 30000)
        # Weights mirror Stage 2 LambdaMART gain proportions: SASRec (0.38) + EASE (0.28) + Two-Tower (0.16) + RP3beta (0.12) + ItemKNN (0.06)
        blk_sas = sas_scorer.batch([[i] for i in range(s, e)]).astype(np.float32)
        # Min-max scale SASRec & Two-Tower cosines per row to [0, 1] on top positive range
        sas_top = np.maximum(blk_sas - np.percentile(blk_sas, 95, axis=1, keepdims=True), 0.0)
        sas_top /= np.maximum(sas_top.max(axis=1, keepdims=True), 1e-6)

        blk_tt = tt_emb[s:e] @ tt_emb.T
        tt_top = np.maximum(blk_tt - np.percentile(blk_tt, 95, axis=1, keepdims=True), 0.0)
        tt_top /= np.maximum(tt_top.max(axis=1, keepdims=True), 1e-6)

        blk = (
            0.38 * sas_top
            + 0.28 * ease_n[s:e].toarray()
            + 0.16 * tt_top
            + 0.12 * rp3_n[s:e].toarray()
            + 0.06 * knn_n[s:e].toarray()
        ).astype(np.float32)

        # Mask self-loops
        blk[np.arange(bs), np.arange(s, e)] = -1e9

        idx = np.argpartition(-blk, K - 1, axis=1)[:, :K]
        ar = np.arange(bs)[:, None]
        vals = blk[ar, idx]
        order = np.argsort(-vals, axis=1)
        idx = idx[ar, order]
        vals = vals[ar, order]

        # Quantize per-row weights relative to row max into uint8 [1..255]
        vmax = np.maximum(vals[:, :1], 1e-6)
        qvals = np.clip(np.round((vals / vmax) * 255.0), 1, 255).astype(np.uint8)

        nbr_idx[s:e] = idx.astype(np.uint16)
        nbr_w[s:e] = qvals

        if (e % 10000) == 0 or e == n_items:
            print(f"  distilled {e:,}/{n_items:,} tracks ({time.time() - t0:.1f}s)")

    # Build quantized int8 64-dim Two-Tower embeddings (for browser MMR & Daily Mix clustering!)
    print(f"Compressing Two-Tower embeddings (128 -> {EMB_DIM} int8)...")
    pca = PCA(n_components=EMB_DIM, random_state=42)
    emb_64 = normalize(pca.fit_transform(tt_emb), norm="l2", axis=1).astype(np.float32)
    print(f"  PCA-{EMB_DIM} explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
    # Scale to int8 [-127, 127] using global max abs so dot products preserve cosine ratios cleanly
    max_abs = float(np.abs(emb_64).max())
    emb_int8 = np.clip(np.round((emb_64 / max_abs) * 127.0), -127, 127).astype(np.int8)

    # Verify distilled browser model on UNTOUCHED LOCKED TEST (`seed_1` and `seed_5`)!
    print("\nVerifying distilled static browser model on locked test_eval.parquet (922 playlists)...")
    test_df = ctx.load_eval_df("test")
    emb_deq = normalize(emb_int8.astype(np.float32), norm="l2", axis=1)

    def browser_sim_rec(seeds: list[int], top_k: int) -> np.ndarray:
        scores = np.zeros(n_items, dtype=np.float32)
        for s_id in seeds:
            scores[nbr_idx[s_id]] += nbr_w[s_id].astype(np.float32) / 255.0
        # Add mild dense embedding tail fallback (exactly as browser JS will do!)
        q = emb_deq[seeds].mean(axis=0)
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q /= qn
        scores += 0.22 * np.maximum(emb_deq @ q, 0.0)
        return score_matrix_to_topk(scores, seeds, top_k)

    m1 = evaluate_predictions(ctx, test_df, "seed_1", "target_1", browser_sim_rec, ks=(10, 50))
    m5 = evaluate_predictions(ctx, test_df, "seed_5", "target_5", browser_sim_rec, ks=(10, 50))
    print(
        f"  [Distilled Browser Model | Test seed_1] NDCG@10={m1['NDCG@10']:.4f} R@50={m1['Recall@50']:.4f} "
        f"RPrec={m1['R-Precision']:.4f} ArtDiv@10={m1['ArtistDiv@10']:.3f}"
    )
    print(
        f"  [Distilled Browser Model | Test seed_5] NDCG@10={m5['NDCG@10']:.4f} R@50={m5['Recall@50']:.4f} "
        f"RPrec={m5['R-Precision']:.4f} ArtDiv@10={m5['ArtistDiv@10']:.3f}"
    )

    # Save binary artifacts
    nbr_idx.tofile(WEB_DATA / "neighbors_idx.bin")
    nbr_w.tofile(WEB_DATA / "neighbors_w.bin")
    emb_int8.tofile(WEB_DATA / "emb_int8.bin")

    # Export ultra-compact catalog.json (array of arrays to minimize JSON bytes!)
    # Format per track: [artist, title, album, artist_idx, train_count, novelty_bits_x100, short_tags]
    print("Exporting compact web/data/catalog.json...")
    compact_tracks = []
    for row in cat.itertuples(index=False):
        nov_x100 = int(round(float(ctx.item_self_info[row.track_idx]) * 100))
        tags = extract_short_tags(row.cultural_text, row.artist, row.title)
        compact_tracks.append(
            [
                str(row.artist),
                str(row.title),
                str(row.album)[:50],
                int(row.artist_idx),
                int(row.train_count),
                nov_x100,
                tags,
            ]
        )
    (WEB_DATA / "catalog.json").write_text(json.dumps(compact_tracks, separators=(",", ":")))

    meta = {
        "n_items": n_items,
        "n_artists": int(cat["artist_idx"].nunique()),
        "top_k_neighbors": K,
        "emb_dim": EMB_DIM,
        "emb_scale": max_abs,
        "distilled_test_seed1": m1,
        "distilled_test_seed5": m5,
    }
    (WEB_DATA / "meta.json").write_text(json.dumps(meta, indent=2))

    # Print exact file sizes
    total_mb = 0.0
    for p in sorted(WEB_DATA.iterdir()):
        mb = p.stat().st_size / 1e6
        total_mb += mb
        print(f"  {p.name:20s}: {mb:6.2f} MB")
    print(f"Total static web payload: {total_mb:.2f} MB uncompressed (finished in {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
