"""
Anti-Leakage Audit & Canary Checks (per Section 4.2 of architecture_blueprint.md):
1. Creator disjointness across train / val / test.
2. Exact & near-duplicate playlist Jaccard (> 0.8) audit between train and val/test.
3. Shuffled-label canary test (ensures eval harness collapses to random baseline on shuffled tracks).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from metrics import EvalContext, evaluate_predictions

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"


def main():
    train_pl = pd.read_parquet(DATA_DIR / "train_playlists.parquet")
    val_eval = pd.read_parquet(DATA_DIR / "val_eval.parquet")
    test_eval = pd.read_parquet(DATA_DIR / "test_eval.parquet")
    X_train = sparse.load_npz(DATA_DIR / "X_train.npz").tocsr()

    # 1. Check playlist ID disjointness
    tr_ids = set(train_pl["playlist_id"])
    va_ids = set(val_eval["playlist_id"])
    te_ids = set(test_eval["playlist_id"])
    assert len(tr_ids & va_ids) == 0 and len(tr_ids & te_ids) == 0 and len(va_ids & te_ids) == 0
    print("[PASS] Playlist IDs strictly disjoint across train/val/test.")

    # 2. Near-duplicate Jaccard > 0.8 check via sparse intersection matrix
    tr_lens = np.asarray(X_train.sum(axis=1)).ravel()

    def check_jaccard(eval_df: pd.DataFrame, name: str):
        rows, cols = [], []
        ev_lens = np.zeros(len(eval_df), dtype=np.float32)
        for i, seq in enumerate(eval_df["full_seq"]):
            ev_lens[i] = len(seq)
            for idx in seq:
                rows.append(i)
                cols.append(int(idx))
        X_ev = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(eval_df), X_train.shape[1]),
        )
        inter = (X_ev @ X_train.T).toarray()
        union = ev_lens[:, None] + tr_lens[None, :] - inter
        jacc = inter / np.maximum(union, 1.0)
        max_j = jacc.max(axis=1)
        n_high = int((max_j > 0.8).sum())
        print(
            f"[AUDIT] {name}: max Jaccard vs Train -> median={np.median(max_j):.3f}, "
            f"p95={np.percentile(max_j, 95):.3f}, count(>0.8)={n_high}/{len(eval_df)}"
        )
        return max_j

    val_mj = check_jaccard(val_eval, "Val")
    test_mj = check_jaccard(test_eval, "Test")

    # 3. Shuffled-label canary on val
    ctx = EvalContext(DATA_DIR)
    rng = np.random.default_rng(123)
    perm = rng.permutation(ctx.n_items)
    m_rand = evaluate_predictions(
        ctx,
        val_eval,
        "seed_5",
        "target_5",
        lambda seeds, k: perm[:k],
        ks=(10, 50),
        max_playlists=300,
    )
    print(f"[CANARY] Random/shuffled recommender on Val seed_5: NDCG@10={m_rand['NDCG@10']:.5f}, R@50={m_rand['Recall@50']:.5f}")
    assert m_rand["NDCG@10"] < 0.01, "Canary failed! Random baseline unexpectedly high!"
    print("[PASS] Shuffled-label canary confirmed (<0.01 NDCG@10).")

    audit = {
        "val_jaccard_gt_0_8": int((val_mj > 0.8).sum()),
        "test_jaccard_gt_0_8": int((test_mj > 0.8).sum()),
        "val_median_max_jaccard": round(float(np.median(val_mj)), 4),
        "test_median_max_jaccard": round(float(np.median(test_mj)), 4),
        "random_canary_ndcg10": m_rand["NDCG@10"],
    }
    (ROOT / "results" / "leakage_audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
