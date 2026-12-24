"""
Filter out near-duplicate playlists (max Jaccard > 0.8 vs Train) from val_eval and test_eval
per Section 4.2 of architecture_blueprint.md, ensuring 100% leak-free evaluation for all models.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def filter_split(name: str, X_train: sparse.csr_matrix, tr_lens: np.ndarray):
    path = DATA_DIR / f"{name}_eval.parquet"
    df = pd.read_parquet(path)
    rows, cols = [], []
    ev_lens = np.zeros(len(df), dtype=np.float32)
    for i, seq in enumerate(df["full_seq"]):
        ev_lens[i] = len(seq)
        for idx in seq:
            rows.append(i)
            cols.append(int(idx))
    X_ev = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(df), X_train.shape[1]),
    )
    inter = (X_ev @ X_train.T).toarray()
    union = ev_lens[:, None] + tr_lens[None, :] - inter
    max_j = (inter / np.maximum(union, 1.0)).max(axis=1)
    keep = max_j <= 0.8
    df_clean = df.loc[keep].reset_index(drop=True)
    df_clean.to_parquet(path, index=False)
    print(f"[{name}] Filtered near-dups (Jaccard > 0.8): {len(df)} -> {len(df_clean)} playlists (removed {(~keep).sum()})")


def main():
    X_train = sparse.load_npz(DATA_DIR / "X_train.npz").tocsr()
    tr_lens = np.asarray(X_train.sum(axis=1)).ravel()
    filter_split("val", X_train, tr_lens)
    filter_split("test", X_train, tr_lens)


if __name__ == "__main__":
    main()
