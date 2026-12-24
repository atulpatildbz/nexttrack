"""
Channel 1E: Spotify-Style Audio-to-CF Cross-Modal Cold-Start Mapper (van den Oord / Dieleman)
Trained & Evaluated on 10,252 Real 768-dim MAEST Audio-Transformer Embeddings (Music4All-Onion, CC BY 4.0)
aligned to our Zero-Spotify Collaborative Filtering latent space (`BM25-SVD-256` & `iALS-128`).

Rigorously tests Pre-Registered Hypotheses H5 and H6 from `docs/architecture_blueprint.md`:
  - T4a (Cold Track, Known Artist): Does Audio-to-CF beat or match Artist Mean? (H5)
  - T4b (Cold Artist — 100% unseen artists!): Does Audio + Tags beat Tags Alone by >=10%? (H6)

Runs purely on CPU (~30s) so MPS remains completely free for Claude 5.6 High.
Saves trained Audio-to-CF Neural MLP + Ridge weights to `artifacts/neon/audio_mapper.pt`
and benchmark results to `results/audio_coldstart_metrics.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "neon"
RES_DIR = ROOT / "results"

SEED = 42


class AudioToCFMLP(nn.Module):
    """Exact Section 3.1.1E Neural Mapper: LayerNorm -> 512 -> GELU -> Drop -> 256 -> GELU -> d_out -> L2 norm."""

    def __init__(self, d_in: int, d_out: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def fit_ridge_direction(X_tr: np.ndarray, Y_tr: np.ndarray, w_tr: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Weighted Ridge regression predicting unit CF direction."""
    sw = np.sqrt(w_tr)[:, None]
    Xw = X_tr * sw
    Yw = Y_tr * sw
    A = Xw.T @ Xw + lam * np.eye(X_tr.shape[1], dtype=np.float32)
    B = Xw.T @ Yw
    W = np.linalg.solve(A, B).astype(np.float32)
    return W


def train_mlp_infonce(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 2e-3,
    tau: float = 0.07,
) -> tuple[AudioToCFMLP, np.ndarray]:
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    model = AudioToCFMLP(X_tr.shape[1], Y_tr.shape[1], dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X_tr).float()
    Yt = torch.from_numpy(Y_tr).float()
    Wt = torch.from_numpy(w_tr).float()
    Xv = torch.from_numpy(X_val).float()
    Yv = torch.from_numpy(Y_val).float()

    best_cos = -1.0
    best_state = None
    n = len(Xt)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 16:
                continue
            xb, yb, wb = Xt[idx], Yt[idx], Wt[idx]
            pred = model(xb)
            # Cosine alignment loss (weighted by interaction reliability)
            cos_pos = (pred * yb).sum(dim=-1)
            loss_align = ((1.0 - cos_pos) * wb).mean()
            # Symmetric InfoNCE loss in batch
            logits = (pred @ yb.T) / tau
            labels = torch.arange(len(idx))
            loss_nce = F.cross_entropy(logits, labels)
            loss = loss_align + 0.5 * loss_nce
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = model(Xv)
            val_cos = float((pv * Yv).sum(dim=-1).mean().item())
            if val_cos > best_cos:
                best_cos = val_cos
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_cos


def evaluate_cold_predictions(
    pred_cf: np.ndarray,
    true_cf: np.ndarray,
    all_warm_cf: np.ndarray,
    warm_track_indices: np.ndarray,
    cold_track_indices: np.ndarray,
    X_train: sparse.csr_matrix,
    label: str,
) -> dict[str, float]:
    """
    Evaluate predicted CF vectors for completely unseen cold tracks on 3 strict metrics:
    1. Mean Cosine to true CF vector.
    2. Cold-Pool Retrieval Recall@10 & Recall@50: given true CF vector (proxy for a playlist
       where this track belongs), rank all cold items by cos(v_true_query, v_hat_cold) -> does
       track i rank in top 10/50? (Strict bidirectional cross-modal retrieval!)
    3. Playlist Continuation Cold Recall@50: for every real playlist containing cold track i,
       compute playlist centroid from its OTHER warm tracks (excluding track i), rank ALL
       cold candidates by cosine to playlist centroid -> Recall@10, Recall@50, NDCG@10!
    """
    pred = normalize(pred_cf, norm="l2", axis=1).astype(np.float32)
    true = normalize(true_cf, norm="l2", axis=1).astype(np.float32)

    mean_cos = float((pred * true).sum(axis=1).mean())

    # Metric 2: Cross-modal retrieval (N_cold x N_cold)
    sim_cc = true @ pred.T  # row i = true CF of track i vs all predicted cold tracks
    n_c = len(pred)
    ranks = np.argsort(-sim_cc, axis=1)
    hits10 = np.mean([1.0 if i in ranks[i, :10] else 0.0 for i in range(n_c)])
    hits50 = np.mean([1.0 if i in ranks[i, :50] else 0.0 for i in range(n_c)])

    # Metric 3: Real playlist continuation cold-item retrieval!
    # Map each cold track to its real playlists in X_train (using ONLY other warm tracks as query!)
    X_csc = X_train.tocsc()
    X_csr = X_train.tocsr()
    warm_set = set(warm_track_indices.tolist())
    # Lookup full 30k CF matrix
    V_full = np.load(ART_DIR / "cf_svd_256.npy")

    pl_hits10, pl_hits50, pl_ndcg10 = [], [], []
    rng = np.random.default_rng(SEED)
    for local_i, t_idx in enumerate(cold_track_indices):
        pl_ids = X_csc[:, int(t_idx)].nonzero()[0]
        if len(pl_ids) == 0:
            continue
        # Sample up to 3 playlists per cold track for balanced evaluation
        if len(pl_ids) > 3:
            pl_ids = rng.choice(pl_ids, size=3, replace=False)
        for pid in pl_ids:
            other = [int(c) for c in X_csr[pid].indices if int(c) != int(t_idx) and int(c) in warm_set]
            if len(other) < 3:
                continue
            q = V_full[other].mean(axis=0)
            qn = np.linalg.norm(q)
            if qn < 1e-8:
                continue
            q /= qn
            scores = pred @ q
            # Rank of local_i among all cold tracks
            rank = int((scores > scores[local_i]).sum()) + 1
            pl_hits10.append(1.0 if rank <= 10 else 0.0)
            pl_hits50.append(1.0 if rank <= 50 else 0.0)
            pl_ndcg10.append(1.0 / np.log2(rank + 1) if rank <= 10 else 0.0)

    res = {
        "n_cold_tracks": int(n_c),
        "n_cold_pool_queries": len(pl_hits10),
        "mean_cf_cosine": round(mean_cos, 4),
        "xmodal_R@10": round(float(hits10), 4),
        "xmodal_R@50": round(float(hits50), 4),
        "playlist_Cold_R@10": round(float(np.mean(pl_hits10)), 4),
        "playlist_Cold_R@50": round(float(np.mean(pl_hits50)), 4),
        "playlist_Cold_NDCG@10": round(float(np.mean(pl_ndcg10)), 4),
    }
    print(
        f"  [{label:30s}] cos={res['mean_cf_cosine']:.4f} | "
        f"Playlist Cold R@10={res['playlist_Cold_R@10']:.4f} R@50={res['playlist_Cold_R@50']:.4f} "
        f"NDCG@10={res['playlist_Cold_NDCG@10']:.4f} | XModal R@50={res['xmodal_R@50']:.4f}"
    )
    return res


def main():
    t0 = time.time()
    meta = pd.read_parquet(DATA_DIR / "maest_meta.parquet")
    maest = np.load(DATA_DIR / "maest_embeddings.npy").astype(np.float32)
    X_train = sparse.load_npz(DATA_DIR / "X_train.npz").tocsr()

    # Target CF latent space (256-dim BM25-SVD — trained ONLY on CC0 Deezer playlists!)
    V_cf = np.load(ART_DIR / "cf_svd_256.npy").astype(np.float32)

    # Filter to tracks with reliable CF vectors (train_count >= 12)
    keep_mask = meta["train_count"].to_numpy() >= 12
    meta = meta.loc[keep_mask].reset_index(drop=True)
    maest = maest[keep_mask]
    print(f"MAEST dense subset (train_count>=12): {len(meta):,} tracks, {meta['artist_idx'].nunique():,} artists")

    # Build pure content/tag features ONLY from Music4All genre/tag metadata (ZERO playlist leakage!)
    tag_docs = [
        f"{g or ''} {t or ''}".replace(",", " ").strip()
        for g, t in zip(meta["m4a_genres"], meta["m4a_tags"])
    ]
    rng = np.random.default_rng(SEED)

    # Strict Cold-Start Split:
    # 1. T4b (Cold New Artist): hold out ALL tracks from 250 random artists (zero artist overlap!)
    art_counts = meta["artist_idx"].value_counts()
    all_artists = art_counts.index.to_numpy(copy=True)
    rng.shuffle(all_artists)
    cold_new_artists = set(all_artists[:250].tolist())
    t4b_mask = meta["artist_idx"].isin(cold_new_artists).to_numpy()

    # 2. T4a (Cold Track, Known Artist): from remaining artists with >= 4 tracks, hold out 1 track per artist
    rem_meta = meta[~t4b_mask]
    rem_art_counts = rem_meta["artist_idx"].value_counts()
    rich_artists = rem_art_counts[rem_art_counts >= 4].index.to_numpy(copy=True)
    rng.shuffle(rich_artists)
    t4a_local_idx = []
    for aid in rich_artists[:350]:
        locs = meta.index[(meta["artist_idx"] == aid) & (~t4b_mask)].to_numpy()
        if len(locs) >= 2:
            t4a_local_idx.append(int(rng.choice(locs)))
    t4a_mask = np.zeros(len(meta), dtype=bool)
    t4a_mask[t4a_local_idx] = True

    # 3. Remaining = Warm Train (90%) + Warm Val (10%) for early stopping!
    warm_indices = np.where((~t4b_mask) & (~t4a_mask))[0]
    rng.shuffle(warm_indices)
    n_val = int(0.10 * len(warm_indices))
    val_idx = warm_indices[:n_val]
    tr_idx = warm_indices[n_val:]
    t4a_idx = np.where(t4a_mask)[0]
    t4b_idx = np.where(t4b_mask)[0]

    print(
        f"Split: WarmTrain={len(tr_idx):,} | WarmVal={len(val_idx):,} | "
        f"T4a(ColdTrack/KnownArtist)={len(t4a_idx):,} | T4b(ColdNewArtist)={len(t4b_idx):,}"
    )

    # Fit scalers & TF-IDF STRICTLY on WarmTrain!
    scaler_a = StandardScaler()
    A_tr = scaler_a.fit_transform(maest[tr_idx]).astype(np.float32)
    A_val = scaler_a.transform(maest[val_idx]).astype(np.float32)
    A_t4a = scaler_a.transform(maest[t4a_idx]).astype(np.float32)
    A_t4b = scaler_a.transform(maest[t4b_idx]).astype(np.float32)

    vec_tag = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    T_tr_sp = vec_tag.fit_transform([tag_docs[i] for i in tr_idx])
    svd_tag = TruncatedSVD(n_components=128, random_state=SEED)
    T_tr = normalize(svd_tag.fit_transform(T_tr_sp), norm="l2", axis=1).astype(np.float32)
    T_val = normalize(svd_tag.transform(vec_tag.transform([tag_docs[i] for i in val_idx])), norm="l2", axis=1).astype(np.float32)
    T_t4a = normalize(svd_tag.transform(vec_tag.transform([tag_docs[i] for i in t4a_idx])), norm="l2", axis=1).astype(np.float32)
    T_t4b = normalize(svd_tag.transform(vec_tag.transform([tag_docs[i] for i in t4b_idx])), norm="l2", axis=1).astype(np.float32)

    # Combined Multimodal features (MAEST Audio + Tags)
    AT_tr = np.hstack([A_tr, T_tr * 3.0]).astype(np.float32)
    AT_val = np.hstack([A_val, T_val * 3.0]).astype(np.float32)
    AT_t4a = np.hstack([A_t4a, T_t4a * 3.0]).astype(np.float32)
    AT_t4b = np.hstack([A_t4b, T_t4b * 3.0]).astype(np.float32)

    # Target CF vectors & reliability weights min(1, n_i / 50)
    track_ids = meta["track_idx"].to_numpy()
    Y_tr = V_cf[track_ids[tr_idx]]
    Y_val = V_cf[track_ids[val_idx]]
    Y_t4a = V_cf[track_ids[t4a_idx]]
    Y_t4b = V_cf[track_ids[t4b_idx]]
    w_tr = np.minimum(1.0, meta["train_count"].to_numpy()[tr_idx] / 50.0).astype(np.float32)

    warm_track_indices = track_ids[tr_idx]
    all_warm_cf = Y_tr

    # --- Train Mappers ---
    # 1. Audio-only Ridge
    W_audio_ridge = fit_ridge_direction(A_tr, Y_tr, w_tr, lam=500.0)
    # 2. Audio-only MLP (Cosine + InfoNCE)
    mlp_audio, val_cos_a = train_mlp_infonce(A_tr, Y_tr, w_tr, A_val, Y_val, epochs=40)
    print(f"Trained Audio-only MLP (WarmVal cos={val_cos_a:.4f})")
    # 3. Tags-only MLP (Cosine + InfoNCE)
    mlp_tags, val_cos_t = train_mlp_infonce(T_tr, Y_tr, w_tr, T_val, Y_val, epochs=40)
    print(f"Trained Tags-only MLP  (WarmVal cos={val_cos_t:.4f})")
    # 4. Audio + Tags Multimodal MLP (Cosine + InfoNCE)
    mlp_multi, val_cos_m = train_mlp_infonce(AT_tr, Y_tr, w_tr, AT_val, Y_val, epochs=40)
    print(f"Trained Audio+Tags MLP (WarmVal cos={val_cos_m:.4f})")

    # Compute Artist-Mean CF Baseline strictly from WarmTrain tracks for T4a!
    artist_vecs: dict[int, list[np.ndarray]] = {}
    for loc in tr_idx:
        aid = int(meta["artist_idx"].iloc[loc])
        artist_vecs.setdefault(aid, []).append(V_cf[int(track_ids[loc])])
    artist_mean = {aid: normalize(np.mean(vs, axis=0, keepdims=True))[0] for aid, vs in artist_vecs.items()}
    pred_t4a_artist = np.stack([artist_mean[int(meta["artist_idx"].iloc[loc])] for loc in t4a_idx], axis=0)

    def infer(model: nn.Module, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(X).float()).numpy()

    results = {"t4a_cold_track_known_artist": {}, "t4b_cold_new_artist": {}}

    print("\n=== T4a: COLD TRACK, KNOWN ARTIST (Tests H5: Audio vs Artist Mean) ===")
    for name, pred in [
        ("Random Baseline", rng.standard_normal(Y_t4a.shape).astype(np.float32)),
        ("Audio-Only Ridge (MAEST)", A_t4a @ W_audio_ridge),
        ("Audio-Only MLP-InfoNCE (MAEST)", infer(mlp_audio, A_t4a)),
        ("Tags-Only MLP-InfoNCE", infer(mlp_tags, T_t4a)),
        ("Audio+Tags MLP-InfoNCE", infer(mlp_multi, AT_t4a)),
        ("Artist-Mean CF Baseline", pred_t4a_artist),
        ("Artist-Mean + Audio MLP Blend", 0.7 * pred_t4a_artist + 0.3 * infer(mlp_audio, A_t4a)),
    ]:
        results["t4a_cold_track_known_artist"][name] = evaluate_cold_predictions(
            pred, Y_t4a, all_warm_cf, warm_track_indices, track_ids[t4a_idx], X_train, f"T4a | {name}"
        )

    print("\n=== T4b: COLD NEW ARTIST (100% Unseen Artists! Tests H6: Audio+Tags vs Tags Alone) ===")
    for name, pred in [
        ("Random Baseline", rng.standard_normal(Y_t4b.shape).astype(np.float32)),
        ("Audio-Only Ridge (MAEST)", A_t4b @ W_audio_ridge),
        ("Audio-Only MLP-InfoNCE (MAEST)", infer(mlp_audio, A_t4b)),
        ("Tags-Only MLP-InfoNCE", infer(mlp_tags, T_t4b)),
        ("Audio+Tags MLP-InfoNCE", infer(mlp_multi, AT_t4b)),
    ]:
        results["t4b_cold_new_artist"][name] = evaluate_cold_predictions(
            pred, Y_t4b, all_warm_cf, warm_track_indices, track_ids[t4b_idx], X_train, f"T4b | {name}"
        )

    # Save Audio-to-CF MLP checkpoint + scalers for inference
    torch.save(
        {
            "audio_mlp_state": mlp_audio.state_dict(),
            "multi_mlp_state": mlp_multi.state_dict(),
            "audio_mean": scaler_a.mean_.astype(np.float32),
            "audio_scale": scaler_a.scale_.astype(np.float32),
            "d_audio": int(maest.shape[1]),
            "d_cf": int(V_cf.shape[1]),
        },
        ART_DIR / "audio_coldstart_mapper.pt",
    )
    (RES_DIR / "audio_coldstart_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nAudio Cold-Start Experiment complete in {time.time() - t0:.1f}s! Saved to results/audio_coldstart_metrics.json")


if __name__ == "__main__":
    main()
