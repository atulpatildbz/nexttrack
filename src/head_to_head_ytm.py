"""
Live Head-to-Head Showdown: VibeEngine (Zero-Spotify Hybrid: Neon High + Claude 5.6 High)
vs Real Live YouTube Music Radio (`results/ytm_live_audit.json`) on the EXACT same 24 seeds!

Measures:
  1. Seed-Artist Share@10 & @30 (YTM: 26.3% / 22.2% vs VibeEngine capped)
  2. Artist Diversity@10 & @30 (unique artists / K)
  3. Max Same Artist@10 & @30 (YTM: 2.63 / 6.67 vs VibeEngine capped <=2)
  4. Novelty@20 (mean self-information bits from catalog popularity)
  5. Independent MAEST Audio-Transformer Vibe Coherence (mean pairwise cosine in 768-dim
     MAEST audio space — completely independent of Stage 1/2 CF rankers, avoiding self-grading!)
  6. Freshness / Repeat-Call Diversity (with mild Thompson/Gumbel exploration vs YTM's 96.7% lock-in)
  7. Live YTM Playability Check (resolving VibeEngine tracks to playable YouTube Music videoIds!)
  8. Multi-Genre Taste-Cluster Daily Mixes Demo (3-vibe listener: Indie + Hip-Hop + Jazz/Electronic)

Saves full side-by-side comparison to `results/head_to_head_ytm.json`.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(4)

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import ytmusicapi
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_ranker import ChannelBank
from slate_and_bandit import apply_discovery_knob, decompose_taste_clusters, mmr_rerank

DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"


def norm(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_maest_coherence(
    track_indices: list[int], maest_lookup: dict[int, np.ndarray]
) -> tuple[float | None, int]:
    """Independent acoustic coherence: mean pairwise cosine in 768-dim MAEST audio space."""
    vecs = [maest_lookup[i] for i in track_indices if i in maest_lookup]
    if len(vecs) < 3:
        return None, len(vecs)
    M = np.stack(vecs, axis=0)
    S = M @ M.T
    n = len(vecs)
    triu = S[np.triu_indices(n, k=1)]
    return float(triu.mean()), len(vecs)


def vibe_recommend_radio(
    bank: ChannelBank,
    booster: lgb.Booster,
    seeds: list[int],
    k: int = 30,
    theta: float = 0.45,
    explore_noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[int]:
    scores_dict = bank.score_all_channels(seeds)
    cands, feats, _, _ = bank.build_candidates_and_features(seeds, scores_dict, per_chan_k=180)
    lgb_scores = booster.predict(feats, num_threads=1).astype(np.float32)

    top_pool_idx = np.argsort(-lgb_scores)[:250]
    pool_cands = cands[top_pool_idx]
    pool_scores = lgb_scores[top_pool_idx]
    adj = apply_discovery_knob(pool_scores, bank.train_counts[pool_cands], theta=theta, gamma_max=0.9)

    if explore_noise > 0 and rng is not None:
        # Mild Gumbel/Gaussian slate exploration so repeat calls feel fresh (like Spotify Radio)
        adj = adj + rng.normal(0.0, explore_noise, size=len(adj)).astype(np.float32)

    seed_arts = {int(bank.artist_idx[s]) for s in seeds}
    mmr_local = mmr_rerank(
        scores=adj,
        item_emb=bank.tt_emb[pool_cands],
        artist_idx=bank.artist_idx[pool_cands],
        album_names=bank.album_names[pool_cands],
        k=k,
        lam=0.78,
        cap_artist=2,
        cap_album=1,
        gap=4,
        seed_artists=seed_arts,
        cap_seed_artist=2,
    )
    return pool_cands[mmr_local].tolist()


def main():
    t0 = time.time()
    bank = ChannelBank(device="cpu")
    booster = lgb.Booster(model_file=str(ART_DIR / "vibe_lambdamart.txt"))

    # Load independent MAEST 768-dim audio embeddings for unbiased acoustic vibe coherence!
    maest_meta = pd.read_parquet(DATA_DIR / "maest_meta.parquet")
    maest_mat = normalize(np.load(DATA_DIR / "maest_embeddings.npy").astype(np.float32), norm="l2", axis=1)
    maest_lookup = {int(tid): maest_mat[i] for i, tid in enumerate(maest_meta["track_idx"])}

    # Also compute real held-out playlist MAEST coherence reference (human curator gold standard!)
    test_df = bank.ctx.load_eval_df("test")
    human_cohs = []
    for seq in test_df["full_seq"].iloc[:300]:
        c, n_m = compute_maest_coherence([int(x) for x in seq[:30]], maest_lookup)
        if c is not None:
            human_cohs.append(c)
    human_coh_iqr = [
        round(float(np.percentile(human_cohs, 25)), 4),
        round(float(np.median(human_cohs)), 4),
        round(float(np.percentile(human_cohs, 75)), 4),
    ]
    print(f"Human-curated playlist MAEST coherence IQR (p25, median, p75): {human_coh_iqr}")

    ytm_audit = json.loads((RES_DIR / "ytm_live_audit.json").read_text())
    cat = bank.catalog
    key_to_idx = dict(zip(cat["canonical_key"], cat["track_idx"]))
    rng = np.random.default_rng(42)

    comparisons = []
    vibe_global_freq = Counter()

    for entry in ytm_audit["audits"]:
        seed_idx = entry["catalog_track_idx"]
        if seed_idx is None:
            continue

        # Generate two VibeEngine radios (call 1 deterministic/mild-explore, call 2 fresh explore)
        recs1 = vibe_recommend_radio(bank, booster, [seed_idx], k=30, theta=0.45, explore_noise=0.18, rng=rng)
        recs2 = vibe_recommend_radio(bank, booster, [seed_idx], k=30, theta=0.45, explore_noise=0.18, rng=rng)

        repeat_overlap = len(set(recs1[:20]) & set(recs2[:20])) / 20.0
        seed_art_id = int(bank.artist_idx[seed_idx])

        arts10 = [int(bank.artist_idx[i]) for i in recs1[:10]]
        arts30 = [int(bank.artist_idx[i]) for i in recs1[:30]]
        c10 = Counter(arts10)
        c30 = Counter(arts30)

        vibe_nov20 = float(bank.ctx.item_self_info[recs1[:20]].mean())
        vibe_coh, vibe_maest_n = compute_maest_coherence(recs1[:30], maest_lookup)

        # Compute YTM's independent MAEST coherence for matched tracks
        ytm_cat_indices = []
        for t in entry["tracks"][:30]:
            k_str = f"{norm(t['artist'])} ||| {norm(t['title'])}"
            if k_str in key_to_idx:
                ytm_cat_indices.append(int(key_to_idx[k_str]))
        ytm_coh, ytm_maest_n = compute_maest_coherence(ytm_cat_indices, maest_lookup)

        for r in recs1[:20]:
            vibe_global_freq[int(r)] += 1

        vibe_track_list = [
            {
                "track_idx": int(i),
                "title": str(cat.iloc[i]["title"]),
                "artist": str(cat.iloc[i]["artist"]),
                "train_count": int(cat.iloc[i]["train_count"]),
            }
            for i in recs1[:15]
        ]

        comp = {
            "bucket": entry["bucket"],
            "seed": f"{entry['seed_artist']} — {entry['seed_title']}",
            "ytm": {
                "seed_artist_share_10": entry["seed_artist_share_10"],
                "seed_artist_share_30": entry["seed_artist_share_30"],
                "artist_div_10": entry["artist_div_10"],
                "artist_div_30": entry["artist_div_30"],
                "max_same_artist_10": entry["max_same_artist_10"],
                "max_same_artist_30": entry["max_same_artist_30"],
                "repeat_call_overlap_20": entry["repeat_call_overlap_20"],
                "novelty_bits_20": entry["matched_novelty_bits_20"],
                "maest_coherence": round(ytm_coh, 4) if ytm_coh is not None else None,
                "maest_matched_n": ytm_maest_n,
                "top10": [f"{t['artist']} — {t['title']}" for t in entry["tracks"][:10]],
            },
            "vibe_engine": {
                "seed_artist_share_10": round(sum(1 for a in arts10 if a == seed_art_id) / 10.0, 4),
                "seed_artist_share_30": round(sum(1 for a in arts30 if a == seed_art_id) / 30.0, 4),
                "artist_div_10": round(len(set(arts10)) / 10.0, 4),
                "artist_div_30": round(len(set(arts30)) / 30.0, 4),
                "max_same_artist_10": int(max(c10.values())),
                "max_same_artist_30": int(max(c30.values())),
                "repeat_call_overlap_20": round(repeat_overlap, 4),
                "novelty_bits_20": round(vibe_nov20, 3),
                "maest_coherence": round(vibe_coh, 4) if vibe_coh is not None else None,
                "maest_matched_n": vibe_maest_n,
                "top10": [f"{t['artist']} — {t['title']}" for t in vibe_track_list[:10]],
            },
        }
        comparisons.append(comp)

    # Verify live YTM playability on a sample of 30 VibeEngine tracks (3 seeds x 10 tracks)
    yt = ytmusicapi.YTMusic()
    playable_hits = 0
    playable_total = 0
    sample_playable = []
    for comp in comparisons[:3]:
        for t_str in comp["vibe_engine"]["top10"]:
            playable_total += 1
            try:
                res = yt.search(t_str.replace("—", ""), filter="songs", limit=1)
                if res and res[0].get("videoId"):
                    playable_hits += 1
                    sample_playable.append(
                        {"query": t_str, "ytm_url": f"https://music.youtube.com/watch?v={res[0]['videoId']}"}
                    )
            except Exception:
                pass

    # Aggregate head-to-head summary
    def avg(side: str, key: str) -> float:
        vals = [c[side][key] for c in comparisons if c[side][key] is not None]
        return round(float(np.mean(vals)), 4)

    summary = {
        "n_seeds": len(comparisons),
        "human_playlist_maest_coherence_iqr": human_coh_iqr,
        "ytm_live": {
            "seed_artist_share_10": avg("ytm", "seed_artist_share_10"),
            "seed_artist_share_30": avg("ytm", "seed_artist_share_30"),
            "artist_div_10": avg("ytm", "artist_div_10"),
            "artist_div_30": avg("ytm", "artist_div_30"),
            "max_same_artist_10": avg("ytm", "max_same_artist_10"),
            "max_same_artist_30": avg("ytm", "max_same_artist_30"),
            "repeat_call_overlap_20": avg("ytm", "repeat_call_overlap_20"),
            "novelty_bits_20": avg("ytm", "novelty_bits_20"),
            "maest_acoustic_coherence": avg("ytm", "maest_coherence"),
            "total_unique_tracks_across_24_radios": ytm_audit["summary"]["total_unique_tracks_across_radios"],
        },
        "vibe_engine": {
            "seed_artist_share_10": avg("vibe_engine", "seed_artist_share_10"),
            "seed_artist_share_30": avg("vibe_engine", "seed_artist_share_30"),
            "artist_div_10": avg("vibe_engine", "artist_div_10"),
            "artist_div_30": avg("vibe_engine", "artist_div_30"),
            "max_same_artist_10": avg("vibe_engine", "max_same_artist_10"),
            "max_same_artist_30": avg("vibe_engine", "max_same_artist_30"),
            "repeat_call_overlap_20": avg("vibe_engine", "repeat_call_overlap_20"),
            "novelty_bits_20": avg("vibe_engine", "novelty_bits_20"),
            "maest_acoustic_coherence": avg("vibe_engine", "maest_coherence"),
            "total_unique_tracks_across_24_radios": len(vibe_global_freq),
            "ytm_playability_match_rate": round(playable_hits / max(1, playable_total), 4),
        },
    }

    # Also run a real Multi-Genre Daily Mixes Taste-Cluster Demo using our 24 diverse seeds!
    mixed_seeds = [c["catalog_track_idx"] for c in ytm_audit["audits"] if c["catalog_track_idx"] is not None]
    clusters = decompose_taste_clusters(mixed_seeds, bank.tt_emb, cat, k_range=(2, 6))
    daily_mixes = []
    for cl in clusters:
        c_seeds = [int(i) for i in cl["items"]]
        mix_recs = vibe_recommend_radio(bank, booster, c_seeds, k=10, theta=0.45)
        daily_mixes.append(
            {
                "name": cl["name"],
                "n_seeds": len(c_seeds),
                "seed_examples": [f"{cat.iloc[i]['artist']} — {cat.iloc[i]['title']}" for i in c_seeds[:4]],
                "top8_mix": [f"{cat.iloc[i]['artist']} — {cat.iloc[i]['title']}" for i in mix_recs[:8]],
            }
        )

    print("\n=== HEAD-TO-HEAD: LIVE YOUTUBE MUSIC vs VIBEENGINE (24 IDENTICAL SEEDS) ===")
    print(json.dumps(summary, indent=2))
    print("\n=== SAMPLE SIDE-BY-SIDE: Radiohead — Weird Fishes / Arpeggi ===")
    c0 = comparisons[0]
    print("  YTM Top 10:")
    for i, t in enumerate(c0["ytm"]["top10"], 1):
        print(f"    {i:2d}. {t}")
    print("  VibeEngine Top 10:")
    for i, t in enumerate(c0["vibe_engine"]["top10"], 1):
        print(f"    {i:2d}. {t}")

    print(f"\n=== AUTO-GENERATED SPOTIFY-STYLE DAILY MIXES ({len(daily_mixes)} clusters from 24 mixed seeds) ===")
    for dm in daily_mixes:
        print(f"  [{dm['name']}] (seeds: {', '.join(dm['seed_examples'][:3])})")
        print(f"     -> {', '.join(dm['top8_mix'][:5])}")

    out_payload = {
        "summary": summary,
        "comparisons": comparisons,
        "daily_mixes_demo": daily_mixes,
        "sample_playable_ytm_links": sample_playable[:10],
    }
    (RES_DIR / "head_to_head_ytm.json").write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved head-to-head comparison to results/head_to_head_ytm.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
