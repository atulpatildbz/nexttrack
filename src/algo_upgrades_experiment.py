"""
NextTrack algorithm upgrades, tested on the exact binaries the browser loads.

  A. Two-hop graph diffusion + a discovery dial that has authority over hit-heavy seeds
  B. Live session steering from skips, completions and likes
  C. Opening anchors + acoustic sequencing (judged in independent 768-d MAEST audio space)
  D. Recency decay, long-term profile blending, exposure fatigue
  E. JavaScript port: parity with this file and latency

Protocol
  * Only `val_eval.parquet` is read. `test_eval.parquet` is never opened.
  * val is split by crc32(playlist_id): the even half was used to pick parameters ("tune"),
    the odd half is what the report quotes ("holdout"). Confidence intervals are 95% paired
    bootstraps over holdout playlists.
  * `web/` is only read. Results go to results/algo_upgrades_report.json.

Run:  OMP_NUM_THREADS=1 .venv/bin/python src/algo_upgrades_experiment.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import zlib
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WEB, PROC = ROOT / "web" / "data", ROOT / "data" / "processed"
OUT = ROOT / "results" / "algo_upgrades_report.json"
WORKERS = 8

# ---------------------------------------------------------------- shipped upgrade parameters
HOP2 = 1.0      # weight of the max-normalised two-hop row, next to the one-hop row
COS_W = 0.22    # dense cosine weight, unchanged from the app
POOL = 600      # candidate pool (app today: 300)
LAM0 = 7.0      # dial penalty slope, lambda = LAM0 * theta, for a one-song radio
LAM0_MULTI = 5.0  # same, for radios with several seeds (keeps Balanced as novel as the app is today)
FLOOR = 0.92    # rarity above which a track is never penalised
KAPPA = 0.4     # an opening anchor must sit at or right of KAPPA * theta on the dial
WINDOW = 5      # sequencing may pull a track forward from the next WINDOW ranks
LIKE_G, STEER_C = 0.5, 0.5  # live steering: graph pull from likes, mean-contrast direction

# ---------------------------------------------------------------- data

META = json.loads((WEB / "meta.json").read_text())
CAT = json.loads((WEB / "catalog.json").read_text())
N, K, D, NG = META["n_items"], META["top_k_neighbors"], META["emb_dim"], META["n_global"]
NBR = np.fromfile(WEB / "neighbors_idx.bin", "<u2").reshape(N, K).astype(np.int32)
WGT = np.fromfile(WEB / "neighbors_w.bin", "u1").reshape(N, K).astype(np.float32) / 255
EMB = np.fromfile(WEB / "emb_int8.bin", "i1").reshape(N, D).astype(np.float32)
EMB /= np.maximum(np.linalg.norm(EMB, axis=1, keepdims=True), 1e-3)
COUNT = np.array([c[4] for c in CAT])
LOGPOP = np.log1p(COUNT).astype(np.float32)
NOV = np.array([c[5] / 100 for c in CAT])
RAR = np.clip((NOV - 11.5) / 4.7, 0, 1)  # same as rarity() in app.js: position on the dial
LANG = np.array([c[7] for c in CAT])
INDEG = np.maximum(np.bincount(NBR.ravel(), minlength=N), 1).astype(np.float32)
TAIL = np.zeros(N, bool)  # bottom 80% by popularity, judged inside each half of the catalog
for part in (slice(0, NG), slice(NG, N)):
    TAIL[part] = COUNT[part] <= np.percentile(COUNT[part], 80)


def norm_str(s: str) -> str:
    """Port of normStr() in app.js."""
    def fold(t):
        t = unicodedata.normalize("NFKD", t)
        t = unicodedata.normalize("NFC", re.sub("[̀-ͯ]", "", t)).lower()
        return "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in t).split()
    cut = re.sub(r"\s(feat\.?|ft\.?|featuring)\s.*$", "", re.sub(r"\s*[(\[{].*?[)\]}]", " ", s), flags=re.I)
    return " ".join(fold(cut) or fold(s))


ALIAS = {
    "ajaygogavale": "ajayatul", "ajaygogavle": "ajayatul", "atulgogavale": "ajayatul", "ajayatulgogavale": "ajayatul",
    "avdhootgupte": "avadhootgupte", "avdhutgupte": "avadhootgupte", "avadhutgupte": "avadhootgupte",
    "pritamchakraborty": "pritam", "mohdrafi": "mohammedrafi", "mohdrafihitsongs": "mohammedrafi",
    "mohammadrafi": "mohammedrafi", "latamangeshkarhitsongs": "latamangeshkar",
    "vishalandsheykhar": "vishalshekhar", "vishalandshekhar": "vishalshekhar",
}
_ids = lambda xs: np.unique(np.array(xs, dtype=object).astype(str), return_inverse=True)[1]
_art = [norm_str(c[0]).replace(" ", "") for c in CAT]
ARTIST = _ids([ALIAS.get(a, a) for a in _art])
ALBUM = _ids([f"{a}|{(c[2] or '').lower()}" for a, c in zip(ARTIST, CAT)])
TITLE = _ids([norm_str(c[1]) for c in CAT])

# Independent judge: MAEST audio embeddings, mean-centred so an unrelated pair scores about 0.
AUD = np.load(PROC / "maest_embeddings.npy").astype(np.float32)
AUD /= np.linalg.norm(AUD, axis=1, keepdims=True)
AUD -= AUD.mean(0)
AUD /= np.linalg.norm(AUD, axis=1, keepdims=True)
ROW = np.full(N, -1)
ROW[pd.read_parquet(PROC / "maest_meta.parquet", columns=["track_idx"]).track_idx.to_numpy()] = np.arange(len(AUD))
HAS_AUD = ROW >= 0

VAL = pd.read_parquet(PROC / "val_eval.parquet")
_half = np.array([zlib.crc32(p.encode()) % 2 for p in VAL.playlist_id])
TUNE, HOLD = np.flatnonzero(_half == 0).tolist(), np.flatnonzero(_half == 1).tolist()
DISC = 1 / np.log2(np.arange(2, 102))


# ---------------------------------------------------------------- scoring

def z(x):
    return (x - x.mean()) / (x.std() or 1)


def probit_ranks(n):
    """Normal scores for ranks 0..n-1 (Winitzki's erfinv, so the JS port matches exactly)."""
    x = 1 - (2 * np.arange(n) + 1) / n
    ln = np.log(1 - x * x)
    t = 2 / (np.pi * 0.147) + ln / 2
    return np.sqrt(2) * np.sign(x) * np.sqrt(np.sqrt(t * t - ln / 0.147) - t)


def hop_row(a, h2=HOP2, beta=0.0):
    """One-hop row + max-normalised two-hop diffusion of one anchor."""
    s = np.zeros(N, np.float32)
    s[NBR[a]] = WGT[a]
    if h2:
        t = np.zeros(N, np.float32)
        b = NBR[a]
        np.add.at(t, NBR[b].ravel(), (WGT[a][:, None] * WGT[b]).ravel())
        if beta:
            t /= INDEG ** beta
        t[a] = 0
        s += h2 * t / max(t.max(), 1e-9)
    return s


def relevance(seeds, w=None, h2=HOP2, beta=0.0, cos=COS_W):
    w = np.ones(len(seeds)) if w is None else w
    s = sum(x * hop_row(a, h2, beta) for x, a in zip(w, seeds)).astype(np.float32)
    q = (np.asarray(w)[:, None] * EMB[seeds]).sum(0)
    s += cos * np.maximum(EMB @ (q / max(np.linalg.norm(q), 1e-6)), 0)
    return s


def other_space(seed):
    m = np.zeros(N, bool)
    m[NG:] = seed < NG
    m[:NG] = seed >= NG
    return m


def seed_ban(seeds):
    return np.isin(TITLE, TITLE[seeds]) | other_space(seeds[0])


def pool_of(s, banned, size):
    s = np.where(banned, -np.inf, s)
    p = np.argpartition(-s, size)[:size]
    p = p[np.argsort(-s[p], kind="stable")]
    return p[s[p] > -np.inf]


def dial(s, p, theta, how="new", lam0=LAM0, z_share=0.5):
    """Turn pool scores into a 0..1 relevance after applying the discovery dial."""
    sc = s[p]
    if how == "app":  # what app.js does today
        a = z(sc) - 0.9 * theta * z(LOGPOP[p])
    else:
        t = z_share * z(sc) + (1 - z_share) * probit_ranks(len(p))
        a = t - lam0 * theta * np.maximum(0, FLOOR - RAR[p])
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def mmr(p, rel, k=25, lam=0.78, cap=2, gap=4, open_rel=None, n_open=0):
    """Same artist/album/title/gap rules as app.js. open_rel replaces rel for the first n_open picks."""
    ca, al, tt = ARTIST[p], ALBUM[p], TITLE[p]
    live, red, ch = np.ones(len(p), bool), np.zeros(len(p), np.float32), []
    while len(ch) < k:
        r = open_rel if len(ch) < n_open else rel
        v = np.where(live, lam * r - (1 - lam) * red, -1e9)
        vg = np.where(np.isin(ca, ca[ch[-gap:]]), -1e9, v) if ch else v
        j = int(vg.argmax())
        if vg[j] < -1e8:
            j = int(v.argmax())
        if v[j] < -1e8:
            break
        ch.append(j)
        live &= (al != al[j]) & (tt != tt[j])
        live[j] = False
        if (ca[ch] == ca[j]).sum() >= cap:
            live &= ca != ca[j]
        red = np.maximum(red, EMB[p] @ EMB[p[j]])
    return p[ch]


def rec_app(seeds, theta, k=25, h2=0.0, beta=0.0, pool=300, mask=None):
    ban = seed_ban(seeds) if mask is None else seed_ban(seeds) | ~mask
    s = relevance(seeds, h2=h2, beta=beta)
    p = pool_of(s, ban, pool)
    p = p[s[p] > 0]
    return mmr(p, dial(s, p, theta, "app"), k)


def rec_new(seeds, theta, k=25, w=None, h2=HOP2, beta=0.0, pool=POOL, lam0=None, z_share=0.5,
            n_open=0, kappa=KAPPA, mask=None, boost=None, noise=0.0, rng=None):
    ban = seed_ban(seeds) if mask is None else seed_ban(seeds) | ~mask
    s = relevance(seeds, w, h2, beta)
    if boost is not None:
        s = s * boost
    p = pool_of(s, ban, pool)
    lam0 = lam0 or (LAM0 if len(seeds) == 1 else LAM0_MULTI)
    rel = dial(s, p, theta, "new", lam0, z_share)
    if noise:
        rel = rel + noise * rng.standard_normal(len(rel))
    opening = None
    if n_open:
        opening = np.where(RAR[p] >= kappa * theta, dial(s, p, 0.1, "new", lam0), -1)
    return mmr(p, rel, k, open_rel=opening, n_open=n_open)


def sequence(items, anchor=3, window=WINDOW):
    """Greedy nearest-neighbour ordering in the 64-d space the browser has. Keeps the opening."""
    items = [int(x) for x in items]
    out, rest = items[:anchor] or items[:1], items[max(anchor, 1):]
    while rest:
        recent = {ARTIST[x] for x in out[-4:]}
        w = [x for x in rest[:window] if ARTIST[x] not in recent] or rest[:window]
        nxt = max(w, key=lambda x: float(EMB[out[-1]] @ EMB[x]))
        out.append(nxt)
        rest.remove(nxt)
    return out


# ---------------------------------------------------------------- metrics

def audio_pairs(items):
    r = ROW[np.asarray(items)]
    return [float(AUD[a] @ AUD[b]) for a, b in zip(r, r[1:]) if a >= 0 and b >= 0]


def metrics(items, seeds, targets):
    items, t = np.asarray(items), set(int(x) for x in targets)
    h, n = np.array([int(x) in t for x in items], float), len(t)
    m = {
        "NDCG@10": float((h[:10] * DISC[:min(10, len(h))]).sum() / DISC[: min(n, 10)].sum()),
        "P@3": float(h[:3].mean()), "Hit@3": float(h[:3].any()), "P@25": float(h.mean()),
        "tail_hits@25": float((h * TAIL[items]).sum()),
        "novelty_bits": float(NOV[items].mean()), "tail_ratio": float(TAIL[items].mean()),
        "dial_mean": float(RAR[items].mean()), "dial_spread": float(RAR[items].std()),
    }
    a, b = ROW[items], ROW[np.asarray(seeds)]
    a, b = a[a >= 0], b[b >= 0]
    m["audio_coherence"] = float((AUD[a] @ AUD[b].T).mean()) if len(b) and len(a) >= 3 else np.nan
    m["audio_coverage"] = float((ROW[items] >= 0).mean())
    return m


def ci(delta, n=2000, seed=7):
    d = np.asarray(delta, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    b = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "significant": bool(lo > 0 or hi < 0)}


def compare(rows, base, cols):
    """rows: {arm: DataFrame}, same playlist order. Means plus paired deltas against base."""
    out = {}
    for arm, df in rows.items():
        out[arm] = {c: round(float(df[c].mean()), 4) for c in df.columns}
        if arm != base:
            out[arm]["vs_" + base] = {c: ci(df[c] - rows[base][c]) for c in cols}
    return out


POOL_PROC = None


def pmap(fn, jobs, chunk=8):
    return pd.DataFrame(POOL_PROC.map(fn, jobs, chunksize=chunk))


# ---------------------------------------------------------------- A. diffusion + dial

ARMS_A = {
    "app_today": ("app", {}),
    "app+2hop": ("app", {"h2": HOP2}),
    "new_dial_only": ("new", {"h2": 0.0}),
    "2hop+new_dial": ("new", {}),
}


def job_a(j):
    i, col, theta, kind, kw = j
    r = VAL.iloc[i]
    seeds = np.asarray(r[f"seed_{col}"])
    return metrics((rec_app if kind == "app" else rec_new)(seeds, theta, **kw), seeds, r[f"target_{col}"])


def matched_novelty(col, ids, arms, bits=(14.4, 14.8, 15.2), cols=("NDCG@10", "P@25", "tail_hits@25"), n_boot=1000):
    """Sweep each arm's knob, read every metric at the same novelty, bootstrap playlists for the CI."""
    cube = {a: np.stack([pmap(job_a, [(i, col, t, kind, kw) for i in ids])[["novelty_bits", *cols]].to_numpy(float)
                         for t in sweep]) for a, (kind, kw, sweep) in arms.items()}  # knob x playlist x metric
    rng, base = np.random.default_rng(11), next(iter(arms))
    draws = [np.arange(len(ids))] + [rng.integers(0, len(ids), len(ids)) for _ in range(n_boot)]
    val = {a: np.array([[[np.interp(b, m[:, 0], m[:, 1 + k]) for k in range(len(cols))] for b in bits]
                        for m in (c[:, d].mean(1) for d in draws)]) for a, c in cube.items()}  # draw x bits x metric
    out = {}
    for a, v in val.items():
        out[a] = {}
        for bi, b in enumerate(bits):
            row = {c: round(float(v[0, bi, k]), 4) for k, c in enumerate(cols)}
            if a != base:
                d = v[:, bi] - val[base][:, bi]
                lo, hi = np.percentile(d[1:], [2.5, 97.5], axis=0)
                row["vs_" + base] = {c: {"delta": round(float(d[0, k]), 4), "pct": round(100 * float(d[0, k] / val[base][0, bi, k]), 1),
                                         "ci95": [round(float(lo[k]), 4), round(float(hi[k]), 4)],
                                         "significant": bool(lo[k] > 0 or hi[k] < 0)} for k, c in enumerate(cols)}
            out[a][f"{b} bits"] = row
    return out


def diagnose(seed=21, item=4, theta=0.75):
    """Why did 'In the End' survive theta = 0.75 on a Numb radio?"""
    s = relevance([seed], h2=0)
    p = pool_of(s, seed_ban([seed]), 300)
    k = int(np.flatnonzero(p == item)[0])
    zs, zp = z(s[p]), z(LOGPOP[p])
    adj = zs - 0.9 * theta * zp
    t = 0.5 * zs + 0.5 * probit_ranks(len(p))
    new = t - LAM0 * theta * np.maximum(0, FLOOR - RAR[p])
    return {"theta": theta, "z_score": round(float(zs[k]), 2), "z_logpop": round(float(zp[k]), 2),
            "app_popularity_penalty": round(float(0.9 * theta * zp[k]), 2), "app_adjusted": round(float(adj[k]), 2),
            "app_rank_after_penalty": int((adj > adj[k]).sum()) + 1,
            "neighbours_left_of_dial_0.35": round(float((RAR[NBR[seed]] < 0.35).mean()), 2),
            "new_penalty": round(float(LAM0 * theta * max(0, FLOOR - RAR[item])), 2), "new_adjusted": round(float(new[k]), 2),
            "new_rank_after_penalty": int((new > new[k]).sum()) + 1}


def run_a():
    out = {"numb_diagnosis": diagnose(), "holdout": {}, "tune_two_hop_sweep": {}, "matched_novelty_holdout": {}}
    cols = ["NDCG@10", "P@25", "tail_hits@25", "novelty_bits", "tail_ratio", "dial_mean", "audio_coherence"]
    dial_pos = {}
    for col in ("1", "5"):
        for theta in (0.10, 0.45, 0.85):
            rows = {a: pmap(job_a, [(i, col, theta, k, kw) for i in HOLD]) for a, (k, kw) in ARMS_A.items()}
            out["holdout"][f"seed_{col}|theta={theta}"] = compare(rows, "app_today", cols)
            for a in rows:
                dial_pos[a, col, theta] = rows[a].dial_mean.to_numpy()

    # Dial authority: how far do the marks travel from Familiar to Deep cuts, seed by seed?
    hit_seed = np.array([NOV[VAL.seed_1[i][0]] < 12.5 for i in HOLD])
    out["dial_travel_seed_1"] = {}
    for a in ARMS_A:
        d = dial_pos[a, "1", 0.85] - dial_pos[a, "1", 0.10]
        out["dial_travel_seed_1"][a] = {
            "mean_travel": round(float(d.mean()), 3), "stuck_share(<0.10)": round(float((d < 0.1).mean()), 3),
            "hit_seeds_mean_travel": round(float(d[hit_seed].mean()), 3),
            "hit_seeds_stuck_share": round(float((d[hit_seed] < 0.1).mean()), 3), "n_hit_seeds": int(hit_seed.sum()),
        }

    # Relevance at EQUAL novelty: the only fair way to compare two debiasing rules.
    for col in ("1", "5"):
        out["matched_novelty_holdout"][f"seed_{col}"] = matched_novelty(col, HOLD, {
            "app_today": ("app", {}, (0, .4, .85, 1.5, 2.5)),
            "app+2hop": ("app", {"h2": HOP2}, (0, .4, .85, 1.5, 2.5)),
            "new_dial_only": ("new", {"h2": 0.0}, (0, .25, .45, .7, 1.0, 1.5)),
            "2hop+new_dial": ("new", {}, (0, .25, .45, .7, 1.0, 1.5))})
    # Which relevance transform should the penalty act on? (tune half)
    out["tune_dial_shape"] = {f"seed_{col}": matched_novelty(col, TUNE, {
        "app_today": ("app", {}, (0, .4, .85, 1.5, 2.5)),
        **{f"z_share={q}": ("new", {"z_share": q}, (0, .25, .45, .7, 1.0, 1.5)) for q in (1.0, 0.5, 0.0)}})
        for col in ("1", "5")}

    # The brief's w1*w2/deg^beta: which beta, and is diffusion a novelty tool at all? (tune half)
    for h2, beta in ((0, 0), (0.5, 0), (1, 0), (2, 0), (1, 0.25), (1, 0.5), (1, 1.0)):
        m = pmap(job_a, [(i, "1", 0.45, "app", {"h2": h2, "beta": beta}) for i in TUNE]).mean()
        out["tune_two_hop_sweep"][f"h2={h2},beta={beta}"] = {
            c: round(float(m[c]), 4) for c in ("NDCG@10", "P@25", "novelty_bits", "tail_ratio")}
    ref = [(AUD[ROW[s[0]]] @ AUD[ROW[t[HAS_AUD[t]]]].T).mean() for s, t in
           ((VAL.seed_1[i], np.asarray(VAL.target_1[i])) for i in HOLD) if HAS_AUD[s[0]] and HAS_AUD[t].sum() >= 3]
    out["human_audio_coherence_seed_to_targets"] = round(float(np.mean(ref)), 4)
    return out


CASES = {
    "Linkin Park - Numb": 21, "Radiohead - Weird Fishes / Arpeggi": 6217,
    "Arijit Singh - Agar Tum Saath Ho": 30010, "Ajay Gogavale - Khel Mandala": 30000,
}


def run_cases():
    out = {}
    for name, s in CASES.items():
        seeds = np.array([s])
        # Audio reference: the seed itself, or the same artist's tracks when the seed has no audio.
        ref = [s] if HAS_AUD[s] else np.flatnonzero((ARTIST == ARTIST[s]) & HAS_AUD).tolist()
        homes = [set(q.tolist()) - {s} for q in VAL.full_seq if s in q]  # val playlists that contain this song
        res = {"audio_reference": "seed" if HAS_AUD[s] else (f"{len(ref)} same-artist tracks" if ref else None),
               "val_playlists_containing_seed": len(homes)}
        for theta in (0.10, 0.45, 0.75, 0.85):
            for arm, L in {
                "app_today": rec_app(seeds, theta),
                "app+2hop": rec_app(seeds, theta, h2=HOP2),
                "new": rec_new(seeds, theta),
                "new+open+sequence": sequence(rec_new(seeds, theta, n_open=3)),
            }.items():
                L = np.asarray(L)
                a = L[HAS_AUD[L]]
                pop_rank = (COUNT[:NG] if s < NG else COUNT[NG:])
                res[f"theta={theta}|{arm}"] = {
                    "novelty_bits": round(float(NOV[L].mean()), 2), "tail_ratio": round(float(TAIL[L].mean()), 2),
                    "dial_mean": round(float(RAR[L].mean()), 2),
                    "dial_min_max": [round(float(RAR[L].min()), 2), round(float(RAR[L].max()), 2)],
                    "dial_spread": round(float(RAR[L].std()), 3),
                    "audio_coherence": round(float((AUD[ROW[a]] @ AUD[ROW[ref]].T).mean()), 3) if ref and len(a) >= 3 else None,
                    "emb_cosine_to_seed": round(float((EMB[L] @ EMB[s]).mean()), 3),
                    "same_language": round(float((LANG[L] == LANG[s]).mean()), 2),
                    "val_P@25": round(float(np.mean([[x in h for x in L.tolist()] for h in homes])), 3) if homes else None,
                    "top3_popularity_rank": [int((pop_rank > COUNT[x]).sum()) + 1 for x in L[:3]],
                    "in_the_end_position": (L.tolist().index(4) + 1 if 4 in L else None) if s == 21 else None,
                    "first8": [f"{CAT[x][0]} - {CAT[x][1]}" for x in L[:8]],
                }
        out[name] = res
    return out


# ---------------------------------------------------------------- B. live steering

def steer(s0, seeds, q0, pos, neg, cfg):
    """Add session feedback to the seed relevance. pos/neg are tracks played through / skipped."""
    s = s0.copy()
    if cfg.get("rocchio"):  # textbook q <- q - beta * e_skip inside the cosine term
        q = q0 - (cfg["rocchio"] * EMB[neg].mean(0) if neg else 0)
        s += COS_W * (np.maximum(EMB @ (q / max(np.linalg.norm(q), 1e-6)), 0) - np.maximum(EMB @ q0, 0))
    for x in neg if cfg.get("skip_sum") else ():  # subtract every skipped track's neighbourhood
        s -= cfg["skip_sum"] * hop_row(x)
    if cfg.get("like"):
        for x in pos:
            s += cfg["like"] * hop_row(x)
    for x in neg if cfg.get("skip_artist") else ():
        s[ARTIST == ARTIST[x]] -= cfg["skip_artist"]
    if cfg.get("contrast") or cfg.get("skip_mean"):  # bounded direction: mean(good) - mean(skipped)
        d = np.zeros(D, np.float32)
        if pos and cfg.get("contrast"):
            d += cfg["contrast"] * EMB[pos].mean(0)
        if neg:
            d -= (cfg.get("contrast") or cfg["skip_mean"]) * EMB[neg].mean(0)
        s += EMB @ d
    return s


def session(seeds, judge, steps, cfg, rng, mask=None, theta=0.45, lam=0.78):
    """Play a queue one track at a time. judge(x) is what the listener truly thinks of x."""
    s0 = relevance(seeds)
    q0 = EMB[seeds].sum(0)
    q0 /= np.linalg.norm(q0)
    ban = seed_ban(seeds) if mask is None else seed_ban(seeds) | ~mask
    pos, neg, hist, truth, stale, n_skip = [], [], [], [], True, 0
    skips = []
    for _ in range(steps):
        if stale:
            s = s0 if cfg.get("static") else steer(s0, seeds, q0, pos, neg, cfg)
            p = pool_of(s, ban, POOL)
            rel, ca, al, tt = dial(s, p, theta, "new", LAM0 if len(seeds) == 1 else LAM0_MULTI), ARTIST[p], ALBUM[p], TITLE[p]
            live, red = np.ones(len(p), bool), np.zeros(len(p), np.float32)
            if hist:
                live = ~np.isin(p, hist) & ~np.isin(al, ALBUM[hist]) & ~np.isin(tt, TITLE[hist])
                u, c = np.unique(ARTIST[hist], return_counts=True)
                live &= ~np.isin(ca, u[c >= 2])
                red = np.maximum((EMB[p] @ EMB[hist].T).max(1), 0)
            stale = False
        v = np.where(live, lam * rel - (1 - lam) * red, -1e9)
        vg = np.where(np.isin(ca, ARTIST[hist[-4:]]), -1e9, v) if hist else v
        j = int(vg.argmax())
        if vg[j] < -1e8:
            j = int(v.argmax())
        if v[j] < -1e8:
            break
        x = int(p[j])
        hist.append(x)
        live &= (al != al[j]) & (tt != tt[j])
        live[j] = False
        if (ARTIST[hist] == ca[j]).sum() >= 2:
            live &= ca != ca[j]
        red = np.maximum(red, EMB[p] @ EMB[x])
        good = bool(judge(x))
        truth.append(good)
        # Noise model: a good track is sometimes skipped, a bad one sometimes just plays on.
        u = rng.random()
        skipped = u < (cfg.get("false_skip", 0) if good else cfg.get("p_skip", 1))
        signal = skipped or (good and u >= 1 - cfg.get("p_complete", 1))
        skips.append(skipped)
        if signal and not cfg.get("static"):
            (neg if skipped else pos).append(x)
            stale = True
    return np.array(truth), np.array(skips)


STEER = {
    "no_steering": {"static": 1},
    "rocchio_query(beta=0.6)": {"rocchio": 0.6},
    "skip_sum(0.25)": {"skip_sum": 0.25},
    "skip_mean(0.5)": {"skip_mean": 0.5},
    "like_graph(0.5)": {"like": LIKE_G},
    "contrast(0.5)": {"contrast": STEER_C},
    "like_graph+contrast": {"like": LIKE_G, "contrast": STEER_C},
    "like_graph+contrast+skip_artist": {"like": LIKE_G, "contrast": STEER_C, "skip_artist": 0.3},
}
NOISE = {"false_skip": 0.10, "p_skip": 0.70, "p_complete": 0.50}


def job_single(j):
    """One hidden playlist. A track is good only if the curator really put it in that playlist."""
    i, cfg = j
    t = set(VAL.target_1[i].tolist())
    h, _ = session(np.asarray(VAL.seed_1[i]), lambda x: x in t, 25, cfg, np.random.default_rng(i))
    h = np.r_[h, np.zeros(25 - len(h))]
    return {"hits_1_25": h.sum(), "hit_rate_1_10": h[:10].mean(), "hit_rate_11_25": h[10:].mean()}


CENTROID = {}
for _i in range(len(VAL)):
    _x = np.asarray(VAL.full_seq[_i])
    _x = _x[HAS_AUD[_x]]
    if len(_x) >= 10:
        _c = AUD[ROW[_x]].mean(0)
        CENTROID[_i] = (_x, _c / np.linalg.norm(_c))


def vibe_pairs(ids, n, seed=0):
    """Pairs of real playlists whose audio centroids point apart and separate their own tracks >= 85%."""
    rng, ids, out = np.random.default_rng(seed), [i for i in ids if i in CENTROID], []
    while len(out) < n:
        a, b = (int(x) for x in rng.choice(ids, 2, replace=False))
        (xa, ca), (xb, cb) = CENTROID[a], CENTROID[b]
        if ca @ cb > 0 or xa[0] in xb or xb[0] in xa or ARTIST[xa[0]] == ARTIST[xb[0]]:
            continue
        da, db = AUD[ROW[xa]] @ (ca - cb), AUD[ROW[xb]] @ (ca - cb)
        if (da > 0).mean() >= .85 and (db < 0).mean() >= .85 and da[0] > 0 and db[0] < 0:
            out.append((a, b))
    return out


def job_vibe(j):
    """Radio starts from one song of A and one of B; tonight the listener only wants A.
    MAEST audio is the judge, so the 64-d space that does the steering never marks its own work."""
    (a, b), cfg, k = j
    (xa, ca), (xb, cb) = CENTROID[a], CENTROID[b]
    h, sk = session(np.array([xa[0], xb[0]]), lambda x: AUD[ROW[x]] @ (ca - cb) > 0, 30, cfg,
                    np.random.default_rng(k), mask=HAS_AUD)
    lock = next((t for t in range(len(h) - 7) if h[t:t + 8].sum() >= 7), None)
    return {"on_vibe_1_10": h[:10].mean(), "on_vibe_11_20": h[10:20].mean(), "on_vibe_21_30": h[20:].mean(),
            "locked": float(lock is not None), "locked_within_3_skips": float(lock is not None and sk[:lock].sum() <= 3),
            "off_vibe_plays_30": float((~h).sum()), "skips_until_lock": float(sk[:lock].sum())}


def run_b():
    pairs = vibe_pairs(HOLD, 400)
    out = {"definition": {"lock": "first point where at least 7 of the next 8 tracks are on-vibe",
                          "noise": NOISE, "n_single": len(HOLD), "n_vibe_pairs": len(pairs)}}
    for world, extra in (("clean", {}), ("noisy", NOISE)):
        single, vibe = {}, {}
        for arm, cfg in STEER.items():
            c = {**cfg, **extra}
            single[arm] = pmap(job_single, [(i, c) for i in HOLD])
            vibe[arm] = pmap(job_vibe, [(p, c, k) for k, p in enumerate(pairs)])
        b = "no_steering"
        out[world] = {"single_vibe_playlist": compare(single, b, ["hits_1_25", "hit_rate_11_25"]),
                      "two_vibe_lock_on": compare(vibe, b, ["on_vibe_1_10", "on_vibe_21_30", "locked", "off_vibe_plays_30"])}
    return out


# ---------------------------------------------------------------- C. opening + sequencing

def job_open(j):
    i, col, theta, kw = j
    seeds = np.asarray(VAL.iloc[i][f"seed_{col}"])
    return metrics(rec_new(seeds, theta, **kw), seeds, VAL.iloc[i][f"target_{col}"])


JAR = 0.0  # set in run_c: 10th percentile of adjacent audio similarity inside human playlists


def job_seq(j):
    i, col, jar = j
    r, rng = VAL.iloc[i], np.random.default_rng(i)
    seeds, tgt, out = np.asarray(r[f"seed_{col}"]), r[f"target_{col}"], {}
    full = rec_new(seeds, 0.45, n_open=3)
    heard = rec_new(seeds, 0.45, n_open=3, mask=HAS_AUD)  # every track has audio, so every seam is judged
    order = {
        "rank_order": lambda L: list(L),
        "shuffled": lambda L: list(L[:3]) + rng.permutation(L[3:]).tolist(),
        "greedy_window_5": lambda L: sequence(L, 3, 5),
        "greedy_window_8": lambda L: sequence(L, 3, 8),
        "greedy_unbounded": lambda L: sequence(L, 3, 25),
    }
    for name, f in order.items():
        pairs = np.array(audio_pairs(f(heard)))
        out[name + "|NDCG@10"] = metrics(f(full), seeds, tgt)["NDCG@10"]
        out[name + "|audio_smoothness"] = pairs.mean()
        out[name + "|jarring_share"] = (pairs < jar).mean()
    return out


def human_sequencing():
    """Do real curators order by sound? Adjacent pairs against all pairs of the same playlist."""
    rows = []
    for s in VAL.full_seq:
        s = np.asarray(s)[:60]
        s = s[HAS_AUD[s]]
        if len(s) < 8:
            continue
        S, diff = AUD[ROW[s]] @ AUD[ROW[s]].T, ARTIST[s][:, None] != ARTIST[s][None]
        up, nx = np.triu(np.ones_like(S, bool), 1), np.eye(len(s), k=1, dtype=bool)
        if (nx & diff).sum() >= 3:
            rows.append((S[nx].mean(), S[up].mean(), S[nx & diff].mean(), S[up & diff].mean()))
    m = np.array(rows)
    return {"n_playlists": len(m), "adjacent": round(float(m[:, 0].mean()), 4), "all_pairs": round(float(m[:, 1].mean()), 4),
            "adjacent_different_artist": round(float(m[:, 2].mean()), 4),
            "all_pairs_different_artist": round(float(m[:, 3].mean()), 4),
            "adjacent_minus_all_different_artist": ci(m[:, 2] - m[:, 3])}


def run_c():
    adj = [x for s in VAL.full_seq for x in audio_pairs(np.asarray(s)[:60])]
    jar = float(np.percentile(adj, 10))
    out = {"human_playlists": human_sequencing(), "jarring_threshold": round(jar, 4), "opening": {}, "sequencing": {}}
    for col in ("1", "5"):
        for theta in (0.45, 0.85):
            rows = {n: pmap(job_open, [(i, col, theta, kw) for i in HOLD]) for n, kw in {
                "no_opening": {}, "open3_unguarded": {"n_open": 3, "kappa": 0}, "open3_guarded": {"n_open": 3}}.items()}
            out["opening"][f"seed_{col}|theta={theta}"] = compare(
                rows, "no_opening", ["P@3", "Hit@3", "NDCG@10", "P@25", "novelty_bits"])
        d = pmap(job_seq, [(i, col, jar) for i in HOLD])
        rows = {n: d[[c for c in d if c.startswith(n + "|")]].rename(columns=lambda c: c.split("|")[1])
                for n in dict.fromkeys(c.split("|")[0] for c in d)}
        out["sequencing"][f"seed_{col}"] = compare(rows, "rank_order", ["NDCG@10", "audio_smoothness", "jarring_share"])
    return out


def job_stack(j):
    i, col, theta, new = j
    seeds = np.asarray(VAL.iloc[i][f"seed_{col}"])
    f = (lambda m: sequence(rec_new(seeds, theta, n_open=3, mask=m))) if new else (lambda m: rec_app(seeds, theta, mask=m))
    m = metrics(f(None), seeds, VAL.iloc[i][f"target_{col}"])
    m["audio_smoothness"] = float(np.mean(audio_pairs(f(HAS_AUD))))
    return m


def run_stack():
    out = {}
    for col in ("1", "5"):
        for theta in (0.10, 0.45, 0.85):
            rows = {n: pmap(job_stack, [(i, col, theta, f) for i in HOLD]) for n, f in (("app_today", 0), ("full_stack", 1))}
            out[f"seed_{col}|theta={theta}"] = compare(rows, "app_today", [
                "NDCG@10", "P@3", "P@25", "tail_hits@25", "novelty_bits", "dial_mean", "audio_coherence", "audio_smoothness"])
    return out


# ---------------------------------------------------------------- D. time scales + fatigue

def job_decay(j):
    i, half, blend = j
    r = VAL.iloc[i]
    seeds = np.asarray(r.seed_half)
    n = len(seeds)
    w = 2.0 ** (-np.arange(n)[::-1] / half) if half else np.ones(n)
    w /= w.sum()
    if blend:
        w = 0.5 * w + 0.5 / n
    L = rec_new(seeds, 0.10, w=w * min(n, 5))
    return {**metrics(L, seeds, r.target_half), "Next5_Hit@10": float(bool(set(L[:10].tolist()) & set(r.target_half[:5].tolist())))}


def creator_jobs():
    """Real multi-playlist listeners: older val playlists of a creator are the long-term profile."""
    raw = pd.concat([pd.read_parquet(p, columns=["deezer_id", "creator_id", "creation_date"])
                     for p in sorted((ROOT / "data/raw/deezer").glob("train-*.parquet"))]).drop_duplicates("deezer_id")
    raw.index = raw.deezer_id.astype(str)
    v = pd.DataFrame({"c": raw.creator_id.reindex(VAL.playlist_id).to_numpy(),
                      "t": pd.to_datetime(raw.creation_date.reindex(VAL.playlist_id)).to_numpy()})
    return [(c, g[k], g[max(0, k - 8):k]) for c, g in ((c, d.sort_values("t").index.tolist()) for c, d in v.groupby("c"))
            for k in range(1, len(g))]


def job_profile(j):
    (c, i, hist), ns, omega = j
    seq = np.asarray(VAL.full_seq[i])
    seeds = seq[:ns]
    s = relevance(seeds, np.ones(ns) / ns)
    H = np.concatenate([np.asarray(VAL.full_seq[h])[:60] for h in hist])[-200:]
    prof = relevance(H, np.ones(len(H)) / len(H))
    s = (1 - omega) * s / s.max() + omega * prof / prof.max()
    p = pool_of(s, seed_ban(seeds), POOL)
    return {"creator": c, **metrics(mmr(p, dial(s, p, 0.10)), seeds, seq[ns:])}


def job_fatigue(j):
    i, noise, phi, tau = j
    r, rng = VAL.iloc[i], np.random.default_rng(i)
    seeds, t = np.asarray(r.seed_5), set(r.target_5.tolist())
    shown, prev, ov, seen, good, daily = np.zeros(N, np.float32), None, [], set(), set(), []
    for _ in range(7):
        L = set(rec_new(seeds, 0.45, noise=noise, rng=rng, boost=1 - phi * np.minimum(shown, 1)).tolist())
        if prev is not None:
            ov.append(len(L & prev) / 25)
        prev, seen, good = L, seen | L, good | (L & t)
        daily.append(len(L & t) / 25)
        shown *= np.exp(-1 / tau)
        shown[list(L)] += 1
    return {"day_to_day_overlap": np.mean(ov), "unique_tracks_7d": len(seen), "P@25_daily": np.mean(daily),
            "unique_hits_7d": len(good)}


def run_d():
    out = {"recency_decay_seed_half": {}, "long_term_blend": {}, "exposure_fatigue_7_days": {}}
    rows = {n: pmap(job_decay, [(i, h, b) for i in HOLD]) for n, h, b in (
        ("uniform", 0, 0), ("half_life_1", 1, 0), ("half_life_2", 2, 0), ("half_life_4", 4, 0), ("half_life_8", 8, 0),
        ("half_uniform+half_life_4", 4, 1))}
    keep = ["NDCG@10", "P@25", "Next5_Hit@10"]
    out["recency_decay_seed_half"] = compare({k: v[keep] for k, v in rows.items()}, "uniform", keep)
    jobs = creator_jobs()
    out["long_term_blend"]["n"] = {"playlists": len(jobs), "creators": len({j[0] for j in jobs}),
                                   "note": "all val creators with 2+ playlists; macro-averaged by creator; CI over creators"}
    for ns in (1, 3):
        by = {om: pmap(job_profile, [(j, ns, om) for j in jobs], 4).groupby("creator")[["NDCG@10", "P@25"]].mean()
              for om in (0, .1, .2, .35, .5, .75, 1.0)}
        out["long_term_blend"][f"session_of_{ns}"] = compare(
            {f"omega={o}": d.reset_index(drop=True) for o, d in by.items()}, "omega=0", ["NDCG@10"])
    fat = {n: pmap(job_fatigue, [(i, *a) for i in HOLD], 4) for n, a in {
        "noise_only(0.03)": (.03, 0, 3), "noise_only(0.12)": (.12, 0, 3), "fatigue(0.3,tau=3d)": (.03, .3, 3),
        "fatigue(0.5,tau=3d)": (.03, .5, 3), "fatigue(0.8,tau=3d)": (.03, .8, 3)}.items()}
    out["exposure_fatigue_7_days"] = compare(fat, "noise_only(0.03)", ["P@25_daily", "unique_hits_7d", "day_to_day_overlap"])
    return out


# ---------------------------------------------------------------- E. JavaScript port

JS_PORT = r"""
// Uses what app.js already has: gauss, FRESH_NOISE, STATE {N, nGlobal, nbrIdx, nbrW, emb, embNorms, catalog, canon, titleKeys}, spaceOf, embCosine
const UP = { hop2: 1.0, cos: 0.22, pool: 600, lam0: 7, lam0Multi: 5, floor: 0.92, kappa: 0.4, window: 5, like: 0.5, steer: 0.5 };
const dialPos = (i) => Math.min(1, Math.max(0, (STATE.catalog[i][5] / 100 - 11.5) / 4.7));

/** A1. One-hop + max-normalised two-hop row of one anchor, added into S with weight w. */
function addHops(S, a, w) {
  const { nbrIdx, nbrW } = STATE, K = 48, two = new Map();
  let mx = 1e-9;
  for (let j = a * K; j < a * K + K; j++) {
    const b = nbrIdx[j], w1 = nbrW[j] / 255;
    S[b] += w * w1;
    for (let l = b * K; l < b * K + K; l++) {
      const c = nbrIdx[l];
      if (c === a) continue;
      const v = (two.get(c) || 0) + w1 * nbrW[l] / 255;
      two.set(c, v);
      if (v > mx) mx = v;
    }
  }
  for (const [c, v] of two) S[c] += UP.hop2 * w * v / mx;
}

/** S += scale * max(cos(track, dir), clip) for every track in the same embedding space as dir. */
function addDirection(S, dir, scale, space, clip) {
  const { N, nGlobal, emb, embNorms } = STATE, D = 64;
  for (let i = space ? nGlobal : 0, end = space ? N : nGlobal; i < end; i++) {
    let dot = 0;
    for (let d = 0, o = i * D; d < D; d++) dot += emb[o + d] * dir[d];
    S[i] += scale * Math.max(dot / embNorms[i], clip);
  }
}
function meanDir(items, weights, space, unit) {
  const D = 64, v = new Float32Array(D);
  let n = 0;
  items.forEach((i, k) => {
    if (spaceOf(i) !== space) return;
    const w = weights ? weights[k] : 1;
    n++;
    for (let d = 0; d < D; d++) v[d] += w * STATE.emb[i * D + d] / STATE.embNorms[i];
  });
  const s = unit ? Math.max(Math.hypot(...v), 1e-6) : Math.max(n, 1);
  for (let d = 0; d < D; d++) v[d] /= s;
  return n ? v : null;
}

/** B. Relevance of every track: anchors, then this session's completed/liked (good) and skipped (bad) tracks. */
function relevanceV2(anchors, good = [], bad = []) {
  const S = new Float32Array(STATE.N), ids = anchors.map((a) => a.i), ws = anchors.map((a) => a.w);
  for (const a of anchors) addHops(S, a.i, a.w);
  for (const x of good) addHops(S, x, UP.like);
  for (const sp of [0, 1]) {
    const q = meanDir(ids, ws, sp, true);
    if (q) addDirection(S, q, UP.cos, sp, 0);
    const g = meanDir(good, null, sp, false), b = meanDir(bad, null, sp, false);
    if (g || b) {
      const d = new Float32Array(64);
      for (let k = 0; k < 64; k++) d[k] = (g ? g[k] : 0) - (b ? b[k] : 0);
      addDirection(S, d, UP.steer, sp, -Infinity);
    }
  }
  return S;
}

/** A2. Discovery dial: half z-score, half normal score of the rank, minus a rarity shortfall. noise: per-pool jitter. */
function applyDial(S, pool, lambda, noise) {
  const n = pool.length, sc = pool.map((i) => S[i]);
  const mu = sc.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(sc.reduce((a, b) => a + (b - mu) ** 2, 0) / n) || 1;
  const t = sc.map((v, r) => { // pool is sorted by S, so r is the rank
    const x = 1 - (2 * r + 1) / n, ln = Math.log(1 - x * x), u = 2 / (Math.PI * 0.147) + ln / 2;
    return 0.5 * (v - mu) / sd + 0.5 * Math.SQRT2 * Math.sign(x) * Math.sqrt(Math.max(0, Math.sqrt(u * u - ln / 0.147) - u));
  });
  const a = t.map((v, i) => v - lambda * Math.max(0, UP.floor - dialPos(pool[i])) + (noise ? noise[i] : 0));
  const lo = Math.min(...a), hi = Math.max(...a);
  return a.map((v) => (v - lo) / (hi - lo + 1e-8));
}

/**
 * Drop-in for recommendTracks(): same anchors [{i, w, keep}] and options, plus
 * good / bad = tracks completed or liked / skipped in this session, boost = (i) => multiplier (fatigue).
 */
function recommendV2(anchors, opts = {}) {
  const { k = 25, theta = 0.45, capArtist = 2, capAlbum = 1, gap = 4, capSeedArtist = 2, lam = 0.78, freshNoise = FRESH_NOISE,
    rng = Math.random, allow = null, exclude = null, open = 3, smooth = true, good = [], bad = [], boost = null } = opts;
  if (!anchors.length) return [];
  const { N, canon, titleKeys, catalog } = STATE, S = relevanceV2(anchors, good, bad);
  const ban = new Set([...(exclude || []), ...good, ...bad]), titles = new Set(), seedArtists = new Set();
  for (const a of anchors) {
    seedArtists.add(canon[a.i]);
    if (a.keep) S[a.i] += 0.35 + a.w; else { ban.add(a.i); titles.add(titleKeys[a.i]); }
  }
  let pool = [];
  for (let i = 0; i < N; i++) {
    if (boost && S[i] > 0) S[i] *= boost(i);
    if (S[i] > 0 && !ban.has(i) && !titles.has(titleKeys[i]) && (!allow || allow(i))) pool.push(i);
  }
  pool.sort((a, b) => S[b] - S[a]);
  pool.length = Math.min(pool.length, UP.pool);
  if (!pool.length) return [];
  const slope = anchors.length > 1 ? UP.lam0Multi : UP.lam0;
  const noise = freshNoise > 0 ? pool.map(() => freshNoise * gauss(rng)) : null;
  const rel = applyDial(S, pool, slope * theta, noise);
  const first = open ? applyDial(S, pool, slope * 0.1, noise).map((v, i) => (dialPos(pool[i]) >= UP.kappa * theta ? v : -1)) : rel;
  const album = pool.map((i) => `${canon[i]}|${(catalog[i][2] || "").toLowerCase()}`);
  const live = new Uint8Array(pool.length).fill(1), red = new Float32Array(pool.length), out = [], cnt = new Map(), albCnt = new Map();
  while (out.length < k) {
    const r = out.length < open ? first : rel, recent = new Set(out.slice(-gap).map((i) => canon[i]));
    let best = -1, bv = -1e9, any = -1, av = -1e9;
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      const v = lam * r[j] - (1 - lam) * red[j];
      if (v > av) { av = v; any = j; }
      if (v > bv && !recent.has(canon[pool[j]])) { bv = v; best = j; }
    }
    const p = best >= 0 ? best : any;
    if (p < 0) break;
    const x = pool[p], n = (cnt.get(canon[x]) || 0) + 1, m = (albCnt.get(album[p]) || 0) + 1;
    const cap = seedArtists.has(canon[x]) ? Math.min(capArtist, capSeedArtist) : capArtist;
    out.push(x); cnt.set(canon[x], n); albCnt.set(album[p], m);
    for (let j = 0; j < pool.length; j++) {
      if (!live[j]) continue;
      if (j === p || (m >= capAlbum && album[j] === album[p]) || titleKeys[pool[j]] === titleKeys[x] || (n >= cap && canon[pool[j]] === canon[x])) live[j] = 0;
      else red[j] = Math.max(red[j], embCosine(pool[j], x));
    }
  }
  return smooth ? smoothOrder(out, open) : out;
}

/** C. Greedy nearest neighbour inside a sliding window. Keeps the opening picks and the artist gap. */
function smoothOrder(items, keep = 3, win = UP.window) {
  const out = items.slice(0, Math.max(keep, 1)), rest = items.slice(Math.max(keep, 1));
  while (rest.length) {
    const recent = new Set(out.slice(-4).map((i) => STATE.canon[i])), last = out[out.length - 1];
    let best = -1, bv = -2;
    for (const strict of [true, false]) {
      for (let j = 0; j < Math.min(win, rest.length); j++) {
        if (strict && recent.has(STATE.canon[rest[j]])) continue;
        const v = embCosine(last, rest[j]);
        if (v > bv) { bv = v; best = j; }
      }
      if (best >= 0) break;
    }
    out.push(rest.splice(best, 1)[0]);
  }
  return out;
}
"""

JS_HARNESS = r"""
const fs = require("fs"), path = require("path");
const [,, web, jobsFile] = process.argv;
const src = fs.readFileSync(path.join(web, "app.js"), "utf8");
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); if (i < 0 || j < 0) throw new Error("marker missing: " + a); return src.slice(i, j); };
const live = [
  cut("function fold(s)", "/** Loose sound key"), cut("const ARTIST_ALIAS", "/** Small seeded PRNG"),
  cut("function embCosine", "/** Popular tracks that share"), cut("function gauss(rng)", "const nearestArm"),
].join("\n");
const buf = (f) => { const b = fs.readFileSync(path.join(web, "data", f)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const meta = JSON.parse(fs.readFileSync(path.join(web, "data/meta.json"))), catalog = JSON.parse(fs.readFileSync(path.join(web, "data/catalog.json")));
const jobs = JSON.parse(fs.readFileSync(jobsFile)), port = fs.readFileSync(jobsFile + ".port.js", "utf8");
const body = `
const FRESH_NOISE = 0.15, N = meta.n_items, D = 64;
const STATE = { N, nGlobal: meta.n_global, meta, catalog, nbrIdx: new Uint16Array(buf("neighbors_idx.bin")), nbrW: new Uint8Array(buf("neighbors_w.bin")), emb: new Int8Array(buf("emb_int8.bin")) };
const spaceOf = (i) => (i < STATE.nGlobal ? 0 : 1);
${live}
STATE.titleKeys = catalog.map((c) => normStr(c[1])); STATE.logPop = Float32Array.from(catalog, (c) => Math.log1p(c[4]));
const ids = new Map(); STATE.canon = Int32Array.from(catalog, (c) => { const k = artistKey(c[0]); if (!ids.has(k)) ids.set(k, ids.size); return ids.get(k); });
STATE.embNorms = Float32Array.from({ length: N }, (_, i) => { let s = 0; for (let d = 0; d < D; d++) s += STATE.emb[i * D + d] ** 2; return Math.sqrt(Math.max(s, 1e-6)); });
${port}
const A = (s) => s.map((i) => ({ i, w: 1 }));
const old = (j) => recommendTracks(A(j.seeds), { theta: j.theta, freshNoise: 0 });
const neu = (j) => recommendV2(A(j.seeds), { theta: j.theta, freshNoise: 0 });
const live10 = (j) => recommendV2(A(j.seeds), { theta: j.theta, open: 0, good: j.good, bad: j.bad });
const clock = (f) => { for (const j of jobs.slice(0, 40)) f(j); const t = jobs.map((j) => { const a = performance.now(); f(j); return performance.now() - a; }).sort((x, y) => x - y); return { median_ms: +t[t.length >> 1].toFixed(2), p95_ms: +t[Math.floor(t.length * .95)].toFixed(2) }; };
return { old: jobs.map(old), neu: jobs.map(neu), time: { app_today: clock(old), upgraded_radio: clock(neu), requeue_after_10_events: clock(live10) } };`;
const crypto = require("crypto");
const out = new Function("meta", "catalog", "buf", "jobs", body)(meta, catalog, buf, jobs);
out.sha = crypto.createHash("sha256").update(cut("function recommendTracks", "/** Popular tracks that share")).digest("hex").slice(0, 16);
console.log(JSON.stringify(out));
"""


def run_e():
    node = shutil.which("node") or "/opt/homebrew/bin/node"
    if not Path(node).exists():
        return {"skipped": "node not found"}
    rng, jobs = np.random.default_rng(3), []
    for n in range(240):
        sp = (0, NG) if n % 6 else (NG, N)
        ev = rng.integers(*sp, 10).tolist()
        jobs.append({"seeds": rng.integers(*sp, 1 if n % 2 else 5).tolist(), "theta": (0.1, 0.45, 0.85)[n % 3],
                     "good": ev[:5], "bad": ev[5:]})
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "jobs.json"
        f.write_text(json.dumps(jobs))
        (Path(td) / "jobs.json.port.js").write_text(JS_PORT)
        (Path(td) / "h.js").write_text(JS_HARNESS)
        r = subprocess.run([node, str(Path(td) / "h.js"), str(ROOT / "web"), str(f)], capture_output=True, text=True)
    if r.returncode:
        return {"skipped": r.stderr[-600:]}
    js = json.loads(r.stdout)
    py_old = [rec_app(np.array(j["seeds"]), j["theta"]).tolist() for j in jobs]
    py_new = [sequence(rec_new(np.array(j["seeds"]), j["theta"], n_open=3)) for j in jobs]
    # Regional songs seen in the same single playlist have identical rows, so their order is an exact tie.
    def par(a, b):
        out = {}
        for half, keep in (("global", lambda j: j["seeds"][0] < NG), ("hindi_marathi(exact ties)", lambda j: j["seeds"][0] >= NG)):
            q = [(x, y) for x, y, j in zip(a, b, jobs) if keep(j)]
            out[half] = {"identical_lists": round(float(np.mean([x == y for x, y in q])), 4),
                         "track_overlap": round(float(np.mean([len(set(x) & set(y)) / max(len(x), 1) for x, y in q])), 4), "n": len(q)}
        return out
    return {"n_queries": len(jobs), "live_recommendTracks_sha": js["sha"],
            "python_port_vs_live_app_js": par(js["old"], py_old), "js_upgrade_vs_python": par(js["neu"], py_new),
            "latency_node_desktop": js["time"]}


# ---------------------------------------------------------------- main

def main():
    global POOL_PROC
    t0 = time.time()
    rep = {"protocol": {
        "data": "web/data binaries + val_eval.parquet; test_eval.parquet not read",
        "tune_playlists": len(TUNE), "holdout_playlists": len(HOLD),
        "numbers_below": "holdout unless the key says tune; long_term_blend uses all val creators with 2+ playlists",
        "audio_judge": "768-d MAEST, mean-centred cosine; covers "
                       f"{int(HAS_AUD.sum())} tracks, 0 of {N - NG} Hindi/Marathi tracks",
        "params": {"HOP2": HOP2, "COS_W": COS_W, "POOL": POOL, "LAM0": LAM0, "LAM0_MULTI": LAM0_MULTI, "FLOOR": FLOOR,
                   "KAPPA": KAPPA, "WINDOW": WINDOW, "LIKE_G": LIKE_G, "STEER_C": STEER_C}}}
    with get_context("fork").Pool(WORKERS) as POOL_PROC:
        for key, fn in (("E_javascript", run_e), ("cases", run_cases), ("A_diffusion_and_dial", run_a),
                        ("C_opening_and_sequencing", run_c), ("full_stack_vs_app_today", run_stack),
                        ("D_time_scales_and_fatigue", run_d), ("B_session_steering", run_b)):
            t = time.time()
            rep[key] = fn()
            print(f"{key}: {time.time() - t:.0f}s", flush=True)
    rep["runtime_seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
