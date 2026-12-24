"""
Stage 3 of VibeEngine: taste clusters, discovery knob, calibrated / diverse slates, bandit.

Typical flow for one user:

    clusters = decompose_taste_clusters(seeds, item_emb, catalog)          # Daily Mixes
    cands = {c["id"]: apply_discovery_knob(score(c["items"]), counts, theta) for c in clusters}
    slate = calibrate_blended_slate(cands, {c["id"]: c["weight"] for c in clusters}, caps=...)
    radio = mmr_rerank(apply_discovery_knob(score(seeds), counts, theta), item_emb, ...)

Score vectors span the whole catalogue; -inf marks an item that must not be recommended.
Run the self-test with:  python src/slate_and_bandit.py
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

GENERIC_TAGS = {"nan", "all", "best songs", "none"}
TRAIN_PLAYLISTS = Path(__file__).resolve().parent.parent / "data" / "processed" / "train_playlists.parquet"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


# --------------------------------------------------------------- 3.3.1 taste clusters

_TAG_CACHE: dict[int, tuple] = {}


def _tag_index(catalog_df: pd.DataFrame):
    """Per-track genre-tag Counters (key "" = number of playlists seen) and catalogue totals.
    `cultural_text` is 'artist | title | album | <playlist title> <genre> | ...', so the tag of
    each playlist field is its longest suffix that is a known training-playlist genre."""
    hit = _TAG_CACHE.get(id(catalog_df))
    if hit is not None and hit[0] is catalog_df:
        return hit[1:]
    g = pd.read_parquet(TRAIN_PLAYLISTS, columns=["genre"])["genre"].str.lower().value_counts()
    vocab = {t for t, v in g.items() if v >= 10 and t} - GENERIC_TAGS
    longest = max(len(t.split()) for t in vocab)
    tracks, total = [], Counter()
    for text in catalog_df["cultural_text"].fillna(""):
        c = Counter()
        for f in text.lower().split(" | ")[3:]:
            c[""] += 1
            w = f.split()
            for n in range(min(longest, len(w)), 0, -1):
                if (t := " ".join(w[-n:])) in vocab:
                    c[t] += 1
                    break
        tracks.append(c)
        total.update(c)
    _TAG_CACHE[id(catalog_df)] = (catalog_df, tracks, total)
    return tracks, total


def cluster_tags(items: Sequence[int], catalog_df: pd.DataFrame, top: int = 6) -> list[str]:
    """Class-based TF-IDF: tags over-represented in these tracks relative to the catalogue."""
    tracks, total = _tag_index(catalog_df)
    c = Counter()
    for i in items:
        c.update(tracks[i])
    n = max(c.pop("", 1), 1)
    score = {t: (v / n) * np.log((v / n) / (total[t] / total[""])) for t, v in c.items()}
    return [t for t in sorted(score, key=lambda t: (-score[t], t)) if score[t] > 0][:top]


def decompose_taste_clusters(
    seed_indices: Sequence[int],
    item_emb: np.ndarray,
    catalog_df: pd.DataFrame,
    k_range: tuple[int, int] = (2, 6),
    weights: Sequence[float] | None = None,
    n_boot: int = 20,
    min_ari: float = 0.6,
    min_silhouette: float = 0.05,
    min_share: float = 0.05,
    seed: int = 0,
) -> list[dict]:
    """
    Ward clustering of a listener's tracks. Among each K (inclusive `k_range`) whose bootstrap
    ARI is at least `min_ari`, takes the smallest whose silhouette is within 15% of the best,
    because silhouette alone keeps rewarding splits into subgenres. If none qualifies, K=1.
    Use the two-tower embedding: raw CF-SVD vectors split single genres into fragments.
    Clusters below `min_share` of listening weight fold into one entry with kind="explore".

    Resamples are 80% subsamples *without* replacement: duplicated points in a classic
    bootstrap have distance zero and make Ward look more stable than it is.
    """
    items = np.asarray(list(seed_indices), dtype=int)
    if len(items) == 0:
        raise ValueError("need at least one seed track")
    items, first = np.unique(items, return_index=True)
    w = np.ones(len(items)) if weights is None else np.asarray(weights, dtype=float)[first]
    w = w / w.sum()
    X = _unit(np.asarray(item_emb)[items].astype(np.float64))
    n, rng = len(items), np.random.default_rng(seed)
    labels, sil, ari, stable = np.ones(n, dtype=int), None, None, []

    k_hi = min(k_range[1], n // 3)  # an average cluster needs three medoids
    if k_hi >= k_range[0]:
        Z = linkage(X, "ward")
        subs = [np.sort(rng.choice(n, max(int(0.8 * n), 3), replace=False)) for _ in range(n_boot)]
        Zs = [linkage(X[s], "ward") for s in subs]
        for k in range(k_range[0], k_hi + 1):
            lab = fcluster(Z, k, "maxclust")
            if len(np.unique(lab)) < 2:
                continue
            a = float(np.mean([adjusted_rand_score(lab[s], fcluster(zs, k, "maxclust"))
                               for s, zs in zip(subs, Zs)]))
            q = float(silhouette_score(X, lab, metric="cosine"))
            if a >= min_ari and q >= min_silhouette:
                stable.append((q, a, lab))
    if stable:
        cut = 0.85 * max(q for q, _, _ in stable)
        sil, ari, labels = next(x for x in stable if x[0] >= cut)

    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    small = [g for g in groups if w[g].sum() < min_share]
    groups = sorted((g for g in groups if w[g].sum() >= min_share), key=lambda g: -w[g].sum())
    if small:
        groups.append(np.concatenate(small))

    out, used = [], set()
    for j, g in enumerate(groups):
        cen = _unit((X[g] * w[g][:, None]).sum(0))
        med = g[np.argsort(-(X[g] @ cen))[:3]]
        explore = bool(small) and j == len(groups) - 1
        tags = cluster_tags(items[g], catalog_df)
        pick = ([t for t in tags if t not in used] or tags)[:2]
        used.update(pick)
        arts = Counter(catalog_df["artist"].iloc[items[g]]).most_common(3)
        name = " & ".join(t.title() for t in pick) or arts[0][0]
        out.append({
            "id": j, "kind": "explore" if explore else "taste",
            "name": f"Explore: {name}" if explore else f"{name} Mix",
            "items": items[g].tolist(), "weight": float(w[g].sum()),
            "medoids": items[med].tolist(), "centroid": cen.astype(np.float32),
            "tags": tags, "top_artists": [a for a, _ in arts],
            "silhouette": sil, "stability_ari": ari,
        })
    return out


# --------------------------------------------------------------- 3.3.2 discovery knob


def apply_discovery_knob(
    scores: np.ndarray, train_counts: np.ndarray, theta: float = 0.5, pool: int | None = 500,
    gamma_max: float = 0.4,
) -> np.ndarray:
    """
    z(s) - gamma(theta) * z(log p), gamma = gamma_max * theta. The only place popularity is removed.

    z-scores are taken over the best `pool` candidates and everything else becomes -inf.
    This matters: over the full catalogue, sparse scorers (EASE, RP3beta) put the top items
    many standard deviations out, so the penalty could never change their order.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must be in [0, 1]")
    s = np.asarray(scores, dtype=np.float64)
    idx = np.flatnonzero(np.isfinite(s))
    if pool is not None and len(idx) > pool:
        idx = idx[np.argpartition(-s[idx], pool - 1)[:pool]]
    out = np.full(s.shape, -np.inf)
    if len(idx) == 0:
        return out
    c = np.asarray(train_counts, dtype=np.float64)
    logp = np.log((c[idx] + 1.0) / (c.sum() + len(c)))
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    out[idx] = z(s[idx]) - gamma_max * theta * z(logp)
    return out


# --------------------------------------------------------------- 3.3.3 diversity


class SlateCaps:
    """
    Hard slate limits: tracks per artist, tracks per album, and spacing between repeats.
    An album is identified by (artist, album name): 192 catalogue tracks sit on something
    called "Greatest Hits", so the name alone would block unrelated records. When nothing
    satisfies the gap, the gap is relaxed; the caps never are, so a slate can come up short.
    `cap_seed_artist` replaces `cap_artist` for each artist in `seed_artists`.
    """

    def __init__(self, artist_idx, album_names, cap_artist=2, cap_album=1, gap=4,
                 seed_artists: Iterable[int] | None = None, cap_seed_artist=3):
        self.artist = np.asarray(artist_idx)
        self.album = np.asarray(album_names, dtype=object)
        self.cap_artist, self.cap_album, self.gap = cap_artist, cap_album, gap
        self.seed_artists = {int(a) for a in (seed_artists if seed_artists is not None else ())}
        self.cap_seed_artist = cap_seed_artist
        self.reset()

    def reset(self) -> "SlateCaps":
        self.n_art, self.n_alb, self.order = Counter(), Counter(), []
        return self

    def album_key(self, i):
        name = str(self.album[i] or "").strip().lower()
        return (int(self.artist[i]), name) if name else None

    def limit(self, artist: int) -> int:
        return self.cap_seed_artist if artist in self.seed_artists else self.cap_artist

    def ok(self, i: int, gap: bool = True) -> bool:
        a, b = int(self.artist[i]), self.album_key(i)
        return (self.n_art[a] < self.limit(a)
                and (b is None or self.n_alb[b] < self.cap_album)
                and not (gap and self.gap and a in self.order[-self.gap:]))

    def add(self, i: int) -> None:
        a, b = int(self.artist[i]), self.album_key(i)
        self.n_art[a] += 1
        self.order.append(a)
        if b is not None:
            self.n_alb[b] += 1


def _argmax_feasible(value: np.ndarray, items: np.ndarray, live: np.ndarray, caps: SlateCaps | None):
    """Best live position by value that satisfies the caps; None if there is none."""
    order = [j for j in np.argsort(-value, kind="stable") if live[j]]
    if caps is None:
        return order[0] if order else None
    for use_gap in (True, False):
        for j in order:
            if caps.ok(int(items[j]), use_gap):
                return j
    return None


def mmr_rerank(
    scores: np.ndarray, item_emb: np.ndarray, artist_idx: np.ndarray, album_names: Sequence[str],
    k: int = 30, lam: float = 0.75, cap_artist: int = 2, cap_album: int = 1, gap: int = 4,
    seed_artists: Iterable[int] | None = None, cap_seed_artist: int = 3, pool: int = 400,
) -> np.ndarray:
    """
    Maximal marginal relevance with hard caps, over the top `pool` finite scores.
    Mask seeds with -inf before calling. Returns ordered catalogue indices, at most k.
    """
    s = np.asarray(scores, dtype=np.float64)
    idx = np.flatnonzero(np.isfinite(s))
    if len(idx) == 0:
        return np.array([], dtype=int)
    idx = idx[np.argsort(-s[idx], kind="stable")[:pool]]
    rel = (s[idx] - s[idx].min()) / (np.ptp(s[idx]) + 1e-9)
    E = _unit(np.asarray(item_emb)[idx].astype(np.float32))
    caps = SlateCaps(artist_idx, album_names, cap_artist, cap_album, gap, seed_artists, cap_seed_artist)
    red, live, chosen = np.zeros(len(idx)), np.ones(len(idx), bool), []
    while len(chosen) < k:
        j = _argmax_feasible(lam * rel - (1 - lam) * red, idx, live, caps)
        if j is None:
            break
        sim = E @ E[j]
        red = sim if not chosen else np.maximum(red, sim)
        chosen.append(int(idx[j]))
        caps.add(chosen[-1])
        live[j] = False
    return np.array(chosen, dtype=int)


def calibrate_blended_slate(
    cluster_candidates: Mapping, cluster_weights: Mapping, k: int = 30, mu: float = 0.3,
    caps: SlateCaps | None = None, pool: int = 200,
) -> list[dict]:
    """
    Steck (2018) calibration: greedily maximise
        (1 - mu) * mean_k(score) - mu * KL(p || 0.99 q + 0.01 p)
    where p is `cluster_weights` and q the slate's cluster mix.

    `cluster_candidates[c]` is a full score vector or a list of (item, score). Scores are
    min-max scaled inside each cluster, since different profiles give different scales. The
    relevance term is a mean, not the sum in the blueprint: a sum grows with k while KL does
    not, which made calibration vanish at k=30. An item offered by several clusters
    is credited to the one that scores it highest.
    """
    names = [c for c in cluster_candidates if cluster_weights.get(c, 0) > 0]
    if not names:
        return []
    p = np.array([cluster_weights[c] for c in names], dtype=float)
    p /= p.sum()
    best: dict[int, tuple[float, int]] = {}
    for ci, c in enumerate(names):
        cand = cluster_candidates[c]
        if isinstance(cand, np.ndarray) and cand.ndim == 1:
            it = np.flatnonzero(np.isfinite(cand))
            sc = cand[it].astype(float)
        else:
            it = np.array([i for i, _ in cand], dtype=int)
            sc = np.array([v for _, v in cand], dtype=float)
        if len(it) == 0:
            continue
        top = np.argsort(-sc, kind="stable")[:pool]
        it, sc = it[top], sc[top]
        sc = (sc - sc.min()) / (np.ptp(sc) + 1e-9) if len(sc) > 1 else np.ones(1)
        for i, v in zip(it, sc):
            if int(i) not in best or v > best[int(i)][0]:
                best[int(i)] = (float(v), ci)
    if not best:
        return []
    items = np.array(list(best))
    rel = np.array([best[i][0] for i in items])
    cl = np.array([best[i][1] for i in items])
    if caps is not None:
        caps.reset()
    n_c, live, slate = np.zeros(len(names)), np.ones(len(items), bool), []
    while len(slate) < k:
        q = (n_c[None, :] + np.eye(len(names))) / (len(slate) + 1)  # row c = mix after adding c
        kl = (p * np.log(p / (0.99 * q + 0.01 * p))).sum(1)
        j = _argmax_feasible((1 - mu) * rel / k - mu * kl[cl], items, live, caps)
        if j is None:
            break
        live[j] = False
        n_c[cl[j]] += 1
        if caps is not None:
            caps.add(int(items[j]))
        slate.append({"item": int(items[j]), "cluster": names[cl[j]], "score": float(rel[j])})
    return slate


# --------------------------------------------------------------- 3.3.4 contextual bandit

REWARDS = {"like": 1.0, "save": 1.0, "playlist_add": 1.0, "played_80": 0.6, "played_30s": 0.2,
           "skip": -0.5, "dislike": -1.0}  # a session that ends mid-track is censored: do not update


class LinTSBandit:
    """
    Linear Thompson sampling over (cluster, discovery theta) arms with forgetting.

    Propensities are exact, not estimated: `mc` posterior draws give the share of draws each
    arm wins, that share is mixed with an `eps` uniform floor, and the action is then sampled
    *from this distribution*. What is logged is therefore the true behaviour policy.

    Context keys, all optional: hour (0-24), weekend (bool), skip_rate (0-1), cluster_mass
    (sequence of length n_clusters). Hour, weekend and skip rate enter only multiplied by
    theta: as plain main effects they are identical for every arm and cannot change the choice.
    """

    def __init__(self, n_clusters: int, thetas: Sequence[float] = (0.0, 0.5, 1.0), sigma2: float = 0.25,
                 prior: float = 1.0, g: float = 0.995, eps: float = 0.02, mc: int = 1000,
                 log_path: str | Path | None = None, model_version: str = "v1", seed: int | None = None):
        self.n_clusters, self.thetas = n_clusters, tuple(thetas)
        self.arms = [(c, t) for c in range(n_clusters) for t in self.thetas]
        self.sigma2, self.g, self.eps, self.mc = sigma2, g, eps, mc
        self.d = n_clusters + 7
        self.A0 = np.eye(self.d) / prior
        self.A, self.b = self.A0.copy(), np.zeros(self.d)
        self.log_path = Path(log_path) if log_path else None
        self.model_version = model_version
        self.rng = np.random.default_rng(seed)
        self._pending: dict[str, np.ndarray] = {}

    def features(self, context: Mapping, arms: Sequence | None = None) -> np.ndarray:
        arms = self.arms if arms is None else arms
        h = 2 * np.pi * float(context.get("hour", 0.0)) / 24
        mass = context.get("cluster_mass") or [0.0] * self.n_clusters
        F = np.zeros((len(arms), self.d))
        for r, (c, t) in enumerate(arms):
            F[r, c] = 1.0
            F[r, self.n_clusters:] = [mass[c], t, t * t, t * np.sin(h), t * np.cos(h),
                                      t * float(context.get("weekend", 0)), t * float(context.get("skip_rate", 0.0))]
        return F

    def propensities(self, context: Mapping, arms: Sequence | None = None) -> np.ndarray:
        """One Monte-Carlo realisation of the action distribution for this context."""
        F = self.features(context, arms)
        L = np.linalg.cholesky(self.A)
        draws = np.linalg.solve(self.A, self.b)[:, None] + np.linalg.solve(
            L.T, self.rng.standard_normal((self.d, self.mc)))
        wins = np.bincount((F @ draws).argmax(0), minlength=len(F)) / self.mc
        return (1 - self.eps) * wins + self.eps / len(F)

    def choose(self, context: Mapping, eligible: Sequence | None = None, slate: Sequence[int] | None = None) -> dict:
        arms = list(self.arms if eligible is None else eligible)
        p = self.propensities(context, arms)
        a = int(self.rng.choice(len(arms), p=p))
        rec = {"type": "decision", "event_id": uuid.uuid4().hex, "ts": time.time(),
               "model_version": self.model_version, "context": dict(context),
               "arms": [list(x) for x in arms], "propensities": p.tolist(), "arm_idx": a,
               "propensity": float(p[a]), "slate": None if slate is None else [int(i) for i in slate]}
        self._pending[rec["event_id"]] = self.features(context, [arms[a]])[0]
        self._log(rec)
        return rec

    def update(self, decision: Mapping, reward: float, position: int | None = None) -> None:
        """Call once per rewarded track. Works after a restart, from the logged decision."""
        phi = self._pending.get(decision["event_id"])
        if phi is None:
            phi = self.features(decision["context"], [tuple(decision["arms"][decision["arm_idx"]])])[0]
        self.A = self.g * self.A + (1 - self.g) * self.A0 + np.outer(phi, phi) / self.sigma2
        self.b = self.g * self.b + reward * phi / self.sigma2
        self._log({"type": "reward", "event_id": decision["event_id"], "ts": time.time(),
                   "reward": float(reward), "position": position})

    def close(self, decision: Mapping) -> None:
        """Drop a finished decision from memory (updates still work, from the record)."""
        self._pending.pop(decision["event_id"], None)

    def _log(self, rec: dict) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=float) + "\n")

    def save(self, path: str | Path) -> None:
        np.savez(path, A=self.A, b=self.b)

    def load(self, path: str | Path) -> "LinTSBandit":
        with np.load(path) as z:
            if z["b"].shape != self.b.shape:
                raise ValueError("saved bandit has a different number of clusters")
            self.A, self.b = z["A"], z["b"]
        return self


def load_bandit_log(path: str | Path) -> list[dict]:
    """Join decisions with the mean of their rewards. Censored decisions are left out."""
    dec, rew = {}, {}
    with Path(path).open() as f:
        for line in f:
            r = json.loads(line)
            if r["type"] == "decision":
                dec[r["event_id"]] = r
            else:
                rew.setdefault(r["event_id"], []).append(r["reward"])
    return [{**d, "reward": float(np.mean(rew[e]))} for e, d in dec.items() if e in rew]


def snips_evaluate(log_records: Sequence[Mapping], new_policy_fn: Callable) -> dict[str, float]:
    """
    Self-normalised IPS value of `new_policy_fn(context, arms) -> probability per arm`.
    Distrust the estimate when `ess` is small or `max_weight_share` is large. The standard
    error is the delta-method one and treats records as independent.
    """
    if not log_records:
        raise ValueError("no rewarded records to evaluate")
    w, r = np.zeros(len(log_records)), np.zeros(len(log_records))
    for i, rec in enumerate(log_records):
        p = np.asarray(new_policy_fn(rec["context"], [tuple(a) for a in rec["arms"]]), dtype=float)
        if len(p) != len(rec["arms"]) or p.min() < 0 or abs(p.sum() - 1) > 1e-6:
            raise ValueError("new_policy_fn must return a probability for every arm")
        w[i], r[i] = p[rec["arm_idx"]] / rec["propensity"], rec["reward"]
    W = w.sum()
    if W == 0:
        raise ValueError("the new policy never picks a logged action")
    v = float((w * r).sum() / W)
    return {"value": v, "se": float(np.sqrt((w**2 * (r - v) ** 2).sum()) / W),
            "ips": float((w * r).mean()), "ess": float(W**2 / (w**2).sum()),
            "max_weight_share": float(w.max() / W), "logged_mean": float(r.mean()), "n": len(r)}


# --------------------------------------------------------------- self-test


def _check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        raise SystemExit(f"self-test failed: {name}")


def _test_slate(cat, emb, emb_name, counts, album, artist):
    print(f"\n== Taste clusters ({emb_name}) ==")
    rng = np.random.default_rng(0)
    tracks, _ = _tag_index(cat)

    def user(genres, sizes=(40, 25, 15)):  # popular tracks whose playlists are mostly about each genre
        truth = {}
        for g, n in zip(genres, sizes):
            share = np.array([c[g] / max(c[""], 1) for c in tracks])
            pool = [i for i in np.flatnonzero(share >= 0.35)[:400] if i not in truth]
            truth.update({int(i): g for i in rng.choice(pool, min(n, len(pool)), replace=False)})
        return truth

    def agreement(truth, cl):
        pred = {i: c["id"] for c in cl for i in c["items"]}
        return adjusted_rand_score([truth[i] for i in pred], list(pred.values()))

    genres = ["salsa", "black metal", "k-pop"]
    truth = user(genres)
    seeds = np.array(list(truth))
    cl = decompose_taste_clusters(seeds, emb, cat)
    for c in cl:
        print(f"    {c['name']:<34} w={c['weight']:.2f} n={len(c['items'])} | {', '.join(c['top_artists'])}")
    taste = [c for c in cl if c["kind"] == "taste"]
    ari = agreement(truth, cl)
    _check("3-genre user: recovers the genres", ari > 0.8 and len(taste) == 3,
           f"ARI={ari:.3f} K={len(taste)} silhouette={cl[0]['silhouette']:.2f} stability={cl[0]['stability_ari']:.2f}")
    _check("names match the genres", all(any(g == c["tags"][0] for c in taste) for g in genres))
    dense = [g for g in {t for c in tracks for t in c} - {""}
             if sum(c[g] / max(c[""], 1) >= 0.35 for c in tracks if c[g]) >= 40]
    aris = []
    for _ in range(12):  # random triples, so some are near-neighbours that ought to merge
        gs = rng.choice(sorted(dense), 3, replace=False)
        t = user(gs)
        c = decompose_taste_clusters(list(t), emb, cat)
        aris.append(agreement(t, c))
        print(f"    {' / '.join(gs):<42} ARI={aris[-1]:.2f} K={len(c)} -> {', '.join(x['name'] for x in c)}")
    _check("12 random 3-genre users", np.mean(aris) > 0.6, f"mean ARI={np.mean(aris):.3f}")
    noise = _unit(np.random.default_rng(1).standard_normal((200, 64)))
    _check("structureless user stays K=1",
           len(decompose_taste_clusters(range(80), noise, cat)) == 1)
    _check("tiny profile stays K=1", len(decompose_taste_clusters(seeds[:4], emb, cat)) == 1)

    print("\n== Slates ==")
    E = _unit(emb)
    cands = {}
    for c in taste:
        s = (E @ c["centroid"]).astype(float)
        s[seeds] = -np.inf
        cands[c["id"]] = apply_discovery_knob(s, counts, 0.5)
    w = {c["id"]: c["weight"] for c in taste}
    p = np.array(list(w.values())) / sum(w.values())
    mix = lambda sl: np.array([sum(x["cluster"] == c for x in sl) for c in w]) / len(sl)  # noqa: E731
    caps = SlateCaps(artist, album)
    err = {}
    for mu in (0.0, 0.3, 0.9):
        sl = calibrate_blended_slate(cands, w, 30, mu, caps)
        err[mu] = np.abs(mix(sl) - p).sum() / 2
        print(f"    mu={mu}: target {np.round(p, 2)} slate {np.round(mix(sl), 2)} (TV distance {err[mu]:.3f})")
    _check("calibration pulls the slate to the target mix",
           len(sl) == 30 and err[0.0] > err[0.3] >= err[0.9] and err[0.3] < 0.1 and err[0.9] <= 0.04)
    _verify_caps("blended slate", [x["item"] for x in sl], artist, album, set(), 2)

    q = int(seeds[0])
    s = (E @ E[q]).astype(float)
    s[q] = -np.inf
    t0 = time.perf_counter()
    r = mmr_rerank(apply_discovery_knob(s, counts, 0.5), emb, artist, album, seed_artists=[artist[q]])
    ms = 1e3 * (time.perf_counter() - t0)
    _verify_caps(f"MMR radio ({ms:.0f} ms)", r, artist, album, {int(artist[q])}, 3)
    # adversarial: one artist owns every top score, so the gap must relax while the caps hold
    a2 = np.array([0] * 50 + [1] * 50)
    r = mmr_rerank(np.arange(100, 0, -1.0), rng.standard_normal((100, 8)), a2, [f"al{i}" for i in range(100)])
    _check("two-artist pool: gap relaxes, caps hold", len(r) == 4 and Counter(a2[r]) == {0: 2, 1: 2})
    pop = [np.log(counts[np.argsort(-apply_discovery_knob(s, counts, t))[:30]]).mean() for t in (0, 0.5, 1)]
    _check("discovery knob lowers popularity monotonically", pop[0] >= pop[1] >= pop[2] and pop[0] > pop[2],
           "mean log count " + " > ".join(f"{x:.2f}" for x in pop))


def _verify_caps(name, slate, artist, album, seed_artists, cap_seed):
    a = [int(artist[i]) for i in slate]
    ca = Counter(a)
    cb = Counter((int(artist[i]), str(album[i]).lower()) for i in slate if str(album[i]).strip())
    gap = min([j - i for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] == a[j]] or [99])
    ok = (len(slate) == 30 == len(set(map(int, slate))) and max(cb.values()) <= 1 and gap > 4
          and all(n <= (cap_seed if x in seed_artists else 2) for x, n in ca.items()))
    _check(f"{name}: 30 unique, artist<=2, album<=1, gap>=4", ok,
           f"artists={len(ca)} max_artist={max(ca.values())} min_distance={gap}")


def _test_bandit(tmp: Path):
    print("\n== LinTS (simulated listener, 3 clusters x 3 thetas) ==")
    rng = np.random.default_rng(7)

    def ctx():
        return {"hour": float(rng.uniform(0, 24)), "weekend": bool(rng.random() < 2 / 7),
                "skip_rate": float(rng.random()), "cluster_mass": [0.5, 0.3, 0.2]}

    def mean_reward(x, arm, flipped=False):
        c, t = arm
        base = [0.35, 0.10, -0.05][::-1][c] if flipped else [0.35, 0.10, -0.05][c]
        return base + t * (0.35 - 0.9 * x["skip_rate"]) + 0.15 * t * np.cos(2 * np.pi * x["hour"] / 24)

    def run(b, n, flip_at=None, log=True):
        reg, uni = [], []
        for i in range(n):
            x, fl = ctx(), flip_at is not None and i >= flip_at
            d = b.choose(x)
            m = np.array([mean_reward(x, a, fl) for a in b.arms])
            b.update(d, float(m[d["arm_idx"]] + rng.normal(0, 0.4)))
            b.close(d)
            reg.append(m.max() - m[d["arm_idx"]])
            uni.append(m.max() - m.mean())
        return np.array(reg), np.mean(uni)

    log = tmp / "bandit.jsonl"
    b = LinTSBandit(3, seed=0, log_path=log)
    reg, uni = run(b, 3000)
    early, late = reg[:100].mean(), reg[-1000:].mean()
    _check("converges", late < 0.25 * uni and late < early,
           f"regret/step first 100={early:.3f}, last 1000={late:.3f}, uniform policy={uni:.3f}")

    post = {}
    for g in (0.995, 1.0):
        r, _ = run(LinTSBandit(3, seed=1, g=g), 4000, flip_at=2000)
        post[g] = r[2300:3000].mean()
    _check("forgetting recovers after taste drift", post[0.995] < post[1.0],
           f"regret after drift: g=0.995 {post[0.995]:.3f}, g=1 {post[1.0]:.3f}")

    print("\n== SNIPS from the JSONL log ==")
    recs = load_bandit_log(log)
    _check("log round-trips", len(recs) == 3000 and all(
        abs(r["propensities"][r["arm_idx"]] - r["propensity"]) < 1e-12 for r in recs))
    k = np.zeros(9)
    for r in recs:
        k += (np.arange(9) == r["arm_idx"]) - np.array(r["propensities"])
    se = np.sqrt(sum(np.array(r["propensities"]) * (1 - np.array(r["propensities"])) for r in recs))
    _check("logged propensities are calibrated", np.abs(k / se).max() < 4, f"max |z|={np.abs(k / se).max():.2f}")

    policies = {
        "uniform": lambda x, arms: np.full(len(arms), 1 / len(arms)),
        "always cluster 0, theta 0": lambda x, arms: np.array([float(a == (0, 0.0)) for a in arms]),
        "cluster 0, theta by skips": lambda x, arms: np.array(
            [float(a == (0, 1.0 if x["skip_rate"] < 0.35 else 0.0)) for a in arms]),
    }
    for name, pi in policies.items():
        true = np.mean([np.dot(pi(r["context"], [tuple(a) for a in r["arms"]]),
                               [mean_reward(r["context"], tuple(a)) for a in r["arms"]]) for r in recs])
        e = snips_evaluate(recs, pi)
        _check(f"SNIPS recovers '{name}'", abs(e["value"] - true) < 3 * e["se"],
               f"true={true:+.3f} est={e['value']:+.3f}±{e['se']:.3f} ess={e['ess']:.0f} (log mean {e['logged_mean']:+.3f})")

    b.save(tmp / "b.npz")
    b2 = LinTSBandit(3).load(tmp / "b.npz")
    _check("state survives a restart", np.allclose(b.A, b2.A) and np.allclose(b.b, b2.b))


if __name__ == "__main__":
    import tempfile

    root = Path(__file__).resolve().parent.parent
    cat = pd.read_parquet(root / "data/processed/catalog.parquet")
    counts, album = cat["train_count"].to_numpy(float), cat["album"].to_numpy(object)
    artist = cat["artist_idx"].to_numpy()
    path = root / "artifacts/claude/twotower_item_emb.npy"
    _test_slate(cat, np.load(path), path.name, counts, album, artist)
    with tempfile.TemporaryDirectory() as t:
        _test_bandit(Path(t))
    print("\nAll self-tests passed.")
