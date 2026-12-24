"""
Neural channel models (family 1C) for VibeEngine, trained on Apple MPS.

  1C-1  SASRec      causal transformer over ordered playlists, sampled softmax + logQ
  1C-2  Mult-VAE    30000-600-200-600-30000, multinomial likelihood (Liang et al. 2018)
  1C-3  Two-Tower   item tower (ID + artist + cultural SVD), attention-pooled playlist tower

Inference (CPU by default, no training code touched):

    from models_claude import load_sasrec_scorer, load_multvae_scorer, load_twotower_scorer
    score = load_sasrec_scorer()
    score([734, 1979, 2909])          # -> np.ndarray, shape (30000,), float32
    score.batch([[734], [95, 429]])   # -> np.ndarray, shape (2, 30000)

Seeds are NOT masked in the returned scores; `metrics.score_matrix_to_topk` does that.

Training (validation split only; this module never opens test_eval.parquet):

    python src/models_claude.py ablate sasrec|multvae|twotower [name ...]
    python src/models_claude.py finalize <sasrec run> <multvae run> <twotower run>
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from metrics import EvalContext, evaluate_predictions, score_matrix_to_topk

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "claude"
RUN_DIR = ART_DIR / "runs"
NEON_DIR = ROOT / "artifacts" / "neon"
RES_DIR = ROOT / "results"

N_ITEMS = 30_000
MPS_CAP_GB = 6.0
TASKS = {"seed_1": "target_1", "seed_5": "target_5", "seed_half": "target_half"}


def get_device() -> torch.device:
    if not torch.backends.mps.is_available():
        return torch.device("cpu")
    limit = torch.mps.recommended_max_memory()
    torch.mps.set_per_process_memory_fraction(min(1.0, MPS_CAP_GB * 2**30 / limit))
    return torch.device("mps")


# --------------------------------------------------------------------------- data


class PlaylistData:
    """Training playlists as one flat array plus offsets, with vectorised cropping."""

    def __init__(self):
        seqs = pd.read_parquet(DATA_DIR / "train_playlists.parquet")["track_indices"]
        self.len = seqs.str.len().to_numpy()
        self.off = np.concatenate([[0], np.cumsum(self.len)[:-1]])
        self.flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
        self.n = len(self.len)
        self.counts = np.bincount(self.flat, minlength=N_ITEMS).astype(np.float64)

    def epoch_rows(self, rng, T: int, max_crops: int = 4) -> np.ndarray:
        """Every playlist once, long ones up to `max_crops` times."""
        reps = np.clip(np.ceil(self.len / T), 1, max_crops).astype(int)
        return rng.permutation(np.repeat(np.arange(self.n), reps))

    def crop(self, rows, rng, T: int):
        """Random contiguous windows. Returns ids (right-padded with 0), window lengths,
        and absolute start offsets into `flat`."""
        L = self.len[rows]
        start = (rng.random(len(rows)) * (np.maximum(L - T, 0) + 1)).astype(np.int64)
        wl = np.minimum(L - start, T)
        pos = np.arange(T)[None, :]
        idx = self.off[rows][:, None] + start[:, None] + np.minimum(pos, wl[:, None] - 1)
        ids = np.where(pos < wl[:, None], self.flat[idx], 0)
        return ids, wl, self.off[rows] + start

    def seeds_and_targets(self, rows, rng, max_seeds: int, n_targets: int):
        """Contiguous seed window with log-uniform size, and targets drawn uniformly from
        the rest of the playlist (every playlist therefore has equal weight)."""
        L = self.len[rows]
        k = np.exp(rng.random(len(rows)) * np.log(max_seeds + 1)).astype(np.int64)
        k = np.clip(k, 1, np.minimum(max_seeds, L - 1))
        start = (rng.random(len(rows)) * (L - k + 1)).astype(np.int64)
        pos = np.arange(max_seeds)[None, :]
        idx = self.off[rows][:, None] + start[:, None] + np.minimum(pos, k[:, None] - 1)
        mask = pos < k[:, None]
        ids = np.where(mask, self.flat[idx], 0)
        # index into playlist-minus-seeds, then hop over the seed window
        t = (rng.random((len(rows), n_targets)) * (L - k)[:, None]).astype(np.int64)
        t = np.where(t >= start[:, None], t + k[:, None], t)
        return ids, mask, self.flat[self.off[rows][:, None] + t]


def pad(seqs, max_len: int):
    """Keep the most recent `max_len` seeds, left-aligned."""
    seqs = [list(s)[-max_len:] for s in seqs]
    if not all(seqs):
        raise ValueError("every seed list needs at least one track")
    T = max(len(s) for s in seqs)
    ids = np.zeros((len(seqs), T), dtype=np.int64)
    mask = np.zeros((len(seqs), T), dtype=bool)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = True
    return torch.from_numpy(ids), torch.from_numpy(mask)


# --------------------------------------------------------------------------- models


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.do = nn.Dropout(drop)

    def forward(self, x, attn_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(D // self.heads)
        a = a.masked_fill(~attn_mask, -1e9).softmax(-1)
        a = F.dropout(a, self.drop, self.training)
        x = x + self.do(self.proj((a @ v).transpose(1, 2).reshape(B, T, D)))
        return x + self.do(self.ff(self.n2(x)))


class SASRec(nn.Module):
    """causal=True: next-item transformer. causal=False: order-free set transformer."""

    def __init__(self, d=256, layers=2, heads=4, max_len=50, drop=0.2, causal=True,
                 cosine=True, tau=0.07, pool="last", **_):
        super().__init__()
        self.max_len, self.causal, self.cosine, self.tau, self.pool = max_len, causal, cosine, tau, pool
        self.emb = nn.Embedding(N_ITEMS, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Embedding(max_len, d) if causal else None
        if causal:
            nn.init.normal_(self.pos.weight, std=0.02)
        self.do = nn.Dropout(drop)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.out = nn.LayerNorm(d)

    def hidden(self, ids, mask):
        T = ids.shape[1]
        x = self.emb(ids)
        if self.causal:
            x = x + self.pos.weight[:T]
            am = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()[None, None]
        else:
            am = mask[:, None, None, :]
        x = self.do(x)
        for b in self.blocks:
            x = b(x, am)
        return self.out(x)

    def norm(self, x):
        return F.normalize(x, dim=-1) if self.cosine else x

    def item_matrix(self):
        return self.norm(self.emb.weight)

    def query(self, ids, mask, pool=None):
        h = self.norm(self.hidden(ids, mask))
        last = h[torch.arange(len(ids), device=ids.device), mask.sum(1) - 1]
        m = mask[..., None].float()
        mean = (h * m).sum(1) / m.sum(1)
        q = {"last": last, "mean": mean, "last+mean": last + mean}[pool or self.pool]
        return self.norm(q)

    def score(self, ids, mask, pool=None):
        return self.query(ids, mask, pool) @ self.item_matrix().T / (self.tau if self.cosine else 1.0)


class MultVAE(nn.Module):
    def __init__(self, hidden=600, latent=200, drop=0.5, **_):
        super().__init__()
        self.drop = drop
        self.enc1, self.enc2 = nn.Linear(N_ITEMS, hidden), nn.Linear(hidden, 2 * latent)
        self.dec1, self.dec2 = nn.Linear(latent, hidden), nn.Linear(hidden, N_ITEMS)
        for m in (self.enc1, self.enc2, self.dec1, self.dec2):
            nn.init.xavier_normal_(m.weight)
            nn.init.normal_(m.bias, std=0.001)

    def forward(self, x):
        h = F.dropout(F.normalize(x, dim=-1), self.drop, self.training)
        mu, logvar = self.enc2(torch.tanh(self.enc1(h))).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)
        return self.dec2(torch.tanh(self.dec1(z))), kl

    def score(self, ids, mask):
        x = torch.zeros(len(ids), N_ITEMS, device=ids.device)
        r, c = mask.nonzero(as_tuple=True)
        x[r, ids[r, c]] = 1.0
        return self(x)[0]


class TwoTower(nn.Module):
    def __init__(self, n_artists, d_id=128, d_art=64, d_txt=128, d=128, drop=0.1, id_drop=0.2,
                 tau=0.07, use_text=True, use_artist=True, **_):
        super().__init__()
        self.tau, self.id_drop, self.use_text, self.use_artist = tau, id_drop, use_text, use_artist
        self.id = nn.Embedding(N_ITEMS, d_id)
        self.art = nn.Embedding(n_artists, d_art)
        self.txt = nn.Linear(256, d_txt)
        nn.init.normal_(self.id.weight, std=0.05)
        nn.init.normal_(self.art.weight, std=0.05)
        d_in = d_id + d_art + d_txt
        self.item = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 384), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(384, d))
        self.skip = nn.Linear(d_in, d, bias=False)
        self.att = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.user = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, d))
        nn.init.zeros_(self.user[-1].weight)
        nn.init.zeros_(self.user[-1].bias)
        self.register_buffer("artist_idx", torch.zeros(N_ITEMS, dtype=torch.long))
        self.register_buffer("text", torch.zeros(N_ITEMS, 256))

    def item_matrix(self):
        e = self.id.weight
        if self.training and self.id_drop:
            e = e * (torch.rand(len(e), 1, device=e.device) >= self.id_drop).float()
        a, t = self.art(self.artist_idx), self.txt(self.text)
        x = torch.cat([e, a * float(self.use_artist), t * float(self.use_text)], -1)
        return F.normalize(self.item(x) + self.skip(x), dim=-1)

    def query(self, ids, mask, items):
        h = items[ids]
        w = self.att(h).squeeze(-1).masked_fill(~mask, -1e9).softmax(-1)
        p = (w[..., None] * h).sum(1)
        return F.normalize(p + self.user(p), dim=-1)

    def score(self, ids, mask, items=None):
        items = self.item_matrix() if items is None else items
        return self.query(ids, mask, items) @ items.T / self.tau


# --------------------------------------------------------------------------- validation


class FastVal:
    """Batched per-playlist NDCG@10 on val, numerically identical to metrics.evaluate_predictions."""

    def __init__(self, device):
        self.device = device
        self.df = pd.read_parquet(DATA_DIR / "val_eval.parquet")
        self.disc = 1 / torch.log2(torch.arange(2, 12, dtype=torch.float32, device=device))
        self.tasks = {}
        for s, t in TASKS.items():
            ids, mask = pad(self.df[s], 50)
            tgt = np.zeros((len(self.df), N_ITEMS), dtype=bool)
            for i, x in enumerate(self.df[t]):
                tgt[i, np.asarray(x)] = True
            n = torch.from_numpy(np.minimum(tgt.sum(1), 10))
            idcg = torch.cumsum(self.disc.cpu(), 0)[n - 1]
            self.tasks[s] = (ids.to(device), mask.to(device), torch.from_numpy(tgt), idcg)

    @torch.no_grad()
    def ndcg(self, score_fn) -> dict[str, np.ndarray]:
        out = {}
        for name, (ids, mask, tgt, idcg) in self.tasks.items():
            s = score_fn(ids, mask).float()
            r, c = mask.nonzero(as_tuple=True)
            s[r, ids[r, c]] = -1e9
            hits = tgt.gather(1, s.topk(10, dim=1).indices.cpu()).float()
            out[name] = ((hits * self.disc.cpu()).sum(1) / idcg).numpy()
        return out


def headline(nd: dict[str, np.ndarray]) -> float:
    """Model selection criterion: mean val NDCG@10 over the three seed tasks."""
    return float(np.mean([v.mean() for v in nd.values()]))


# --------------------------------------------------------------------------- training


def _lr(step, total, warm):
    if step < warm:
        return (step + 1) / warm
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def fit(model, name, cfg, steps_per_epoch, epoch_batches, loss_fn, val, pools=(None,)):
    """Shared loop: AdamW, warm-up + cosine, clipping, best-on-val checkpointing."""
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    total = cfg["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr(s, total, min(300, total // 10)))
    best, best_state, hist, step, t0, peak = -1.0, None, [], 0, time.time(), 0.0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for batch in epoch_batches():
            loss = loss_fn(model, batch, step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.detach())
        if dev.type == "mps":
            peak = max(peak, torch.mps.driver_allocated_memory() / 2**30)
        avg = torch.stack(losses).mean().item()
        if not math.isfinite(avg):
            raise RuntimeError(f"{name}: loss diverged at epoch {ep}")
        if ep % cfg["eval_every"] == 0 or ep == cfg["epochs"]:
            model.eval()
            for pool in pools:
                fn = model.score if pool is None else (lambda i, m, p=pool: model.score(i, m, p))
                nd = val.ndcg(fn)
                h = headline(nd)
                hist.append({"epoch": ep, "pool": pool, "loss": round(avg, 4), "mean": round(h, 5),
                             **{k: round(float(v.mean()), 5) for k, v in nd.items()},
                             # halves of val: select the epoch on A, read B for an honest estimate
                             "A": round(headline({k: v[::2] for k, v in nd.items()}), 5),
                             "B": round(headline({k: v[1::2] for k, v in nd.items()}), 5)})
                if h > best:
                    best, best_row = h, hist[-1]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    secs = time.time() - t0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": {**cfg, **({"pool": best_row["pool"]} if best_row["pool"] else {})},
                "state": best_state, "val": best_row}, RUN_DIR / f"{name}.pt")
    rec = {"name": name, "cfg": cfg, "best": best_row, "secs": round(secs), "steps": step,
           "peak_mps_gb": round(peak, 2), "history": hist}
    (RUN_DIR / f"{name}.json").write_text(json.dumps(rec, indent=1))
    b = best_row
    print(f"{name:24s} ep{b['epoch']:>3} pool={str(b['pool']):9s} S1={b['seed_1']:.4f} S5={b['seed_5']:.4f} "
          f"SH={b['seed_half']:.4f} mean={b['mean']:.4f} | {secs:.0f}s {step} steps, {peak:.1f} GB", flush=True)
    # best epoch per pool, so pooling is compared on the same weights family
    if len(pools) > 1:
        for p in pools:
            r = max((x for x in hist if x["pool"] == p), key=lambda x: x["mean"])
            print(f"    pool={p:9s} ep{r['epoch']:>3} S1={r['seed_1']:.4f} S5={r['seed_5']:.4f} SH={r['seed_half']:.4f}", flush=True)
    return rec


SASREC_BASE = dict(d=256, layers=2, heads=4, max_len=50, drop=0.2, causal=True, cosine=True, tau=0.07,
                   c=1.0, n_neg=2048, target="next", future=20, shuffle=0.0, init="random",
                   batch=256, lr=1e-3, wd=0.01, epochs=60, eval_every=5, seed=0)


def train_sasrec(name, cfg, data, val, device):
    cfg = {**SASREC_BASE, **cfg}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = SASRec(**cfg)
    if cfg["init"] == "svd":  # train-only BM25-SVD item factors
        v = torch.from_numpy(np.load(NEON_DIR / "cf_svd_256.npy")).float()
        model.emb.weight.data.copy_(F.normalize(v, dim=-1) * 0.32)
    model.to(device)
    uni = data.counts / data.counts.sum()
    logq = torch.tensor(np.log(0.5 * uni + 0.5 / N_ITEMS), dtype=torch.float32, device=device)
    cdf = np.cumsum(uni)
    T, K = cfg["max_len"], cfg["n_neg"]
    n_rows = len(data.epoch_rows(np.random.default_rng(0), T))

    def negatives():
        a = np.minimum(np.searchsorted(cdf, rng.random(K // 2)), N_ITEMS - 1)
        return np.concatenate([a, rng.integers(0, N_ITEMS, K - K // 2)])

    def causal_batches():
        rows = data.epoch_rows(rng, T)
        for s in range(0, len(rows) - cfg["batch"] + 1, cfg["batch"]):
            r = rows[s : s + cfg["batch"]]
            ids, wl, st = data.crop(r, rng, T + 1)
            if cfg["shuffle"]:
                # `shuffle` = share of windows whose order is destroyed; padding stays at the end
                rnd = np.where(rng.random((len(ids), 1)) < cfg["shuffle"], rng.random(ids.shape),
                               np.arange(T + 1)[None] / (T + 1))
                key = np.where(np.arange(T + 1)[None] < wl[:, None], rnd, 2.0)
                ids = np.take_along_axis(ids, key.argsort(1), 1)
            p = np.arange(T)[None]
            m = p < (wl - 1)[:, None]
            if cfg["target"] == "next":
                hop = np.ones_like(ids[:, 1:])
            else:  # dense all-action: any of the next `future` tracks inside the window
                room = np.minimum(np.maximum(wl[:, None] - 1 - p, 1), cfg["future"])
                hop = 1 + (rng.random(room.shape) * room).astype(np.int64)
            tgt = np.take_along_axis(ids, np.minimum(p + hop, T), 1)
            yield tuple(torch.from_numpy(a).to(device) for a in (ids[:, :-1], m, tgt, negatives()))

    def set_batches():
        rows = data.epoch_rows(rng, T)
        for s in range(0, len(rows) - cfg["batch"] + 1, cfg["batch"]):
            ids, m, tgt = data.seeds_and_targets(rows[s : s + cfg["batch"]], rng, 20, 16)
            yield tuple(torch.from_numpy(a).to(device) for a in (ids, m, tgt, negatives()))

    def loss_fn(model, batch, step):
        ids, m, tgt, neg = batch
        if cfg["causal"]:
            z, y = model.hidden(ids, m)[m], tgt[m]
        else:
            q = model.query(ids, m, "mean")
            z, y = q.repeat_interleave(tgt.shape[1], 0), tgt.reshape(-1)
        z = model.norm(z)
        ep, en = model.norm(model.emb(y)), model.norm(model.emb(neg))
        tau = cfg["tau"] if cfg["cosine"] else 1.0
        lp = (z * ep).sum(-1, keepdim=True) / tau - cfg["c"] * logq[y][:, None]
        ln = (z @ en.T) / tau - cfg["c"] * logq[neg][None]
        ln = ln.masked_fill(y[:, None] == neg[None], -1e9)
        return -F.log_softmax(torch.cat([lp, ln], 1), 1)[:, 0].mean()

    pools = ("last", "mean", "last+mean") if cfg["causal"] else ("mean",)
    return fit(model, name, cfg, n_rows // cfg["batch"], causal_batches if cfg["causal"] else set_batches,
               loss_fn, val, pools)


VAE_BASE = dict(hidden=600, latent=200, drop=0.5, beta=0.2, anneal=0.5, seed_input=0.0, row_pow=0.0,
                batch=256, lr=1e-3, wd=0.01, epochs=60, eval_every=3, seed=0)


def train_multvae(name, cfg, data, val, device):
    cfg = {**VAE_BASE, **cfg}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = MultVAE(**cfg).to(device)
    X = torch.from_numpy(sparse.load_npz(DATA_DIR / "X_train.npz").astype(np.uint8).toarray()).to(device)
    spe = data.n // cfg["batch"]
    ramp = max(1, cfg["anneal"] * spe * cfg["epochs"])

    def batches():
        p = rng.permutation(data.n)
        for s in range(0, spe * cfg["batch"], cfg["batch"]):
            yield torch.from_numpy(p[s : s + cfg["batch"]]).to(device)

    def loss_fn(model, idx, step):
        x = X[idx].float()
        inp = x
        if cfg["seed_input"]:  # some rows see only 1..20 tracks, as at serving time
            v, top = (torch.rand_like(x) * x).topk(20, dim=1)
            k = torch.exp(torch.rand(len(x), 1, device=device) * math.log(21)).floor()
            keep = (torch.arange(20, device=device)[None] < k) & (v > 0)
            few = torch.zeros_like(x).scatter_(1, top, keep.float())
            inp = torch.where(torch.rand(len(x), 1, device=device) < cfg["seed_input"], few, x)
        logits, kl = model(inp)
        nll = -(F.log_softmax(logits, -1) * x).sum(-1)
        w = x.sum(-1).pow(-cfg["row_pow"])
        return ((nll + min(cfg["beta"], cfg["beta"] * step / ramp) * kl) * w).sum() / w.sum()

    return fit(model, name, cfg, spe, batches, loss_fn, val)


TT_BASE = dict(d_id=128, d_art=64, d_txt=128, d=128, drop=0.1, id_drop=0.2, tau=0.07, use_text=True,
               use_artist=True, max_seeds=20, n_targets=16, batch=512, lr=1e-3, wd=0.01,
               epochs=80, eval_every=5, seed=0)


def build_twotower(cfg, catalog=None):
    n_art = cfg.get("n_artists") or int(catalog["artist_idx"].max()) + 1
    m = TwoTower(n_art, **{k: v for k, v in cfg.items() if k != "n_artists"})
    if catalog is not None:
        m.artist_idx.copy_(torch.from_numpy(catalog["artist_idx"].to_numpy(np.int64).copy()))
        m.text.copy_(torch.from_numpy(np.load(NEON_DIR / "cultural_svd_256.npy")) * 16.0)  # unit variance
    return m


def train_twotower(name, cfg, data, val, device):
    cat = pd.read_parquet(DATA_DIR / "catalog.parquet", columns=["artist_idx"])
    cfg = {**TT_BASE, **cfg, "n_artists": int(cat["artist_idx"].max()) + 1}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = build_twotower(cfg, cat).to(device)
    n_rows = len(data.epoch_rows(np.random.default_rng(0), 50))

    def batches():
        rows = data.epoch_rows(rng, 50)
        for s in range(0, len(rows) - cfg["batch"] + 1, cfg["batch"]):
            r = rows[s : s + cfg["batch"]]
            yield tuple(torch.from_numpy(a).to(device)
                        for a in data.seeds_and_targets(r, rng, cfg["max_seeds"], cfg["n_targets"]))

    def loss_fn(model, batch, step):
        # InfoNCE against the entire 30K catalogue: exact, so no logQ correction is needed
        ids, m, tgt = batch
        return -F.log_softmax(model.score(ids, m), -1).gather(1, tgt).mean()

    return fit(model, name, cfg, n_rows // cfg["batch"], batches, loss_fn, val)


# --------------------------------------------------------------------------- inference


class Scorer:
    """scorer(seed_indices) -> (30000,) float32; scorer.batch(list_of_seeds) -> (B, 30000)."""

    def __init__(self, model, fn, max_len, meta):
        self.model, self._fn, self.max_len, self.meta = model, fn, max_len, meta

    @torch.inference_mode()
    def batch(self, seed_lists) -> np.ndarray:
        ids, mask = pad(seed_lists, self.max_len)
        dev = next(self.model.parameters()).device
        return self._fn(ids.to(dev), mask.to(dev)).float().cpu().numpy()

    def __call__(self, seed_indices) -> np.ndarray:
        return self.batch([seed_indices])[0]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_sasrec_scorer(path=ART_DIR / "sasrec.pt", device="cpu", pool=None) -> Scorer:
    ck = _load(path)
    m = SASRec(**ck["cfg"])
    m.load_state_dict(ck["state"])
    m.eval().to(device)
    with torch.no_grad():
        E = m.item_matrix().T.contiguous() / (m.tau if m.cosine else 1.0)
    return Scorer(m, lambda i, k: m.query(i, k, pool) @ E, m.max_len, ck)


def load_multvae_scorer(path=ART_DIR / "multvae.pt", device="cpu") -> Scorer:
    ck = _load(path)
    m = MultVAE(**ck["cfg"])
    m.load_state_dict(ck["state"])
    m.eval().to(device)
    return Scorer(m, m.score, 10_000, ck)  # bag-of-items input, no length limit


def load_twotower_scorer(path=ART_DIR / "twotower.pt", device="cpu") -> Scorer:
    ck = _load(path)
    m = build_twotower(ck["cfg"])
    m.load_state_dict(ck["state"])
    m.eval().to(device)
    with torch.no_grad():
        E = m.item_matrix()
    return Scorer(m, lambda i, k: m.score(i, k, E), 500, ck)


# --------------------------------------------------------------------------- experiments

ABLATIONS = {
    "sasrec": (train_sasrec, {
        "sas_c1_cos_next": {},
        "sas_c05_cos_next": {"c": 0.5},
        "sas_c1_dot_next": {"cosine": False},
        "sas_c1_cos_future": {"target": "future"},
        "sas_c1_cos_shuffled": {"shuffle": 1.0},
        "sas_set_bidir": {"causal": False},
        # round 2, from the round-1 winner (order destroyed in training)
        "sas_shuf_half": {"shuffle": 0.5},
        "sas_shuf_svdinit": {"shuffle": 1.0, "init": "svd"},
        "sas_shuf_tau10": {"shuffle": 1.0, "tau": 0.10},
        "sas_half_svd_tau10": {"shuffle": 0.5, "init": "svd", "tau": 0.10, "epochs": 80},
    }),
    "multvae": (train_multvae, {
        "vae_base": {},
        "vae_seedinput": {"seed_input": 0.5},
        "vae_seedinput_row": {"seed_input": 0.5, "row_pow": 0.5},
        "vae_seedinput1_row1": {"seed_input": 1.0, "row_pow": 1.0},
        "vae_seedinput_row1": {"seed_input": 0.5, "row_pow": 1.0},
        "vae_seedinput1_row1_e120": {"seed_input": 1.0, "row_pow": 1.0, "epochs": 120},
    }),
    "twotower": (train_twotower, {
        "tt_base": {},
        "tt_no_text": {"use_text": False},
        "tt_id_only": {"use_text": False, "use_artist": False},
        "tt_tau05": {"tau": 0.05},
        "tt_tau10": {"tau": 0.10},
        "tt_drop3_id5": {"drop": 0.3, "id_drop": 0.5},
        "tt_tau10_drop3_id5": {"tau": 0.10, "drop": 0.3, "id_drop": 0.5},
    }),
}


def run_ablations(family, names):
    device = get_device()
    data, val = PlaylistData(), FastVal(device)
    fn, table = ABLATIONS[family]
    for n in names or table:
        base, _, sd = n.partition("@")  # "name@3" repeats a config with random seed 3
        fn(n, {**table[base], **({"seed": int(sd)} if sd else {})}, data, val, device)
        if device.type == "mps":
            torch.mps.empty_cache()


def finalize(sasrec: str, multvae: str, twotower: str):
    """Promote the chosen runs and write results/claude_val_metrics.json (validation only)."""
    import shutil

    for run, out in ((sasrec, "sasrec"), (multvae, "multvae"), (twotower, "twotower")):
        shutil.copy(RUN_DIR / f"{run}.pt", ART_DIR / f"{out}.pt")
    models = {"SASRec": load_sasrec_scorer(), "Mult-VAE": load_multvae_scorer(), "Two-Tower": load_twotower_scorer()}
    with torch.no_grad():
        np.save(ART_DIR / "twotower_item_emb.npy", models["Two-Tower"].model.item_matrix().numpy())

    ctx = EvalContext(DATA_DIR)
    val = ctx.load_eval_df("val")
    neon = {n: sparse.load_npz(NEON_DIR / f).tocsr() for n, f in
            (("EASE^R", "ease_best.npz"), ("RP3beta", "rp3beta_best.npz"), ("ItemKNN-BM25", "itemknn_bm25.npz"))}

    def sparse_scores(W, seeds):  # same rule as models_neon.make_sparse_recommender: sum of seed rows
        return np.asarray(W[seeds].sum(0)).ravel()

    # H3 needs a model that was trained on real order; the shipped one may not be
    ordered = load_sasrec_scorer(RUN_DIR / "sas_c1_cos_next.pt")
    full = {**models, "SASRec-ordered": ordered, **{n: (lambda q, W=W: sparse_scores(W, q)) for n, W in neon.items()}}
    lists, metrics = {}, {}
    for name, fn in full.items():
        metrics[name] = {}
        for s, t in TASKS.items():
            cache = {}

            def rec(q, k):
                r = score_matrix_to_topk(fn(q), q, max(k, 200))
                cache[len(cache)] = r
                return r[:k]

            metrics[name][f"val_{s}"] = evaluate_predictions(ctx, val, s, t, rec)
            lists[name, s] = [cache[i] for i in range(len(val))]
        m = metrics[name]
        print(f"{name:14s} " + " | ".join(
            f"{s[5:]:>4}: N10={m['val_'+s]['NDCG@10']:.4f} R50={m['val_'+s]['Recall@50']:.4f} "
            f"nx5={m['val_'+s]['Next5_Hit@10']:.3f}" for s in TASKS), flush=True)

    disc = 1 / np.log2(np.arange(2, 12))

    def per_playlist(ls, s):
        nd, nx = np.zeros(len(val)), np.zeros(len(val))
        for i, (r, t) in enumerate(zip(ls, val[TASKS[s]])):
            h = np.isin(r[:10], t)
            nd[i] = (h * disc).sum() / disc[: min(10, len(t))].sum()
            nx[i] = np.isin(r[:10], t[:5]).any()
        return {"NDCG@10": nd, "Next5_Hit@10": nx}

    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(val), (10_000, len(val)))

    def compare(a, b):
        d = a - b
        lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
        return {"diff": round(float(d.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "rel_pct": round(100 * float(d.mean() / b.mean()), 2)}

    pp = {k: per_playlist(v, k[1]) for k, v in lists.items()}
    paired = {f"{m} vs {b}": {s: {k: compare(pp[m, s][k], pp[b, s][k]) for k in ("NDCG@10", "Next5_Hit@10")}
                              for s in TASKS} for m in [*models, "SASRec-ordered"] for b in neon}
    paired["SASRec vs SASRec-ordered"] = {
        s: {k: compare(pp["SASRec", s][k], pp["SASRec-ordered", s][k]) for k in ("NDCG@10", "Next5_Hit@10")} for s in TASKS}

    # does order at inference help? same model, same seeds, seed order shuffled
    order = {}
    for s in ("seed_5", "seed_half"):
        for tag, path, pool in [(t, p, q) for t, p in (("shipped", ART_DIR / "sasrec.pt"),
                                                       ("order-trained", RUN_DIR / "sas_c1_cos_next.pt"))
                                for q in ("last", "mean", "last+mean")]:
            sc = load_sasrec_scorer(path, pool=pool)
            sh = [rng.permutation(q).tolist() for q in val[s]]
            a = per_playlist([score_matrix_to_topk(sc(list(q)), list(q), 10) for q in val[s]], s)
            b = per_playlist([score_matrix_to_topk(sc(q), q, 10) for q in sh], s)
            order[f"{tag}/{s}/{pool}"] = {k: {"ordered": round(float(a[k].mean()), 5), "shuffled": round(float(b[k].mean()), 5),
                                        **compare(b[k], a[k])} for k in a}

    def rrf(names, s):
        out = []
        for i in range(len(val)):
            sc = np.zeros(N_ITEMS)
            for n in names:
                r = lists[n, s][i]
                sc[r] += 1 / (60 + np.arange(1, len(r) + 1))
            out.append(np.argsort(-sc, kind="stable")[:10])
        return per_playlist(out, s)["NDCG@10"]

    combos = [["EASE^R", "RP3beta"]] + [["EASE^R", "RP3beta", m] for m in models] + [["EASE^R", "RP3beta", *models]]
    fusion = {" + ".join(c): {s: {"NDCG@10": round(float(v.mean()), 5), "vs_EASE": compare(v, pp["EASE^R", s]["NDCG@10"])}
                              for s in TASKS for v in [rrf(c, s)]} for c in combos}

    runs = [json.loads(p.read_text()) for p in sorted(RUN_DIR.glob("*.json"))]
    out = {
        "split": "val only; test_eval.parquet was never opened by this module",
        "selection": "mean NDCG@10 over seed_1, seed_5, seed_half on val; best epoch and pooling kept",
        "n_val_playlists": len(val),
        "final_runs": {"SASRec": sasrec, "Mult-VAE": multvae, "Two-Tower": twotower},
        "results": {n: metrics[n] for n in models},
        "sasrec_ordered_training": metrics["SASRec-ordered"],
        "seed_repeats": seed_repeats(runs),
        "neon_reference_same_harness": {n: metrics[n] for n in neon},
        "paired_bootstrap": paired, "sasrec_seed_order_test": order, "rrf_fusion_ndcg10": fusion,
        "ablations": [{k: r[k] for k in ("name", "best", "secs", "steps", "peak_mps_gb", "cfg")} for r in runs],
    }
    (RES_DIR / "claude_val_metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("paired_bootstrap", "sasrec_seed_order_test", "rrf_fusion_ndcg10")}, indent=1))


def seed_repeats(runs) -> dict:
    """Final configs over random seeds, plus the epoch-selection check: the epoch and pooling
    are picked on even val playlists (A) and read on odd ones (B)."""
    out = {}
    for r in runs:
        base = r["name"].split("@")[0]
        if any(x["name"].startswith(base + "@") for x in runs):
            out.setdefault(base, []).append(r)
    res = {}
    for base, rs in out.items():
        e = {k: [r["best"][k] for r in rs] for k in (*TASKS, "mean")}
        h = [(max(r["history"], key=lambda x: x["A"])["B"], max(x["B"] for x in r["history"]))
             for r in rs if "A" in r["history"][0]]
        res[base] = {"n_seeds": len(rs), **{k: {"mean": round(float(np.mean(v)), 5), "sd": round(float(np.std(v, ddof=1)), 5)}
                                            for k, v in e.items()},
                     "selection_optimism": round(float(np.mean([b - a for a, b in h])), 5) if h else None}
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ablate":
        run_ablations(sys.argv[2], sys.argv[3:])
    elif cmd == "finalize":
        finalize(*sys.argv[2:5])
    else:
        print(__doc__)
