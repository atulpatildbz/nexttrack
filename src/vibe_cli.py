"""
VibeEngine CLI — Zero-Spotify Open Music Recommendation Engine (Neon High + Claude 5.6 High).

Usage examples:
  .venv/bin/python src/vibe_cli.py radio "Radiohead - Weird Fishes" --k 15 --theta 0.5 --ytm-links
  .venv/bin/python src/vibe_cli.py mixes "Radiohead - Weird Fishes" "Tame Impala - Let It Happen" \
      "Kendrick Lamar - Money Trees" "MF DOOM - Rapp Snitch Knishes" \
      "Miles Davis - So What" "Sade - Smooth Operator"
  .venv/bin/python src/vibe_cli.py player --seed "Radiohead - Weird Fishes" --port 8765

Features:
  - 100% Zero Spotify API & Zero Spotify Training Data
  - Stage 1: 7-channel retrieval (Neon EASE^R, RP3beta, ItemKNN-BM25, Cultural-Text + Claude SASRec, Two-Tower, Mult-VAE)
  - Stage 2: Learned LightGBM LambdaMART Hybrid Ranker
  - Stage 3: Ward Taste-Cluster Daily Mixes, Discovery Knob theta in [0, 1], Artist/Album/Gap-capped MMR,
             and LinTS Contextual Bandit with local YouTube IFrame Player & propensity event logging!
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(4)

import http.server
import json
import re
import socketserver
import sys
import urllib.parse
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import typer
import ytmusicapi
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_ranker import ChannelBank
from slate_and_bandit import (
    LinTSBandit,
    apply_discovery_knob,
    decompose_taste_clusters,
    mmr_rerank,
)

ART_DIR = ROOT / "artifacts"
app = typer.Typer(help="VibeEngine: Zero-Spotify Open Music Recommender (Neon High + Claude 5.6 High)")
console = Console()


def _norm(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class VibeEngine:
    def __init__(self):
        self.bank = ChannelBank(device="cpu")
        self.booster = lgb.Booster(model_file=str(ART_DIR / "vibe_lambdamart.txt"))
        self.cat = self.bank.catalog
        self.yt = ytmusicapi.YTMusic()
        self._ytm_cache: dict[int, str] = {}

    def resolve_seed(self, query: str) -> int | None:
        q = query.strip()
        if " - " in q or " — " in q:
            parts = re.split(r"\s[-—]\s", q, maxsplit=1)
            na, nt = _norm(parts[0]), _norm(parts[1])
            exact = self.cat[
                (self.cat["artist_norm"] == na) & (self.cat["canonical_key"].str.endswith(f"||| {nt}"))
            ]
            if len(exact) > 0:
                return int(exact.iloc[0]["track_idx"])
            sub = self.cat[self.cat["artist_norm"] == na]
            for row in sub.itertuples(index=False):
                if nt in row.canonical_key:
                    return int(row.track_idx)
        # Fallback fuzzy token match
        nq = _norm(q)
        toks = [t for t in nq.split() if len(t) >= 2]
        if not toks:
            return None
        scores = np.zeros(len(self.cat), dtype=np.int32)
        keys = self.cat["canonical_key"].tolist()
        for i, k in enumerate(keys):
            scores[i] = sum(1 for t in toks if t in k)
        best = int(np.argmax(scores))
        return best if scores[best] >= max(1, len(toks) - 1) else None

    def resolve_ytm_video(self, track_idx: int) -> str | None:
        if track_idx in self._ytm_cache:
            return self._ytm_cache[track_idx]
        row = self.cat.iloc[track_idx]
        try:
            res = self.yt.search(f"{row['artist']} {row['title']}", filter="songs", limit=1)
            if res and res[0].get("videoId"):
                vid = res[0]["videoId"]
                self._ytm_cache[track_idx] = vid
                return vid
        except Exception:
            pass
        return None

    def recommend(
        self,
        seed_indices: list[int],
        k: int = 20,
        theta: float = 0.45,
        explore: float = 0.15,
        cap_artist: int = 2,
    ) -> list[dict]:
        scores_dict = self.bank.score_all_channels(seed_indices)
        cands, feats, _, _ = self.bank.build_candidates_and_features(seed_indices, scores_dict, per_chan_k=180)
        lgb_scores = self.booster.predict(feats, num_threads=1).astype(np.float32)

        top_idx = np.argsort(-lgb_scores)[:250]
        pool_cands = cands[top_idx]
        pool_scores = lgb_scores[top_idx]
        adj = apply_discovery_knob(pool_scores, self.bank.train_counts[pool_cands], theta=theta, gamma_max=0.9)

        if explore > 0:
            rng = np.random.default_rng()
            adj = adj + rng.normal(0.0, explore, size=len(adj)).astype(np.float32)

        seed_arts = {int(self.bank.artist_idx[s]) for s in seed_indices}
        mmr_local = mmr_rerank(
            scores=adj,
            item_emb=self.bank.tt_emb[pool_cands],
            artist_idx=self.bank.artist_idx[pool_cands],
            album_names=self.bank.album_names[pool_cands],
            k=k,
            lam=0.78,
            cap_artist=cap_artist,
            cap_album=1,
            gap=4,
            seed_artists=seed_arts,
            cap_seed_artist=2,
        )
        chosen = pool_cands[mmr_local]
        out = []
        for idx in chosen:
            r = self.cat.iloc[int(idx)]
            out.append(
                {
                    "track_idx": int(idx),
                    "artist": str(r["artist"]),
                    "title": str(r["title"]),
                    "album": str(r["album"]),
                    "novelty_bits": round(float(self.bank.ctx.item_self_info[int(idx)]), 2),
                    "train_playlists": int(r["train_count"]),
                }
            )
        return out


@app.command()
def radio(
    seeds: list[str] = typer.Argument(..., help='One or more seed songs, e.g. "Radiohead - Weird Fishes"'),
    k: int = typer.Option(15, help="Number of songs to recommend"),
    theta: float = typer.Option(0.45, help="Discovery knob: 0.0=familiar, 0.5=balanced, 1.0=deep cuts"),
    explore: float = typer.Option(0.15, help="Freshness noise (0=deterministic, 0.15=fresh Spotify-style)"),
    ytm_links: bool = typer.Option(False, help="Resolve playable YouTube Music URLs"),
):
    """Generate a Spotify-style Song Radio with zero Spotify dependency."""
    eng = VibeEngine()
    seed_ids = []
    for s in seeds:
        idx = eng.resolve_seed(s)
        if idx is None:
            console.print(f"[yellow]Warning: could not match '{s}' in 30k catalog[/yellow]")
        else:
            r = eng.cat.iloc[idx]
            console.print(f"[green]Matched seed:[/green] {r['artist']} — {r['title']} (in {r['train_count']} playlists)")
            seed_ids.append(idx)
    if not seed_ids:
        raise typer.Exit(code=1)

    recs = eng.recommend(seed_ids, k=k, theta=theta, explore=explore)
    table = Table(title=f"VibeEngine Radio (theta={theta:.2f}, zero Spotify)")
    table.add_column("#", justify="right")
    table.add_column("Artist")
    table.add_column("Title")
    table.add_column("Novelty (bits)", justify="right")
    if ytm_links:
        table.add_column("YouTube Music")
    for i, rec in enumerate(recs, 1):
        row = [str(i), rec["artist"], rec["title"], f"{rec['novelty_bits']:.2f}"]
        if ytm_links:
            vid = eng.resolve_ytm_video(rec["track_idx"])
            row.append(f"https://music.youtube.com/watch?v={vid}" if vid else "—")
        table.add_row(*row)
    console.print(table)


@app.command()
def mixes(
    seeds: list[str] = typer.Argument(..., help="6+ mixed-genre seed tracks to cluster into Daily Mixes"),
    k: int = typer.Option(10, help="Tracks per Daily Mix"),
    theta: float = typer.Option(0.45, help="Discovery knob"),
):
    """Split a mixed listening history into coherent Spotify-style Daily Mixes."""
    eng = VibeEngine()
    seed_ids = [idx for s in seeds if (idx := eng.resolve_seed(s)) is not None]
    if len(seed_ids) < 4:
        console.print("[red]Need at least 4 matched seed tracks to decompose taste clusters.[/red]")
        raise typer.Exit(code=1)

    clusters = decompose_taste_clusters(seed_ids, eng.bank.tt_emb, eng.cat, k_range=(2, 6))
    for ci, cl in enumerate(clusters, 1):
        c_seeds = [int(i) for i in cl["items"]]
        recs = eng.recommend(c_seeds, k=k, theta=theta, explore=0.1)
        table = Table(title=f"Daily Mix {ci}: {cl['name']} (weight={cl['weight']:.0%}, {len(c_seeds)} seeds)")
        table.add_column("#", justify="right")
        table.add_column("Artist")
        table.add_column("Title")
        table.add_column("Novelty", justify="right")
        for i, rec in enumerate(recs, 1):
            table.add_row(str(i), rec["artist"], rec["title"], f"{rec['novelty_bits']:.2f}")
        console.print(table)


PLAYER_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>VibeEngine Local Player (Zero-Spotify + LinTS Bandit)</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f1117; color: #e6edf3; max-width: 900px; margin: 24px auto; padding: 0 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  button { background: #238636; color: #fff; border: none; padding: 8px 14px; border-radius: 8px; cursor: pointer; margin-right: 8px; font-weight: 600; }
  button.skip { background: #da3633; }
  button.sec { background: #30363d; }
  input { background: #0d1117; color: #e6edf3; border: 1px solid #30363d; padding: 8px 10px; border-radius: 8px; width: 320px; }
  .track { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #21262d; }
  .badge { background: #1f6feb; padding: 2px 8px; border-radius: 999px; font-size: 12px; }
</style>
</head>
<body>
  <h2>VibeEngine Local Player <span class="badge">Zero-Spotify + LinTS Bandit</span></h2>
  <div class="card">
    <input id="seed" value="SEED_DEFAULT" placeholder="Artist - Song" />
    <label> Discovery θ: <input id="theta" type="range" min="0" max="1" step="0.1" value="0.45" style="width:120px" /> <span id="tval">0.45</span></label>
    <button onclick="loadRadio()">Generate Radio</button>
    <button class="sec" onclick="banditNext()">Let LinTS Bandit Pick θ</button>
  </div>
  <div class="card" id="nowPlaying">
    <h3 id="npTitle">Ready — click Generate Radio</h3>
    <div id="playerWrap"></div>
    <div style="margin-top:10px">
      <button onclick="sendFeedback('like', 1.0)">Like (+1.0)</button>
      <button class="sec" onclick="sendFeedback('complete', 0.6)">Finished (+0.6)</button>
      <button class="skip" onclick="sendFeedback('skip_early', -0.5)">Skip &lt;30s (-0.5)</button>
      <button class="sec" onclick="nextTrack()">Next Track</button>
      <span id="status" style="margin-left:10px;color:#8b949e"></span>
    </div>
  </div>
  <div class="card"><h3>Queue</h3><div id="queue"></div></div>
<script>
let queue = [], cur = 0, lastArm = 1, lastProp = 0.33;
const thetaEl = document.getElementById('theta');
thetaEl.oninput = () => document.getElementById('tval').textContent = thetaEl.value;

async function loadRadio(overrideTheta=null) {
  const seed = document.getElementById('seed').value;
  const th = overrideTheta !== null ? overrideTheta : thetaEl.value;
  document.getElementById('status').textContent = 'Generating...';
  const r = await fetch(`/api/radio?seed=${encodeURIComponent(seed)}&theta=${th}`);
  const d = await r.json();
  queue = d.tracks || [];
  cur = 0;
  renderQueue();
  if (queue.length) playTrack(0);
  document.getElementById('status').textContent = d.bandit_info || `Loaded ${queue.length} tracks`;
}
async function banditNext() {
  const r = await fetch('/api/bandit_choose');
  const d = await r.json();
  lastArm = d.arm; lastProp = d.propensity;
  thetaEl.value = d.theta; document.getElementById('tval').textContent = d.theta;
  await loadRadio(d.theta);
}
function renderQueue() {
  document.getElementById('queue').innerHTML = queue.map((t, i) =>
    `<div class="track" style="opacity:${i===cur?1:0.75}"><span>${i+1}. <b>${t.artist}</b> — ${t.title}</span><span>${t.novelty_bits} bits <button class="sec" onclick="playTrack(${i})">Play</button></span></div>`
  ).join('');
}
function playTrack(i) {
  cur = i; renderQueue();
  const t = queue[cur];
  document.getElementById('npTitle').textContent = `${t.artist} — ${t.title} (${t.novelty_bits} bits)`;
  document.getElementById('playerWrap').innerHTML = t.videoId
    ? `<iframe width="100%" height="220" src="https://www.youtube.com/embed/${t.videoId}?autoplay=1" allow="autoplay; encrypted-media" frameborder="0"></iframe>`
    : `<p>No YouTube embed found for this track.</p>`;
}
function nextTrack() { if (cur + 1 < queue.length) playTrack(cur + 1); }
async function sendFeedback(evt, reward) {
  const t = queue[cur]; if (!t) return;
  const r = await fetch('/api/feedback', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({event: evt, reward, arm: lastArm, propensity: lastProp, track: t})
  });
  const d = await r.json();
  document.getElementById('status').textContent = `Logged ${evt} (r=${reward}) -> LinTS updated (events=${d.n_events})`;
  if (evt === 'skip_early') nextTrack();
}
</script>
</body>
</html>"""


@app.command()
def player(
    seed: str = typer.Option("Radiohead - Weird Fishes", help="Default seed song"),
    port: int = typer.Option(8765, help="Local HTTP port"),
):
    """Launch the local YouTube IFrame Player with live LinTS Contextual Bandit logging."""
    eng = VibeEngine()
    thetas = [0.0, 0.45, 0.9]
    bandit = LinTSBandit(d=6, log_path=ROOT / "results" / "bandit_player_events.jsonl")
    state = {"n_events": 0, "recent_skips": 0.0}

    def arm_features(arm_idx: int) -> np.ndarray:
        th = thetas[arm_idx]
        return np.array([1.0, th, th * th, state["recent_skips"], th * state["recent_skips"], float(arm_idx == 1)], dtype=np.float64)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                html = PLAYER_HTML.replace("SEED_DEFAULT", seed).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html)
            elif u.path == "/api/bandit_choose":
                Phi = np.stack([arm_features(i) for i in range(len(thetas))], axis=0)
                arm, prop = bandit.choose(Phi)
                self._json({"arm": int(arm), "theta": thetas[arm], "propensity": round(float(prop), 4)})
            elif u.path == "/api/radio":
                qs = urllib.parse.parse_qs(u.query)
                q_seed = qs.get("seed", [seed])[0]
                th = float(qs.get("theta", ["0.45"])[0])
                idx = eng.resolve_seed(q_seed)
                if idx is None:
                    self._json({"error": "Seed not found", "tracks": []})
                    return
                recs = eng.recommend([idx], k=12, theta=th, explore=0.15)
                for r in recs[:8]:
                    r["videoId"] = eng.resolve_ytm_video(r["track_idx"])
                self._json({"tracks": recs, "theta": th})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/api/feedback":
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                arm = int(payload.get("arm", 1))
                reward = float(payload.get("reward", 0.0))
                prop = float(payload.get("propensity", 0.33))
                phi = arm_features(arm)
                bandit.update(phi, reward, arm=arm, propensity=prop, extra={"track": payload.get("track"), "event": payload.get("event")})
                state["n_events"] += 1
                state["recent_skips"] = 0.8 * state["recent_skips"] + (0.2 if payload.get("event") == "skip_early" else 0.0)
                self._json({"ok": True, "n_events": state["n_events"]})

    console.print(f"[bold green]VibeEngine Local Player running at http://127.0.0.1:{port}[/bold green]")
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        httpd.serve_forever()


if __name__ == "__main__":
    app()
