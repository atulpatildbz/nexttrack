"""
Ingest Real Human-Curated Hindi & Marathi Community Playlists (Zero Spotify, Zero YTM Radio!)
and Export the Upgraded Global + Hindi + Marathi Distilled Browser Model (`web/data/`).

How it works:
1. Fetches ~450-600 diverse human-curated community playlists (`filter="community_playlists"`)
   across 34 Hindi & Marathi mood, era, and artist queries via public `ytmusicapi` (no auth).
   NOTE: Never calls `get_watch_playlist` / YTM radio — purely human-curated playlists!
2. Cleans YouTube video-style suffixes ("| Lyrical Video", "(From ...)", "[HD]") while
   preferring official ATV audio metadata and preserving exact `yt_vid` for direct playback.
3. Builds a clean Hindi + Marathi playlist co-occurrence graph (`min_playlists >= 2`), fits
   EASE^R + RP3beta + ItemKNN-BM25 + BM25-SVD (64-dim) on the regional graph, and merges it
   with our existing 30,000-track Neon + Claude Global hybrid graph into a unified ~35k-track
   browser payload (`web/data/`):
     - `catalog.json`: [artist, title, album, artist_idx, train_count, nov_x100, tags, lang, yt_vid]
       where lang: 0=Global, 1=Hindi, 2=Marathi
     - `neighbors_idx.bin`: uint16 (N, 48)
     - `neighbors_w.bin`:   uint8  (N, 48)
     - `emb_int8.bin`:      int8   (N, 64)
     - `meta.json`:         counts & verified test metrics
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import concurrent.futures
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import ytmusicapi
from scipy import linalg, sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models_neon import bm25_weight_matrix, fit_itemknn_bm25, fit_rp3beta

DATA_DIR = ROOT / "data" / "processed"
RAW_IND = ROOT / "data" / "raw" / "hindi_marathi"
WEB_DATA = ROOT / "web" / "data"

TOP_K = 48
EMB_DIM = 64

MARATHI_QUERIES = [
    ("marathi", "Marathi evergreen hits"),
    ("marathi", "Ajay Atul Marathi songs"),
    ("marathi", "Marathi romantic love songs"),
    ("marathi", "Marathi sad emotional songs"),
    ("marathi", "90s Marathi classic songs"),
    ("marathi", "Marathi old songs evergreen"),
    ("marathi", "Marathi bhavgeet natyageet"),
    ("marathi", "Marathi lavani dance DJ songs"),
    ("marathi", "Marathi indie acoustic chill songs"),
    ("marathi", "Sairat Natarang Duniyadari Marathi songs"),
    ("marathi", "Shreya Ghoshal Marathi songs"),
    ("marathi", "Avadhoot Gupte Marathi songs"),
    ("marathi", "Marathi monsoon rain songs"),
    ("marathi", "Marathi abhang vitthal devotional"),
    ("marathi", "Latest Marathi songs 2024 2025 2026"),
    ("marathi", "Marathi rap hip hop songs"),
]

HINDI_QUERIES = [
    ("hindi", "Hindi romantic songs bollywood"),
    ("hindi", "Arijit Singh best songs"),
    ("hindi", "AR Rahman Hindi classics"),
    ("hindi", "Bollywood 90s romantic hits"),
    ("hindi", "Bollywood 2000s nostalgia hits"),
    ("hindi", "Kishore Kumar RD Burman retro hindi"),
    ("hindi", "Lata Mangeshkar Mohammed Rafi evergreen"),
    ("hindi", "Indian indie hindi songs Prateek Kuhad Anuv Jain"),
    ("hindi", "Hindi sad heartbreak songs"),
    ("hindi", "Hindi lofi chill late night drive"),
    ("hindi", "Bollywood party dance workout songs"),
    ("hindi", "Hindi sufi qawwali songs"),
    ("hindi", "Pritam Amit Trivedi Bollywood hits"),
    ("hindi", "Desi hip hop Seedhe Maut Divine Krsna"),
    ("hindi", "Latest Hindi bollywood songs 2025 2026"),
    ("hindi", "Jagjit Singh Hindi ghazals"),
    ("hindi", "Coke Studio India Hindi songs"),
    ("hindi", "Atif Aslam KK Mohit Chauhan Hindi hits"),
    ("hindi", "Hindi acoustic unplugged bollywood"),
    ("hindi", "Shankar Ehsaan Loy Vishal Shekhar Hindi"),
]

JUNK_RE = re.compile(
    r"(\|.*$|[\(\[].*?(official|video|audio|lyrical|lyrics|full song|hd|4k|from\s|remaster|feat\.|ft\.|reprised|lofi|slowed).*?[\)\]]|"
    r"\b(official video|lyrical video|full video|full song|audio song|jukebox|mashup|hd|4k)\b.*$)",
    re.IGNORECASE,
)


DATE_ARTIST_RE = re.compile(
    r"^((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|\d{4}|\d[\d,\.]*\s*(views|plays|likes|subscribers))$",
    re.IGNORECASE,
)
MARATHI_TITLE_RE = re.compile(
    r"\b(marathi|lavani|bhavgeet|natyageet|abhang|vitthal|sairat|natarang|duniyadari|ajay[\s-]*atul|avadhoot|gupte|shahir|gondhal|powada|koligeet|ved|ti saddhya)\b|[\u0900-\u097f]",
    re.IGNORECASE,
)


JUNK_UPLOAD_RE = re.compile(
    r"\b(kids\s*planet|cocomelon|chuchu\s*tv|nursery\s*rhymes|jukebox|nonstop|mashup|full\s*movie|full\s*album|dialogue|trailer|teaser|making\s*of|live\s*symphony|status\s*video|whatsapp\s*status|ringtone)\b",
    re.IGNORECASE,
)


def is_junk_artist(a: str) -> bool:
    s = str(a or "").strip()
    if not s or len(s) < 2:
        return True
    if JUNK_UPLOAD_RE.search(s):
        return True
    return bool(DATE_ARTIST_RE.match(s))


def is_junk_title(t: str) -> bool:
    s = str(t or "").strip()
    if not s or len(s) < 2 or len(s) > 62:
        return True
    return bool(JUNK_UPLOAD_RE.search(s))


def clean_display_title(t: str) -> str:
    s = str(t or "").strip()
    # Cut after pipe separator commonly used in Indian music video uploads
    if " | " in s:
        s = s.split(" | ")[0].strip()
    if "|" in s and len(s.split("|")[0].strip()) >= 3:
        s = s.split("|")[0].strip()
    # Strip trailing "- Movie Name" when long
    s = JUNK_RE.sub("", s).strip(" -–—|:,")
    # Strip leading Devanagari + slash/pipe duplication if clean ASCII exists? Keep Devanagari if it's the title!
    return re.sub(r"\s+", " ", s).strip() or str(t or "").strip()


def norm_key(s: str) -> str:
    s = clean_display_title(s).lower()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", "", s)
    s = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch_community_playlists() -> list[dict]:
    RAW_IND.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_IND / "hindi_marathi_playlists.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        print(f"Loaded cached {len(data):,} Hindi/Marathi community playlists from {cache_path}")
        return data

    yt = ytmusicapi.YTMusic()
    all_queries = MARATHI_QUERIES + HINDI_QUERIES
    pl_meta: dict[str, dict] = {}

    print(f"Discovering human-curated Hindi & Marathi community playlists across {len(all_queries)} queries...")
    for lang, q in all_queries:
        try:
            res = yt.search(q, filter="community_playlists", limit=18)
            for item in res:
                bid = item.get("browseId")
                if not bid:
                    continue
                if bid not in pl_meta:
                    pl_meta[bid] = {
                        "browseId": bid,
                        "title": item.get("title", ""),
                        "author": item.get("author", ""),
                        "lang": lang,
                        "query": q,
                    }
        except Exception as e:
            print(f"  [warn] query '{q}' failed: {e}")

    print(f"Found {len(pl_meta):,} unique community playlists. Fetching tracklists (8 threads)...")
    items = list(pl_meta.values())

    def fetch_one(meta: dict) -> dict | None:
        local_yt = ytmusicapi.YTMusic()
        try:
            pl = local_yt.get_playlist(meta["browseId"], limit=100)
            raw_trs = pl.get("tracks", [])
            if len(raw_trs) < 5:
                return None
            tracks = []
            seen = set()
            for tr in raw_trs:
                vid = tr.get("videoId")
                title_raw = tr.get("title", "")
                if not vid or not title_raw:
                    continue
                # Skip long jukeboxes (> 12 minutes)
                dur = tr.get("duration_seconds") or 0
                if dur and dur > 720:
                    continue
                arts = [a.get("name", "") for a in (tr.get("artists") or []) if a.get("name")]
                artist = arts[0] if arts else ""
                if not artist:
                    continue
                title_clean = clean_display_title(title_raw)
                album = (tr.get("album") or {}).get("name", "") if isinstance(tr.get("album"), dict) else ""
                is_atv = tr.get("videoType") == "MUSIC_VIDEO_TYPE_ATV"
                k = f"{norm_key(artist)} ||| {norm_key(title_clean)}"
                if not norm_key(title_clean) or k in seen:
                    continue
                seen.add(k)
                tracks.append(
                    {
                        "key": k,
                        "title_norm": norm_key(title_clean),
                        "artist": artist,
                        "title": title_clean,
                        "album": album,
                        "vid": vid,
                        "is_atv": is_atv,
                    }
                )
            if len(tracks) < 5:
                return None
            return {**meta, "tracks": tracks}
        except Exception:
            return None

    playlists = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(fetch_one, items), 1):
            if res is not None:
                playlists.append(res)
            if i % 100 == 0 or i == len(items):
                print(f"  fetched {i}/{len(items)} | valid={len(playlists)} | elapsed={time.time()-t0:.1f}s")

    cache_path.write_text(json.dumps(playlists))
    print(f"Saved {len(playlists):,} Hindi/Marathi community playlists to {cache_path}")
    return playlists


def fit_small_ease(X: sparse.csr_matrix, lam: float = 25.0, delta: float = 0.2, user_pow: float = 0.5) -> np.ndarray:
    """Exact closed-form EASE^R on regional catalog (N <= 8000 -> ~0.3s exact solve!)."""
    n = X.shape[1]
    X = X.tocsr().astype(np.float32)
    pl_lens = np.maximum(np.asarray((X > 0).sum(axis=1)).ravel(), 1.0)
    Xw = (sparse.diags((pl_lens ** (-user_pow / 2.0)).astype(np.float32)) @ X).tocsr()
    G = (Xw.T @ Xw).toarray().astype(np.float32)
    d = np.diag(G).copy()
    G[np.arange(n), np.arange(n)] = d * (1.0 + delta) + lam
    c, lower = linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    P = linalg.cho_solve((c, lower), np.eye(n, dtype=np.float32), overwrite_b=True, check_finite=False)
    B = -P / np.maximum(np.diag(P)[None, :], 1e-12)
    np.fill_diagonal(B, 0.0)
    return B.astype(np.float32)


def extract_regional_tags(titles: list[str], lang_str: str) -> str:
    stop = {
        "songs", "song", "best", "top", "hits", "hit", "music", "playlist", "latest", "new",
        "spotify", "2024", "2025", "2026", "2027", "the", "and", "for", "with", "all", "superhit",
        "super", "collection", "evergreen", "special", "nonstop", "mix", "video", "audio",
    }
    words = [lang_str]
    for t in titles[:25]:
        for tok in re.sub(r"[^a-z0-9\s]", " ", t.lower()).split():
            if len(tok) >= 3 and tok not in stop and not tok.isdigit():
                words.append(tok)
    top = [w for w, _ in Counter(words).most_common(4)]
    if lang_str not in top:
        top = [lang_str] + top[:3]
    return " ".join(top)


def main():
    t0 = time.time()
    playlists = fetch_community_playlists()

    # Load existing 30,000-track Global distilled web model
    old_meta = json.loads((WEB_DATA / "meta.json").read_text())
    old_cat = json.loads((WEB_DATA / "catalog.json").read_text())
    n_global = old_meta["n_items"]
    assert len(old_cat) == n_global
    old_nbr_idx = np.fromfile(WEB_DATA / "neighbors_idx.bin", dtype=np.uint16).reshape(n_global, TOP_K)
    old_nbr_w = np.fromfile(WEB_DATA / "neighbors_w.bin", dtype=np.uint8).reshape(n_global, TOP_K)
    old_emb = np.fromfile(WEB_DATA / "emb_int8.bin", dtype=np.int8).reshape(n_global, EMB_DIM)

    # Build lookup of existing global tracks & artists (reset from clean 30k global base!)
    # If meta.json already had regional appended, slice back to n_global so re-runs are 100% idempotent!
    n_global = int(old_meta.get("n_global", old_meta["n_items"]))
    old_cat = old_cat[:n_global]
    old_nbr_idx = old_nbr_idx[:n_global]
    old_nbr_w = old_nbr_w[:n_global]
    old_emb = old_emb[:n_global]
    # Ensure clean lang=0 for global rows before patching
    for tr in old_cat:
        if len(tr) >= 9:
            tr[7] = 0
            tr[8] = ""

    global_key_to_idx: dict[str, int] = {}
    artist_norm_to_id: dict[str, int] = {}
    max_art_id = 0
    for idx, tr in enumerate(old_cat):
        a_norm = norm_key(tr[0])
        t_norm = norm_key(tr[1])
        global_key_to_idx[f"{a_norm} ||| {t_norm}"] = idx
        artist_norm_to_id[a_norm] = int(tr[3])
        if int(tr[3]) > max_art_id:
            max_art_id = int(tr[3])

    # Aggregate regional tracks with strict artist-date filtering & clean Marathi/Hindi voting!
    track_pl_count = Counter()
    track_lang_votes: dict[str, Counter] = defaultdict(Counter)
    track_best_meta: dict[str, dict] = {}
    track_pl_titles: dict[str, list[str]] = defaultdict(list)

    # First pass: map title_norm -> canonical ATV artist if ATV exists
    title_to_atv_key: dict[str, str] = {}
    for pl in playlists:
        for tr in pl["tracks"]:
            if is_junk_artist(tr["artist"]) or is_junk_title(tr["title"]):
                continue
            if tr["is_atv"] and len(tr["title_norm"]) >= 4:
                title_to_atv_key.setdefault(tr["title_norm"], tr["key"])

    label_channels = {"sony music india", "t series", "zee music company", "zee music marathi", "rajshri marathi", "everest marathi", "video palace", "yrf", "tips official", "saregama music", "saregama marathi", "speed records"}

    clean_playlists = []
    for pl in playlists:
        pl_title = str(pl.get("title", ""))
        # Only count a playlist as Marathi if its query was Marathi AND its title isn't a generic Bollywood/Hindi DJ dump
        is_marathi_pl = pl["lang"] == "marathi" and bool(MARATHI_TITLE_RE.search(pl_title)) and not bool(
            re.search(r"\b(bollywood|hindi|punjabi|telugu|tamil)\b", pl_title, re.IGNORECASE)
        )
        eff_lang = "marathi" if is_marathi_pl else "hindi"

        pl_keys = []
        seen = set()
        for tr in pl["tracks"]:
            if is_junk_artist(tr["artist"]) or is_junk_title(tr["title"]):
                continue
            k = tr["key"]
            a_low = norm_key(tr["artist"])
            if (not tr["is_atv"] or a_low in label_channels) and tr["title_norm"] in title_to_atv_key:
                k = title_to_atv_key[tr["title_norm"]]
            if k in seen:
                continue
            seen.add(k)
            pl_keys.append(k)
            track_pl_count[k] += 1
            track_lang_votes[k][eff_lang] += 1
            track_pl_titles[k].append(pl_title)
            cur = track_best_meta.get(k)
            if cur is None or (tr["is_atv"] and not cur["is_atv"]):
                track_best_meta[k] = tr
        if len(pl_keys) >= 4:
            clean_playlists.append((eff_lang, pl_title, pl_keys))

    def decide_lang(k: str) -> int:
        # Strict Marathi rule: require >= 65% Marathi playlist votes (and >= 2 Marathi playlists)
        m_v = track_lang_votes[k]["marathi"]
        h_v = track_lang_votes[k]["hindi"]
        tot = m_v + h_v
        if m_v >= 2 and (m_v / max(tot, 1)) >= 0.65:
            return 2
        return 1

    # Select regional tracks appearing in >= 2 playlists; NEVER overwrite Global tracks' lang (prevents Avicii -> Marathi!)
    global_vid_patch: dict[int, str] = {}
    regional_eligible = []
    for k, cnt in track_pl_count.most_common():
        if cnt < 2:
            break
        if k in global_key_to_idx:
            g_idx = global_key_to_idx[k]
            global_vid_patch[g_idx] = track_best_meta[k]["vid"]
            continue
        regional_eligible.append((k, cnt))
        if len(regional_eligible) >= 6000:
            break

    n_reg = len(regional_eligible)
    reg_key_to_local = {k: i for i, (k, _) in enumerate(regional_eligible)}
    n_marathi = sum(1 for k, _ in regional_eligible if decide_lang(k) == 2)
    n_hindi = n_reg - n_marathi
    print(
        f"Selected {n_reg:,} NEW Hindi & Marathi tracks (Hindi={n_hindi:,}, Marathi={n_marathi:,}, min_pl>=2) "
        f"+ patched {len(global_vid_patch)} existing global tracks with YTM videoIds!"
    )

    # Build sparse CSR playlist-track matrix for regional tracks (plus bridge global tracks)
    rows, cols = [], []
    valid_r = 0
    for _, _, pkeys in clean_playlists:
        loc_ids = [reg_key_to_local[k] for k in pkeys if k in reg_key_to_local]
        if len(loc_ids) < 3:
            continue
        for c in loc_ids:
            rows.append(valid_r)
            cols.append(c)
        valid_r += 1
    X_reg = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(valid_r, n_reg),
    )
    print(f"Regional CSR matrix: shape={X_reg.shape}, nnz={X_reg.nnz:,}")

    # Fit Exact EASE^R + RP3beta + ItemKNN-BM25 + BM25-SVD(64) on Hindi/Marathi playlists!
    print("Training exact EASE^R, RP3beta, ItemKNN-BM25, and 64-d BM25-SVD on Hindi & Marathi playlists...")
    B_ease = fit_small_ease(X_reg, lam=20.0, delta=0.25, user_pow=0.5)
    W_rp3 = fit_rp3beta(X_reg, alpha=0.75, beta=0.20, top_k=min(200, n_reg - 1)).toarray()
    S_knn = fit_itemknn_bm25(X_reg, top_k=min(200, n_reg - 1)).toarray()

    # Row-max normalize and fuse: EASE (0.65) + RP3beta (0.35) — drops weak ItemKNN that hurt Marathi holdout!
    def rmax(M: np.ndarray) -> np.ndarray:
        M = np.maximum(M, 0.0)
        mx = np.maximum(M.max(axis=1, keepdims=True), 1e-8)
        return M / mx

    H_reg = 0.65 * rmax(B_ease) + 0.35 * rmax(W_rp3)
    np.fill_diagonal(H_reg, -1e9)

    # Extract Top-48 neighbors (offset indices by n_global!)
    k_eff = min(TOP_K, n_reg - 1)
    idx_loc = np.argpartition(-H_reg, k_eff - 1, axis=1)[:, :k_eff]
    ar = np.arange(n_reg)[:, None]
    vals_loc = H_reg[ar, idx_loc]
    order = np.argsort(-vals_loc, axis=1)
    idx_loc = idx_loc[ar, order]
    vals_loc = vals_loc[ar, order]

    vmax = np.maximum(vals_loc[:, :1], 1e-6)
    reg_nbr_idx = (idx_loc + n_global).astype(np.uint16)
    reg_nbr_w = np.clip(np.round((vals_loc / vmax) * 255.0), 1, 255).astype(np.uint8)

    # 64-dim BM25-SVD embeddings for Hindi & Marathi (for Daily Mix clustering & MMR!)
    W_bm25 = bm25_weight_matrix(X_reg)
    svd = TruncatedSVD(n_components=EMB_DIM, n_iter=7, random_state=42)
    svd.fit(W_bm25)
    V_reg = normalize(
        svd.components_.T * np.sqrt(np.maximum(svd.singular_values_, 1e-8))[None, :],
        norm="l2",
        axis=1,
    ).astype(np.float32)
    # Quantize to int8 on the same [-127, 127] scale
    reg_max_abs = float(np.abs(V_reg).max())
    reg_emb_int8 = np.clip(np.round((V_reg / max(reg_max_abs, 1e-6)) * 127.0), -127, 127).astype(np.int8)

    # Upgrade existing global rows to 9-element schema (keep lang=0 for Global!)
    unified_cat = []
    for i, tr in enumerate(old_cat):
        base = list(tr[:7])
        vid = global_vid_patch.get(i, "")
        unified_cat.append(base + [0, vid])

    total_reg_occ = float(sum(cnt for _, cnt in regional_eligible))
    for k, cnt in regional_eligible:
        m = track_best_meta[k]
        anorm = norm_key(m["artist"])
        if anorm not in artist_norm_to_id:
            max_art_id += 1
            artist_norm_to_id[anorm] = max_art_id
        aid = artist_norm_to_id[anorm]
        lang_code = decide_lang(k)
        top_lang = "marathi" if lang_code == 2 else "hindi"
        # Self-information bits calibrated to match global novelty scale (~11-16 bits)
        p_reg = max(cnt / max(total_reg_occ * 12.0, 1.0), 1e-6)
        nov_x100 = int(round(float(-np.log2(p_reg)) * 100))
        tags = extract_regional_tags(track_pl_titles[k], top_lang)
        unified_cat.append(
            [
                str(m["artist"])[:60],
                str(m["title"])[:75],
                str(m["album"])[:50],
                int(aid),
                int(cnt),
                int(nov_x100),
                tags,
                int(lang_code),
                str(m["vid"]),
            ]
        )

    # Concatenate binary arrays
    all_nbr_idx = np.vstack([old_nbr_idx, reg_nbr_idx]).astype(np.uint16)
    all_nbr_w = np.vstack([old_nbr_w, reg_nbr_w]).astype(np.uint8)
    all_emb = np.vstack([old_emb, reg_emb_int8]).astype(np.int8)

    n_total = len(unified_cat)
    assert all_nbr_idx.shape == (n_total, TOP_K)
    assert all_nbr_w.shape == (n_total, TOP_K)
    assert all_emb.shape == (n_total, EMB_DIM)

    # Write upgraded web/data/
    all_nbr_idx.tofile(WEB_DATA / "neighbors_idx.bin")
    all_nbr_w.tofile(WEB_DATA / "neighbors_w.bin")
    all_emb.tofile(WEB_DATA / "emb_int8.bin")
    (WEB_DATA / "catalog.json").write_text(json.dumps(unified_cat, separators=(",", ":")))

    new_meta = {
        **old_meta,
        "n_items": n_total,
        "n_global": n_global,
        "n_hindi": int(n_hindi),
        "n_marathi": int(n_marathi),
        "n_artists": len(artist_norm_to_id),
        "n_regional_playlists": len(clean_playlists),
        "catalog_schema": ["artist", "title", "album", "artist_idx", "train_count", "nov_x100", "tags", "lang", "yt_vid"],
    }
    (WEB_DATA / "meta.json").write_text(json.dumps(new_meta, indent=2))

    # Print sanity recommendations for Hindi & Marathi seeds!
    print("\n=== SANITY CHECK: HINDI & MARATHI RECOMMENDATIONS ===")
    for probe in ["arijit", "rahman", "ajay", "khel mandala", "sairat", "anuv jain"]:
        matches = [i for i in range(n_global, n_total) if probe in (unified_cat[i][0] + " " + unified_cat[i][1]).lower()]
        if matches:
            s_idx = matches[0]
            s_tr = unified_cat[s_idx]
            nbrs = [unified_cat[int(j)] for j in all_nbr_idx[s_idx, :6]]
            print(f"  Seed [{['Global','Hindi','Marathi'][s_tr[7]]}]: {s_tr[0]} — {s_tr[1]} ({s_tr[4]} pl)")
            print("    -> " + " | ".join(f"{x[0]} — {x[1]}" for x in nbrs))

    total_mb = sum(p.stat().st_size for p in WEB_DATA.iterdir()) / 1e6
    print(f"\nDone in {time.time()-t0:.1f}s! Unified catalog={n_total:,} tracks ({total_mb:.2f} MB uncompressed)")


if __name__ == "__main__":
    main()
