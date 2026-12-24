"""
Live YouTube Music Radio Audit (`ytmusicapi` unauthenticated `get_watch_playlist`).

Captures real live YouTube Music radio queues across 24 diverse seed tracks (8 genre buckets)
that exist in our Zero-Spotify catalog, measuring:
  - Seed Artist Share (% of radio tracks by the exact seed artist)
  - Artist Diversity@10 and @30 (unique primary artists / K)
  - Max Same Artist in top 10 and top 30
  - Back-to-back call overlap (determinism / staleness across two calls)
  - Official Audio (ATV) vs Video bleed ratio
  - Catalog Popularity / Novelty (self-information bits for matched catalog tracks)
  - Cross-seed track overlap (popularity trap / generic hits appearing across unrelated seeds)

Saves full raw audit to `results/ytm_live_audit.json` for direct head-to-head comparison
against VibeEngine (Neon + Claude 5.6 High hybrid) on the EXACT same seeds!
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import ytmusicapi

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"


def norm(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# 24 diverse seed tracks across 8 genre/cultural buckets
SEED_QUERIES = [
    # Indie / Alternative
    ("Indie/Alt", "Radiohead", "Weird Fishes/Arpeggi"),
    ("Indie/Alt", "Tame Impala", "Let It Happen"),
    ("Indie/Alt", "Beach House", "Space Song"),
    # Hip-Hop / Rap
    ("Hip-Hop", "Kendrick Lamar", "Money Trees"),
    ("Hip-Hop", "MF DOOM", "Rapp Snitch Knishes"),
    ("Hip-Hop", "Frank Ocean", "Nights"),
    # Electronic / House / Ambient
    ("Electronic", "Daft Punk", "Instant Crush"),
    ("Electronic", "Disclosure", "Latch"),
    ("Electronic", "Fred again..", "Delilah (pull me out of this)"),
    # Rock / Metal
    ("Rock/Metal", "Fleetwood Mac", "Dreams"),
    ("Rock/Metal", "Deftones", "Change (In the House of Flies)"),
    ("Rock/Metal", "Metallica", "Master of Puppets"),
    # Pop / Synthpop
    ("Pop", "The Weeknd", "After Hours"),
    ("Pop", "Lorde", "Ribs"),
    ("Pop", "Billie Eilish", "Chihiro"),
    # Jazz / Soul / R&B
    ("Jazz/Soul", "Miles Davis", "So What"),
    ("Jazz/Soul", "Sade", "Smooth Operator"),
    ("Jazz/Soul", "Erykah Badu", "Didn't Cha Know"),
    # Latin / Global / Afrobeats
    ("Global/Latin", "Bad Bunny", "Tití Me Preguntó"),
    ("Global/Latin", "Burna Boy", "Last Last"),
    ("Global/Latin", "Stromae", "Alors on danse"),
    # Classical / Acoustic / Chill
    ("Acoustic/Chill", "Bon Iver", "Holocene"),
    ("Acoustic/Chill", "Ludovico Einaudi", "Nuvole Bianche"),
    ("Acoustic/Chill", "Nujabes", "Feather"),
]


def match_catalog_track(catalog: pd.DataFrame, artist: str, title: str) -> dict | None:
    na, nt = norm(artist), norm(title)
    exact = catalog[(catalog["artist_norm"] == na) & (catalog["canonical_key"].str.endswith(f"||| {nt}"))]
    if len(exact) > 0:
        row = exact.iloc[0]
        return row.to_dict()
    # Partial title match for exact artist
    sub = catalog[catalog["artist_norm"] == na]
    for row in sub.itertuples(index=False):
        if nt in row.canonical_key or row.canonical_key.split("||| ")[-1] in nt:
            return row._asdict()
    return None


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(DATA_DIR / "catalog.parquet")
    key_to_row = {r["canonical_key"]: r for r in catalog.to_dict("records")}
    total_occ = float(catalog["train_count"].sum())

    yt = ytmusicapi.YTMusic()
    audits = []
    global_track_freq = Counter()

    for bucket, artist_q, title_q in SEED_QUERIES:
        cat_match = match_catalog_track(catalog, artist_q, title_q)
        query_str = f"{artist_q} {title_q}"
        try:
            search_res = yt.search(query_str, filter="songs", limit=3)
            if not search_res:
                print(f"[SKIP] No YTM search match for {query_str}")
                continue
            seed_vid = search_res[0]["videoId"]
            seed_yt_title = search_res[0]["title"]
            seed_yt_artist = search_res[0]["artists"][0]["name"] if search_res[0].get("artists") else artist_q

            # Call 1
            r1 = yt.get_watch_playlist(videoId=seed_vid, radio=True, limit=40)
            time.sleep(0.5)
            # Call 2 (staleness / determinism check!)
            r2 = yt.get_watch_playlist(videoId=seed_vid, radio=True, limit=40)

            def clean_tracks(raw_tracks):
                out = []
                seen_v = {seed_vid}
                for t in raw_tracks:
                    vid = t.get("videoId")
                    if not vid or vid in seen_v:
                        continue
                    seen_v.add(vid)
                    arts = [a["name"] for a in t.get("artists", []) if a.get("name")]
                    primary_art = arts[0] if arts else "Unknown"
                    out.append(
                        {
                            "videoId": vid,
                            "title": t.get("title", ""),
                            "artist": primary_art,
                            "artists_all": arts,
                            "videoType": t.get("videoType", ""),
                        }
                    )
                return out

            t1 = clean_tracks(r1.get("tracks", []))[:30]
            t2 = clean_tracks(r2.get("tracks", []))[:30]

            if len(t1) < 10:
                print(f"[SKIP] Short radio ({len(t1)}) for {query_str}")
                continue

            vids1 = [t["videoId"] for t in t1]
            vids2 = [t["videoId"] for t in t2]
            repeat_overlap = len(set(vids1[:20]) & set(vids2[:20])) / max(1, min(20, len(vids1), len(vids2)))

            seed_art_norm = norm(seed_yt_artist)
            arts10 = [norm(t["artist"]) for t in t1[:10]]
            arts30 = [norm(t["artist"]) for t in t1[:30]]

            c10 = Counter(arts10)
            c30 = Counter(arts30)
            atv_ratio = sum(1 for t in t1 if t["videoType"] == "MUSIC_VIDEO_TYPE_ATV") / len(t1)

            # Cross-reference with our catalog popularity to estimate novelty bits
            nov_bits = []
            for t in t1[:20]:
                k = f"{norm(t['artist'])} ||| {norm(t['title'])}"
                global_track_freq[k] += 1
                if k in key_to_row:
                    p = key_to_row[k]["train_count"] / total_occ
                    nov_bits.append(float(-np.log2(max(p, 1e-12))))

            rec = {
                "bucket": bucket,
                "seed_query": query_str,
                "seed_artist": seed_yt_artist,
                "seed_title": seed_yt_title,
                "seed_videoId": seed_vid,
                "catalog_track_idx": int(cat_match["track_idx"]) if cat_match is not None else None,
                "catalog_train_count": int(cat_match["train_count"]) if cat_match is not None else None,
                "n_tracks": len(t1),
                "seed_artist_share_10": round(sum(1 for a in arts10 if a == seed_art_norm) / 10.0, 4),
                "seed_artist_share_30": round(sum(1 for a in arts30 if a == seed_art_norm) / len(arts30), 4),
                "artist_div_10": round(len(set(arts10)) / 10.0, 4),
                "artist_div_30": round(len(set(arts30)) / len(arts30), 4),
                "max_same_artist_10": int(max(c10.values())),
                "max_same_artist_30": int(max(c30.values())),
                "repeat_call_overlap_20": round(repeat_overlap, 4),
                "atv_official_audio_ratio": round(atv_ratio, 4),
                "matched_catalog_count_20": len(nov_bits),
                "matched_novelty_bits_20": round(float(np.mean(nov_bits)), 3) if nov_bits else None,
                "tracks": t1,
            }
            audits.append(rec)
            print(
                f"  [{bucket:14s}] {seed_yt_artist} - {seed_yt_title[:24]:24s} | "
                f"in_cat={'YES' if cat_match else 'NO ':3s} | seedArt@30={rec['seed_artist_share_30']:.0%} "
                f"ArtDiv@10={rec['artist_div_10']:.2f} MaxArt@10={rec['max_same_artist_10']} "
                f"Overlap={rec['repeat_call_overlap_20']:.0%} ATV={rec['atv_official_audio_ratio']:.0%}"
            )
            time.sleep(0.3)
        except Exception as e:
            print(f"[ERR] {query_str}: {e}")

    summary = {
        "n_seeds_audited": len(audits),
        "n_in_catalog": sum(1 for a in audits if a["catalog_track_idx"] is not None),
        "mean_seed_artist_share_10": round(float(np.mean([a["seed_artist_share_10"] for a in audits])), 4),
        "mean_seed_artist_share_30": round(float(np.mean([a["seed_artist_share_30"] for a in audits])), 4),
        "mean_artist_div_10": round(float(np.mean([a["artist_div_10"] for a in audits])), 4),
        "mean_artist_div_30": round(float(np.mean([a["artist_div_30"] for a in audits])), 4),
        "mean_max_same_artist_10": round(float(np.mean([a["max_same_artist_10"] for a in audits])), 3),
        "mean_max_same_artist_30": round(float(np.mean([a["max_same_artist_30"] for a in audits])), 3),
        "mean_repeat_call_overlap_20": round(float(np.mean([a["repeat_call_overlap_20"] for a in audits])), 4),
        "mean_atv_ratio": round(float(np.mean([a["atv_official_audio_ratio"] for a in audits])), 4),
        "mean_matched_novelty_bits_20": round(
            float(np.mean([a["matched_novelty_bits_20"] for a in audits if a["matched_novelty_bits_20"] is not None])),
            3,
        ),
        "cross_seed_repeated_tracks": sum(1 for c in global_track_freq.values() if c >= 2),
        "total_unique_tracks_across_radios": len(global_track_freq),
    }
    print("\n=== LIVE YOUTUBE MUSIC RADIO AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    (RES_DIR / "ytm_live_audit.json").write_text(
        json.dumps({"summary": summary, "audits": audits}, indent=2)
    )


if __name__ == "__main__":
    main()
