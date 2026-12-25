# NextTrack: phone app audit and v8 plan

25 Dec 2026. Audited: `web/` at `?v=7`.

> **State at 15:44:** the patch is already applied in `web/` (not by this audit; the files match it exactly). `deploy_gh/` is still `?v=7`. **`web/data/meta.json` has no `data_version` yet. Run the stamp in section 9 before deploying**, or phones could keep old model files forever.

**The P0 work and the core P1 work below are already built and tested in a scratch copy.** The result is [`docs/app_v8.patch`](app_v8.patch), 9 files, verified to apply cleanly to `?v=7`. Section 9 has the ship steps.

## 1. What matters most

| # | Finding | Evidence | Fix |
|---|---|---|---|
| 1 | **The new song picker in Sync does not work on a phone.** Its results open behind the tab bar. A tap on a result hits the tab bar. | At 360 px, results start at y=674 and the bar at y=681. 5 songs searched and tapped, **0 added**. | Results in the page flow, picker first. 5 of 5 added. In patch. |
| 2 | **Skip and Like do not change the queue.** | Queue identical after a skip and a like. | Live steering with Undo. In patch. |
| 3 | **Play all on YouTube is missing for Global lists.** | 2 of 30,000 Global songs have a video ID. All 3,152 Hindi and Marathi songs do. | Look up IDs offline. 38 of 40 matched in a trial. Section 6. |
| 4 | **Daily opens are slow and the app is dead offline.** GitHub Pages caches for only 10 minutes. | Ready in 1,342 ms (4x slower CPU, 150 ms latency). Offline: browser error page. | Service worker. Ready in 781 ms, first paint 56 ms, works offline. In patch. |
| 5 | **A retrained model can be mixed with old files.** The `?v=` on data files uses song counts only. | Same counts give the same URL, so a browser can pair a new `catalog.json` with an old `.bin`. With a service worker this would be permanent. | `data_version` hash. In patch; needs the export step in section 9. |
| 6 | **YouTube links fail in the main search box.** | "No match in the catalog", then offers to look up the URL on iTunes. | "Start radio from this link". In patch. |

**Do not ship a network-first service worker for the whole shell.** That was the original idea, and I measured it. It adds a network round trip before anything appears. Inside the 10-minute cache window it was slower than having no service worker at all (802 ms against 625 ms). The patch answers from the phone first, checks for a newer version, and reloads if there is one.

## 2. How this was tested

Headless Chrome with touch input at 360x740 and 390x844. Network latency and bandwidth (150 ms, 9 Mbps) were set in the local server, because DevTools throttling does not cover service worker requests. "4x" means Chrome's 4x CPU slowdown, a rough stand-in for a mid-range phone. The machine was shared, so compare numbers within one row, not across tables.

**Not tested, needs a real phone:** the on-screen keyboard, iOS Safari, lock-screen controls, installing to the home screen, Android's share sheet, and what the YouTube Music app does with a temporary playlist.

## 3. First use and phone ergonomics

| Problem | Detail | Status |
|---|---|---|
| Picker hidden behind the dock | See finding 1. With the mini-player open and a short viewport, 0 result rows are visible. | Patch |
| Nothing says what to do after adding songs | "Build Daily Mixes" was 299 px above the top of the screen while adding. The toast covered the search box. | Patch: the summary card sits under the picker and counts down ("Add 1 more for Discover Weekly, 2 for Daily Mixes") |
| Each pick closed the results | Adding 5 songs meant 5 full searches. | Patch: the row changes to "Added", results and focus stay |
| The start screen disappears for good | After the first radio, the only way back was "Clear this radio" inside a menu. Tapping the logo or Radio did nothing. | Patch: tap Radio again for the top, then the start screen, with a "Back to ..." button |
| Rarity bars carry little information | The user read them as signal strength. They also barely vary within a list: from popular songs 65% of rows show 1 bar; from random catalog songs 58% show all 4. The "now playing" icon is also three amber bars. | Patch: bars and legend removed. The song menu says "Well known" or "Rare". The dial still shows the spread. |
| First song starts too low | y=518 of 740. With the player open, one row was visible. | Patch: settings chips (`θ 0.45`, `2 per artist`) removed, first song at y=466. |
| The Radio dial looks draggable but is a link | A tap leaves the page for Tune. | P1-C |
| Adding a second seed is hidden | Only through a small `+` in search results or the song menu. | P1-C |
| Player and tabs use 165 px (22% of a 740 px screen) | The lower player row holds one status line and one link. | P1-D |

No horizontal overflow on any tab at 360 or 390 px. Tap targets are at least 44 px, except two inline text links and the switches, whose whole row is tappable.

## 4. Instant steering (in patch)

**What the user sees.** Tap Skip in the first 10 seconds: the next song starts, changed rows fade in, kept rows slide to their new place, and a toast says `Less Linkin Park · 9 new next` with **Undo**. Tap Like: `More like this · 3 new next`. Songs already heard never move.

**Rules**

- An early skip counts -1. A skip after 10 seconds counts -0.4 and shows no toast, because it often means "heard enough". Like counts +1.
- Each older vote counts 15% less. The last 12 votes are kept, in memory only. A new radio starts clean.
- The toast names the artist only if that artist was in the upcoming queue and is now gone. The number is a real count of changed songs.
- The LinTS bandit still gets its reward. It picks the discovery level; steering picks the songs.

**How it works.** Votes are added to the candidate scores after the discovery step and before the MMR pass:

```js
adj[j] += g * (0.4 * zscore(cosine(candidate, voted)) + sameArtist); // skip: 4, like: 1.2
```

`recommendTracks` also takes `head`, the songs already heard. They stay in place and still count toward the artist, album and gap limits.

**Checks**

| Check | Result |
|---|---|
| No votes gives exactly today's queue | 200/200 radios; 30/30 for Discover Weekly and for Blend |
| Heard songs stay in place | 800/800 |
| Upcoming songs replaced, of 21 | 1 skip: 5.4. 3 skips: 12.1. 1 like: 3.5 |
| Songs left by the skipped artist (80 radios per scene) | 0 on average in all three scenes |
| Time to rebuild | about 3 ms on desktop |

Two design points came out of testing:

- **Similarity must be standardised within the pool.** With raw cosine, one skip replaced 9.9 Hindi songs but 4.8 Global songs, and up to all 22. Standardised: 6.1 Global, 4.9 Hindi, 5.8 Marathi.
- **The artist term must be strong.** With a weak one, skipping "Numb" swapped one Linkin Park song for another.

**Limits.** These numbers show that the queue moves, not that listeners prefer the result. The strengths are hand-set; check them against session data from the algorithm work. The song after a skip changes about two times in three, so its preloaded preview is often wasted and the next one takes about 0.4 s to find.

**Next (P1-B).** Add "Less like this" to the song menu: `steerQueue({ i, w: -1 }, STATE.canon[i])`. The second argument already blocks an artist for the session. It currently steers only from the playing song in the Radio list, so give it an index argument first. Mixes are not steered yet.

## 5. Playback

| Problem | Status |
|---|---|
| Hands-free play stopped for good after one failed iTunes lookup (tested with a 403) | Patch: waits 3, 6, 9 s and moves on |
| Skip on the last song recorded a new negative vote every tap (5 taps, 5 votes, skip rate 67%) | Patch: 0 votes |
| The lock-screen Pause button started playback if already paused | Patch: separate play and pause |
| No Previous or seek on the lock screen | Patch: added. Previous restarts the song first |
| Previews are looked up again on every visit | P1-E |

Preview hit rate in a small sample: 10 of 12 regional, 10 of 12 Global, typically about 0.4 s each.

## 6. Handoff to YouTube Music

**Best option: real video IDs for every Global song (P1-A).** This turns on "Play all", direct song links and real covers together. No app code changes, because the app already reads column 8 of `catalog.json`.

- **Trial:** 38 of 40 songs matched on exact artist and title (19/20 from the top 5,000, 19/20 from the rest), median 0.48 s each. All 30,000 take roughly 4 to 7 hours one at a time. Save progress and slow down on errors.
- **Do all 30,000, not just the hits.** At the Balanced setting, the top 5,000 cover 40% of recommended songs, 10,000 cover 56%, and 15,000 cover 68%. Go in popularity order so a partial run is still useful.
- **Size:** about 330 KB before compression.

```python
# src/resolve_global_vids.py (core; norm() = strip brackets and accents, lowercase)
for i in sorted(range(n_global), key=lambda i: -catalog[i][4]):
    if catalog[i][8]: continue
    artist, title = catalog[i][:2]
    for r in yt.search(f"{artist} {title}", filter="songs", limit=5):
        same_artist = any(norm(a["name"]) == norm(artist) for a in r["artists"])
        if r.get("videoId") and same_artist and norm(r["title"]).startswith(norm(title)):
            catalog[i][8] = r["videoId"]; break      # no match: leave empty, never guess
    checkpoint_every(200); time.sleep(0.3)
```

`startswith` can accept a live or remix version. Prefer an exact title when both are present.

**Play all.** `youtube.com/watch_videos?video_ids=...` still works: it redirects to a temporary `TLGG...` playlist. Whether the YouTube Music app opens that list needs a phone check. Label the button "Play all on YouTube" until then.

**Copy for TuneMyMusic or Soundiiz.** I found no documented text format for either. One plain `Artist - Title` per line, without the `1.` numbers used today, is the sensible choice. Try one list before promising it in the UI.

**Do not resolve IDs in the browser.** I know of no keyless YouTube search that allows it, and iTunes returns no YouTube IDs.

## 7. Home-screen app, offline and speed

**Opening the app, HTTP cache expired (the normal case for daily use)**

| | First paint | Ready, desktop CPU | Ready, 4x slower CPU |
|---|---|---|---|
| Today | 324-364 ms | 805 ms | 1,342 ms |
| Service worker in patch | 40-56 ms | 186 ms | 781 ms |

Opening offline works, with all 33,152 songs. The app appears well under 200 ms, but on a phone it is probably usable after 0.5 to 0.8 s. The rest is CPU time, mostly building the search tables (275 to 450 ms at 4x). Precomputing those at export is the next step (P2); a quick attempt to optimise them in the browser gained nothing.

**The first visit is still about 6.7 s at 9 Mbps** (6.6 MB compressed). A service worker cannot help there. P1-F: enable search once `catalog.json` (1.2 MB) arrives, and load the model files behind it.

**Updates.** The app opens from the phone, then checks `index.html` and `meta.json`. If either changed and nobody has touched the screen in the first 5 seconds, it reloads. Otherwise a toast offers **Reload**. Both paths are tested.

> With this service worker, `app.js?v=8` is kept forever. **Every deploy must change `?v=`**, or phones keep the old file. Use the stamp in section 9.

**Share from YouTube Music straight into NextTrack.** The patch adds a `share_target`, so on Android an installed NextTrack can appear in the share sheet and start a radio from the shared song. Opening the share URL works in tests. [iOS does not support this](https://caniuse.com/mdn-manifests_webapp_share_target), and [Android puts the link in `text`, not `url`](https://developer.chrome.com/docs/capabilities/web-apis/web-share-target), which the patch handles.

**Search.** Exact search is fast (5 ms at 4x). Typo search costs 26 to 55 ms at 4x and ran on nearly every key press. The patch runs it 180 ms after typing pauses: stalls over 50 ms while typing a 19-character query fell from 16 to 1. Trigram or word indexes are not needed; a word index I tried made the first typo search slower (85 to 232 ms).

## 8. Other bugs

**Fixed in the patch**

- Saved settings from before `?v=7` could hold Global and Blend together: the switch and chip said "Blended" while Blend did nothing. This is likely the state on the user's own phone.
- Pressing Enter twice in the picker added a different song ("Take on Me" by Bossa Nova Covers).
- Several links pasted at once into the picker added only the first.
- `/embed/` and `/live/` links were not recognised.
- `Song name https://youtu.be/...` failed if the video was unavailable. It now uses the name.

**Still open**

| Problem | Size |
|---|---|
| ListenBrainz sync replaces its songs with the last 100 plays each time, so older taste is lost. Merge instead, with fading counts. | P1 |
| Keyboard focus is lost after tapping a scene pill, because the pills are redrawn. Update `aria-pressed` in place. | P2 |
| Playlist links (`playlist?list=`) return nothing, with no explanation. | P2 |
| Titles in Devanagari do not match (tested with "खेळ मांडला"). Needs transliterated search keys. | P2 |
| Takeout import removes only the English word "Watched". | P2 |

**For the algorithm work.** 290 of 3,152 regional songs have a label as the artist ("Zee", "Sony Music India"), so the per-artist limit groups unrelated songs. 217 have titles over 45 characters. A Khel Mandala radio ranked "Natrang Marathi movie song..." by "Zee" first (no preview) and included a "Kids Planet" song.

Storage keys: keep the `vibeengine_*` names. Users never see them, and renaming risks losing likes.

## 9. Roadmap

### P0: ship now (in `app_v8.patch`)

Picker, steering, link radio, service worker and manifest, playback fixes, start screen, rarity bars, saved-settings fix.

```bash
# already applied in web/ on 25 Dec, 15:43. On a clean v7 copy, from the project root:
git apply docs/app_v8.patch                # adds sw.js, manifest, 4 icons
```

Then run this before **every** deploy. It covers finding 5 and the `?v=` rule:

```python
# src/stamp_release.py
import hashlib, json, pathlib, re
web = pathlib.Path(__file__).parent.parent / "web"
sha = lambda *names: hashlib.sha1(b"".join((web / n).read_bytes() for n in names)).hexdigest()[:10]
meta = json.loads((web / "data/meta.json").read_text())
meta["data_version"] = sha("data/catalog.json", "data/neighbors_idx.bin", "data/neighbors_w.bin", "data/emb_int8.bin")
(web / "data/meta.json").write_text(json.dumps(meta, indent=2))
page = (web / "index.html").read_text()
for name in ("app.js", "style.css"):
    page = re.sub(rf"{re.escape(name)}\?v=\w+", f"{name}?v={sha(name)}", page)
(web / "index.html").write_text(page)
```

Copy the new files (`sw.js`, `manifest.webmanifest`, `icon-*.png`) to `deploy_gh/` too.

**Check on the phone:** add 4 songs in Sync with the keyboard open; skip twice and undo once; lock the screen and use Pause and Next; add to the home screen; open in airplane mode; on Android, share a song from YouTube Music.

### P1: high impact

| | Item | Spec |
|---|---|---|
| A | Global video IDs | Section 6 |
| B | "Less like this", steering in Mixes | Section 4. Store a rebuild function with each list, so `steerQueue` works for any list |
| C | Tune on the Radio page | Replace the dial link with a three-way control using the existing `data-act="theta"` buttons. Add an `+ Add a song` chip that focuses search and makes the next pick call `add-seed` |
| D | One-row player | Move the YouTube Music link into the main row as an icon and the status into the artist line. Set the `106px` in `.has-player` to `64px`. Saves 42 px |
| E | Remember previews | Save `{songKey: [url, art, date]}` in `localStorage`, newest 500, 14 days. On an audio error, delete the entry and look it up once more |
| F | Faster first visit | Section 7 |

### P2: later

Search tables built at export. Recent radios. Share links that open a radio (`#radio?s=<songKey>`). Playlist link import. Devanagari search.
