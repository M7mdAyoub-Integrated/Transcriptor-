"""Collect Iraqi-Arabic speech that has captions typed by a person, from YouTube, for testing and training.

  find   --query Q [Q ...] [--lengths long,medium] [--max N]    add videos from YouTube searches (has-captions filter)
  find   --list URL [URL ...] [--max N]                         add the videos of channels or playlists
  check  [--limit N] [--ids FILE]       look at each new candidate: typed Arabic captions? Arabic speech? which dialect?
  rejudge                               apply the current rules again to what was checked, from the saved captions
  pick                                  list what passes, with hours per dialect
  fetch  [--limit N]                    download audio and captions of the videos that pass into D:\\transcript\\youtube

State (resumable) lives in runtime\\lab\\ytcorpus. Run with the yt-dlp environment, which the app does not use:
  runtime\\tools\\yt-dlp-env\\Scripts\\python.exe -X utf8 scripts\\lab\\yt_corpus.py <step> ...
A video passes when its uploaded Arabic captions are not YouTube's automatic text uploaded again (they use ة, which
YouTube's speech recognition never writes, and share under 85% of their words with the automatic track), the speech
is Arabic (not a translation), they cover the talk (>= 45 words a minute, >= 50% of its length), and the words lean
Iraqi (see DIALECT). When YouTube refuses requests (HTTP 429), check waits and retries, then stops; run it again later."""
import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from yt_dlp import YoutubeDL, parse_options

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "runtime" / "lab" / "ytcorpus"
CAPS = STATE / "captions"
DEST = ROOT / "youtube"
FILTER = {"long": "EgQYAigB", "medium": "EgQYAygB"}  # YouTube search: duration (>20 / 4-20 min) + subtitles

DIAC = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
FOLD = str.maketrans("أإآٱىةگچڤپ", "اااايهكجفب")
DIALECT = {  # words that mark a dialect, after folding (گ->ك, چ->ج, ة->ه, ى->ي, hamza seats -> ا)
    "iraqi": "هواي هوايه كلش شكو ماكو اكو هسه هسا شلون شنو شنهي شكد جان جانت جانوا جنت جنا هيج لعد بلكي وياك وياه "
             "وياها ويانا وياهم وياكم ويايه اكول يكول تكول نكول كتله كتلك كلت كال كالت كالوا يمعود اشو اغاتي خطيه حيل",
    "gulf": "ابغي يبغي تبغي نبغي وش ايش كذا واجد وايد الحين اللحين عشان زي",
    "egyptian": "عايز عاوز عايزه ازاي كده دلوقتي اوي بتاع بتاعت خالص ايوه النهارده انهارده مش",
    "levantine": "شو هلق كتير منيح بدي بدك بدو بدنا هيك تبع هون هنيك لكان مبارح",
    "msa": "الذي التي الذين سوف لقد ذلك تلك هؤلاء حيث ليس لم لن",
}
DIALECT = {k: set(v.split()) for k, v in DIALECT.items()}


def words(text):
    return re.findall(r"[\u0621-\u064a]+|[a-z]+", DIAC.sub("", text).translate(FOLD).lower())


def dialect_rates(ws):
    n, out = max(len(ws), 1), Counter()
    for w in ws:
        for name, marks in DIALECT.items():
            if w in marks or (len(w) > 3 and w[0] in "وف" and w[1:] in marks):
                out[name] += 1
    return {k: round(1000 * out[k] / n, 1) for k in DIALECT}


def lean(r):
    """Which dialect the words lean to: Iraqi only when its marks clearly outnumber the others'."""
    other = max(r["gulf"], r["egyptian"], r["levantine"])
    if r["iraqi"] >= 6 and r["iraqi"] >= 1.5 * other:
        return "iraqi"
    if r["iraqi"] >= 3 and r["iraqi"] >= other:
        return "iraqi-mixed"
    if other >= 3:
        return max(("gulf", "egyptian", "levantine"), key=r.get)
    return "msa" if r["msa"] >= 8 else "unclear"


TAA_MIN = 3.0  # word-final ة per 100 words: 36 of 40 re-uploaded automatic tracks had less, typed tracks 9.3 or more
BLOCK = ("429", "Too Many Requests", "confirm you", "not a bot")


def taa_rate(text):
    """Word-final ة per 100 Arabic words. People typing Arabic write ة; YouTube's speech recognition writes ه."""
    ws = re.findall(r"[ء-ي]+", DIAC.sub("", text))
    return round(100 * sum(w.endswith("ة") for w in ws) / max(len(ws), 1), 1)


def judge(r):
    """The verdict on a video whose typed Arabic captions were read."""
    if r["wpm"] < 45 or r["coverage"] < 0.5:
        return "captions too thin"
    if r.get("taa", TAA_MIN) < TAA_MIN:
        return "auto text uploaded again"  # no ة: machine text, even where YouTube shows no automatic track to compare
    if r["dialect"] not in ("iraqi", "iraqi-mixed"):
        return "other dialect"
    if (r.get("auto_overlap") or 0) >= 0.85:
        return "auto text uploaded again"
    return "pass"


class Blocked(Exception):
    """YouTube keeps refusing requests from this computer."""


def patient(fn, tries=3, wait=180):
    """Run fn(); when YouTube refuses (HTTP 429, 'confirm you're not a bot'), wait longer each time, then raise Blocked."""
    for t in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not any(b in str(e) for b in BLOCK):
                raise
            if t == tries:
                raise Blocked(str(e)[:120]) from e
            print(f"   YouTube refused a request; waiting {wait * t // 60} min", flush=True)
            time.sleep(wait * t)


def ydl(**extra):
    opts = parse_options(["--js-runtimes", "node", "--quiet", "--no-warnings", "--skip-download",
                          "--sleep-requests", "1", "--cache-dir", str(ROOT / "runtime" / "tools" / "yt-dlp-cache")]).ydl_opts
    return YoutubeDL({**opts, **extra})


def load(name):
    p = STATE / name
    out = []
    for x in (p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        try:
            out.append(json.loads(x))
        except ValueError:  # a line cut short when a run was stopped mid-write
            pass
    return out


def append(name, rec):
    with (STATE / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def find(a):
    seen = {c["id"] for c in load("candidates.jsonl")}
    sources = [("query", q, l) for q in a.query or [] for l in a.lengths.split(",")] + [("list", u, None) for u in a.list or []]
    with ydl(extract_flat="in_playlist", playlistend=a.max) as y:
        for kind, what, length in sources:
            url = ("https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": what, "sp": FILTER[length]})
                   if kind == "query" else what)
            try:
                res = patient(lambda: y.extract_info(url, download=False))
            except Blocked:
                print("YouTube keeps refusing; stopping. Run find again later.")
                break
            except Exception as e:  # noqa: BLE001
                print(f"! {what[:50]}: {str(e)[:120]}")
                continue
            if not res:  # yt-dlp printed why (e.g. the channel has no such tab)
                continue
            entries = list(res.get("entries") or [])
            if entries and entries[0].get("_type") == "playlist":  # a channel page: its tabs
                entries = [e for tab in entries for e in (tab.get("entries") or [])]
            new = 0
            for e in entries:
                vid, dur = e.get("id"), e.get("duration")
                if not vid or len(vid) != 11 or vid in seen or (dur is not None and dur < 240):
                    continue
                seen.add(vid)
                new += 1
                append("candidates.jsonl", {"id": vid, "title": e.get("title"), "channel": e.get("channel") or e.get("uploader"),
                                            "channel_id": e.get("channel_id"), "duration": dur, "source": what})
            print(f"{what[:60]:60} {length or '':6} found {len(entries):3} new {new:3}")


def json3(y, url):
    time.sleep(4)  # caption downloads are where YouTube refuses first, so they go slowly
    data = json.loads(y.urlopen(url).read().decode("utf-8"))
    out = []
    for e in data.get("events") or []:
        text = re.sub(r"\s+", " ", "".join(s.get("utf8", "") for s in e.get("segs") or [])).strip()
        if text:
            out.append({"start": e.get("tStartMs", 0) / 1000, "dur": (e.get("dDurationMs") or 0) / 1000, "text": text})
    return out


def check(a):
    done = {c["id"] for c in load("checked.jsonl")}
    todo = [c for c in load("candidates.jsonl") if c["id"] not in done]
    if a.ids:  # only these videos, in this order
        order = [x.strip() for x in Path(a.ids).read_text(encoding="utf-8").split() if x.strip()]
        by = {c["id"]: c for c in todo}
        todo = [by[x] for x in order if x in by]
    todo = todo[: a.limit]
    CAPS.mkdir(parents=True, exist_ok=True)
    print(f"to check: {len(todo)}", flush=True)
    with ydl() as y, (downloader() if a.fetch else nullcontext()) as dl:
        if dl:  # keepers from earlier runs first
            try:
                for r in keepers():
                    fetch_one(dl, r["id"])
            except Blocked as e:
                print(f"YouTube keeps refusing ({e}); stopping. Run check again later.")
                return
        for i, c in enumerate(todo, 1):
            try:
                rec = look(y, c)
            except Blocked as e:  # nothing is written for this video, so the next run checks it again
                print(f"YouTube keeps refusing ({e}); stopping after {i - 1}. Run check again later.")
                break
            except Exception as e:  # noqa: BLE001  (a private, removed or region-locked video)
                rec = {"id": c["id"], "source": c.get("source"), "verdict": "error", "reason": str(e)[:160]}
            append("checked.jsonl", rec)
            if dl and rec["verdict"] == "pass":
                try:
                    fetch_one(dl, c["id"])
                except Blocked as e:
                    print(f"YouTube keeps refusing ({e}); stopping after {i}. Run check again later.")
                    break
            if i % 10 == 0 or rec["verdict"] == "pass":
                print(f"{i:4}/{len(todo)} {c['id']} {rec['verdict']:24} {rec.get('dialect', ''):12} "
                      f"{round((rec.get('seconds') or 0) / 60):4} min | {(rec.get('channel') or '')[:25]} | "
                      f"{(rec.get('title') or '')[:40]}", flush=True)
            time.sleep(2)


def look(y, c):
    """Check one candidate. Requests: the watch page, then the typed captions, then the automatic track only when
    the typed text alone cannot rule the video out."""
    rec = {"id": c["id"], "source": c.get("source")}
    info = patient(lambda: y.extract_info(f"https://www.youtube.com/watch?v={c['id']}", download=False))
    subs, auto = info.get("subtitles") or {}, info.get("automatic_captions") or {}
    spoken = [k[:-5] for k in auto if k.endswith("-orig")]
    rec.update(title=info.get("title"), channel=info.get("channel"), channel_id=info.get("channel_id"),
               seconds=info.get("duration"), date=info.get("upload_date"), uploaded=sorted(subs), spoken=spoken)
    key = next((k for k in ("ar", *sorted(subs)) if k in subs and (k == "ar" or k.startswith("ar-"))), None)
    if not key:
        return {**rec, "verdict": "no typed Arabic captions"}
    if spoken and not any(s.startswith("ar") for s in spoken):
        return {**rec, "verdict": "translation", "reason": f"speech is {spoken}"}
    fmt = next((f for f in subs[key] if f.get("ext") == "json3"), None)
    cues = patient(lambda: json3(y, fmt["url"])) if fmt else []
    text = " ".join(x["text"] for x in cues)
    ws = words(text)
    span = (cues[-1]["start"] + cues[-1]["dur"] - cues[0]["start"]) if cues else 0
    rates = dialect_rates(ws)
    rec.update(track=key, words=len(ws), wpm=round(len(ws) / max(span / 60, 0.1)),
               coverage=round(span / max(info.get("duration") or 1, 1), 2), taa=taa_rate(text), auto_overlap=None,
               rates=rates, dialect=lean(rates))
    akey = next((k for k in ("ar-orig", "ar") if k in auto), None)
    afmt = next((f for f in auto[akey] if f.get("ext") == "json3"), None) if akey else None
    if afmt and judge(rec) == "pass":
        aw = Counter(words(" ".join(x["text"] for x in patient(lambda: json3(y, afmt["url"])))))
        hit = 0
        for w in ws:
            if aw[w] > 0:
                hit += 1
                aw[w] -= 1
        rec["auto_overlap"] = round(hit / max(len(ws), 1), 2)
    rec["verdict"] = judge(rec)
    (CAPS / f"{c['id']}.json").write_text(json.dumps(
        {"id": c["id"], "title": info.get("title"), "channel": info.get("channel"), "seconds": info.get("duration"),
         "url": f"https://www.youtube.com/watch?v={c['id']}", "track": f"{key}, uploaded by the channel (not auto-generated)",
         "cues": cues}, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def rejudge(_a=None):
    """Apply the current rules to the videos already checked, from their saved captions (no requests to YouTube)."""
    changed = 0
    for r in {r["id"]: r for r in load("checked.jsonl")}.values():
        p = CAPS / f"{r['id']}.json"
        if "words" not in r or not p.exists():
            continue
        new = {**r, "taa": taa_rate(" ".join(x["text"] for x in json.loads(p.read_text(encoding="utf-8"))["cues"]))}
        new["verdict"] = judge(new)
        if new != r:
            append("checked.jsonl", new)
            changed += 1
            if new["verdict"] != r["verdict"]:
                print(f"{r['id']} {r['verdict']} -> {new['verdict']} (ة {new['taa']} per 100 words)")
    print(f"re-judged: {changed} records updated")


def pick(_a=None):
    recs = {r["id"]: r for r in load("checked.jsonl")}  # the last check of a video wins
    verdicts = Counter(r["verdict"] for r in recs.values())
    print("verdicts:", dict(verdicts))
    keep = [r for r in recs.values() if r["verdict"] == "pass"]
    hours = Counter()
    for r in keep:
        hours[r["dialect"]] += (r.get("seconds") or 0) / 3600
    print("passing hours:", {k: round(v, 1) for k, v in hours.items()}, "videos:", len(keep))
    by = Counter()
    for r in keep:
        by[r.get("channel")] += (r.get("seconds") or 0) / 3600
    for ch, h in by.most_common(25):
        print(f"  {h:5.1f} h  {ch}")
    return keep


def keepers():
    return [r for r in {r["id"]: r for r in load("checked.jsonl")}.values() if r["verdict"] == "pass"]


def has_audio(vid):
    return any(p.suffix in (".m4a", ".webm", ".mp3", ".opus") for p in DEST.glob(f"{vid}.*"))


def downloader():
    DEST.mkdir(exist_ok=True)
    return ydl(skip_download=False, format="bestaudio[ext=m4a]/bestaudio", outtmpl=str(DEST / "%(id)s.%(ext)s"),
               download_archive=str(STATE / "fetched.txt"), noprogress=True)


def fetch_one(dl, vid):
    """Put a keeper's typed captions and audio in D:\\transcript\\youtube (captions first; the audio once)."""
    cap = DEST / f"{vid}.ar.captions.json"
    if not cap.exists():
        cap.write_bytes((CAPS / f"{vid}.json").read_bytes())
    if has_audio(vid):
        return
    time.sleep(2)
    try:
        patient(lambda: dl.download([f"https://www.youtube.com/watch?v={vid}"]))
    except Blocked:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"! {vid}: {str(e)[:120]}", flush=True)


def fetch(a):
    pick()
    with downloader() as dl:
        for r in keepers()[: a.limit]:
            try:
                fetch_one(dl, r["id"])
            except Blocked:
                print("YouTube keeps refusing; stopping. Run fetch again later.")
                break
    catalogue()


def catalogue():
    recs = {r["id"]: r for r in load("checked.jsonl") if r["verdict"] == "pass"}
    rows = []
    for vid, r in sorted(recs.items(), key=lambda kv: -(kv[1].get("seconds") or 0)):
        audio = next((p.name for p in DEST.glob(f"{vid}.*") if p.suffix in (".m4a", ".webm", ".mp3", ".opus")), "")
        rows.append({"id": vid, "minutes": round((r.get("seconds") or 0) / 60, 1), "dialect": r["dialect"],
                     "iraqi_marks_per_1000": r["rates"]["iraqi"], "caption_words": r["words"], "words_per_min": r["wpm"],
                     "overlap_with_auto": r["auto_overlap"], "taa_per_100_words": r.get("taa"), "audio": audio, "channel": r.get("channel"),
                     "title": r.get("title"), "url": f"https://www.youtube.com/watch?v={vid}"})
    with (DEST / "catalogue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    print(f"catalogue: {len(rows)} videos, {sum(x['minutes'] for x in rows) / 60:.1f} h, "
          f"audio for {sum(1 for x in rows if x['audio'])}")


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="step", required=True)
    f = sub.add_parser("find")
    f.add_argument("--query", nargs="+")
    f.add_argument("--list", nargs="+")
    f.add_argument("--lengths", default="long,medium")
    f.add_argument("--max", type=int, default=60)
    c = sub.add_parser("check")
    c.add_argument("--limit", type=int, default=10_000)
    c.add_argument("--ids", help="file of video ids to check, in order")
    c.add_argument("--fetch", action="store_true", help="also download the captions and audio of each keeper into youtube\\")
    sub.add_parser("rejudge")
    sub.add_parser("pick")
    g = sub.add_parser("fetch")
    g.add_argument("--limit", type=int, default=10_000)
    sub.add_parser("catalogue")
    a = p.parse_args()
    {"find": find, "check": check, "rejudge": rejudge, "pick": pick, "fetch": fetch, "catalogue": lambda _a: catalogue()}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
