"""Caption windows: pieces (at most 28 s) of a YouTube video whose typed Arabic captions really match its speech.

  D:\\transcript\\.venv\\Scripts\\python.exe -X utf8 scripts\\lab\\caption_windows.py <id> [<id> ...]

Input in D:\\transcript\\youtube: <id>.ar.captions.json ({"seconds", "cues": [{"start", "dur", "text"}]}) and the
audio <id>.m4a or <id>.mp3. For each video:
 1 transcript  youtube\\<id>.app.txt; when missing, the running app makes it (http://127.0.0.1:8080, loopback only):
               one job at a time, only while runtime\\jobs is empty, holding the lab GPU lock. The job's id and token
               go to runtime\\lab\\ytcorpus\\appjobs\\<id>.json before polling; a stopped run takes that job up again.
 2 offset      caption and app words are aligned (normalised words; words found once in each, in order, anchor it,
               difflib with autojunk off aligns between anchors, so a podcast's teaser is not paired with its repeat).
               Each app paragraph gives one estimate: the caption time of the word matched to one of its first three
               words minus the paragraph's time stamp. The offset is a robust median of those (the median of the
               estimates near their densest 3 s): how late the captions run, so audio time = caption time - offset.
               Matches more than a minute away from it are dropped.
 3 windows     consecutive cues merged up to 28 s, a cue never split, a new window after a caption gap over 1.5 s;
               moved by the offset; scored against the app words aligned to their caption words (app words no
               caption word has, at a window edge, count when they do not fit in the gap between windows):
               CER (letters, spaces left out) and WER, both after normalize(fold=True). keep: see KEEP below.
 4 output      runtime\\lab\\ytcorpus\\windows\\<id>.json
               {"id", "offset", "windows": [{"start", "end", "text", "cer", "keep"}]}, times in seconds of the audio.
 5 summary     one line per video: minutes, windows kept/total, kept minutes, median CER (all / kept), the share of
               app words no caption word matches (how much the captions trim), offset (+ anchors used).
"""
import bisect
import json
import re
import statistics
import sys
import time
from collections import Counter
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, ROOT, lev, normalize  # noqa: E402
from common import align as word_align  # noqa: E402

YT = ROOT / "youtube"
OUT = LAB / "ytcorpus" / "windows"
PENDING = LAB / "ytcorpus" / "appjobs"
JOBS = ROOT / "runtime" / "jobs"
APP = "http://127.0.0.1:8080"
AUDIO = (".m4a", ".mp3", ".webm", ".opus")
WAIT = 3600.0  # s to wait for an idle app or the lab GPU lock before skipping a video

MAX_LEN, MAX_GAP = 28.0, 1.5  # window length; a longer caption gap ends a window
WORD_SEC = 0.4  # about one spoken word; corrects an anchor on a paragraph's 2nd or 3rd word
BAND = 60.0  # a match whose times disagree by more than this after the offset is a repeat matched elsewhere
# KEEP: a window is kept when all of these hold. The numbers come from qMIrVVnKYUE, whose captions are close to
# word-for-word, so its windows show how far the app alone strays: CER median 0.11, 95% of windows under 0.21; app
# words with no caption word median 5%, 95% under 14%. JWY4QQQdxgo's cleaned captions: CER median 0.25, extra 20%.
KEEP_CER = 0.25  # letters (spaces left out): no more than the app's own errors on word-for-word captions
KEEP_EXTRA = 0.15  # app words with no caption word, per caption word: the captions left out little of what was said
#                    (fillers, repeats, asides). CER alone misses it: a dropped "يعني" costs 4 letters of ~300
KEEP_WER = 0.60  # words: a loose guard only, clitic spacing and spelling put the WER at about twice the CER
KEEP_TIME = 3.0  # s: a paragraph start inside the window lands this close to where the offset puts it (95% < 1.6 s)
KEEP_RATE = (0.5, 2.0)  # letters per second within this factor of the video's median: no long silence or untyped
#                         speech inside, no text squeezed into a cue that ends too early
KEEP_MIN = (1.0, 8)  # at least 1 s and 8 letters, and the app heard words there: speech, and a CER that means something

ANNOTATION = re.compile(r"\[[^\]]*\]|[♪♫]+|\((?:موسيقى|ضحك|ضحكات|تصفيق)\)")
STAMP = re.compile(r"(?:.*\s)?\[(\d+):(\d\d):(\d\d)\]")


# ---- inputs --------------------------------------------------------------------------------------------------------
def load_cues(vid):
    cap = json.loads((YT / f"{vid}.ar.captions.json").read_text(encoding="utf-8"))
    cues = []
    for c in sorted(cap["cues"], key=lambda c: float(c["start"])):
        text = " ".join(ANNOTATION.sub(" ", c["text"]).split())
        words = normalize(text, fold=True).split()
        if words:
            start = float(c["start"])
            cues.append({"start": start, "end": start + max(float(c["dur"]), 0.0), "text": text, "words": words})
    for a, b in zip(cues, cues[1:]):  # overlapping cues: each ends where the next begins
        if a["end"] > b["start"] > a["start"]:
            a["end"] = b["start"]
    seconds = float(cap.get("seconds") or (cues[-1]["end"] if cues else 0))
    return cues, seconds


def load_app(path):
    """The app's txt: blocks split by a blank line, '[hh:mm:ss]' (maybe after 'Speaker N') then the paragraph."""
    paras = []
    for block in re.split(r"\r?\n[ \t]*\r?\n", path.read_text(encoding="utf-8-sig").strip()):
        head, _, body = block.strip().partition("\n")
        m = STAMP.fullmatch(head.strip())
        if not m:
            raise ValueError(f"{path.name}: a paragraph without a time stamp ({head.strip()[:30]!r})")
        start = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        paras.append({"start": start, "words": normalize(body, fold=True).split()})
    return paras


def caption_side(cues):
    """Caption words with start/end times spread over their cue by letters; first[k] = first word of cue k."""
    w, s, e, first = [], [], [], []
    for c in cues:
        first.append(len(w))
        n, pos, dur = sum(len(x) + 1 for x in c["words"]) - 1, 0, c["end"] - c["start"]
        for x in c["words"]:
            w.append(x)
            s.append(c["start"] + dur * pos / n)
            e.append(c["start"] + dur * (pos + len(x)) / n)
            pos += len(x) + 1
    first.append(len(w))
    return SimpleNamespace(words=w, start=s, end=e, first=first)


def app_side(paras, seconds):
    """App words with their paragraph, place in it, and a rough time (spread over the paragraph by letters)."""
    stamp = [p["start"] + 0.5 for p in paras]  # the txt truncates stamps to the whole second
    w, para, index, t = [], [], [], []
    for p, x in enumerate(paras):
        nxt = stamp[p + 1] if p + 1 < len(paras) else max(seconds, stamp[p] + 1)
        dur, n, pos = min(max(nxt - stamp[p], 0.5), 60.0), sum(len(y) + 1 for y in x["words"]) or 1, 0
        for k, y in enumerate(x["words"]):
            w.append(y)
            para.append(p)
            index.append(k)
            t.append(stamp[p] + dur * pos / n)
            pos += len(y) + 1
    return SimpleNamespace(words=w, para=para, index=index, t=t, stamp=stamp)


# ---- alignment and offset ------------------------------------------------------------------------------------------
def robust_median(xs, width=3.0):
    """Median of the values near the densest stretch `width` wide: ignores a scattered majority of bad values."""
    xs = sorted(xs)
    best, span, j = 0, (0, 0), 0
    for i in range(len(xs)):
        while xs[i] - xs[j] > width:
            j += 1
        if i - j + 1 > best:
            best, span = i - j + 1, (j, i)
    mid = (xs[span[0]] + xs[span[1]]) / 2
    return statistics.median(x for x in xs if abs(x - mid) <= width)


def anchors_of(blocks, C, A):
    """{paragraph: (caption time - paragraph stamp, caption word)} from the caption word matched to one of the
    paragraph's first three words, inside a run of at least two matched words."""
    out = {}
    for i, j, n in blocks:
        if n >= 2:
            for d in range(n):
                p, k = A.para[j + d], A.index[j + d]
                if k <= 2 and p not in out:
                    out[p] = (C.start[i + d] - A.stamp[p] - k * WORD_SEC, i + d)
    return out


def offset_of(blocks, C, A):
    anchors = anchors_of(blocks, C, A)
    if len(anchors) >= 3:
        return robust_median([d for d, _ in anchors.values()]), anchors
    pairs = [C.start[i + d] - A.t[j + d] for i, j, n in blocks for d in range(n)]  # few paragraphs: rough times
    return (robust_median(pairs, 10.0) if pairs else 0.0), anchors


def increasing(pairs):
    """Longest run of (i, j) pairs rising in both (pairs sorted by i)."""
    tails, ends, back = [], [], [None] * len(pairs)
    for k, (_, j) in enumerate(pairs):
        p = bisect.bisect_left(ends, j)
        if p == len(ends):
            ends.append(j)
            tails.append(k)
        else:
            ends[p], tails[p] = j, k
        back[k] = tails[p - 1] if p else None
    out, k = [], tails[-1] if tails else None
    while k is not None:
        out.append(pairs[k])
        k = back[k]
    return out[::-1]


def match(a, b, i0=0, j0=0, depth=0):
    """Matching blocks [(i, j, length)] of word lists a, b, in order. Words found once in each, kept in order, anchor
    the alignment (patience diff), so a phrase never pairs with its repeat far away (a podcast's teaser: difflib breaks
    ties toward the earliest place); difflib (autojunk off) aligns the stretches between anchors."""
    if not a or not b:
        return []
    anchors = []
    if depth < 3 and min(len(a), len(b)) >= 40:
        ca, cb = Counter(a), Counter(b)
        where = {w: j for j, w in enumerate(b) if cb[w] == 1}
        anchors = increasing([(i, where[w]) for i, w in enumerate(a) if ca[w] == 1 and w in where])
    if not anchors:
        sm = SequenceMatcher(None, a, b, autojunk=False)
        return [(i0 + x, j0 + y, n) for x, y, n in sm.get_matching_blocks() if n]
    out, pi, pj = [], 0, 0
    for i, j in anchors + [(len(a), len(b))]:
        out += match(a[pi:i], b[pj:j], i0 + pi, j0 + pj, depth + 1)
        if i < len(a):
            out.append((i0 + i, j0 + j, 1))
        pi, pj = i + 1, j + 1
    return out


def align(C, A):
    """-> matching blocks [(caption word, app word, length)] in order, offset, anchors. Matches that disagree with
    the offset by more than BAND are dropped."""
    blocks = []
    for i, j, n in match(C.words, A.words):  # join touching blocks: anchors want runs of matched words
        if blocks and blocks[-1][0] + blocks[-1][2] == i and blocks[-1][1] + blocks[-1][2] == j:
            blocks[-1] = (blocks[-1][0], blocks[-1][1], blocks[-1][2] + n)
        else:
            blocks.append((i, j, n))
    offset, _ = offset_of(blocks, C, A)
    blocks = [b for b in blocks if abs(C.start[b[0]] - offset - A.t[b[1]]) <= BAND]
    offset, anchors = offset_of(blocks, C, A)
    return blocks, offset, anchors


def boundaries(blocks, n, m):
    """For each caption word boundary x (0..n), the app word boundaries [lo[x], hi[x]] it maps to. lo < hi where app
    words that no caption word has sit at x; inside unmatched stretches the mapping is proportional."""
    lo, hi = [m] * (n + 1), [0] * (n + 1)

    def put(x, y):
        lo[x], hi[x] = min(lo[x], y), max(hi[x], y)

    i = j = 0
    for a, b, size in blocks + [(n, m, 0)]:
        if a > i:
            for x in range(i, a + 1):
                put(x, j + round((x - i) * (b - j) / (a - i)))
        else:
            put(i, j)
            put(i, b)
        for d in range(size + 1):
            put(a + d, b + d)
        i, j = a + size, b + size
    return lo, hi


def trimmed_share(blocks, n, m):
    """Share of app words that no caption word matches or stands in for (as substitution) in the alignment."""
    paired, i, j = 0, 0, 0
    for a, b, size in blocks + [(n, m, 0)]:
        paired += min(a - i, b - j) + size
        i, j = a + size, b + size
    return 1 - paired / max(m, 1)


# ---- windows -------------------------------------------------------------------------------------------------------
def make_windows(cues):
    wins = []
    for k, c in enumerate(cues):
        w = wins[-1] if wins else None
        if w and c["start"] - cues[k - 1]["end"] <= MAX_GAP and max(w["end"], c["end"]) - w["start"] <= MAX_LEN:
            w["last"], w["end"] = k, max(w["end"], c["end"])
        else:
            wins.append({"first": k, "last": k, "start": c["start"], "end": c["end"]})
    return wins


def split_insert(js, A, gap, rate, left, right):
    """App words no caption word has, between two windows: those that do not fit in the gap spill over into the
    window before (the first ones) and the window after (the last ones). -> (to the left window, to the right)."""
    lens = [len(A.words[j]) for j in js]
    need = sum(lens) / rate
    over = max(0.0, need - max(gap, 0.0))
    if not left:
        edge = (0.0, need - over)
    elif not right:
        edge = (over, need)
    else:
        edge = (over / 2, need - over / 2)
    to_left, to_right, pos = [], [], 0
    for j, n in zip(js, lens):
        mid = (pos + n / 2) / rate
        if mid < edge[0]:
            to_left.append(j)
        elif mid > edge[1]:
            to_right.append(j)
        pos += n
    return to_left, to_right


def analyse(cues, paras, seconds):
    C, A = caption_side(cues), app_side(paras, seconds)
    blocks, offset, anchors = align(C, A)
    lo, hi = boundaries(blocks, len(C.words), len(A.words))
    wins = make_windows(cues)
    for w in wins:
        w["a0"], w["a1"] = C.first[w["first"]], C.first[w["last"] + 1]
        w["ref"] = C.words[w["a0"]:w["a1"]]
        w["text"] = " ".join(cues[k]["text"] for k in range(w["first"], w["last"] + 1))
        w["start"], w["end"] = w["start"] - offset, w["end"] - offset
        w["letters"] = sum(len(x) for x in w["ref"])
        w["rate"] = w["letters"] / max(w["end"] - w["start"], 0.1)
    rate = statistics.median([w["rate"] for w in wins if w["end"] - w["start"] >= 3] or [12.0])
    edges = [[] for _ in wins], [[] for _ in wins]  # spilled-over app words at each window's head, tail
    for k in range(len(wins) + 1):
        x = wins[k]["a0"] if k < len(wins) else len(C.words)
        if hi[x] > lo[x]:
            before = wins[k - 1]["end"] if k else 0.0
            after = wins[k]["start"] if k < len(wins) else max(seconds, before)
            to_left, to_right = split_insert(range(lo[x], hi[x]), A, after - before, rate, k > 0, k < len(wins))
            if k:
                edges[1][k - 1] = to_left
            if k < len(wins):
                edges[0][k] = to_right
    for k, w in enumerate(wins):
        core = range(hi[w["a0"]], max(hi[w["a0"]], lo[w["a1"]]))
        hyp = [A.words[j] for j in [*edges[0][k], *core, *edges[1][k]]]
        ref_l, hyp_l = "".join(w["ref"]), "".join(hyp)
        w["cer"] = lev(ref_l, hyp_l) / len(ref_l) if ref_l else None
        w["wer"] = lev(w["ref"], hyp) / len(w["ref"]) if w["ref"] else None
        w["extra"] = sum(op == "I" for op, _, _ in word_align(w["ref"], hyp)) / max(len(w["ref"]), 1)
        w["hyp"] = hyp
        w["time_err"] = [d - offset for d, i in anchors.values() if w["a0"] <= i < w["a1"]]
        dur = w["end"] - w["start"]
        w["why"] = ("long" if dur > MAX_LEN + 1e-6 else
                    "outside" if w["start"] < -0.5 or w["end"] > seconds + 1 else
                    "short" if dur < KEEP_MIN[0] or w["letters"] < KEEP_MIN[1] or not hyp else
                    "cer" if w["cer"] is None or w["cer"] > KEEP_CER else
                    "extra" if w["extra"] > KEEP_EXTRA else
                    "wer" if w["wer"] > KEEP_WER else
                    "time" if any(abs(e) > KEEP_TIME for e in w["time_err"]) else
                    "rate" if not KEEP_RATE[0] * rate <= w["rate"] <= KEEP_RATE[1] * rate else "")
        w["keep"] = not w["why"]
    stats = {"offset": offset, "anchors": len(anchors), "rate": rate,
             "trimmed": trimmed_share(blocks, len(C.words), len(A.words)),
             "matched": sum(n for _, _, n in blocks) / max(len(C.words), 1)}
    return wins, stats


# ---- the app -------------------------------------------------------------------------------------------------------
@contextmanager
def gpu_turn(timeout):
    """The lab's GPU lock (as common.gpu_lock: same file and byte), given up after `timeout` seconds of waiting."""
    import msvcrt
    LAB.mkdir(parents=True, exist_ok=True)
    f, deadline, told = open(LAB / "gpu.lock", "a+b"), time.monotonic() + timeout, False
    try:
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("the lab GPU lock stayed taken")
                if not told:
                    print("  waiting for the lab GPU lock...", flush=True)
                    told = True
                time.sleep(5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        f.close()


def wait_idle(client, timeout):
    """Until runtime\\jobs is empty and the app accepts work."""
    deadline, told = time.monotonic() + timeout, False
    while True:
        busy = JOBS.exists() and any(JOBS.iterdir())
        if not busy:
            h = client.get("/api/health").json()
            if h.get("accepting"):
                return
        if time.monotonic() > deadline:
            raise TimeoutError("the app stayed busy")
        if not told:
            print("  waiting for the app to be idle...", flush=True)
            told = True
        time.sleep(10)


def transcribe(vid, audio, wait):
    """Send the audio to the running app and save its txt as youtube\\<id>.app.txt. -> True when saved."""
    import httpx
    PENDING.mkdir(parents=True, exist_ok=True)
    pend, dest = PENDING / f"{vid}.json", YT / f"{vid}.app.txt"
    with httpx.Client(base_url=APP, timeout=httpx.Timeout(120.0, connect=10.0), trust_env=False) as c, gpu_turn(wait):
        job = json.loads(pend.read_text(encoding="utf-8")) if pend.exists() else None
        for attempt in range(2):
            if not job:
                wait_idle(c, wait)
                with audio.open("rb") as f:
                    r = c.post("/api/transcribe", data={"consent": "true", "timestamps": "true", "speakers": "off"},
                               files={"file": (audio.name, f, "application/octet-stream")},
                               timeout=httpx.Timeout(900.0, connect=10.0))
                if r.status_code != 202:
                    print(f"  app refused the upload: {r.status_code} {r.text[:150]}")
                    return False
                job = {"id": vid, "jobId": r.json()["jobId"], "token": r.json()["token"], "audio": audio.name,
                       "posted": time.strftime("%Y-%m-%d %H:%M:%S")}
                pend.write_text(json.dumps(job), encoding="utf-8")  # before polling: the result can't be lost
                print(f"  app job {job['jobId']} started ({audio.stat().st_size / 1e6:.0f} MB)", flush=True)
            else:
                print(f"  taking up app job {job['jobId']} again", flush=True)
            state, t0, down = None, time.monotonic(), 0.0
            head = {"Authorization": f"Bearer {job['token']}"}
            while True:
                try:
                    r = c.get(f"/api/jobs/{job['jobId']}/status", headers=head)
                    if r.status_code not in (200, 404):
                        raise httpx.HTTPStatusError(str(r.status_code), request=r.request, response=r)
                except httpx.HTTPError:  # the app is down or busy: keep trying for 10 minutes
                    down += 5
                    if down > 600:
                        print("  the app stopped answering; the job file is kept for a later run")
                        return False
                    time.sleep(5)
                    continue
                down = 0.0
                if r.status_code == 404:  # the app no longer knows the job (restarted, or it expired)
                    break
                s = r.json()
                state = s["state"]
                if state in ("completed", "failed", "cancelled", "expired"):
                    break
                time.sleep(5)
            if r.status_code == 404:
                pend.unlink(missing_ok=True)
                job = None
                if attempt == 0:
                    continue
                print("  the app lost the job twice; giving up on this video")
                return False
            ok = False
            if state == "completed":
                r = c.get(f"/api/jobs/{job['jobId']}/download", params={"format": "txt"}, headers=head)
                if r.status_code == 200 and r.content:
                    part = dest.with_name(dest.name + ".part")
                    part.write_bytes(r.content)
                    part.replace(dest)
                    ok = True
                    print(f"  app transcript saved ({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
                else:
                    print(f"  download failed: {r.status_code} {r.text[:150]}")
            else:
                err = (s.get("error") or {}).get("code")
                print(f"  app job ended {state}{f' ({err})' if err else ''}")
            c.delete(f"/api/jobs/{job['jobId']}", headers=head)
            pend.unlink(missing_ok=True)
            return ok
    return False


# ---- main ----------------------------------------------------------------------------------------------------------
def run(vid, wait):
    cap = YT / f"{vid}.ar.captions.json"
    if not cap.exists():
        print(f"{vid}: no {cap.name}")
        return
    app = YT / f"{vid}.app.txt"
    if not app.exists():
        audio = next((YT / f"{vid}{s}" for s in AUDIO if (YT / f"{vid}{s}").exists()), None)
        if not audio:
            print(f"{vid}: no app transcript and no audio")
            return
        print(f"{vid}: transcribing {audio.name} with the app", flush=True)
        if not transcribe(vid, audio, wait):
            return
    cues, seconds = load_cues(vid)
    paras = load_app(app)
    if not cues or not any(p["words"] for p in paras):
        print(f"{vid}: no caption or app words")
        return
    wins, st = analyse(cues, paras, seconds)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"id": vid, "offset": round(st["offset"], 2), "windows": [
        {"start": round(w["start"], 2), "end": round(w["end"], 2), "text": w["text"],
         "cer": None if w["cer"] is None else round(w["cer"], 3), "keep": w["keep"]} for w in wins]}
    part = OUT / f"{vid}.json.part"
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(OUT / f"{vid}.json")
    kept = [w for w in wins if w["keep"]]
    cers = [w["cer"] for w in wins if w["cer"] is not None]
    med = lambda xs: f"{statistics.median(xs):.2f}" if xs else "-"  # noqa: E731
    print(f"{vid}  {seconds / 60:5.1f} min  kept {len(kept)}/{len(wins)} windows, "
          f"{sum(w['end'] - w['start'] for w in kept) / 60:.1f} min  median CER {med(cers)} "
          f"(kept {med([w['cer'] for w in kept])})  app words without caption {st['trimmed']:.1%}  "
          f"offset {st['offset']:+.1f} s ({st['anchors']} anchors)", flush=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        return 2
    for vid in sys.argv[1:]:
        try:
            run(vid, WAIT)
        except Exception as e:  # noqa: BLE001  one bad video does not stop the others
            print(f"{vid}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
