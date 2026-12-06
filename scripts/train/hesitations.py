"""Put the hesitation sounds the app writes back into the training text.

Typed captions never contain hesitation sounds (آآ, ااا, امم...): train.jsonl has none in 75,730 words. Run r1, trained
on them, learned to leave them out (hes/k 1.4 -> 0.0 on the test windows during training), and the user wants them kept.

  decode  decodes every training window with the untouched add-on through the app's own decoder and saves its text,
          one line per window, as it goes (run it again to go on after a stop). A window that runs past --limit
          seconds ends the run; the next run marks it stuck and skips it. Greedy with the app's temperature fallback
          by default (about 1-2 s per window); --beam 5 is exactly the app. App environment, app stopped:
            .venv\\Scripts\\python.exe scripts\\train\\hesitations.py decode
  build   lines each caption up with the add-on's text (word alignment on normalize()d words) and puts every
          hesitation sound the add-on wrote back into the caption at that place, in the add-on's spelling. Caption
          words are never changed or removed. Writes train_hes.jsonl next to train.jsonl. Any environment:
            .venv\\Scripts\\python.exe scripts\\train\\hesitations.py build
Then train on it: train.py --train runtime\\lab\\train_cache\\train_hes.jsonl ...
"""
import argparse
import faulthandler
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (APP_ADDON, CACHE, HESITATION, ROOT, align, full_speed, gpu_lock, key, need_gpu,  # noqa: E402
                    normalize, read_jsonl, setup_console, write_jsonl)

HYPS = CACHE / "addon_hyp.jsonl"


def decode(a):
    rows = read_jsonl(a.train)
    started, done, stuck = set(), set(), set()
    if a.hyps.exists():
        for line in a.hyps.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            (stuck if d.get("stuck") else done if "text" in d else started).add(d["key"])
    out = a.hyps.open("a", encoding="utf-8")

    def write(d):
        out.write(json.dumps(d, ensure_ascii=False) + "\n")
        out.flush()

    for k in sorted(started - done - stuck):
        print(f"window {k} was running when the last run ended: marked stuck, skipped", flush=True)
        write({"key": k, "stuck": True})
        stuck.add(k)
    todo = [r for r in rows if key(r) not in done and key(r) not in stuck]
    print(f"{len(todo)} windows to decode, {len(done)} done, {len(stuck)} stuck", flush=True)
    if not todo:
        return
    sys.path.insert(0, str(ROOT / "backend"))
    from app.transcription import Decoder  # the app's decoder: same features, prompt and suppressed tokens
    with gpu_lock():
        need_gpu(4.0, a.force)
        t0 = time.perf_counter()
        dec = Decoder(a.model, "cuda", "float16", beam_size=a.beam)
        print(f"{a.model} loaded in {time.perf_counter() - t0:.0f}s; beam {a.beam}, fallback "
              f"{'on' if a.retry else 'off'}", flush=True)
        t0 = time.perf_counter()
        for n, r in enumerate(todo, 1):
            write({"key": key(r), "start": True})
            audio = np.load(r["audio"])
            faulthandler.dump_traceback_later(a.limit, exit=True)
            t = time.perf_counter()
            lines, _ = dec.decode(dec.encode(audio), "ar", retry=a.retry)
            faulthandler.cancel_dump_traceback_later()
            write({"key": key(r), "text": " ".join(lines), "time": round(time.perf_counter() - t, 3)})
            if n % 100 == 0 or n == len(todo):
                spent = time.perf_counter() - t0
                print(f"  {n}/{len(todo)} {spent:.0f}s (~{spent / n * (len(todo) - n) / 60:.0f} min left)", flush=True)


def words(text):
    """normalize()d words of text, each with the index of the text token it comes from."""
    out = []
    for i, t in enumerate(text.split()):
        out += [(w, i) for w in normalize(t).split()]
    return out


def put_back(caption, hyp):
    """-> (caption with hyp's hesitation sounds inserted, number inserted). A hesitation counts where the alignment
    has it as an extra word (I) or opposite a caption word (S): the caption word stays and the sound goes before it."""
    toks, htoks = caption.split(), hyp.split()
    cw, hw = words(caption), words(hyp)
    before = {}  # caption token index -> sounds to put before it (len(toks) = at the end)
    k = j = 0
    for op, _, h in align([w for w, _ in cw], [w for w, _ in hw]):
        if op in "IS" and HESITATION.fullmatch(h):
            sound = re.sub(r"[^\w]", "", htoks[hw[j][1]]) or h  # the add-on's own spelling, without punctuation
            before.setdefault(cw[k][1] if k < len(cw) else len(toks), []).append(sound)
        k += op != "I"
        j += op != "D"
    if not before:
        return caption, 0
    out = []
    for i, t in enumerate(toks):
        out += before.get(i, []) + [t]
    out += before.get(len(toks), [])
    return " ".join(out), sum(map(len, before.values()))


def build(a):
    rows = read_jsonl(a.train)
    hyps, stuck = {}, set()
    for line in a.hyps.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if "text" in d:
            hyps[d["key"]] = d["text"]
        elif d.get("stuck"):
            stuck.add(d["key"])
    out, changed, added, heard, missing, nwords, odd = [], 0, 0, 0, 0, 0, 0
    for r in rows:
        nwords += len(normalize(r["text"]).split())
        h = hyps.get(key(r))
        if h is None:
            missing += 1
            out.append(r)
            continue
        n = sum(bool(HESITATION.fullmatch(w)) for w in normalize(h).split())
        heard += n
        if n > max(3, r["dur"] / 3):  # more than one every 3 s: a decoding loop, not speech; leave the caption alone
            odd += 1
            out.append(r)
            continue
        text, n = put_back(r["text"], h)
        if n:
            changed += 1
            added += n
            r = {**r, "text": text}
        out.append(r)
    write_jsonl(a.out, out)
    print(f"{len(rows)} windows, {nwords} caption words; the add-on wrote {heard} hesitation sounds; {added} put back "
          f"in {changed} windows ({1000 * added / max(nwords, 1):.1f} per 1000 words); "
          f"{odd} windows left alone (too many sounds: a loop); {missing} windows without add-on text "
          f"({len(stuck)} stuck)\nwrote {a.out}")


def main():
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("decode", help="decode the training windows with the untouched add-on")
    d.add_argument("--train", type=Path, default=CACHE / "train.jsonl")
    d.add_argument("--hyps", type=Path, default=HYPS)
    d.add_argument("--model", type=Path, default=APP_ADDON)
    d.add_argument("--beam", type=int, default=1)
    d.add_argument("--no-retry", dest="retry", action="store_false",
                   help="skip the app's temperature fallback (faster, but a decoding loop can slip through)")
    d.add_argument("--limit", type=int, default=180, help="seconds one window may take")
    d.add_argument("--force", action="store_true", help="run although little GPU memory is free")
    b = sub.add_parser("build", help="write train_hes.jsonl")
    b.add_argument("--train", type=Path, default=CACHE / "train.jsonl")
    b.add_argument("--hyps", type=Path, default=HYPS)
    b.add_argument("--out", type=Path, default=CACHE / "train_hes.jsonl")
    a = p.parse_args()
    if a.mode == "decode":
        full_speed()
        decode(a)
    else:
        build(a)


if __name__ == "__main__":
    main()
