"""Speaker-step accuracy on recordings with known speakers (VoxConverse shards unpacked by vox_extract.py).

  python scripts/lab/diar.py <set dir> --label NAME [--embedding FILE] [--count oracle|auto] [--threshold X]
                             [--shift 0.1] [--threads 4] [--limit 16] [--seconds 180] [--speakers 1-6]

Scores the turns the app would use (app.speakers.turns), on 10 ms frames where exactly one reference speaker talks:
  wrong  = share of that time given to another speaker (best one-to-one matching of found and real speakers)
  missed = share of that time with no speaker found
  count  = found speakers minus real speakers"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.speakers import Speakers, turns  # noqa: E402
from app.transcription import decode  # noqa: E402

full_speed()

FRAME = 0.01


def frames(segments, n, names):
    grid = np.zeros((len(names), n), bool)
    for start, end, who in segments:
        grid[names.index(who), int(start / FRAME):int(end / FRAME)] = True
    return grid


def score(ref, hyp, seconds):
    n = int(seconds / FRAME)
    rn, hn = sorted({k for *_, k in ref}), sorted({k for *_, k in hyp})
    r, h = frames(ref, n, rn), frames(hyp, n, hn) if hn else np.zeros((0, n), bool)
    single = r.sum(0) == 1
    total = int(single.sum())
    overlap = np.array([[int((h[i] & r[j] & single).sum()) for j in range(len(rn))] for i in range(len(hn))]).reshape(len(hn), len(rn))
    best = {0: 0}  # set of used reference speakers -> most frames matched
    for i in range(len(hn)):
        nxt = dict(best)
        for mask, got in best.items():
            for j in range(len(rn)):
                if not mask >> j & 1:
                    key = mask | 1 << j
                    nxt[key] = max(nxt.get(key, 0), got + int(overlap[i, j]))
        best = nxt
    right = max(best.values())
    labelled = int((h.any(0) & single).sum()) if hn else 0
    return {"speech": total * FRAME, "wrong": (labelled - right) * FRAME, "missed": (total - labelled) * FRAME,
            "count": len(hn) - len(rn), "real": len(rn)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("set")
    p.add_argument("--label", required=True)
    p.add_argument("--embedding", default="models/speakers/embedding.onnx")
    p.add_argument("--count", default="auto")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--shift", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--speakers", default="1-6")
    p.add_argument("--shortest", type=float, default=1.0)
    a = p.parse_args()
    folder = ROOT / a.set
    refs = json.loads((folder / "refs.json").read_text())
    low, high = map(int, a.speakers.split("-"))
    s = Speakers({"speakers": {"segmentation": "models/speakers/segmentation.onnx", "embedding": a.embedding,
                               "threshold": a.threshold, "threads": a.threads, "shift": a.shift}})
    rows, spent, heard = [], 0.0, 0.0
    for name in sorted(refs):
        ref = [(x, min(y, a.seconds), k) for x, y, k in refs[name] if x < a.seconds]
        real = len({k for *_, k in ref})
        if not low <= real <= high:
            continue
        audio = decode(folder / f"{name}.bin", 4 * 3600)[:int(a.seconds * 16000)]
        t = time.time()
        raw = s.raw(audio, real if a.count == "oracle" else None)
        spent, heard = spent + time.time() - t, heard + len(audio) / 16000
        rows.append({"name": name, **score(ref, turns(raw, a.shortest), len(audio) / 16000),
                     "raw": raw, "ref": ref, "seconds": len(audio) / 16000})  # kept so that tidying rules can be compared later
        if len(rows) >= a.limit:
            break
    speech = sum(r["speech"] for r in rows)
    out = {"label": a.label, "recordings": len(rows), "speech_min": round(speech / 60, 1),
           "wrong_pct": round(100 * sum(r["wrong"] for r in rows) / speech, 2),
           "missed_pct": round(100 * sum(r["missed"] for r in rows) / speech, 2),
           "count_exact": sum(r["count"] == 0 for r in rows), "count_over": sum(r["count"] > 0 for r in rows),
           "count_under": sum(r["count"] < 0 for r in rows), "rtf": round(spent / heard, 3),
           "args": {k: v for k, v in vars(a).items() if k not in ("set", "label")}, "rows": rows}
    target = ROOT / "runtime" / "lab" / "diar" / "out"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{a.label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "args")}))


if __name__ == "__main__":
    main()
