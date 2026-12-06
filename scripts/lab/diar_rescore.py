"""Compare rules for tidying the diarizer's raw output into turns, on results saved by diar.py (no audio needed).

  python scripts/lab/diar_rescore.py runtime/lab/diar/out/<label>.json [more.json ...]

Rules:
  app      what app.speakers.turns does now
  merge    same speaker's pieces are joined first; a short turn then goes to the nearest neighbour
  nearest  a short piece takes the speaker of the nearest piece before anything is joined
  touch    as merge, but first a short piece that touches another speaker's piece, and is cut off from its own
           speaker by a pause, is given to the piece it touches"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.speakers import turns as app_turns  # noqa: E402
from diar import score  # noqa: E402


def joined(items):
    merged = []
    for start, end, who in items:
        if merged and merged[-1][2] == who:
            merged[-1][1] = end
        else:
            merged.append([start, end, who])
    return merged


def absorb(out, shortest):
    while len(out) > 1:
        i = min(range(len(out)), key=lambda n: out[n][1] - out[n][0])
        if out[i][1] - out[i][0] >= shortest:
            break
        before = out[i][0] - out[i - 1][1] if i else float("inf")
        after = out[i + 1][0] - out[i][1] if i + 1 < len(out) else float("inf")
        near = i - 1 if before <= after else i + 1
        out[near][0], out[near][1] = min(out[near][0], out[i][0]), max(out[near][1], out[i][1])
        del out[i]
    return out


def tidy(segments, shortest, rule, touching=0.15, pause=0.4):
    out = []
    for start, end, who in sorted(map(tuple, segments)):
        if out and start < out[-1][1]:
            if end <= out[-1][1]:
                continue
            start = out[-1][1] = (start + out[-1][1]) / 2
        if end > start:
            out.append([start, end, who])
    if rule == "nearest":
        return [tuple(x) for x in joined(absorb(out, shortest))]
    if rule == "touch":
        for i, (start, end, who) in enumerate(out):
            if end - start >= shortest:
                continue
            prev, nxt = (out[i - 1] if i else None), (out[i + 1] if i + 1 < len(out) else None)
            for other, same in ((nxt, prev), (prev, nxt)):
                if other is None or other[2] == who:
                    continue
                gap = other[0] - end if other is nxt else start - other[1]
                apart = float("inf") if same is None or same[2] != who else (start - same[1] if same is prev else same[0] - end)
                if gap <= touching and apart >= pause:
                    out[i][2] = other[2]
                    break
    out = joined(out)
    while len(out) > 1:
        i = min(range(len(out)), key=lambda n: out[n][1] - out[n][0])
        if out[i][1] - out[i][0] >= shortest:
            break
        before = out[i][0] - out[i - 1][1] if i else float("inf")
        after = out[i + 1][0] - out[i][1] if i + 1 < len(out) else float("inf")
        near = i - 1 if before <= after else i + 1
        out[near][0], out[near][1] = min(out[near][0], out[i][0]), max(out[near][1], out[i][1])
        del out[i]
        out = joined(out)
    return [tuple(x) for x in out]


for path in sys.argv[1:]:
    rows = json.loads(Path(path).read_text())["rows"]
    print(Path(path).stem)
    for rule in ("app", "merge", "nearest", "touch"):
        for shortest in (0.5, 1.0, 1.5):
            got = [score(r["ref"], app_turns(r["raw"], shortest) if rule == "app" else tidy(r["raw"], shortest, rule), r["seconds"])
                   for r in rows]
            speech = sum(g["speech"] for g in got)
            print(f"  {rule:8} shortest {shortest}: wrong {100 * sum(g['wrong'] for g in got) / speech:5.2f}%  "
                  f"missed {100 * sum(g['missed'] for g in got) / speech:5.2f}%")
