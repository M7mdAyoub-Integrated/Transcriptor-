"""What the reader sees: the share of transcribed words printed under the right speaker, through the real engine.

  python scripts/lab/diar_engine.py <set dir> --label NAME [--count oracle|auto] [--limit 10] [--seconds 240]
                                    [--speakers 2-4] [--no-cuts]

Each stretch of speech the engine transcribes gets one speaker (app.speakers.speaker). Its words are spread evenly
over the stretch; a word counts when the speaker printed for it is the reference speaker at that moment (only moments
where exactly one reference speaker talks are counted). Found and real speakers are matched one-to-one in the way
that favours the result most. Stop the app first: the graphics card holds one large model."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import speakers as who  # noqa: E402
from app.config import full_speed  # noqa: E402
from app.transcription import Engine, decode  # noqa: E402

full_speed()


def at(moment, ref):
    talking = {k for a, b, k in ref if a <= moment < b}
    return next(iter(talking)) if len(talking) == 1 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("set")
    p.add_argument("--label", required=True)
    p.add_argument("--count", default="auto")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--seconds", type=float, default=240)
    p.add_argument("--speakers", default="2-4")
    p.add_argument("--no-cuts", action="store_true")
    a = p.parse_args()
    folder = ROOT / a.set
    refs = json.loads((folder / "refs.json").read_text())
    low, high = map(int, a.speakers.split("-"))
    engine, diarizer = Engine(), who.Speakers()
    engine.load()
    rows = []
    for name in sorted(refs):
        ref = [(x, min(y, a.seconds), k) for x, y, k in refs[name] if x < a.seconds]
        real = sorted({k for *_, k in ref})
        if not low <= len(real) <= high:
            continue
        audio = decode(folder / f"{name}.bin", 4 * 3600)[:int(a.seconds * 16000)]
        t = time.time()
        turns = diarizer.turns(audio, len(real) if a.count == "oracle" else None)
        t_speakers = time.time() - t
        segments = engine.segments(audio, cuts=() if a.no_cuts else who.changes(turns))
        pairs = {}  # (found speaker, real speaker) -> words
        for start, end, lines in segments:
            words, found = len(" ".join(lines).split()), who.speaker(start, end, turns)
            for n in range(words):
                truth = at(start + (n + 0.5) * (end - start) / words, ref)
                if truth is not None:
                    pairs[found, truth] = pairs.get((found, truth), 0) + 1
        best = {0: 0}
        for found in sorted({f for f, _ in pairs}, key=str):
            nxt = dict(best)
            for mask, got in best.items():
                for j, truth in enumerate(real):
                    if not mask >> j & 1:
                        nxt[mask | 1 << j] = max(nxt.get(mask | 1 << j, 0), got + pairs.get((found, truth), 0))
            best = nxt
        total = sum(pairs.values())
        rows.append({"name": name, "real": len(real), "found": len({k for *_, k in turns}), "words": total,
                     "right": max(best.values()), "speakers_s": round(t_speakers, 1), "audio_s": len(audio) / 16000,
                     "text": " ".join(line for _, _, lines in segments for line in lines)})
        print({k: v for k, v in rows[-1].items() if k != "text"}, flush=True)
        if len(rows) >= a.limit:
            break
    words = sum(r["words"] for r in rows)
    out = {"label": a.label, "recordings": len(rows), "words": words,
           "right_pct": round(100 * sum(r["right"] for r in rows) / words, 2),
           "count_exact": sum(r["found"] == r["real"] for r in rows),
           "speakers_rtf": round(sum(r["speakers_s"] for r in rows) / sum(r["audio_s"] for r in rows), 3),
           "args": vars(a), "rows": rows}
    if (folder / "texts.json").exists():  # word error rate, to see whether cutting at speaker changes costs accuracy
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from common import lev, normalize
        texts = json.loads((folder / "texts.json").read_text(encoding="utf-8"))
        pairs = [(normalize(texts[r["name"]]).split(), normalize(r["text"]).split()) for r in rows]
        out["wer_pct"] = round(100 * sum(lev(ref, hyp) for ref, hyp in pairs) / sum(len(ref) for ref, _ in pairs), 2)
    target = ROOT / "runtime" / "lab" / "diar" / "out"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{a.label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "args")}))


if __name__ == "__main__":
    main()
