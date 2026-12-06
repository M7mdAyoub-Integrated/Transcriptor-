"""Counting speakers on whole recordings: cluster finely, then join speakers whose voice prints are alike.

  python scripts/lab/diar_merge.py run <set dir> --label NAME [--threshold 0.6] [--speakers 1-10] [--limit 99]
        runs the speaker step on whole recordings (speakers counted by it), keeps its raw output and one voice print
        per speaker found  ->  runtime/lab/diar/out/NAME.json
  python scripts/lab/diar_merge.py sweep NAME [NAME ...]
        tries joining rules on those results without running anything again

Same scoring as diar.py (wrong = single-speaker speech given to another speaker; count = speakers found - real)."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import full_speed  # noqa: E402
from app.speakers import Speakers, turns  # noqa: E402
from app.transcription import decode  # noqa: E402
from diar import score  # noqa: E402
from speaker_worker import same_voices, voice_prints  # noqa: E402

full_speed()
OUT = ROOT / "runtime" / "lab" / "diar" / "out"


def run(a):
    import sherpa_onnx as s
    folder = ROOT / a.set
    refs = json.loads((folder / "refs.json").read_text())
    low, high = map(int, a.speakers.split("-"))
    cfg = {"speakers": {"segmentation": "models/speakers/segmentation.onnx", "embedding": "models/speakers/embedding.onnx",
                        "threshold": a.threshold, "shift": 0.25, "threads": a.threads}}
    diarizer = Speakers(cfg)
    extractor = s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(
        model=str(ROOT / "models/speakers/embedding.onnx"), num_threads=2))
    rows, spent = [], 0.0
    for name in sorted(refs):
        real = len({k for *_, k in refs[name]})
        if not low <= real <= high:
            continue
        audio = decode(folder / f"{name}.bin", 4 * 3600)
        t = time.time()
        raw = diarizer.raw(audio, None)
        spent += time.time() - t
        rows.append({"name": name, "raw": raw, "ref": refs[name], "seconds": len(audio) / 16000,
                     "prints": {str(k): v for k, v in voice_prints(extractor, audio, raw).items()}})
        if len(rows) >= a.limit:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.label}.json").write_text(json.dumps({"label": a.label, "threshold": a.threshold, "rows": rows}))
    print(a.label, len(rows), "recordings", round(sum(r["seconds"] for r in rows) / 60), "minutes", "speaker step", round(spent), "s")


def joined(row, same, least):
    """least: a share of the recording's speech (0.01 = one per cent) below which a speaker is not kept apart"""
    if same is None:
        return row["raw"]
    prints = {int(k): v for k, v in row["prints"].items()}
    becomes = same_voices(prints, same, least * sum(seconds for _, seconds in prints.values()))
    return [(a, b, becomes.get(k, k)) for a, b, k in row["raw"]]


def sweep(a):
    for label in a.labels:
        data = json.loads((OUT / f"{label}.json").read_text())
        rows = data["rows"]
        print(label, "first clustering threshold", data["threshold"], "recordings", len(rows))
        for same, least in [(None, 0)] + [(x, y) for x in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85) for y in (0, 0.005, 0.01, 0.02)]:
            line = []
            for part, test in (("all", lambda r: True), ("8 min or more", lambda r: r["seconds"] >= 480),
                               ("1-3 speakers", lambda r: len({k for *_, k in r["ref"]}) <= 3)):
                got = [score(r["ref"], turns(joined(r, same, least)), r["seconds"]) for r in rows if test(r)]
                speech = sum(g["speech"] for g in got)
                line.append(f"{part}: n={len(got)} wrong {100 * sum(g['wrong'] for g in got) / speech:5.2f}% count "
                            f"{sum(g['count'] == 0 for g in got)}/{sum(g['count'] > 0 for g in got)}/{sum(g['count'] < 0 for g in got)}")
            print(f"  join at {same} least {100 * least:.1f}% | " + " | ".join(line))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("set")
    r.add_argument("--label", required=True)
    r.add_argument("--threshold", type=float, default=0.6)
    r.add_argument("--speakers", default="1-10")
    r.add_argument("--limit", type=int, default=99)
    r.add_argument("--threads", type=int, default=4)
    w = sub.add_parser("sweep")
    w.add_argument("labels", nargs="+")
    a = p.parse_args()
    run(a) if a.what == "run" else sweep(a)


if __name__ == "__main__":
    main()
