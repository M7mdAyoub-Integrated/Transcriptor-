"""Run the real app engine (backend/app/transcription.py, whole pipeline) over evaluation sets.

  python scripts/lab/run_engine.py --sets iq_test_s,mixat_old --label prod [--model models/x] [--set key=json ...]
--set overrides entries of the "transcribe" options; --no-english-words disables the built-in English word list."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, ROOT, gpu_lock, load_manifests, read_wav  # noqa: E402

sys.path.insert(0, str(ROOT / "backend"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--sets", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--model")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--cfg", nargs="*", default=[], help="top-level engine config overrides, key=json")
    p.add_argument("--no-english-words", action="store_true")
    a = p.parse_args()
    from app.config import engine_config
    from app.transcription import Engine
    cfg = engine_config()
    if a.model:
        cfg["model_path"] = a.model
    if a.no_english_words:
        cfg["english_words"] = False
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg["transcribe"][k] = json.loads(v)
    for kv in a.cfg:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    items, utts = load_manifests(a.sets), {}
    with gpu_lock():
        e = Engine(cfg)
        e.load()
        for it in items:
            t = time.perf_counter()
            lines = e.transcribe(read_wav(it["path"]))
            utts[it["id"]] = {"text": " ".join(lines), "time": round(time.perf_counter() - t, 3), "lines": len(lines)}
    (LAB / "out").mkdir(parents=True, exist_ok=True)
    (LAB / "out" / f"{a.label}.json").write_text(json.dumps(
        {"label": a.label, "sets": a.sets, "model": cfg["model_path"], "precision": e.precision, "utts": utts},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("done:", a.label, e.precision)


if __name__ == "__main__":
    main()
