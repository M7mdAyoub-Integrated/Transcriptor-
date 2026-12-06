"""Run one or more decoding strategies of one Whisper (CTranslate2) model over evaluation sets.

  python scripts/lab/run.py --model models/faster-whisper-large-v3 --sets mixat_tune,iq_test --strategies FILE.json
FILE.json = {label: strategy, ...} (see whisperlab.py). Writes runtime/lab/out/<label>.json per strategy.
All strategies share one model load and one encoding per utterance."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, ROOT, gpu_lock, load_manifests, read_wav  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/faster-whisper-large-v3")
    p.add_argument("--compute", default="float16")
    p.add_argument("--sets", required=True)
    p.add_argument("--strategies", required=True, type=Path)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    strategies = json.loads(a.strategies.read_text(encoding="utf-8"))
    items = load_manifests(a.sets)
    if a.limit:
        items = items[:a.limit]
    out_dir = LAB / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    from whisperlab import Lab, transcribe
    import postprocess

    def save(results):
        for label, utts in results.items():
            (out_dir / f"{label}.json").write_text(json.dumps(
                {"label": label, "sets": a.sets, "model": a.model, "compute": a.compute, "strategy": strategies[label],
                 "utts": utts}, ensure_ascii=False, indent=1), encoding="utf-8")
    with gpu_lock():
        t0 = time.perf_counter()
        lab = Lab(ROOT / a.model, a.compute)
        print(f"model loaded in {time.perf_counter() - t0:.1f}s", flush=True)
        results = {label: {} for label in strategies}
        for n, it in enumerate(items):
            audio = read_wav(it["path"])
            for label, S in strategies.items():
                S = dict(S)
                if isinstance(S.get("post"), str):
                    S["post"] = getattr(postprocess, S["post"])
                t = time.perf_counter()
                text, info = transcribe(lab, audio, S, it["id"])
                results[label][it["id"]] = {"text": text, "time": round(time.perf_counter() - t, 3), "clips": info}
            if n % 25 == 24:
                print(f"{n + 1}/{len(items)} {time.perf_counter() - t0:.0f}s", flush=True)
                save(results)  # partial results stay usable if the run is stopped
    save(results)
    print("done:", ", ".join(results))


if __name__ == "__main__":
    main()
