"""Word and character error rates on the held-out test windows: the add-on as it is vs. after fine-tuning.

  ct2    The app's own decoder (backend/app/transcription.py Decoder: its features, beam 5, temperature fallback,
         timestamp decoding) on CTranslate2 models, i.e. what the app would write. App environment, app stopped:
           .venv\\Scripts\\python.exe scripts\\train\\evaluate.py ct2 [--base models\\w3-iraqi] [--tuned runtime\\lab\\w3-iraqi-tuned]
  hf     Hugging Face weights without and with a LoRA adapter (greedy unless --beams), training environment:
           runtime\\lab\\train-env\\Scripts\\python.exe scripts\\train\\evaluate.py hf --adapter runtime\\lab\\train_runs\\r1\\best
  score  Re-score saved outputs, first file = reference (any environment):
           evaluate.py score runtime\\lab\\train_eval\\ct2-w3-iraqi.json runtime\\lab\\train_eval\\ct2-w3-iraqi-tuned.json

Decoded text goes to runtime/lab/train_eval/<label>.json. Scores use normalize() and lev() of scripts/lab/common.py:
  WER, WERf   word error rate; f = spelling conventions folded (گ/ق/ك, چ/ج, ة/ه, hamza seats...), spelling-tolerant
  SDf         swapped + missing words only, folded: typed captions leave out fillers and repeats, so a word the model
              adds is often not an error (see BENCHMARK.md, side test on typed captions)
  CER, CERf   the same on letters, spaces removed
  hes/k       hesitation sounds (آآ, امم, Uh...) per 1000 output words: the user wants them kept, so it should not fall
  RTF         decoding seconds per second of audio
Every later model is compared with the first one by a paired bootstrap over windows (change in points, 95% interval,
probability that it is better).
"""
import argparse
import gc
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (APP_ADDON, CACHE, EVALS, HEADER, HF_BASE, PROCESSING, ROOT, TUNED, bootstrap, fmt,  # noqa: E402
                    gpu_lock, key, need_gpu, read_jsonl, score, setup_console, spread)


def save(a, label, backend, model, hyps, decoding):
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f"{a.prefix}{label}.json"
    out = {"label": a.prefix + label, "backend": backend, "model": str(model), "test": str(a.test),
           "made": time.strftime("%Y-%m-%d %H:%M"), "decoding": decoding, "utts": hyps}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out


def run_ct2(a, rows):
    sys.path.insert(0, str(ROOT / "backend"))
    from app.transcription import Decoder  # the app's decoder: same features, prompt and fallback as in the app
    models = [(a.base, "base")] + ([(a.tuned, "tuned")] if a.tuned else [])
    outs = []
    with gpu_lock() if a.device == "cuda" else nullcontext():  # the lab's one-GPU-job-at-a-time lock
        if a.device == "cuda":
            need_gpu(4.0, a.force)
        for path, role in models:
            if not (Path(path) / "model.bin").is_file():
                print(f"{role} model {path}: no model.bin, skipped (export.py makes the tuned one)")
                continue
            t0 = time.perf_counter()
            dec = Decoder(Path(path), a.device, a.compute, beam_size=a.beam)
            print(f"{path} loaded in {time.perf_counter() - t0:.0f}s; decoding {len(rows)} windows", flush=True)
            hyps = {}
            for i, r in enumerate(rows):
                audio = np.load(r["audio"])
                t = time.perf_counter()
                lines, _ = dec.decode(dec.encode(audio), "ar", english_token=a.english_token)
                hyps[key(r)] = {"text": " ".join(lines), "time": round(time.perf_counter() - t, 3)}
                if i % 50 == 49:
                    print(f"  {i + 1}/{len(rows)} {time.perf_counter() - t0:.0f}s", flush=True)
            del dec
            gc.collect()
            outs.append(save(a, f"ct2-{Path(path).name}", "ct2", path, hyps,
                             {"beam": a.beam, "compute": a.compute, "english_token": a.english_token,
                              "temperatures": "app default", "timestamps": True}))
    return outs


def run_hf(a, rows):
    import torch
    from transformers import WhisperForConditionalGeneration

    from shared import Features, Tok, hf_transcribe
    feats, tok = Features(a.processing), Tok(a.processing)
    cuda = a.device == "cuda"
    decoding = {"beams": a.beams, "timestamps": not a.no_timestamps, "features": "app-style"}
    outs = []
    with gpu_lock() if cuda else nullcontext():
        if cuda:
            need_gpu(5.0, a.force)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(a.base), dtype=torch.float16 if cuda else torch.float32).to(a.device).eval()
        run = lambda: hf_transcribe(model, rows, feats, tok, batch=a.batch, beams=a.beams,  # noqa: E731
                                    timestamps=not a.no_timestamps, progress=10)
        if not a.skip_base:
            outs.append(save(a, "hf-base", "hf", a.base, run(), decoding))
        if a.adapter:
            from peft import PeftModel
            PeftModel.from_pretrained(model, str(a.adapter)).eval()  # injects the adapter into `model`
            model.eval()
            label = f"hf-{a.adapter.parent.name}-{a.adapter.name}"
            outs.append(save(a, label, "hf", f"{a.base} + {a.adapter}", run(), decoding))
    return outs


def report(outs, rows):
    common = set.intersection(*(set(o["utts"]) for o in outs))
    rows = [r for r in rows if key(r) in common]
    if not rows:
        sys.exit("the outputs share no test windows")
    print(f"\n{len(rows)} test windows decoded by every model, {sum(r['dur'] for r in rows) / 3600:.2f} h\n{HEADER}")
    ref = None
    for o in outs:
        groups, per, _ = score(rows, o["utts"])
        print(fmt(o["label"], "ALL", groups["ALL"]))
        for g in sorted(k for k in groups if k != "ALL"):
            print(fmt("", g, groups[g]))
        if ref is None:
            ref = per
            continue
        for m in ("sdf", "werf"):
            b = bootstrap(ref, per, m)
            if b:
                print(f"{'':26s} d{m.upper()} vs {outs[0]['label']}: {b[0]:+.2f} points "
                      f"[{b[1]:+.2f}, {b[2]:+.2f}]  P(better) {b[3]:.2f}")


def main():
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--test", type=Path, default=CACHE / "test.jsonl")
    common.add_argument("--limit", type=int, default=0, help="decode only this many windows, spread over the set")
    common.add_argument("--out-dir", type=Path, default=EVALS)
    common.add_argument("--prefix", default="", help="put before the output labels, e.g. r1-")
    common.add_argument("--force", action="store_true", help="run although little GPU memory is free")
    c = sub.add_parser("ct2", parents=[common], help="CTranslate2 models through the app's decoder")
    c.add_argument("--base", type=Path, default=APP_ADDON)
    c.add_argument("--tuned", type=Path, default=TUNED)
    c.add_argument("--device", default="cuda")
    c.add_argument("--compute", default="float16")
    c.add_argument("--beam", type=int, default=5)
    c.add_argument("--english-token", action="store_true",
                   help="add <|en|> after <|ar|> as the app does for clips with English in them")
    h = sub.add_parser("hf", parents=[common], help="Hugging Face weights, with and without a LoRA adapter")
    h.add_argument("--base", type=Path, default=HF_BASE)
    h.add_argument("--processing", type=Path, default=PROCESSING)
    h.add_argument("--adapter", type=Path, help="PEFT adapter folder (train_runs/<name>/best)")
    h.add_argument("--skip-base", action="store_true", help="only decode with the adapter")
    h.add_argument("--beams", type=int, default=1)
    h.add_argument("--batch", type=int, default=4)
    h.add_argument("--no-timestamps", action="store_true", help="decode with <|notimestamps|> (the app does not)")
    h.add_argument("--device", default="cuda")
    s = sub.add_parser("score", help="score saved outputs")
    s.add_argument("files", nargs="+", type=Path)
    s.add_argument("--test", type=Path, default=CACHE / "test.jsonl")
    a = p.parse_args()
    if a.mode == "score":
        outs = [json.loads(f.read_text(encoding="utf-8")) for f in a.files]
        rows = read_jsonl(a.test)
    else:
        from shared import full_speed
        full_speed()
        rows = spread(read_jsonl(a.test), a.limit)
        if not rows:
            sys.exit(f"no windows in {a.test}")
        outs = run_ct2(a, rows) if a.mode == "ct2" else run_hf(a, rows)
    if outs:
        report(outs, rows)


if __name__ == "__main__":
    main()
