"""Two Arabic add-ons on the real interviews, measured without a transcript. Numbers only, never words.

  .venv\\Scripts\\python.exe scripts\\lab\\kii_hes.py [--a models\\w3-iraqi] [--b runtime\\lab\\w3-iraqi-tuned]
        [--start 0] [--minutes 0] [k1 k2 ...]      (recordings: runtime/lab/kii/map.json; --minutes 0 = to the end)

Cuts each recording into the app's speech clips (its voice detector and settings; no speaker cuts), decodes every clip
with add-on a, then with add-on b, through the app's decoder with the app's decoding settings (one model on the card
at a time), and reports per recording and in all: clips, minutes, words, hesitation sounds (آآ, امم...: the user keeps
them), the share of words that differ between a and b (spelling conventions folded), empty and repetitive outputs,
how sure each model is, and speed. The text stays in memory: only counts are printed or written
(runtime/lab/kii/hes.json). Stop the app first: the graphics card holds one large model."""
import argparse
import gc
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "train"))
from app.config import full_speed  # noqa: E402
from app.transcription import RATE, Engine, decode  # noqa: E402
from common import gpu_lock, lev, normalize  # noqa: E402
from shared import HESITATION  # noqa: E402


def counts(texts, sure):
    words = [normalize(t).split() for t in texts]
    return {"words": sum(map(len, words)),
            "hesitations": sum(bool(HESITATION.fullmatch(w)) for ws in words for w in ws),
            "latin_words": sum(any("a" <= ch <= "z" for ch in w.lower()) for ws in words for w in ws),
            "empty_clips": sum(not t for t in texts),
            "repetitive_clips": sum(bool(t) and len(t.encode()) / len(zlib.compress(t.encode())) > 2.4 for t in texts),
            "unsure_clips": sum(lp < -1.0 for lp in sure)}


def main():
    full_speed()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    p.add_argument("--a", type=Path, default=ROOT / "models" / "w3-iraqi")
    p.add_argument("--b", type=Path, default=ROOT / "runtime" / "lab" / "w3-iraqi-tuned")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--minutes", type=float, default=0)
    a = p.parse_args()
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    engine = Engine()
    clips = {}
    for name in a.names or sorted(table):
        whole = decode(ROOT / table[name], 4 * 3600)
        end = int((a.start + a.minutes) * 60 * RATE) if a.minutes else len(whole)
        audio = whole[int(a.start * 60 * RATE):end]
        clips[name] = [audio[s:e] for s, e in engine._clips(audio, lambda: False)]
        print(f"{name}: {len(clips[name])} clips, {sum(map(len, clips[name])) / RATE / 60:.1f} min of speech", flush=True)
    out, texts, sure, spent = {}, {}, {}, {}
    with gpu_lock():
        for side, path in (("a", a.a), ("b", a.b)):
            t0 = time.perf_counter()
            dec = engine.make_decoder(path, engine.cfg.get("device", "cuda"), engine.cfg["compute_type"],
                                      **engine.cfg.get("decoding", {}))
            t1 = time.perf_counter()
            for name, cs in clips.items():
                for c in cs:
                    lines, lp = dec.decode(dec.encode(c), "ar")
                    texts.setdefault((side, name), []).append(" ".join(lines))
                    sure.setdefault((side, name), []).append(lp)
            spent[side] = time.perf_counter() - t1
            print(f"{side}: {path.name} loaded in {t1 - t0:.0f}s, decoded in {spent[side]:.0f}s", flush=True)
            del dec
            gc.collect()
    seconds = sum(len(c) for cs in clips.values() for c in cs) / RATE
    for name in list(clips) + ["ALL"]:
        names = list(clips) if name == "ALL" else [name]
        ta = [t for n in names for t in texts[("a", n)]]
        tb = [t for n in names for t in texts[("b", n)]]
        diff = sum(lev(normalize(x, True).split(), normalize(y, True).split()) for x, y in zip(ta, tb))
        out[name] = {"clips": len(ta), "minutes": round(sum(len(c) for n in names for c in clips[n]) / RATE / 60, 1),
                     "a": counts(ta, [s for n in names for s in sure[("a", n)]]),
                     "b": counts(tb, [s for n in names for s in sure[("b", n)]]),
                     "words_differing_pct_of_a": round(100 * diff / max(sum(len(normalize(x, True).split())
                                                                          for x in ta), 1), 1)}
    out["models"] = {"a": str(a.a), "b": str(a.b)}
    out["speed_rtf"] = {s: round(spent[s] / seconds, 3) for s in spent}
    (ROOT / "runtime/lab/kii/hes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
