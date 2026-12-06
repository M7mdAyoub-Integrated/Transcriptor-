"""The app as it is against the two-pass (trained add-on's words + the untouched add-on's hesitation sounds), on the
real interviews, through the app's whole engine. Numbers only, never words.

  .venv\\Scripts\\python.exe scripts\\lab\\kii_twopass.py [--tuned runtime\\lab\\w3-iraqi-tuned] [--start 5] [--minutes 20]
        [k1 k2 ...]      (recordings: runtime/lab/kii/map.json)

Per recording and in all: words, hesitation sounds, words in Latin letters, the share of words that differ between
the two (spelling conventions folded), and the time each took. Writes runtime/lab/kii/twopass.json. Stop the app first:
the graphics card holds one large model."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import engine_config, full_speed  # noqa: E402
from app.hesitation import HESITATION  # noqa: E402
from app.transcription import RATE, Engine, decode  # noqa: E402
from common import lev, normalize  # noqa: E402


def counts(text):
    ws = normalize(text).split()
    return {"words": len(ws), "hesitations": sum(bool(HESITATION.fullmatch(w)) for w in ws),
            "latin_words": sum(any("a" <= c <= "z" for c in w) for w in ws)}


def main():
    full_speed()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    p.add_argument("--tuned", default="runtime/lab/w3-iraqi-tuned")
    p.add_argument("--start", type=float, default=5)
    p.add_argument("--minutes", type=float, default=20)
    a = p.parse_args()
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    names = a.names or sorted(table)
    audio = {}
    for n in names:
        whole = decode(ROOT / table[n], 4 * 3600)
        audio[n] = whole[int(a.start * 60 * RATE):int((a.start + a.minutes) * 60 * RATE)]
        print(f"{n}: {len(audio[n]) / RATE / 60:.1f} min", flush=True)
    now = engine_config()
    two = {**now, "language_models": {"ar": a.tuned}, "hesitation_models": dict(now["language_models"])}
    texts, spent = {}, {}
    for side, cfg in (("now", now), ("two_pass", two)):
        e = Engine(cfg)
        e.load()
        t0 = time.perf_counter()
        for n in names:
            texts[(side, n)] = " ".join(e.transcribe(audio[n]))
        spent[side] = time.perf_counter() - t0
        print(f"{side}: {spent[side]:.0f}s", flush=True)
        e.unload()
        del e
        gc.collect()
    seconds = sum(len(x) for x in audio.values()) / RATE
    out = {}
    for n in names + ["ALL"]:
        group = names if n == "ALL" else [n]
        x = " ".join(texts[("now", g)] for g in group)
        y = " ".join(texts[("two_pass", g)] for g in group)
        xf, yf = normalize(x, True).split(), normalize(y, True).split()
        out[n] = {"minutes": round(sum(len(audio[g]) for g in group) / RATE / 60, 1), "now": counts(x),
                  "two_pass": counts(y), "words_differing_pct": round(100 * lev(xf, yf) / max(len(xf), 1), 1)}
    out["speed_rtf"] = {s: round(spent[s] / seconds, 3) for s in spent}
    out["tuned"] = a.tuned
    (ROOT / "runtime/lab/kii/twopass.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
