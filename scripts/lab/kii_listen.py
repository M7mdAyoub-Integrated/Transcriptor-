"""How the two speech models behave on real recordings, measured without a transcript. Numbers only, never words.

  python scripts/lab/kii_listen.py [--start 5] [--minutes 15] [k1 k2 ...]   (recordings: runtime/lab/kii/map.json)

For every clip of an excerpt: the language the original model hears, its own Arabic transcript, its transcript with
the code-switched example, and the Iraqi add-on's transcript. Reported: which languages are heard and how surely,
how far the two models' transcripts differ (where they agree the text is probably right; where they differ, at least
one is wrong), how confident the add-on is, empty and repetitive outputs, English words found, example echoes, speed.
Stop the app first: the graphics card holds one large model."""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import full_speed  # noqa: E402
from app.english import echoes  # noqa: E402
from app.transcription import RATE, SURE, Engine, decode  # noqa: E402
from common import is_latin, lev, normalize  # noqa: E402

full_speed()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--start", type=float, default=5)
    p.add_argument("--minutes", type=float, default=15)
    a = p.parse_args()
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    engine = Engine()
    engine.load()
    hint, preferred = engine.cfg.get("hint"), engine.cfg.get("preferred_languages", ["ar", "en"])
    rows, audio, spent = [], {}, {"base": 0.0, "addon": 0.0, "audio": 0.0}
    for name in a.names or sorted(table):
        whole = decode(ROOT / table[name], 4 * 3600)
        audio[name] = whole[int(a.start * 60 * RATE):int((a.start + a.minutes) * 60 * RATE)]
        t = time.time()
        for start, end in engine._clips(audio[name], lambda: False):
            encoded = engine.decoder.encode(audio[name][start:end])
            scores = engine.decoder.languages(encoded)
            top = max(scores, key=scores.get)
            plain, logprob = engine.decoder.decode(encoded, "ar")
            hinted = " ".join(engine.decoder.decode(encoded, "ar", hint=hint, retry=False)[0])
            rows.append({"name": name, "a": start, "b": end, "s": (end - start) / RATE, "top": top, "p": scores[top],
                         "ar": scores.get("ar", 0.0), "en": scores.get("en", 0.0), "base": " ".join(plain), "base_lp": logprob,
                         "hinted": hinted, "echo": bool(hint) and echoes(hinted, hint)})
        spent["base"] += time.time() - t
        spent["audio"] += len(audio[name]) / RATE
    addon = engine._open("ar")
    t = time.time()
    for r in rows:
        lines, r["addon_lp"] = addon.decode(addon.encode(audio[r["name"]][r["a"]:r["b"]]), "ar")
        r["addon"] = " ".join(lines)
    spent["addon"] = time.time() - t
    engine._home()

    def share(test, of=rows):
        return round(100 * sum(r["s"] for r in of if test(r)) / max(sum(r["s"] for r in of), 1e-9), 1)

    out = {}
    for name in sorted({r["name"] for r in rows}) + ["all"]:
        part = [r for r in rows if name in (r["name"], "all")]
        other = {}
        for r in part:
            if r["top"] not in preferred and r["p"] >= SURE:
                other[r["top"]] = other.get(r["top"], 0) + 1
        both = [r for r in part if r["base"] and r["addon"]]
        diff = []
        for r in both:
            x, y = normalize(r["addon"], fold=True), normalize(r["base"], fold=True)
            diff.append(lev(x, y) / max(len(x), 1))
        words = [(normalize(r["addon"], fold=True).split(), normalize(r["base"], fold=True).split()) for r in both]
        latin_hint = sum(sum(map(is_latin, normalize(r["hinted"]).split())) for r in part if not r["echo"])
        out[name] = {
            "clips": len(part), "minutes": round(sum(r["s"] for r in part) / 60, 1),
            "heard_pct": {"arabic_sure": share(lambda r: r["top"] == "ar" and r["p"] >= 0.5, part),
                          "english_sure": share(lambda r: r["top"] == "en" and r["p"] >= 0.5, part),
                          "other_language_sure": share(lambda r: r["top"] not in preferred and r["p"] >= SURE, part),
                          "unsure": share(lambda r: (r["top"] in preferred and r["p"] < 0.5) or (r["top"] not in preferred and r["p"] < SURE), part)},
            "other_languages_clips": dict(sorted(other.items(), key=lambda kv: -kv[1])),
            "models_differ": {"words_pct": round(100 * sum(lev(x, y) for x, y in words) / max(sum(len(x) for x, _ in words), 1), 1),
                              "letters_median_pct": round(100 * float(np.median(diff)), 1) if diff else None,
                              "clips_within_10pct": round(100 * float(np.mean([d <= 0.10 for d in diff])), 1) if diff else None,
                              "clips_over_50pct": round(100 * float(np.mean([d > 0.50 for d in diff])), 1) if diff else None},
            "addon": {"confidence_median": round(float(np.median([r["addon_lp"] for r in part])), 2),
                      "low_confidence_pct": share(lambda r: r["addon_lp"] < -1.0, part),
                      "empty_pct": share(lambda r: not r["addon"], part),
                      "repetitive_pct": share(lambda r: len(r["addon"].encode()) / max(len(zlib.compress(r["addon"].encode())), 1) > 2.4, part),
                      "latin_words": sum(sum(map(is_latin, normalize(r["addon"]).split())) for r in part),
                      "words": sum(len(normalize(r["addon"]).split()) for r in part)},
            "original_model": {"empty_pct": share(lambda r: not r["base"], part),
                               "example_echoed_pct": share(lambda r: r["echo"], part),
                               "clips_with_english": round(100 * float(np.mean([any(map(is_latin, normalize(r["hinted"]).split())) and not r["echo"] for r in part])), 1),
                               "latin_words_with_example": latin_hint},
            "one_empty_other_not_pct": share(lambda r: bool(r["base"]) != bool(r["addon"]), part)}
    out["speed"] = {"original_pass": round(spent["base"] / spent["audio"], 2), "addon_pass": round(spent["addon"] / spent["audio"], 2)}
    (ROOT / "runtime/lab/kii/listen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
