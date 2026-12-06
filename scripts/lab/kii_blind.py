"""Blind reading of two models' text for the same interview clips (no transcript exists to score against).

  python scripts/lab/kii_blind.py make                 hides which model wrote which version (clips.json: a / b)
  python scripts/lab/fuse.py sheet kii --limit N       shows the differences; the reader answers "n: ABNA..."
                                                       (A = first version reads right, B = second, N = cannot tell)
  python scripts/lab/kii_blind.py score <answers>      reveals the sides and counts the reader's preferences

clips.json must hold "a" (the app's text) and "j" (the other model's text) for every clip; make moves them to
"app" / "other" and puts them into "a" / "b" in an order decided by a fixed random draw."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "runtime" / "lab" / "kii" / "clips.json"
PLAN = ROOT / "runtime" / "lab" / "fuse" / "kii_plan.json"


def make():
    clips = json.loads(CLIPS.read_text(encoding="utf-8"))
    draw = random.Random(20261201)
    for c in clips:
        c["app"], c["other"] = c.get("app", c["a"]), c.get("other", c.get("j", c.get("b")))
        c["flip"] = draw.random() < 0.5
        c["a"], c["b"] = (c["other"], c["app"]) if c["flip"] else (c["app"], c["other"])
    CLIPS.write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")
    print(len(clips), "clips; the first version is the app's in", sum(not c["flip"] for c in clips))


def score(path):
    flip = {c["id"]: c["flip"] for c in json.loads(CLIPS.read_text(encoding="utf-8"))}
    plan = {p["n"]: p for p in json.loads(PLAN.read_text(encoding="utf-8"))}
    total = {"app": 0, "other": 0, "none": 0, "app_words": 0, "other_words": 0, "none_words": 0, "clips": 0}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        n, letters = line.split(":", 1)
        p, letters = plan[int(n)], [ch for ch in letters.upper() if ch in "ABN"]
        spans = [(x, y) for x, y in p["parts"] if y is not None]
        if len(spans) != len(letters):
            sys.exit(f"clip {n}: {len(spans)} choices but {len(letters)} letters")
        total["clips"] += 1
        for (x, y), letter in zip(spans, letters):
            first_is_app = not flip[p["id"]]
            who = "none" if letter == "N" else "app" if (letter == "A") == first_is_app else "other"
            total[who] += 1
            total[who + "_words"] += max(len(x), len(y))
    n = total["app"] + total["other"] + total["none"]
    print(f"{total['clips']} clips read, {n} places where the two differ: the app's version preferred in {total['app']} "
          f"({100 * total['app'] / max(n, 1):.0f}%), the other model's in {total['other']} ({100 * total['other'] / max(n, 1):.0f}%), "
          f"no preference in {total['none']}; weighted by words: app {total['app_words']}, other {total['other_words']}, "
          f"none {total['none_words']}")


if __name__ == "__main__":
    make() if sys.argv[1] == "make" else score(sys.argv[2])
