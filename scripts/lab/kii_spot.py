"""Run the engine twice over one stretch of an interview and say whether the two runs agree. Prints numbers only.

  python scripts/lab/kii_spot.py k3 00:41:10 180     recording (runtime/lab/kii/map.json), start, seconds

Stop the app first: the graphics card holds one copy of the models."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.transcription import RATE, Engine, decode, unloop  # noqa: E402

full_speed()
name, start, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
h, m, s = (int(x) for x in start.split(":"))
table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
audio = decode(ROOT / table[name], 4 * 3600)
a = (h * 3600 + m * 60 + s) * RATE
audio = audio[a:a + int(seconds * RATE)]
e = Engine()
e.load()
runs = [[line for _, _, lines in e.segments(audio) for line in lines] for _ in range(2)]


def longest(lines):
    best = 0
    for line in lines:
        words, n = line.split(), 1
        for x, y in zip(words, words[1:]):
            n = n + 1 if x.strip("،.؟!") == y.strip("،.؟!") else 1
            best = max(best, n)
    return best


print("lines", [len(r) for r in runs], "words", [sum(len(x.split()) for x in r) for r in runs], "same text:", runs[0] == runs[1],
      "| longest run of one word:", [longest(r) for r in runs], "| project terms:", e.project.size if e.project else 0,
      "| lines a loop was taken out of:", sum(unloop(x) != x for x in runs[0]))
