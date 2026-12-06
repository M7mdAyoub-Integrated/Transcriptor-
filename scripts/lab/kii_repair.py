"""Every word the repair step (backend/app/repair.py) weighs in an interview, with the model's verdict.

  python scripts/lab/kii_repair.py k1 [k2 ...]

Runs the engine over the recordings of runtime/lab/kii/map.json with nothing repaired, and writes for each odd word
and each candidate how much less (or more) likely the model finds the clip with the candidate in its place:
runtime/lab/kii/repair_<name>.json, and a table on the console (words only, most likely first).
Stop the app first."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.transcription import Engine, decode  # noqa: E402

full_speed()
sys.stdout.reconfigure(encoding="utf-8")
table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
e = Engine()
e.cfg["repair"] = {"least_uses": 2, "margin": -1e9}  # weigh everything, change nothing
e.load()
for name in sys.argv[1:]:
    t, e.trace = time.time(), []
    audio = decode(ROOT / table[name], 4 * 3600)
    lines = [line for _, _, texts in e.segments(audio) for line in texts]
    (ROOT / "runtime/lab/kii" / f"repair_{name}.json").write_text(json.dumps(e.trace, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(audio) / 16000 / 60:.1f} min in {time.time() - t:.0f}s, {sum(len(x.split()) for x in lines)} words, "
          f"{len({(r[0], r[1]) for r in e.trace})} odd words weighed, {len(e.trace)} candidates", flush=True)
    for start, word, other, uses, gain in sorted(e.trace, key=lambda r: -r[4]):
        print(f"  {gain:+7.2f}  {word} -> {other}  x{uses}")
