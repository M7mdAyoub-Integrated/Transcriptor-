"""Does opting out of Windows' background throttling speed up transcription itself?

  python scripts/lab/speed_ab.py <recording> [full]     (run once without and once with "full", in separate processes)"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.transcription import Engine, decode  # noqa: E402

mode = "full speed" if len(sys.argv) > 2 and full_speed() else "as Windows schedules a windowless process"
audio = decode(ROOT / sys.argv[1], 4 * 3600)
engine = Engine()
engine.load()
t = time.time()
segments = engine.segments(audio)
spent = time.time() - t
print(f"{mode}: audio {len(audio) / 16000:.0f}s in {spent:.1f}s = {spent / (len(audio) / 16000):.2f} per audio second, "
      f"{sum(len(' '.join(lines).split()) for _, _, lines in segments)} words")
