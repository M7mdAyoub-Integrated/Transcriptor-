"""Real GPU check: load the configured models and run actual inference (an import or nvidia-smi proves nothing)."""
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
from app.transcription import RATE, Engine, add_cuda_dlls  # noqa: E402

add_cuda_dlls()
import ctranslate2  # noqa: E402
import numpy as np  # noqa: E402

print("CUDA devices", ctranslate2.get_cuda_device_count(), "types", sorted(ctranslate2.get_supported_compute_types("cuda")))
e = Engine()
t = time.time()
e.load()
noise = np.random.default_rng(0).normal(0, .01, RATE * 5).astype(np.float32)
e.decoder.decode(e.decoder.encode(noise), "en")
print(f"Original model OK: precision={e.precision} {time.time() - t:.1f}s")
for language in e.cfg.get("language_models") or {}:
    t = time.time()
    addon = e._open(language)
    addon.decode(addon.encode(noise), language)
    print(f"Add-on model for '{language}' OK: {time.time() - t:.1f}s")
e._home()
print("Real GPU inference OK" if e.state == "ready" else "FAILED to restore the original model")

# Speaker labels are optional: the app works without them, so a missing model is reported, not fatal.
from app.speakers import Speakers, SpeakerError  # noqa: E402

who = Speakers()
if not who.ready:
    print("Speaker labels: NOT INSTALLED (run scripts\\get_model.py); the page will not offer them")
else:
    t = time.time()
    try:
        who.raw(noise, 2)
        print(f"Speaker labels OK: {time.time() - t:.1f}s")
    except SpeakerError:
        print("Speaker labels: FAILED to run")
        sys.exit(1)
# The project's documents are optional as well (folder `project`).
print(f"Project documents OK: {e.project.size} names and abbreviations" if e.project else "Project documents: none")
sys.exit(0 if e.state == "ready" else 1)
