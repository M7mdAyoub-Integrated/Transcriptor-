"""Send the recordings listed in runtime/lab/kii/map.json through the running app, one after the other, exactly as
the page would, and save each transcript (Word and text) under transcripts/ with the recording's own name.

  python scripts/lab/kii_transcribe.py [speakers: off|auto|2..8] [timestamps: true|false] [only these: k1 k3 ...]

Prints stages and timings only, never words."""
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
count = sys.argv[1] if len(sys.argv) > 1 else "2"
stamps = sys.argv[2] if len(sys.argv) > 2 else "true"
table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
out = ROOT / "transcripts"
out.mkdir(exist_ok=True)
with httpx.Client(base_url="http://127.0.0.1:8080", timeout=600) as c:
    for name in sorted(n for n in table if not sys.argv[3:] or n in sys.argv[3:]):
        src, t = ROOT / table[name], time.time()
        with src.open("rb") as f:
            r = c.post("/api/transcribe", data={"consent": "true", "timestamps": stamps, "speakers": count}, files={"file": (src.name, f)})
        r.raise_for_status()
        job = r.json()
        url, h = f"/api/jobs/{job['jobId']}", {"Authorization": "Bearer " + job["token"]}
        stages = []
        while True:
            s = c.get(url + "/status", headers=h).json()
            if not stages or stages[-1][1] != s["state"]:
                stages.append((round(time.time() - t), s["state"]))
            if s["state"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(2)
        print(name, "minutes", round((s["durationSeconds"] or 0) / 60, 1), "stages", stages, "error", s["error"], flush=True)
        if s["state"] == "completed":
            for kind in ("docx", "txt"):
                (out / f"{src.stem}.{kind}").write_bytes(c.get(url + "/download", params={"format": kind}, headers=h).content)
            c.delete(url, headers=h)
