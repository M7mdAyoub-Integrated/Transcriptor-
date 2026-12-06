"""Upload one recording to the running app, wait, and save both transcripts under runtime/lab/e2e.

  python scripts/lab/e2e.py <recording> <label> [timestamps: true|false] [speakers: off|auto|2..8]"""
import pathlib
import sys
import time

import httpx

src, label = pathlib.Path(sys.argv[1]), sys.argv[2]
stamps = sys.argv[3] if len(sys.argv) > 3 else "true"
count = sys.argv[4] if len(sys.argv) > 4 else "auto"
out = pathlib.Path(__file__).resolve().parents[2] / "runtime" / "lab" / "e2e"
out.mkdir(parents=True, exist_ok=True)
with httpx.Client(base_url="http://127.0.0.1:8080", timeout=120) as c:
    t = time.time()
    with src.open("rb") as f:
        r = c.post("/api/transcribe", data={"consent": "true", "timestamps": stamps, "speakers": count}, files={"file": (src.name, f)})
    r.raise_for_status()
    job = r.json()
    url, h = f"/api/jobs/{job['jobId']}", {"Authorization": "Bearer " + job["token"]}
    stages = []
    while True:
        s = c.get(url + "/status", headers=h).json()
        if not stages or stages[-1][1] != s["state"]:
            stages.append((round(time.time() - t, 1), s["state"]))
        if s["state"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.3)
    print("stages", stages, "audio", s["durationSeconds"], "error", s["error"])
    if s["state"] == "completed":
        for kind in ("txt", "docx"):
            d = c.get(url + "/download", params={"format": kind}, headers=h)
            (out / f"{label}.{kind}").write_bytes(d.content)
            print(kind, len(d.content), "bytes", d.headers["content-type"])
        c.delete(url, headers=h)
