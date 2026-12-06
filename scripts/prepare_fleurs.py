"""Fetch a small CC-BY-4.0 FLEURS subset (human read speech + references) and build benchmark recordings."""
import io, json, sys, time, urllib.request, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.transcription import decode

out = Path(__file__).resolve().parents[1] / "benchmarks" / "fleurs"
out.mkdir(parents=True, exist_ok=True)

SEEN = {}  # no sentence is shared between tuning and holdout

def get(url):
    for i in range(6):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            if i == 5: raise
            time.sleep(3 * (i + 1))

def rows(cfg, offset, n):
    u = f"https://datasets-server.huggingface.co/rows?dataset=google/fleurs&config={cfg}&split=validation&offset={offset}&length=60"
    res, seen = [], SEEN.setdefault(cfg, set())
    for r in json.loads(get(u))["rows"]:
        r = r["row"]
        if r["id"] in seen: continue
        seen.add(r["id"])
        p = out / f"_{cfg}_{offset}_{len(res)}.audio"
        p.write_bytes(get(r["audio"][0]["src"]))
        res.append((decode(p, 600), r["raw_transcription"]))
        p.unlink()
        if len(res) == n: break
    return res

manifest = []
def save(name, split, group, items):
    gap = np.zeros(8000, np.float32)
    a = np.concatenate([x for i in items for x in (i[0], gap)])
    with wave.open(str(out / f"{name}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((a * 32767).clip(-32768, 32767).astype(np.int16).tobytes())
    manifest.append({"id": name, "split": split, "group": group, "audio": f"{name}.wav",
                     "reference": " ".join(i[1] for i in items)})

for split, offset, n in (("tune", 0, 14), ("holdout", 100, 8)):
    ar, en = rows("ar_eg", offset, n), rows("en_us", offset, n)
    h = n // 2
    save(f"{split}_ar", split, "arabic_msa", ar[:h])
    save(f"{split}_en", split, "english", en[:h])
    save(f"{split}_mix", split, "mixed_alternating", [x for p in zip(ar[h:], en[h:]) for x in p])
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
