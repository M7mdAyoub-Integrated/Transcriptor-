"""Small evaluation subset of sqrk/mixat-tri (CC-BY-NC-SA-4.0): Emirati Arabic-English code-switching."""
import json, re, sys, time, urllib.request, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.transcription import decode
out = Path(__file__).resolve().parents[1] / "benchmarks" / "mixat"; out.mkdir(parents=True, exist_ok=True)
def get(u):
    for i in range(6):
        try: return urllib.request.urlopen(u, timeout=90).read()
        except Exception:
            if i == 5: raise
            time.sleep(3 * (i + 1))
man = []
for split, src, starts in (("tune", "train", (100, 1500, 3000)), ("holdout", "test", (100, 1000))):
    for st in starts:
        rows = json.loads(get(f"https://datasets-server.huggingface.co/rows?dataset=sqrk/mixat-tri&config=default&split={src}&offset={st}&length=30"))["rows"]
        audio, refs = [], []
        for r in rows:
            r = r["row"]; t = r["transcript"]
            if not (re.search("[a-zA-Z]{3}", t) and re.search("[ء-ي]{3}", t)) or r["duration_ms"] > 20000: continue
            p = out / "_tmp.audio"; p.write_bytes(get(r["audio"][0]["src"]))
            audio += [decode(p, 600), np.zeros(8000, np.float32)]; refs.append(t); p.unlink()
            if len(refs) == 10: break
        n = f"{split}_{st}"
        with wave.open(str(out / f"{n}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.concatenate(audio) * 32767).clip(-32768, 32767).astype(np.int16).tobytes())
        man.append({"id": n, "split": split, "group": "code_switched", "audio": f"{n}.wav", "reference": " ".join(refs)})
        print(n, len(refs))
(out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
