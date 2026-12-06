"""Local ASR benchmark. python scripts/benchmark.py MANIFEST [--split tune] [--set key=json ...]
Manifest: [{"id","split","group","audio","reference"}]. Prints/saves aggregate metrics only."""
import argparse, json, re, subprocess, sys, threading, time, unicodedata
from pathlib import Path
import psutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.transcription import Engine, decode

def normalize(t):
    """NFKC, lowercase, drop Arabic diacritics/tatweel and punctuation, unify alef/ya forms, Western digits.
    Dialect spelling, ta marbuta and English terms are preserved."""
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[ً-ٰٟـ]", "", t)
    t = t.translate(str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩", "ااااي0123456789"))
    t = re.sub(r"(?<=\d)[,٬](?=\d)", "", t).replace("'", "").replace("’", "")
    return " ".join("".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in t).split())

def edits(r, h):
    """(substitutions, deletions, insertions)"""
    row = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i, x in enumerate(r, 1):
        new = [(i, 0, i, 0)]
        for j, y in enumerate(h, 1):
            if x == y: new.append(row[j - 1]); continue
            s, d, n = row[j - 1], row[j], new[j - 1]
            new.append(min((s[0] + 1, s[1] + 1, s[2], s[3]), (d[0] + 1, d[1], d[2] + 1, d[3]), (n[0] + 1, n[1], n[2], n[3] + 1)))
        row = new
    return row[-1][1:]

def repeats(words):
    return sum(words[i:i + 3] == words[i + 3:i + 6] for i in range(len(words) - 5))

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path); p.add_argument("--split"); p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--segmentation", help="JSON, or null to disable")
    p.add_argument("--save-text", type=Path, help="write hypotheses here (public fixtures only)")
    a = p.parse_args()
    e = Engine()
    if a.segmentation: e.cfg["segmentation"] = json.loads(a.segmentation)
    for kv in a.set:
        k, v = kv.split("=", 1); e.cfg.setdefault("decoding", {})[k] = json.loads(v)
    gpu, stop, proc, rss = [], threading.Event(), psutil.Process(), [0]
    def sample():
        while not stop.is_set():
            try: gpu.append(int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])))
            except Exception: pass
            rss[0] = max(rss[0], proc.memory_info().rss); stop.wait(.5)
    base = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))
    t = threading.Thread(target=sample); t.start()
    try:
        t0 = time.perf_counter(); e.load(); load = time.perf_counter() - t0
        groups, text = {}, {}
        for item in json.loads(a.manifest.read_text(encoding="utf-8")):
            if a.split and item["split"] != a.split: continue
            audio = decode(a.manifest.parent / item["audio"], 14400)
            t0 = time.perf_counter(); hyp = " ".join(e.transcribe(audio)); took = time.perf_counter() - t0
            text[item["id"]] = hyp
            ref, nr, nh = item["reference"], normalize(item["reference"]), normalize(hyp)
            vals = [sum(edits(ref.split(), hyp.split())), len(ref.split()), *edits(nr.split(), nh.split()), len(nr.split()),
                    sum(edits(nr.replace(" ", ""), nh.replace(" ", ""))), len(nr.replace(" ", "")),
                    len(audio) / 16000, took, repeats(nh.split())]
            en, he = (re.findall(r"[a-z]+", x) for x in (nr, nh))
            vals += [len(en) - sum(edits(en, he)[:2]), len(en)]
            for g in (item["group"], "ALL"):
                groups[g] = [x + y for x, y in zip(groups.get(g, [0] * len(vals)), vals)]
    finally:
        stop.set(); t.join()
    res = {g: {"rawWER": round(v[0] / v[1], 4), "WER": round(sum(v[2:5]) / v[5], 4), "CER": round(v[6] / v[7], 4),
               "S/D/I": v[2:5], "words": v[5], "audio_s": round(v[8], 1), "time_s": round(v[9], 2), "RTF": round(v[9] / v[8], 4),
               "repeats": v[10], "englishWordRecall": round(v[11] / v[12], 4) if v[12] else None} for g, v in groups.items()}
    print(json.dumps({"precision": e.precision, "load_s": round(load, 1), "peak_rss_mb": rss[0] >> 20, "gpu_base_mb": base,
                      "gpu_peak_total_mb": max(gpu, default=0)}))
    for g, v in res.items(): print(g, json.dumps(v))
    if a.save_text: a.save_text.write_text(json.dumps(text, ensure_ascii=False, indent=1), encoding="utf-8")
if __name__ == "__main__":
    main()
