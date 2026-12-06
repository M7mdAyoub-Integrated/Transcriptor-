"""Decode the test windows with one CTranslate2 model through the app's decoder, one window at a time, saving each
result as it goes. A window that runs longer than --limit seconds ends the process (faulthandler prints where it was);
the next run marks that window stuck, skips it and goes on. Order: --first .. end, then 0 .. --first-1."""
import argparse
import faulthandler
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\transcript")
sys.path.insert(0, str(ROOT / "scripts" / "train"))
from shared import CACHE, full_speed, gpu_lock, key, need_gpu, read_jsonl, setup_console  # noqa: E402


def main():
    setup_console()
    full_speed()
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--limit", type=int, default=180)
    a = p.parse_args()
    rows = read_jsonl(CACHE / "test.jsonl")
    started, done, stuck = set(), set(), set()
    if a.out.exists():
        for line in a.out.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            (stuck if d.get("stuck") else done if "text" in d else started).add(d["i"])
    out = a.out.open("a", encoding="utf-8")

    def write(d):
        out.write(json.dumps(d, ensure_ascii=False) + "\n")
        out.flush()

    for i in sorted(started - done - stuck):
        print(f"window {i} was running when the last run ended: marked stuck", flush=True)
        write({"i": i, "key": key(rows[i]), "stuck": True, "limit": a.limit})
        stuck.add(i)
    order = [i for i in list(range(a.first, len(rows))) + list(range(a.first)) if i not in done and i not in stuck]
    print(f"{len(order)} windows to go, {len(done)} done, stuck: {sorted(stuck)}", flush=True)
    if not order:
        return
    sys.path.insert(0, str(ROOT / "backend"))
    from app.transcription import Decoder
    with gpu_lock():
        need_gpu(4.0, False)
        t0 = time.perf_counter()
        dec = Decoder(a.model, "cuda", "float16", beam_size=5)
        print(f"{a.model} loaded in {time.perf_counter() - t0:.0f}s", flush=True)
        for n, i in enumerate(order):
            r = rows[i]
            write({"i": i, "start": True})
            audio = np.load(r["audio"])
            faulthandler.dump_traceback_later(a.limit, exit=True)
            t = time.perf_counter()
            lines, _ = dec.decode(dec.encode(audio), "ar")
            faulthandler.cancel_dump_traceback_later()
            took = time.perf_counter() - t
            write({"i": i, "key": key(r), "text": " ".join(lines), "time": round(took, 3)})
            if took > 10 or n % 25 == 0:
                print(f"  window {i} ({r['dur']:.1f}s audio) {took:.1f}s; {n + 1}/{len(order)}", flush=True)
    print("all windows done", flush=True)


if __name__ == "__main__":
    main()
