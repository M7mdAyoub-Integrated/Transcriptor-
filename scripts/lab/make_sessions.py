"""Concatenate utterances of a set into multi-minute recordings to test the whole pipeline (VAD cutting included).

  python scripts/lab/make_sessions.py mixat_tune [per_session=8] [suffix=_s]  ->  benchmarks/sets/mixat_tune_s.json + wavs
(per_session=1000 suffix=_long: one long recording per group, for steps that look at a whole recording)
Utterances keep their order (Mixat rows are consecutive podcast segments), separated by 0.4-1.2 s of silence."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RATE, SETS, load_manifests, read_wav, write_wav  # noqa: E402


def main(name, per=8, suffix="_s"):
    items, out, groups = load_manifests(name), [], {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    (SETS / f"{name}{suffix}").mkdir(exist_ok=True)
    for group, its in groups.items():
        for n in range(0, len(its), per):
            part, audio = its[n:n + per], []
            for k, it in enumerate(part):
                audio += [read_wav(it["path"]), np.zeros(int(RATE * (0.4 + 0.2 * ((n + k) % 5))), np.float32)]
            sid = f"{name}_{group}_{n // per}"
            data = np.concatenate(audio)
            write_wav(SETS / f"{name}{suffix}" / f"{sid}.wav", data)
            out.append({"id": sid, "set": f"{name}{suffix}", "group": group, "split": part[0].get("split"), "dataset": part[0]["dataset"],
                        "audio": f"{name}{suffix}/{sid}.wav", "dur": round(len(data) / RATE, 2), "ref": " ".join(i["ref"] for i in part)})
    (SETS / f"{name}{suffix}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}{suffix}: {len(out)} recordings, {sum(o['dur'] for o in out) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8, sys.argv[3] if len(sys.argv) > 3 else "_s")
