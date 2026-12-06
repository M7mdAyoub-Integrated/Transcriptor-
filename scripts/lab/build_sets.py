"""Download utterance-level evaluation sets (public Hub data, fetched without login) into benchmarks/sets.

  mixat_tune / mixat_hold : sqrk/mixat-tri (CC-BY-NC-SA-4.0) Emirati Arabic-English podcast speech, English in Latin letters
  iq_test / iq_train / sa_test : oddadmix/dialectal-arabic-lahgtna-v2 (no licence stated; local evaluation only)
  fleurs_tune / fleurs_hold : google/fleurs ar_eg + en_us (CC-BY-4.0) read speech
Usage: python scripts/lab/build_sets.py [set ...]"""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.transcription import decode  # noqa: E402
from common import SETS, clean_reference, write_wav  # noqa: E402

API = "https://datasets-server.huggingface.co"


def get(url, tries=8):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(4 * (i + 1) if "loading" not in str(e) else 20)


def page(dataset, config, split, offset, length=100, where=None):
    """Rows [offset, offset+length). The server fails on big pages at some offsets, so fetch small pages and back off."""
    rows, pos, end, step, failures, waits = [], offset, offset + length, 25, 0, 0
    while pos < end:
        n = min(step, end - pos)
        q = {"dataset": dataset, "config": config, "split": split, "offset": pos, "length": n}
        if where:
            q["where"] = where
        try:
            d = json.loads(urllib.request.urlopen(f"{API}/{'filter' if where else 'rows'}?{urllib.parse.urlencode(q)}",
                                                  timeout=120).read())
        except Exception as e:
            body = e.read().decode("utf-8", "replace") if hasattr(e, "read") else str(e)
            if "loading" in body and waits < 20:
                waits += 1
                time.sleep(20)
                continue
            failures += 1
            if failures > 80:
                raise RuntimeError(f"{getattr(e, 'code', '')} {body[:120]}")
            if step > 5:
                step = max(5, step // 2)
            else:
                pos += n  # this small window keeps failing: skip it
                step = 25
            time.sleep(2)
            continue
        rows += d["rows"]
        pos += n
        if len(d["rows"]) < n:
            break
    return rows


def fetch(job):
    name, uid, url, lo, hi = job
    out = SETS / name / f"{uid}.wav"
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(get(url))
        audio = decode(tmp, 600)
        tmp.unlink()
        if not lo <= len(audio) / 16000 <= hi:
            return None
        write_wav(out, audio)
        return len(audio) / 16000
    import wave
    with wave.open(str(out)) as w:
        return w.getnframes() / 16000


def build(name, plan, lo=1.5, hi=28.0):
    """plan: list of (rows, quota, meta_fn) ; meta_fn(row_idx, row) -> dict(id, ref, group, split, dataset) or None."""
    (SETS / name).mkdir(parents=True, exist_ok=True)
    items = []
    for rows, quota, meta in plan:
        picked = []
        for r in rows:
            m = meta(r["row_idx"], r["row"])
            if m and m["ref"].strip():
                picked.append((m, r["row"]["audio"][0]["src"]))
            if len(picked) >= quota * 2:
                break
        with ThreadPoolExecutor(6) as ex:
            durs = list(ex.map(fetch, [(name, m["id"], url, lo, hi) for m, url in picked]))
        kept = [(m, d) for (m, _), d in zip(picked, durs) if d][:quota]
        for m, d in kept:
            m.update(audio=f"{name}/{m['id']}.wav", dur=round(d, 2), set=name, ref=clean_reference(m["ref"], m["dataset"]))
            items.append(m)
    (SETS / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(i["dur"] for i in items)
    groups = {}
    for i in items:
        groups[i["group"]] = groups.get(i["group"], 0) + 1
    print(f"{name}: {len(items)} utterances, {total / 60:.1f} min, {groups}", flush=True)


def mixat(split, offsets, name, per_cs, per_ar):
    plan = []
    for off in offsets:
        rows = page("sqrk/mixat-tri", "default", split, off)

        def meta(idx, row, want):
            if row["language"] != want or not 1500 <= row["duration_ms"] <= 28000:
                return None
            return {"id": f"mx_{split}_{idx}", "ref": row["transcript"], "group": "cs" if want == "CS" else "arabic_gulf",
                    "split": name.split("_")[1], "dataset": "mixat"}
        plan.append((rows, per_cs, lambda i, r: meta(i, r, "CS")))
        plan.append((rows, per_ar, lambda i, r: meta(i, r, "Arabic")))
    build(name, plan)


def lahgtna(split, code, name, quota, group, dataset="oddadmix/dialectal-arabic-lahgtna-v2"):
    rows, off = [], 0
    while len(rows) < quota * 2:
        got = page(dataset, "default", split, off, 100, where=f"\"language\"='{code}'")
        rows += got
        off += 100
        if len(got) < 100:
            break

    def meta(idx, row):
        return {"id": f"lg_{code}_{split}_{idx}", "ref": row["transcript_text"], "group": group, "split": split, "dataset": "lahgtna"}
    build(name, [(rows, quota, meta)])


def fleurs(name, offset, quota):
    plan = []
    for cfg, group in (("ar_eg", "arabic_msa"), ("en_us", "english")):
        rows, seen = page("google/fleurs", cfg, "validation", offset), set()

        def meta(idx, row, cfg=cfg, group=group, seen=seen):
            if row["id"] in seen:
                return None
            seen.add(row["id"])
            return {"id": f"fl_{cfg}_{idx}", "ref": row["raw_transcription"], "group": group, "split": name.split("_")[1], "dataset": "fleurs"}
        plan.append((rows, quota, meta))
    build(name, plan)


def fleurs_multi(name, configs, quota):
    """Other languages (read speech) to check that the multilingual model still handles them."""
    plan = []
    for cfg in configs:
        rows, seen = page("google/fleurs", cfg, "validation", 0, 30), set()

        def meta(idx, row, cfg=cfg, seen=seen):
            if row["id"] in seen:
                return None
            seen.add(row["id"])
            return {"id": f"fl_{cfg}_{idx}", "ref": row["raw_transcription"], "group": cfg, "split": "check", "dataset": "fleurs"}
        plan.append((rows, quota, meta))
    build(name, plan)


TARGETS = {
    "multi": lambda: fleurs_multi("multi", ("ckb_iq", "fa_ir", "tr_tr", "fr_fr"), 12),
    "mixat_tune": lambda: mixat("train", (0, 1400, 2800), "mixat_tune", 17, 8),
    "mixat_hold": lambda: mixat("test", (200, 500, 800, 1150, 1300, 1450), "mixat_hold", 17, 8),
    "iq_test": lambda: lahgtna("test", "iq", "iq_test", 60, "iraqi"),
    "iq_train": lambda: lahgtna("train", "iq", "iq_train", 120, "iraqi_seen_by_lahgtna_models"),
    "sa_test": lambda: lahgtna("test", "sa", "sa_test", 60, "saudi"),
    # dialect-balanced Lahgtna v3-small: 200 held-out clips per dialect (in-domain for the oddadmix *-v2 models)
    "iq200": lambda: lahgtna("test", "iq", "iq200", 100, "iraqi", "oddadmix/lahgtna-v3-small"),
    "sa100": lambda: lahgtna("test", "sa", "sa100", 100, "saudi_gulf", "oddadmix/lahgtna-v3-small"),
    "fleurs_tune": lambda: fleurs("fleurs_tune", 0, 40),
    "fleurs_hold": lambda: fleurs("fleurs_hold", 250, 40),
}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for target in sys.argv[1:] or TARGETS:
        try:
            TARGETS[target]()
        except Exception as e:
            print(f"{target}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
