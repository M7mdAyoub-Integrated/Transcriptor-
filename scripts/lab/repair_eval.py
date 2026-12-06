"""Measure the repair step (backend/app/repair.py) on long recordings with known text.

  python scripts/lab/repair_eval.py run iq200_long sa_test_long ...
        transcribes each recording once with every candidate weighed and nothing repaired
        -> runtime/lab/out/repair_<set>.json  {recording id: {"text", "trace"}}
  python scripts/lab/repair_eval.py score iq200_long sa_test_long ... [--list 1.5] [--unguarded]
        for a range of margins: the changes the step would make, how many make a wrong word right, a right word
        wrong, or neither (by the known text), and the word error rate. --list M prints every change at margin M.
        --unguarded: without the rules for words that are left alone (as the step was first measured).

A change is "right" when the known text holds the new word and not the old one, "wrong" when it holds the old one and
not the new one, "neither" otherwise. Long recordings: scripts/lab/make_sessions.py <set> 1000 _long.
Stop the app before "run"."""
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, ROOT, gpu_lock, lev, load_manifests, normalize, read_wav  # noqa: E402

sys.path.insert(0, str(ROOT / "backend"))
EDGE = ".,،؟?!:؛;\"'()[]«»…-"


def run(names):
    from app.config import engine_config, full_speed
    from app.transcription import Engine
    full_speed()
    cfg = engine_config()
    cfg["repair"] = {"least_uses": 2, "margin": -1e9}  # weigh everything, change nothing
    with gpu_lock():
        e = Engine(cfg)
        e.load()
        for name in names:
            out = {}
            for it in load_manifests(name):
                t, e.trace = time.time(), []
                text = " ".join(e.transcribe(read_wav(it["path"])))
                out[it["id"]] = {"text": text, "trace": e.trace}
                print(f"{it['id']}: {it['dur'] / 60:.1f} min in {time.time() - t:.0f}s, {len(text.split())} words, "
                      f"{len(e.trace)} candidates", flush=True)
            (LAB / "out" / f"repair_{name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def guard():
    """The words the step leaves alone since round 9 (repair.carries, repair.dialect) -> skip(word, other). The
    traces were made before those rules, so the score applies them afterwards."""
    from app import project, repair
    from app.config import engine_config
    known = project.load(engine_config())
    ordinary = project.ordinary_words()
    everyday = known._everyday if known else (lambda word: project._listed(word, ordinary))
    return lambda word, other: repair.carries(word, everyday) or repair.dialect(word, other)


def choose(trace, least, margin, skip=lambda word, other: False):
    """The changes the step makes with these settings -> {word: (other, gain)}."""
    best = {}
    for row in trace:
        word, other, uses, gain = row[1], row[2], row[3], row[-1] if len(row) == 5 else row[5]
        if len(row) == 7 and row[4] != "recording":  # traces of round 9 also hold the sources that were dropped
            continue
        if skip(word, other):
            continue
        if uses >= least and gain >= -margin and gain > best.get(word, ("", -1e9))[1]:
            best[word] = (other, gain)
    return best


def apply(text, made):
    out = []
    for token in text.split():
        core = token.strip(EDGE)
        out.append(token.replace(core, made[core][0]) if core in made else token)
    return " ".join(out)


def kind(word, other, have):
    a, b = normalize(word), normalize(other)
    return "right" if b in have and a not in have else "wrong" if a in have and b not in have else "neither"


def score(names, show):
    sys.stdout.reconfigure(encoding="utf-8")
    data = {}
    for name in names:
        saved = json.loads((LAB / "out" / f"repair_{name}.json").read_text(encoding="utf-8"))
        for it in load_manifests(name):
            data[it["id"]] = (normalize(it["ref"]).split(), saved[it["id"]]["text"], saved[it["id"]]["trace"])
    words = sum(len(ref) for ref, _, _ in data.values())
    base = sum(lev(ref, normalize(text).split()) for ref, text, _ in data.values())
    print(f"{len(data)} recordings, {words} words; without the step {base} errors = {100 * base / words:.2f}%")
    skip = (lambda word, other: False) if "--unguarded" in sys.argv else guard()
    print("least uses  margin  changes  right  wrong  neither  errors      %")
    for least in (2, 3):
        for margin in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
            errors, kinds, lines = 0, collections.Counter(), []
            for ref, text, trace in data.values():
                made = choose(trace, least, margin, skip)
                errors += lev(ref, normalize(apply(text, made)).split())
                for word, (other, gain) in made.items():
                    kinds[kind(word, other, set(ref))] += 1
                    lines.append((gain, word, other, kind(word, other, set(ref))))
            print(f"{least:10d}  {margin:6.1f}  {sum(kinds.values()):7d}  {kinds['right']:5d}  {kinds['wrong']:5d}  {kinds['neither']:7d}  "
                  f"{errors:6d}  {100 * errors / words:5.2f}")
            if show == margin and least == 2:
                for gain, word, other, k in sorted(lines, reverse=True):
                    print(f"      {gain:+6.2f}  {word} -> {other}   {k}")


if __name__ == "__main__":
    names = [a for a in sys.argv[2:] if not a.startswith("--") and not a.replace(".", "").isdigit()]
    if sys.argv[1] == "run":
        run(names)
    else:
        score(names, float(sys.argv[sys.argv.index("--list") + 1]) if "--list" in sys.argv else -1)
