"""Second reading of a transcript: where the two speech models wrote different words, someone who reads the
language chooses between the two versions (never adding words that neither model wrote).

  python scripts/lab/fuse.py sheet <source> [--limit N] [--skip N]   -> prints the choice sheet, saves its structure
  python scripts/lab/fuse.py apply <source> <answers file>           -> builds the chosen text; on public clips with a
                                                                        known transcript it also scores it

Sources: "mixat" and "iq200" (public clips, to test whether the chooser does better than the app alone) and "kii"
(runtime/lab/kii/clips.json, the real interviews). The sheet shows each clip as one line; words both models agree on
(up to spelling conventions) appear once, the rest as {app version|original model's version}. An answers file has
one line per clip that has choices: "<number>: ABBA" (one letter per pair of braces, A = first, B = second).
The sheet never contains reference transcripts."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, clean_reference, lev, load_manifests, normalize  # noqa: E402


def key(token):
    return normalize(token, fold=True)


def words(text):
    return [t for t in text.replace("{", " ").replace("}", " ").replace("|", " ").split() if key(t)]


def align(a, b):
    """-> [(tokens of a, tokens of b)]: equal stretches (b side None) and differing stretches, in order"""
    ka, kb = [key(t) for t in a], [key(t) for t in b]
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ka[i - 1] != kb[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and ka[i - 1] == kb[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(("=", a[i - 1], None))
            i, j = i - 1, j - 1
        elif i and j and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(("x", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("x", a[i - 1], None))
            i -= 1
        else:
            ops.append(("x", None, b[j - 1]))
            j -= 1
    out = []
    for op, x, y in reversed(ops):
        if op == "=":
            if out and out[-1][1] is None:
                out[-1][0].append(x)
            else:
                out.append(([x], None))
        else:
            if not out or out[-1][1] is None:
                out.append(([], []))
            if x is not None:
                out[-1][0].append(x)
            if y is not None:
                out[-1][1].append(y)
    return out


def clips(source):
    """-> [{id, a (the app's text), b (the original model's text), ref (public sources only)}] in a fixed order"""
    if source == "kii":
        return json.loads((LAB / "kii" / "clips.json").read_text(encoding="utf-8"))
    if source == "mixat":
        dump = json.loads((LAB / "merge_dump.json").read_text(encoding="utf-8"))
        a, b = dump["smart: all of it only if English is heard"], dump["original only"]
        items = load_manifests("mixat_hold")
    else:
        a = {k: v["text"] for k, v in json.loads((LAB / "out" / "ft_iq200.json").read_text(encoding="utf-8"))["utts"].items()}
        b = {k: v["text"] for k, v in json.loads((LAB / "out" / "v3_iq200.json").read_text(encoding="utf-8"))["utts"].items()}
        items = load_manifests("iq200")
    out = [{"id": it["id"], "a": a[it["id"]], "b": b[it["id"]], "ref": clean_reference(it["ref"], it["dataset"])}
           for it in items if it["id"] in a and it["id"] in b]
    return sorted(out, key=lambda c: key(c["id"])[::-1])  # a fixed shuffle: neighbours are unrelated clips


def sheet(a):
    rows = clips(a.source)[a.skip:a.skip + a.limit]
    plan = []
    for n, c in enumerate(rows, a.skip + 1):
        parts = align(words(c["a"]), words(c["b"]))
        plan.append({"n": n, "id": c["id"], "parts": parts})
        line = " ".join(" ".join(x) if y is None else "{" + " ".join(x) + "|" + " ".join(y) + "}" for x, y in parts)
        print(f"{n}: {line}")
    target = LAB / "fuse" / f"{a.source}_plan.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
    keep = {p["n"]: p for p in old}
    keep.update({p["n"]: p for p in plan})
    target.write_text(json.dumps([keep[k] for k in sorted(keep)], ensure_ascii=False), encoding="utf-8")
    spans = sum(1 for p in plan for _, y in p["parts"] if y is not None)
    print(f"# {len(plan)} clips, {spans} choices", file=sys.stderr)


def chosen(parts, letters):
    out, k = [], 0
    for x, y in parts:
        if y is None:
            out += x
        else:
            out += y if letters[k:k + 1] == "B" else x
            k += 1
    return " ".join(out)


def apply(a):
    plan = json.loads((LAB / "fuse" / f"{a.source}_plan.json").read_text(encoding="utf-8"))
    answers = {}
    for line in Path(a.answers).read_text(encoding="utf-8").splitlines():
        if ":" in line:
            n, letters = line.split(":", 1)
            answers[int(n)] = "".join(ch for ch in letters.upper() if ch in "AB")
    refs = {c["id"]: c.get("ref") for c in clips(a.source)}
    fused, total = {}, {"ref": 0, "a": 0, "b": 0, "fused": 0, "best": 0, "choices": 0, "took_b": 0, "clips": 0}
    for p in plan:
        if a.only_answered and p["n"] not in answers and any(y is not None for _, y in p["parts"]):
            continue
        spans = sum(1 for _, y in p["parts"] if y is not None)
        letters = answers.get(p["n"], "")
        if len(letters) != spans and letters:
            sys.exit(f"clip {p['n']}: {spans} choices but {len(letters)} letters")
        letters = letters or "A" * spans
        fused[p["id"]] = chosen(p["parts"], letters)
        total["choices"] += spans
        total["took_b"] += letters.count("B")
        total["clips"] += 1
        ref = refs.get(p["id"])
        if ref:
            r = normalize(ref).split()
            total["ref"] += len(r)
            for name, text in (("a", chosen(p["parts"], "A" * spans)), ("b", chosen(p["parts"], "B" * spans)), ("fused", fused[p["id"]])):
                total[name] += lev(r, normalize(text).split())
            best = list("A" * spans)  # the most a chooser could gain: try each choice the other way, one at a time
            for k in range(spans):
                for letter in "AB":
                    trial = best[:k] + [letter] + best[k + 1:]
                    if lev(r, normalize(chosen(p["parts"], "".join(trial))).split()) < lev(r, normalize(chosen(p["parts"], "".join(best))).split()):
                        best = trial
            total["best"] += lev(r, normalize(chosen(p["parts"], "".join(best))).split())
    (LAB / "fuse" / f"{a.source}_fused.json").write_text(json.dumps(fused, ensure_ascii=False), encoding="utf-8")
    print(f"{total['clips']} clips, {total['choices']} choices, the original model's version taken in {total['took_b']}")
    if total["ref"]:
        print("word errors against the known transcript (%d words): app %.1f%%  original model %.1f%%  chosen %.1f%%  "
              "best possible choosing %.1f%%" % (total["ref"], *(100 * total[k] / total["ref"] for k in ("a", "b", "fused", "best"))))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("source")
    s.add_argument("--limit", type=int, default=10 ** 6)
    s.add_argument("--skip", type=int, default=0)
    w = sub.add_parser("apply")
    w.add_argument("source")
    w.add_argument("answers")
    w.add_argument("--only-answered", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sheet(a) if a.what == "sheet" else apply(a)


if __name__ == "__main__":
    main()
