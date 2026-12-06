"""Score hypothesis files against the evaluation sets.

  python scripts/lab/score.py OUT.json [OUT.json ...] [--vs BASE.json] [--details]
OUT.json = {"label", "sets": "a,b", "utts": {id: {"text", "time"}}} as written by the lab runners.
Columns: WER (normalised), WERf (also folding spelling conventions), CER, EN recall / precision of Latin-script
words, lat/k = Latin words per 1000 reference words where the reference has none (false English)."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, align, is_latin, lev, load_manifests, normalize  # noqa: E402


def utt_stats(ref, hyp):
    rn, hn = normalize(ref), normalize(hyp)
    rw, hw = rn.split(), hn.split()
    ren, hen = [w for w in rw if is_latin(w)], [w for w in hw if is_latin(w)]
    return {
        "words": len(rw), "err": lev(rw, hw),
        "errf": lev(normalize(ref, True).split(), normalize(hyp, True).split()),
        "chars": len(rn.replace(" ", "")), "cerr": lev(rn.replace(" ", ""), hn.replace(" ", "")),
        "ren": len(ren), "hen": len(hen), "men": sum(op == "=" for op, _, _ in align(ren, hen)),
    }


def score(out, details=False):
    items = load_manifests(out["sets"])
    groups, per_utt, missing, rows = {}, {}, 0, []
    for it in items:
        h = out["utts"].get(it["id"])
        if h is None:
            missing += 1
            continue
        s = utt_stats(it["ref"], h["text"])
        s["dur"], s["time"] = it["dur"], h.get("time", 0.0)
        per_utt[it["id"]] = (it["set"], it["group"], s)
        for key in ((it["set"], it["group"]), (it["set"], "ALL")):
            g = groups.setdefault(key, {"n": 0})
            g["n"] += 1
            for k, v in s.items():
                g[k] = g.get(k, 0) + v
        if details:
            ops = align(normalize(it["ref"]).split(), normalize(h["text"]).split())
            rows.append({"id": it["id"], "set": it["set"], "group": it["group"], "ref": it["ref"], "hyp": h["text"],
                         "errors": [(o, r, y) for o, r, y in ops if o != "="], **{k: s[k] for k in ("words", "err")}})
    if details:
        (LAB / "details").mkdir(parents=True, exist_ok=True)
        (LAB / "details" / f"{out['label']}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return groups, per_utt, missing


def fmt(g):
    pct = lambda a, b: f"{100 * a / b:5.1f}" if b else "    -"
    lat = f"{1000 * g['hen'] / g['words']:5.1f}" if not g["ren"] and g["words"] else "    -"
    rtf = f"{g['time'] / g['dur']:.3f}" if g.get("time") else "    -"
    return (f"{g['n']:4d} {g['words']:6d}  {pct(g['err'], g['words'])} {pct(g['errf'], g['words'])} {pct(g['cerr'], g['chars'])}  "
            f"{pct(g['men'], g['ren'])} {pct(g['men'], g['hen'])} {lat}  {rtf}")


def bootstrap(a, b, key, n=2000, seed=7):
    """Paired bootstrap over utterances: WER(b) - WER(a) for one (set, group)."""
    ids = [i for i in a if i in b and (a[i][0], a[i][1]) == key or (i in b and key[1] == "ALL" and a[i][0] == key[0])]
    if len(ids) < 10:
        return None
    rnd, deltas = random.Random(seed), []
    for _ in range(n):
        pick = [ids[rnd.randrange(len(ids))] for _ in ids]
        w = sum(a[i][2]["words"] for i in pick) or 1
        deltas.append(100 * (sum(b[i][2]["err"] for i in pick) - sum(a[i][2]["err"] for i in pick)) / w)
    deltas.sort()
    return deltas[n // 2], deltas[int(n * .025)], deltas[int(n * .975)], sum(d < 0 for d in deltas) / n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--vs", type=Path)
    p.add_argument("--details", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    base = score(json.loads(a.vs.read_text(encoding="utf-8")))[1] if a.vs else None
    print(f"{'label':28s} {'set:group':34s}    n  words    WER  WERf   CER  ENrec ENprc lat/k    RTF")
    for path in a.outs:
        out = json.loads(path.read_text(encoding="utf-8"))
        groups, per_utt, missing = score(out, a.details)
        for key in sorted(groups):
            line = f"{out['label'][:28]:28s} {(key[0] + ':' + key[1])[:34]:34s} {fmt(groups[key])}"
            if base:
                b = bootstrap(base, per_utt, key)
                if b:
                    line += f"   dWER {b[0]:+5.1f} [{b[1]:+5.1f},{b[2]:+5.1f}] p(better)={b[3]:.2f}"
            print(line)
        if missing:
            print(f"{out['label']}: {missing} utterances missing")
        if a.json:
            print(json.dumps({f"{k[0]}:{k[1]}": v for k, v in groups.items()}))


if __name__ == "__main__":
    main()
