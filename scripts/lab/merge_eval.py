"""Offline comparison of ways to combine the original model and the Iraqi-trained add-on (no GPU needed).

Reads lab outputs for the same utterances: b_plain / b_hint (original large-v3) and f_plain_ar / f_dual_ar /
f_dual_hint_ar (Iraqi-trained, decoded as Arabic) and prints scores for each recipe.
  python scripts/lab/merge_eval.py mixat_tune,mixat_hold [prefix_b=b prefix_f=f]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, ROOT, load_manifests  # noqa: E402
from score import fmt, utt_stats  # noqa: E402

sys.path.insert(0, str(ROOT / "backend"))
from app.english import LATIN, echoes, graft  # noqa: E402
from app.transcription import load_glossary, only_script_differs, use_english_script  # noqa: E402

HINT = "هسه عدنا meeting ويا الـ team، لازم أخلص الـ project قبل الـ deadline وأدز email للـ manager. شنو رأيك بالـ application الجديد؟"


def load(label, sets):
    out = json.loads((LAB / "out" / f"{label}.json").read_text(encoding="utf-8"))
    return out["utts"]


def main(sets, names):
    sys.stdout.reconfigure(encoding="utf-8")
    items = load_manifests(sets)
    U = {k: load(v, sets) for k, v in names.items() if (LAB / "out" / f"{v}.json").exists()}
    G = load_glossary()
    words = lambda t: use_english_script(t, G)

    def arabic(i):
        return U["b_plain"][i]["clips"][0]["lang"] == "ar"

    recipes = {
        "original only": lambda i: words(U["b_plain"][i]["text"]) if arabic(i) else U["b_plain"][i]["text"],
        "add-on plain": lambda i: words(U["f_plain"][i]["text"]),
        "add-on <|en|>": lambda i: words(U["f_dual"][i]["text"]),
        "add-on + own guarded hint": lambda i: words(
            U["f_dual_hint"][i]["text"] if only_script_differs(U["f_dual"][i]["text"], U["f_dual_hint"][i]["text"], HINT)
            else U["f_dual"][i]["text"]),
        "add-on plain + graft": lambda i: words(graft(U["f_plain"][i]["text"], U["b_hint"][i]["text"], HINT)),
        "add-on <|en|> + graft": lambda i: words(graft(U["f_dual"][i]["text"], U["b_hint"][i]["text"], HINT)),
        "guarded hint + graft": lambda i: words(graft(
            U["f_dual_hint"][i]["text"] if only_script_differs(U["f_dual"][i]["text"], U["f_dual_hint"][i]["text"], HINT)
            else U["f_dual"][i]["text"], U["b_hint"][i]["text"], HINT)),
    }
    def english_there(i):
        b = U["b_hint"][i]["text"]
        return bool(LATIN.search(b)) and not echoes(b, HINT)

    def smart(i, guard=True):
        if not english_there(i):
            return words(U["f_plain"][i]["text"])  # no sign of English: the add-on's plain decoding is its best
        text = U["f_dual"][i]["text"]
        if guard and only_script_differs(text, U["f_dual_hint"][i]["text"], HINT):
            text = U["f_dual_hint"][i]["text"]
        return words(graft(text, U["b_hint"][i]["text"], HINT))
    recipes["smart: all of it only if English is heard"] = smart
    recipes["smart without the add-on's own hint"] = lambda i: smart(i, False)
    print("clips where the original model's hinted text shows English:", sum(english_there(it["id"]) for it in items if it["id"] in U["b_hint"]),
          "of", sum(it["id"] in U["b_hint"] for it in items))
    print(f"{'recipe':28s} {'set:group':24s}    n  words    WER  WERf   CER  ENrec ENprc lat/k")
    dump = {}
    for name, fn in recipes.items():
        if any(k not in U for k in ("b_plain",)):
            continue
        groups = {}
        for it in items:
            i = it["id"]
            try:
                text = fn(i) if arabic(i) or name == "original only" else U["b_plain"][i]["text"]
            except KeyError:
                continue  # utterance (or a whole recipe input) not decoded
            dump.setdefault(name, {})[i] = text
            s = utt_stats(it["ref"], text)
            g = groups.setdefault((it["set"], it["group"]), {"n": 0})
            g["n"] += 1
            for k, v in s.items():
                g[k] = g.get(k, 0) + v
        for key in sorted(groups):
            print(f"{name[:40]:40s} {(key[0] + ':' + key[1])[:24]:24s} {fmt(groups[key])}")
    (LAB / "merge_dump.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    names = {"b_plain": "b_plain", "b_hint": "b_hint", "f_plain": "f_plain_ar", "f_dual": "f_dual_ar", "f_dual_hint": "f_dual_hint_ar"}
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        names[k] = v
    main(sys.argv[1], names)
