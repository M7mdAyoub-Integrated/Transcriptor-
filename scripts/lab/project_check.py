"""What the project's terms (backend/app/project.py, documents in the folder `project`) change in text the app has
already written. Prints the terms found, and for each body of text how many words change and each distinct change.

  python scripts/lab/project_check.py terms                the names and abbreviations taken from the documents
  python scripts/lab/project_check.py kii                  the interview transcripts in transcripts/*.txt
  python scripts/lab/project_check.py out e_final ...      stored test outputs runtime/lab/out/<name>.json (unrelated
                                                           speech: every change there is a mistake)
  python scripts/lab/project_check.py audit                every Arabic word of the public wordfreq list (620,000; needs
                                                           runtime/lab/wf, see build_words.py) that the "said as a word"
                                                           rule reads as one of the terms: all should be spellings of it
Only the changed words are printed, never the sentences around them."""
import collections
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import project  # noqa: E402
from app.config import engine_config  # noqa: E402


def changes(p, lines):
    found, words = collections.Counter(), 0
    for line in lines:
        new = p.apply(line)
        words += len(line.split())
        if new != line:
            a, b = line.split(), new.split()
            for tag, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag != "equal":
                    found[(" ".join(a[i:j]), " ".join(b[k:m]))] += 1
    return words, found


def show(title, words, found, most=60):
    print(f"{title}: {words} words, {sum(found.values())} changes, {len(found)} distinct")
    for (a, b), n in found.most_common(most):
        print(f"   {n:3d}  {a}  ->  {b}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = project.load({"project": {"folder": "project"}, **engine_config()})
    if p is None:
        sys.exit("no project documents")
    what = sys.argv[1]
    if what == "terms":
        print(p.size, "terms;", len(p.names), "names:", " ".join(sorted(p.names.values())))
        print("terms the documents write both ways: in Arabic letters", p.arabic, "| in Latin letters", p.roman)
        print(len(p.spelled), "abbreviations that can be spelled out:", " ".join(s for s, _, _ in p.spelled))
        said = sorted({shape for ways in p.said.values() for _, shape in ways})
        print(len(said), "that can be said as a word:", " ".join(said))
        print(len(p.cases), "whose letter case is kept:", " ".join(p.cases.values()))
    elif what == "audit":
        sys.path.insert(0, str(ROOT / "runtime" / "lab" / "wf"))
        from wordfreq import top_n_list, zipf_frequency
        hits = []
        for word in top_n_list("ar", 10 ** 7, wordlist="large"):
            if re.fullmatch("[ء-يپچڤگ]+", word):
                shape = next((s for s in (p._said(stem, written=True) for _, stem in project._stems(word)) if s), None)
                if shape:
                    hits.append((zipf_frequency(word, "ar", wordlist="large"), word, shape, p._everyday(word)))
        hits.sort(reverse=True)
        print(len(hits), "words read as a term;", sum(not h[3] for h in hits), "of them are not kept back as everyday or document words:")
        print(" ".join(f"{w}:{s}:{f:.1f}" for f, w, s, kept in hits if not kept))
    elif what == "kii":
        total = collections.Counter()
        for n, path in enumerate(sorted((ROOT / "transcripts").glob("*.txt")), 1):
            lines = [x for x in path.read_text(encoding="utf-8-sig").splitlines() if x and not re.match(r"^Speaker \d", x)]
            words, found = changes(p, lines)
            show(f"interview {n}", words, found, 0)
            total.update(found)
        show("all interviews", 0, total)
    else:
        for name in sys.argv[2:]:
            data = json.loads((ROOT / "runtime" / "lab" / "out" / f"{name}.json").read_text(encoding="utf-8"))
            show(f"{name} ({data.get('sets', '')})", *changes(p, [u["text"] for u in data["utts"].values() if u.get("text")]))


if __name__ == "__main__":
    main()
