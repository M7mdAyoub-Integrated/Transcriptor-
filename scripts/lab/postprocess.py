"""Post-decoding hooks for lab strategies: post(lab, result, strategy) -> text."""


def _words(text):
    return [w.strip(".,،؟?!:؛ ") for w in text.split() if w.strip(".,،؟?!:؛ ")]


def echoes(text, hint, run=3):
    """True when the text contains a run of `run` consecutive words of the hint (the model parroting its prompt)."""
    words, source = _words(text), _words(hint or "")
    grams = {tuple(source[i:i + run]) for i in range(len(source) - run + 1)}
    return any(tuple(words[i:i + run]) in grams for i in range(len(words) - run + 1))


def echo_guard(lab, r, S):
    """Decode again without the hint when the hinted result parrots the hint."""
    hint = S.get(f"hint_{r['lang']}")
    if not hint or not echoes(r["text"], hint):
        return r["text"]
    seq = [x for x in r["prompt"] if x >= r["tok"].sot]  # start-of-transcript sequence without the previous-text slot
    return lab.generate(r["enc"], seq, r["tok"], beam=S.get("beam", 5))["text"]
