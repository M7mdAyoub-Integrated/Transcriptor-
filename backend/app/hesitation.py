"""Two-pass Arabic: the trained add-on's words, with the hesitation sounds (آآ, ااا, امم...) that the untouched
add-on hears put back.

Typed captions never contain hesitation sounds, so the add-on trained on them leaves them out (BENCHMARK.md,
2026-12-03), and the user keeps them. The untouched add-on decodes the same clip; the two texts are lined up word by
word, and each hesitation sound that only the untouched add-on wrote goes into the trained add-on's text at that place,
in the untouched add-on's spelling. The trained add-on's own words are never changed, moved or removed."""
import re
import unicodedata

HESITATION = re.compile(r"ا{2,}|ا*م{2,}|ا+ه{2,}|h*m{2,}|u+[hm]+|e+[hr]+m*|a+h+")
_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_BASE = str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "ااااي01234567890123456789")


def words(token):
    """The words of one token for matching: lower case, no diacritics or punctuation, alef and ya forms unified."""
    t = _MARKS.sub("", unicodedata.normalize("NFKC", token).lower()).translate(_BASE)
    return "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in t).split()


def align(ref, hyp):
    """Word alignment -> [(op, ref word or None, hyp word or None)], op in = S D I."""
    n, m = len(ref), len(hyp)
    d = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        ri, di, dp = ref[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            di[j] = dp[j - 1] if ri == hyp[j - 1] else 1 + min(dp[j - 1], dp[j], di[j - 1])
    out, i, j = [], n, m
    while i or j:
        if i and j and ref[i - 1] == hyp[j - 1]:
            out.append(("=", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and j and d[i][j] == d[i - 1][j - 1] + 1:
            out.append(("S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append(("D", ref[i - 1], None))
            i -= 1
        else:
            out.append(("I", None, hyp[j - 1]))
            j -= 1
    return out[::-1]


def put_back(lines, other, seconds):
    """-> (lines with the hesitation sounds of `other` put in, how many). `lines` and `other` are one clip's lines from
    the trained and from the untouched add-on. A sound counts where the alignment has it as an extra word or opposite
    one of the trained add-on's words; it goes before that word. More sounds in `other` than one every three seconds
    (and more than 3) is a decoding loop, not speech: nothing is put in then."""
    toks = [(n, t) for n, line in enumerate(lines) for t in line.split()]
    htoks = [t for line in other for t in line.split()]
    if not toks or not htoks:
        return lines, 0
    cw = [(w, k) for k, (_, t) in enumerate(toks) for w in words(t)]
    hw = [(w, k) for k, t in enumerate(htoks) for w in words(t)]
    if sum(bool(HESITATION.fullmatch(w)) for w, _ in hw) > max(3, seconds / 3):
        return lines, 0
    before, k, j = {}, 0, 0  # trained-add-on token index -> sounds to put before it (len(toks): at the end)
    for op, _, h in align([w for w, _ in cw], [w for w, _ in hw]):
        if op in "IS" and HESITATION.fullmatch(h):
            sound = re.sub(r"[^\w]", "", htoks[hw[j][1]]) or h
            before.setdefault(cw[k][1] if k < len(cw) else len(toks), []).append(sound)
        k += op != "I"
        j += op != "D"
    if not before:
        return lines, 0
    out = [[] for _ in lines]
    for k, (n, t) in enumerate(toks):
        out[n] += before.get(k, []) + [t]
    out[toks[-1][0]] += before.get(len(toks), [])
    return [" ".join(x) for x in out], sum(map(len, before.values()))
