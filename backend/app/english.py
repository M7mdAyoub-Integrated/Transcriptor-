"""English words inside Arabic speech: write them in Latin letters without touching the Arabic words.

`graft` takes two decodings of the same clip: the text from the Arabic-trained model (best Arabic words, but English
words spelled in Arabic letters) and a text from the original Whisper model prompted to keep English in Latin letters.
A Latin word is copied over only where it lines up with an Arabic-letter word that *sounds like it*, so translations,
prompt echoes and rewrites in the second text can never leak in."""
import itertools
import re

MARKS = re.compile("[ً-ٰٟـ]")
LATIN = re.compile("[A-Za-z]")
ARABIC = re.compile("[ء-يپچڤگ]")
EDGE = ".,،؟?!:؛;\"'()[]«»…-"
FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ء": None, "گ": "ك", "ق": "ك", "چ": "ج",
                      "پ": "ب", "ڤ": "ف"})
CONSONANT = {**dict.fromkeys("بپ", "b"), **dict.fromkeys("تط", "t"), **dict.fromkeys("دض", "d"), **dict.fromkeys("كقگغڨک", "k"),
             **dict.fromkeys("جچژ", "j"), **dict.fromkeys("فڤ", "f"), **dict.fromkeys("سصثزذظ", "s"), "ش": "x", "م": "m", "ن": "n",
             "ل": "l", "ر": "r", **dict.fromkeys("هحخ", "h")}
PREFIXES = re.compile(r"^([وف]?(?:بال|كال|لل|ال))(.{2,})$")
ARTICLE_ONLY = re.compile(r"^[وف]?(?:بال|كال|لل|ال)$")
GLUED = re.compile(r"^([ء-ي]+)ـ?([A-Za-z].*)$")
# English spelling -> possible consonant skeletons as an Arabic speaker would write the sounds
SOUNDS = [("tion", ("xn",)), ("sion", ("xn", "jn")), ("ture", ("xr", "tr", "txr")), ("ch", ("x", "j", "tx", "k")), ("sh", ("x",)),
          ("ph", ("f",)), ("th", ("s", "t", "d")), ("ck", ("k",)), ("qu", ("k",)), ("gh", ("", "f", "k")), ("ng", ("nk", "n", "nj")),
          ("x", ("ks",)), ("ce", ("s",)), ("ci", ("s",)), ("cy", ("s",)), ("c", ("k",)), ("g", ("k", "j")), ("j", ("j",)),
          ("s", ("s",)), ("z", ("s",)), ("v", ("f",)), ("f", ("f",)), ("p", ("b",)), ("b", ("b",)), ("q", ("k",)), ("k", ("k",)),
          ("d", ("d",)), ("t", ("t",)), ("h", ("h", "")), ("m", ("m",)), ("n", ("n",)), ("l", ("l",)), ("r", ("r",))]


def _squeeze(s):
    return "".join(c for c, _ in itertools.groupby(s))


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(prev + (x != y), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def arabic_skeleton(word):
    word = MARKS.sub("", word)
    if word.endswith("ه"):
        word = word[:-1]
    return _squeeze("".join(CONSONANT.get(c, "") for c in word))


def english_skeletons(word):
    word, parts, i = word.lower(), [], 0
    if word.startswith(("kn", "wr")):
        i = 1
    while i < len(word):
        for spelling, sounds in SOUNDS:
            if word.startswith(spelling, i):
                parts.append(sounds)
                i += len(spelling) - (1 if spelling in ("ce", "ci", "cy") else 0)
                break
        else:
            i += 1  # vowels, w, y, digits
    return {_squeeze("".join(p)) for p in itertools.islice(itertools.product(*parts), 300)}


def sounds_like(arabic, english):
    """Is `arabic` an Arabic-letter spelling of the English word? Returns the attached Arabic prefix ('' if none) or None."""
    wanted = english_skeletons(english)
    m = PREFIXES.match(arabic)
    for prefix, stem in ((("", arabic),) + (((m[1], m[2]),) if m else ())):
        s = arabic_skeleton(stem)
        if len(s) < 2 or (len(s) == 2 and (len(english) < 3 or len(MARKS.sub("", stem)) < 4)):
            continue  # too short to tell apart from a real Arabic word such as بس
        if s in wanted or (len(s) >= 5 and any(w and w[0] == s[0] and _distance(s, w) <= 1 for w in wanted)):
            return prefix
    return None


def _core(token):
    """(leading punctuation, word, trailing punctuation)"""
    core = token.strip(EDGE)
    if not core:
        return token, "", ""
    start = token.index(core)
    return token[:start], core, token[start + len(core):]


def _key(word):
    return MARKS.sub("", word).translate(FOLD)


def _units(text):
    """Words of the mixed text as (alignment key, Arabic prefix, Latin word or None)."""
    tokens, units, i = [_core(t)[1] for t in text.split()], [], 0
    tokens = [t for t in tokens if t]
    while i < len(tokens):
        t = tokens[i]
        bare = MARKS.sub("", t)
        glued = GLUED.match(t)
        if ARTICLE_ONLY.match(bare) and i + 1 < len(tokens) and LATIN.match(tokens[i + 1]):
            units.append(("\0" + tokens[i + 1].lower(), bare, tokens[i + 1]))
            i += 2
            continue
        if glued and ARTICLE_ONLY.match(glued[1]):
            units.append(("\0" + glued[2].lower(), glued[1], glued[2]))
        elif LATIN.search(t):
            units.append(("\0" + t.lower(), "", t))
        else:
            units.append((_key(t), "", None))
        i += 1
    return units


def _align(a, b, cost):
    """Edit-distance alignment -> [(i or None, j or None)]. cost(i, j): 0 same word, 1 different, less for an
    Arabic-letter word facing the Latin word it sounds like, so those pair up whenever the choice is open."""
    n, m = len(a), len(b)
    sub = [[cost(i, j) for j in range(m)] for i in range(n)]
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = float(i)
    for j in range(1, m + 1):
        d[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + sub[i - 1][j - 1], d[i - 1][j] + 1, d[i][j - 1] + 1)
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + sub[i - 1][j - 1]:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((i - 1, None))
            i -= 1
        else:
            out.append((None, j - 1))
            j -= 1
    return out[::-1]


def echoes(text, hint, run=3):
    """Does the text repeat `run` consecutive words of the hint? (Whisper sometimes parrots its prompt.)"""
    words, source = ([_key(_core(t)[1]).lower() for t in x.split() if _core(t)[1]] for x in (text, hint))
    grams = {tuple(source[i:i + run]) for i in range(len(source) - run + 1)}
    return any(tuple(words[i:i + run]) in grams for i in range(len(words) - run + 1))


def graft(arabic_text, mixed_text, hint=None):
    """Copy Latin-script words of `mixed_text` into `arabic_text` where they replace an Arabic-letter spelling of the
    same word. Everything else in `arabic_text` is returned unchanged. A text that parrots the hint is ignored."""
    if not LATIN.search(mixed_text) or (hint and echoes(mixed_text, hint)):
        return arabic_text
    tokens = arabic_text.split()
    cores = [_core(t) for t in tokens]
    units = _units(mixed_text)
    keys = [_key(c[1]) if not LATIN.search(c[1]) else "\0" + c[1].lower() for c in cores]

    def cost(i, j):
        if keys[i] == units[j][0]:
            return 0.0
        arabic = ARABIC.search(cores[i][1]) and not LATIN.search(cores[i][1])
        return 0.25 if arabic and units[j][2] and sounds_like(cores[i][1], units[j][2]) is not None else 1.0
    pairs = _align(keys, units, cost)
    swap, k = {}, 0  # token index -> replacement text ("" = merged into the neighbour)
    while k < len(pairs):
        # a run of consecutive Arabic-letter words facing Latin words
        run = []
        while k < len(pairs) and pairs[k][0] is not None and pairs[k][1] is not None \
                and units[pairs[k][1]][2] and ARABIC.search(cores[pairs[k][0]][1]) and not LATIN.search(cores[pairs[k][0]][1]):
            run.append(pairs[k])
            k += 1
        if not run:
            k += 1
            continue
        found, first = [], k - len(run)
        for i, j in run:
            word, latin = cores[i][1], units[j][2]
            prefix = sounds_like(word, latin)
            # one English word written as two Arabic words ("سكرين شوت"): the other half shows up as an extra word
            for other, at in ((i + 1, k), (i - 1, first - 1)):
                if prefix is None and 0 <= at < len(pairs) and pairs[at] == (other, None) \
                        and ARABIC.search(cores[other][1]) and not LATIN.search(cores[other][1]) and other not in swap:
                    joined = cores[min(i, other)][1] + cores[max(i, other)][1]
                    prefix = sounds_like(joined, latin)
                    if prefix is not None:
                        swap[other] = ""
            found.append(prefix)
        sure = [p is not None or len(max(english_skeletons(units[j][2]), key=len, default="")) < 2 for p, (i, j) in zip(found, run)]
        whole = all(sure) and any(p is not None for p in found)  # short words ("of", "to") ride along with a verified phrase
        for prefix, (i, j) in zip(found, run):
            if prefix is None and not whole:
                continue
            lead, _, trail = cores[i]
            prefix = prefix or ""
            swap[i] = lead + (prefix + "ـ " if prefix else "") + units[j][2] + trail
    if not swap:
        return arabic_text
    return " ".join(swap.get(i, t) for i, t in enumerate(tokens) if swap.get(i, t) != "")
