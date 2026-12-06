"""A project's own documents tell the app how the project writes its names.

Word (.docx) and text (.txt) documents put in the folder `project` (a report, the interview guides) are read when a
recording starts. Two kinds of terms are taken from them:
  * names that everyday Arabic does not have, used five times or more:        "إيتعديل"
  * abbreviations and names in Latin letters with two or more capitals:       "EMIS", "ICSEF", "ToT", "EdTech"
A line of a transcript is changed only where the speech model plainly wrote one of these in another way:
  1. a name in pieces or with other hamzas                    "آي تعديل" -> "إيتعديل"   (pieces that are everyday
     words only for a name the documents use fifty times or more)
  2. a name the documents write both in Arabic and in Latin letters gets the form they use most ("ITADEEL" ->
     "إيتعديل", or the other way round), an abbreviation in another letter case theirs   "Emis" -> "EMIS"
  3. an abbreviation spelled out with Arabic letter names      "سي بي دي" -> "CPD"
  4. an abbreviation said as a word and written in Arabic letters that are no Arabic word   "إيمس" -> "EMIS"
Everyday Arabic words (backend/arabic_words.txt) and the words the documents use themselves are never changed, so
"التعديل" stays "التعديل"; nothing is written that was not said. One exception: that list also holds names as others
spell them, so a word (or two pieces) that reads as a term the documents write in Arabic letters and has the letters
of their spelling in another order is that term: "اليونسيف", "اليونس يف" -> "اليونيسف"."""
import itertools
import logging
import re
import zipfile
from collections import Counter
from xml.etree import ElementTree

from .config import ROOT
from .english import ARABIC, ARTICLE_ONLY, CONSONANT, LATIN, MARKS, PREFIXES, SOUNDS, _core, _key

log = logging.getLogger("app")
WORDS = ROOT / "backend" / "arabic_words.txt"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LIMIT = 50_000_000  # bytes of one document, packed or unpacked
ARABIC_WORD = re.compile("[ء-يپچڤگ]+")
LATIN_WORD = re.compile("[A-Za-z]+")
ATTACHED = re.compile("[وف]?(?:بال|كال|لل|ال|[بلك])?")  # what Arabic writes in one piece with the next word
SPELLING = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ء": None})
# A Latin vowel letter -> the kinds of Arabic vowel that can write it; an Arabic letter -> the kind of vowel it writes.
VOWEL = {"a": "AI", "e": "I", "i": "IA", "o": "UA", "u": "UIA", "y": "I", "w": "U"}
WRITTEN = {**dict.fromkeys("اآأع", "A"), **dict.fromkeys("إيىئ", "I"), **dict.fromkeys("وؤ", "U")}
SOUND = {**CONSONANT, "ز": "z"}  # as english.py hears the consonants, but "z" is not "s" here
SPELLED = [(spelling, ("s", "z") if spelling == "s" else ("z",) if spelling == "z" else sounds) for spelling, sounds in SOUNDS]
NATIVE = frozenset("صضطظذثحخعق")  # letters for sounds English does not have: a word with one of them is no foreign term
# The names of the Latin letters as the speech model writes them in Arabic letters (hamzas folded).
LETTERS = {c: frozenset(names.split()) for c, names in {
    "A": "اي", "B": "بي", "C": "سي", "D": "دي", "E": "اي", "F": "اف ايف", "G": "جي", "H": "اتش ايتش اج", "I": "اي",
    "J": "جي جاي", "K": "كي كاي كيه", "L": "ال ايل", "M": "ام ايم", "N": "ان اين", "O": "او", "P": "بي", "Q": "كيو",
    "R": "ار", "S": "اس ايس", "T": "تي", "U": "يو", "V": "في", "W": "دبليو دابليو", "X": "اكس ايكس", "Y": "واي",
    "Z": "زد زي زيد"}.items()}
OPENING = {**dict.fromkeys("aei", "اأإآع"), **dict.fromkeys("uy", "ياأإآ"), **dict.fromkeys("ow", "واأإآع")}
EVERYDAY = frozenset("اي في او ال ان ام كي دي بي".split())  # letter names that are also everyday words
_words = {}


def ordinary_words(path=WORDS):
    """Everyday Arabic words (hamzas and sound-alike letters folded), or None when the list is missing."""
    if path not in _words:
        _words[path] = frozenset(_key(w) for w in path.read_text(encoding="utf-8").split("\n")
                                 if w and w[0] != "#") if path.exists() else None
    return _words[path]


def read(path):
    """The text of a Word or plain-text document."""
    if path.suffix.lower() != ".docx":
        return path.read_text(encoding="utf-8-sig", errors="replace")
    lines = []
    with zipfile.ZipFile(path) as z:
        for part in ("word/document.xml", "word/footnotes.xml", "word/endnotes.xml"):
            if part in z.namelist() and z.getinfo(part).file_size <= LIMIT:
                for p in ElementTree.fromstring(z.read(part)).iter(W + "p"):
                    lines.append("".join((n.text or "") if n.tag == W + "t" else " " if n.tag in (W + "tab", W + "br") else ""
                                         for n in p.iter()))
    return "\n".join(lines)


def _fold(word):
    return MARKS.sub("", word).translate(SPELLING)


def _listed(word, *lists):
    """Is the word, as it is or without what Arabic attaches in front of it ("و", "بال"...), in one of the lists?"""
    return any(ATTACHED.fullmatch(word[:cut]) and any(_key(word[cut:]) in words for words in lists)
               for cut in range(max(0, min(4, len(word) - 2)) + 1))


def _shape(sounds):
    """Sounds in the order said, consonants in lower case and vowels in upper case ("." = a vowel of any kind)
    -> (the consonants, {number of consonants before a vowel: the kinds of vowel there})."""
    consonants, vowels = "", {}
    for c in sounds:
        if c.isupper() or c == ".":
            vowels.setdefault(len(consonants), set()).update(c.strip("."))
        elif not consonants or c != consonants[-1] or len(consonants) in vowels:  # a doubled consonant is one sound
            consonants += c
    return consonants, vowels


def latin_sounds(word):
    """How a Latin-letter term sounds when said as a word: its consonants as english.py names them, and for each of
    its vowels the Arabic vowel letters that can write it. The spelling can be read in several ways, hence a list."""
    word, parts, i = word.lower(), [], 0
    while i < len(word):
        for spelling, sounds in SPELLED:
            if word.startswith(spelling, i):
                parts.append(sounds)
                i += len(spelling) - (1 if spelling in ("ce", "ci", "cy") else 0)
                break
        else:
            parts.append((VOWEL.get(word[i], ""),))
            i += 1
    ways = {}
    for way in itertools.islice(itertools.product(*parts), 300):
        consonants, vowels = _shape("".join(way))
        ways[consonants, tuple(sorted((k, "".join(sorted(v))) for k, v in vowels.items()))] = (consonants, vowels)
    return list(ways.values())


def arabic_sounds(word):
    """The same for an Arabic-letter word. Short vowels are not written, so it shows fewer vowels than were said; an
    alef or hamza in front only carries the first vowel."""
    word = word[:-1] if word[-1:] in ("ه", "ة") else word
    sounds = "".join(SOUND.get(c, WRITTEN.get(c, "")) for c in word)
    return _shape("." + sounds[1:] if word[:1] in ("ا", "أ", "إ", "آ") else sounds)


def fits(arabic, latin):
    """Can this Arabic spelling be that Latin term? The consonants are the same, both or neither start with a vowel,
    and every vowel the Arabic spelling shows is one the term has in that place ("جيسب" can be GESP, "جاسب" cannot)."""
    (a, written), (b, said) = arabic, latin
    return a == b and (0 in written) == (0 in said) and all(k in said and v <= said[k] for k, v in written.items())


def _latin(front, shape):
    """A Latin-letter term behind what Arabic attaches in front: "الـ EMIS", "بـ EMIS", but "و EMIS"."""
    return (front + (" " if front[-1] in "وف" else "ـ ") if front else "") + shape


def _stems(word):
    """The word as it is, and without its article: (attached article, rest)."""
    m = PREFIXES.match(word)
    return (("", word),) + (((m[1], m[2]),) if m else ())


def _reordered(word, name):
    """Does the word have the name's letters in another order ("يونسيف" for "يونيسف")?"""
    a, b = _fold(word), _fold(name)
    return a != b and sorted(a) == sorted(b)


class Project:
    """The terms of one project, and the rules that write them into a line of transcript."""

    def __init__(self, texts, ordinary, least_uses=2, name_uses=5, join_uses=50, case_uses=5, said_uses=10, short_uses=20,
                 arabic_times=10, prefer="documents"):
        text = MARKS.sub("", "\n".join(texts))
        self.ordinary = ordinary
        arabic, uses, shapes = Counter(ARABIC_WORD.findall(text)), Counter(), {}
        for word, n in arabic.most_common():  # most used first: that spelling stands for its other spellings
            uses[_fold(word)] += n
            shapes.setdefault(_fold(word), word)
        self.known = frozenset(_key(w) for w in arabic)
        # names: words of the documents that everyday Arabic does not have
        self.names = {k: shapes[k] for k, n in uses.items() if n >= name_uses and len(k) >= 5 and not _listed(k, ordinary)}
        self.tails = {}
        for key, name in self.names.items():
            self.tails.setdefault(key[-3:], []).append((key, name))
        # Pieces that are all everyday words are joined into a name only if it is one the documents are full of.
        self.main = frozenset(k for k in self.names if uses[k] >= join_uses)
        forms = Counter()
        for word, n in Counter(LATIN_WORD.findall(text)).items():
            if word.endswith("s") and sum(c.isupper() for c in word[:-1]) >= 2:
                word = word[:-1]  # KIIs -> KII
            if len(word) >= 3 and sum(c.isupper() for c in word) >= 2:
                forms[word] += n
        latin = {}  # lower case -> [the documents' usual spelling, uses]
        for word, n in forms.most_common():
            latin.setdefault(word.lower(), [word, 0])[1] += n
        latin = sorted(latin.values(), key=lambda v: -v[1])
        self.size = len(self.names) + len(latin)
        # Said as a word, which takes a vowel and no three consonants in a row (EMIS, not MHPSS):
        # consonants -> [(sounds, term)], the most used term first.
        count = dict(latin)
        sounds = {shape: latin_sounds(shape) for shape, n in latin
                  if n >= least_uses and re.search("[aeiou]", shape.lower()) and not re.search("[^aeiouyw]{3}", shape.lower())}
        self.said = self._index(sounds, lambda shape, consonants: consonants >= 3)
        # A term the documents write in Arabic letters far more often than in Latin ones is written in Arabic letters:
        # "اليونيسف", not "UNICEF". Only long words count, a short one could be any word.
        seen = {}
        for word, n in arabic.items():
            for _, stem in _stems(word):
                shape = self._said(stem) if len(stem) >= 5 else None
                if shape:
                    seen.setdefault(shape, Counter())[stem] += n
        # A name of the project's own, which cannot be mistaken for another word, takes the form used most; `prefer`
        # ("arabic" or "latin") settles it whatever the counts.
        self.arabic, self.roman = {}, {}
        for shape, stems in seen.items():
            stem, total = stems.most_common(1)[0][0], sum(stems.values())
            if _fold(stem) in self.names:
                if prefer == "arabic" or (prefer != "latin" and total > count[shape]):
                    self.arabic[shape] = stem
                else:
                    self.roman[_fold(stem)] = shape
            elif total >= arabic_times * count[shape]:
                self.arabic[shape] = stem
        # A sound-alike is little to go by, two consonants even less: the documents must use the term a lot.
        often = {shape: max(n, sum(seen[shape].values()) if shape in self.arabic else 0) for shape, n in latin}
        self.said = self._index(sounds, lambda shape, consonants: often[shape] >= (
            said_uses if consonants >= 3 else short_uses if consonants == 2 else float("inf")))
        self.twins = {shape.lower(): stem for shape, stem in self.arabic.items() if _fold(stem) in self.names}
        self.cases = {shape.lower(): shape for shape, n in latin if n >= case_uses and shape not in self.arabic}
        # spelled out: one set of letter names per letter, longest abbreviations first
        self.spelled = sorted(((shape, [LETTERS[c] for c in shape.upper()], n) for shape, n in latin
                               if len(shape) <= 6 and shape not in self.arabic), key=lambda x: -len(x[1]))
        self.first = frozenset().union(*(names[0] for _, names, _ in self.spelled))
        self.short_uses = short_uses

    @staticmethod
    def _index(sounds, keep):
        table = {}
        for shape, ways in sounds.items():
            for way in ways:
                if keep(shape, len(way[0])):
                    table.setdefault(way[0], []).append((way, shape))
        return table

    def _said(self, stem, written=False):
        """The term this Arabic-letter word (without article) is when read aloud, or None. `written`: the word is
        from a transcript, where it must also look like a foreign word spelled out in Arabic letters: no letter for
        an Arabic-only sound, and a vowel written out (a term of two consonants: its first vowel). Arabic words that
        merely share a term's consonants ("الكسبة", "أنصف") fail that."""
        if written and NATIVE.intersection(stem):
            return None
        consonants, vowels = sounds = arabic_sounds(stem)
        shown = vowels.get(0) if len(consonants) == 2 else any(vowels.values())
        if len(consonants) < 2 or (len(consonants) == 2 and len(stem) < 4) or (written and not shown):
            return None
        for wanted, shape in self.said.get(consonants, ()):
            # "و" and "ي" in front are mostly "and" and a verb's "he": only a term in U, Y, O or W starts that way
            if fits(sounds, wanted) and stem[0] in OPENING.get(shape[0].lower(), stem[0]):
                return shape
        return None

    def _everyday(self, word):
        """An everyday Arabic word, or a word the documents use: such a word is what the speaker said."""
        return _listed(word, self.ordinary, self.known)

    @staticmethod
    def _run(cores, bare, i, n):
        """Are there n words in Arabic letters from position i, with no punctuation between them?"""
        return i + n <= len(cores) and all(b and ARABIC.search(b) and not LATIN.search(b) and not any(c.isdigit() for c in b)
                                           for b in bare[i:i + n]) \
            and not any(cores[j][2] for j in range(i, i + n - 1)) and not any(cores[j][0] for j in range(i + 1, i + n))

    def _name(self, cores, bare, i, out):
        """Rules 1 and 2 -> (words used up, new text), or (0, None)."""
        word = bare[i]
        if word.isascii() and word.isalpha():  # a word in Latin letters
            if word.lower() in self.twins:
                article = MARKS.sub("", out[-1]) if out else ""
                if ARTICLE_ONLY.match(article):
                    out.pop()  # "الـ ITADEEL" -> "الإيتعديل"
                else:
                    article = ""
                return 1, article + self.twins[word.lower()]
            if word.lower() in self.cases and not word.islower() and word != self.cases[word.lower()]:
                return 1, self.cases[word.lower()]
            return 0, None
        for n in (3, 2, 1):  # a name, in up to three pieces
            if self._run(cores, bare, i, n):
                joined = "".join(_fold(b) for b in bare[i:i + n])
                for key, name in self.tails.get(joined[-3:], ()):
                    front = joined[:len(joined) - len(key)]
                    pieces = n > 1 and key not in self.main and all(self._everyday(b) for b in bare[i:i + n])
                    if joined.endswith(key) and ATTACHED.fullmatch(front) and not pieces:
                        if key in self.roman:  # the documents write this name in Latin letters
                            return n, _latin(front, self.roman[key])
                        return (0, None) if n == 1 and front + name == word else (n, front + name)
        return 0, None

    def _abbreviation(self, cores, bare, i, out):
        """Rules 3 and 4 -> (words used up, new text), or (0, None)."""
        if not self._run(cores, bare, i, 1):
            return 0, None
        for prefix, stem in _stems(bare[i]):  # spelled out
            if _key(stem) in self.first:
                for shape, names, uses in self.spelled:
                    n = len(names)
                    said = [stem] + bare[i + 1:i + n]
                    if self._run(cores, bare, i, n) and all(_key(b) in names[j] for j, b in enumerate(said)):
                        # "ان", "في", "بي"... are words too: the run must hold letter names that are nothing else
                        sure = sum(_key(b) not in EVERYDAY or b == "آي" for b in said)
                        if sure >= 2 or (sure and uses >= self.short_uses):
                            return n, _latin(prefix, shape)
        for n in (2, 1):  # said as a word, perhaps written in two pieces
            words = bare[i:i + n]
            if not self._run(cores, bare, i, n):
                continue
            odd = not self._everyday("".join(words)) and not all(self._everyday(b) for b in words) \
                and not any(len(b) > 3 and self._everyday(b) for b in words)
            for prefix, stem in _stems("".join(words)):
                shape = self._said(stem, written=True)
                # The list of everyday words holds names as others spell them ("اليونسيف"): a word with the letters
                # of the documents' spelling in another order is that name, everyday or not.
                if shape in self.arabic and (odd or _reordered(stem, self.arabic[shape])):
                    return n, prefix + self.arabic[shape]
                if shape and odd:
                    return n, _latin(prefix, shape)
        return 0, None

    def _pass(self, line, rule):
        tokens = line.split()
        cores = [_core(t) for t in tokens]
        bare = [MARKS.sub("", c[1]) for c in cores]
        out, i = [], 0
        while i < len(tokens):
            n, new = rule(cores, bare, i, out) if bare[i] else (0, None)
            out.append(cores[i][0] + new + cores[i + n - 1][2] if n else tokens[i])
            i += n or 1
        return " ".join(out)

    def apply(self, line):
        """The line with the project's terms written the way its documents write them."""
        return self._pass(self._pass(line, self._name), self._abbreviation)


def _documents(folder):
    """The documents of the folder and what tells whether they changed."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".docx", ".txt")
                   and not p.name.startswith("~$")) if folder.is_dir() else []
    return files, tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files)


def load(cfg, previous=None):
    """The project described by the documents in the settings' folder, or None. `previous` is returned as it is while
    the documents have not changed, so calling this before every recording costs nothing."""
    settings = cfg.get("project") or {}
    if not settings.get("folder"):
        return None
    files, stamp = _documents(ROOT / settings["folder"])
    if previous is not None and previous.stamp == stamp:
        return previous
    ordinary = ordinary_words()
    if not files or ordinary is None:
        if files:
            log.error("project documents ignored: the list of everyday words is missing")
        return None
    texts = []
    for path in files:
        try:
            if path.stat().st_size <= LIMIT:
                texts.append(read(path))
        except Exception as e:  # a damaged document must not stop a transcription
            log.error("project document unreadable %s", type(e).__name__)
    if not texts:
        return None
    project = Project(texts, ordinary, **{k: v for k, v in settings.items() if k != "folder"})
    project.stamp = stamp
    log.info("project documents %d terms %d", len(texts), project.size)
    return project
