"""A word the model wrote once, oddly, next to a word the recording uses again and again: it probably misheard that word.

A speech model writes what it hears letter by letter, so a word it is unsure of comes out as a near miss: "وزامة" for
"وزارة", "وأشكرت" for "وأشكرچ". The right word is usually in the same recording several times. So for every unusual
word that the recording holds only once, the app looks for a word one letter away that the recording uses twice or
more, and asks the speech model itself: with each of the two texts forced on it for that clip, how likely does it
find them? The other word is taken only if the model finds it nearly as likely as its own. A word that merely looks
similar fails by a wide margin ("حتكون" is not "تكون": the model heard the extra sound), so dialect forms, names and
rare words stay as they were said.

Three kinds of word are never touched, whatever the model says (each was a wrong change before it was a rule):
  - an everyday word with "your", "its", "them"... attached behind it: "منظماتكم" is not a slip of "منظمتكم";
  - the Iraqi and the standard way of saying one word: "نحچي" stays "نحچي" next to any number of "نحكي";
  - a word the later steps rewrite anyway: half of a name the project's documents will put together (kept()).

Tried and dropped (BENCHMARK.md, round 9): taking the candidates from what the original model wrote for the clip,
from the project's documents or from a list of common words. Against known text those were right only half the time."""
import difflib
import re
from collections import Counter

from .english import ARABIC, LATIN, MARKS, _core, _key
from .project import ATTACHED

LETTERS = "ابتثجحخدذرزسشصضطظعغفكلمنهوي"  # the alphabet once _key has folded letters that look or sound alike
PRONOUNS = ("كم", "هم", "ها", "نا", "ني", "كن", "هن", "ك", "چ", "ه", "ي")  # "your", "their", "her", "our", "me"...
ARTICLE = re.compile("[وف]?(?:بال|كال|لل|ال)")  # a word with "the" in front takes no such ending


def carries(word, everyday):
    """Is this an everyday word with "your", "its", "them"... attached behind it ("منظماتكم", "حلاله", "مدرستهم")?
    Then it is what the speaker said, however rare the whole of it is."""
    if ARTICLE.match(word):
        return False
    for end in PRONOUNS:
        rest = word[:-len(end)]
        if word.endswith(end) and len(rest) >= 3 and (everyday(rest) or rest.endswith("ت") and everyday(rest[:-1] + "ة")):
            return True
    return False


def dialect(word, other):
    """One word said the Iraqi way and the standard way ("نحچي" and "نحكي", "عليچ" and "عليك")? Neither is a slip."""
    return "چ" in word + other and _key(word.replace("چ", "ك")) == _key(other.replace("چ", "ك"))


def kept(line, later):
    """The positions of the words of the line that the later steps leave as they are. `later`: the line as those steps
    write it, with English words in Latin letters and the project's names in one piece."""
    blocks = difflib.SequenceMatcher(None, line.split(), later.split(), autojunk=False).get_matching_blocks()
    return {a + n for a, _, size in blocks for n in range(size)}


def near(key):
    """Every spelling one letter away: a letter changed, added or dropped, or two neighbours swapped."""
    out = set()
    for i in range(len(key) + 1):
        for c in LETTERS:
            out.add(key[:i] + c + key[i:])
            if i < len(key):
                out.add(key[:i] + c + key[i + 1:])
        if i < len(key):
            out.add(key[:i] + key[i + 1:])
        if i < len(key) - 1:
            out.add(key[:i] + key[i + 1] + key[i] + key[i + 2:])
    out.discard(key)
    return out


def splits(word):
    """The word as (what Arabic attaches in front, the rest), for every reading that leaves three letters or more."""
    return [(word[:cut], word[cut:]) for cut in range(max(0, min(4, len(word) - 3)) + 1) if ATTACHED.fullmatch(word[:cut])]


def words(line):
    """(position, word) for the words of the line that are all Arabic letters."""
    out = []
    for n, token in enumerate(line.split()):
        word = MARKS.sub("", _core(token)[1])
        if word and ARABIC.search(word) and not LATIN.search(word) and not any(c.isdigit() for c in word):
            out.append((n, word))
    return out


def swap(line, position, word):
    """The line with the word at that position replaced; the punctuation around it stays."""
    tokens = line.split()
    lead, _, trail = _core(tokens[position])
    tokens[position] = lead + word + trail
    return " ".join(tokens)


class Words:
    """The words of one recording and how often each is used, alone and behind "و", "ال", "بال"..."""

    def __init__(self, lines, everyday):
        """everyday(word) -> bool: an everyday word, or one the project's documents use."""
        self.everyday = everyday
        seen = Counter(word for line in lines for _, word in words(line))
        whole = {_key(word) for word in seen}
        self.count, shapes = Counter(), {}
        for word, n in seen.items():
            for front, rest in splits(word):
                key = _key(rest)
                if not front or key in whole or everyday(rest):  # "لمنظمتكم" is one more use of "منظمتكم"
                    self.count[key] += n
                    shapes.setdefault(key, Counter())[rest] += n
        self.shape = {key: forms.most_common(1)[0][0] for key, forms in shapes.items()}

    def odd(self, word):
        """Four letters or more, no everyday word (with or without "your", "its"... behind it), and in the recording
        once only, with or without what is attached in front: the kind of word a mishearing produces."""
        return (len(_key(word)) >= 4 and not self.everyday(word) and not carries(word, self.everyday)
                and all(self.count[_key(rest)] <= 1 for _, rest in splits(word)))

    def like(self, word, least=2, most=3):
        """Words one letter away that the recording uses `least` times or more -> [(spelling, uses)], most used
        first. What is attached in front of the odd word stays in front of the other. The same word said the Iraqi
        way and the standard way is no candidate."""
        found, own = {}, {_key(rest) for _, rest in splits(word)}
        for front, rest in splits(word):
            if len(_key(rest)) >= 4:
                for key in near(_key(rest)) - own:
                    if self.count.get(key, 0) >= least and not dialect(rest, self.shape[key]):
                        found[front + self.shape[key]] = max(found.get(front + self.shape[key], 0), self.count[key])
        return sorted(found.items(), key=lambda x: -x[1])[:most]
