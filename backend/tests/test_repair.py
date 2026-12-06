"""The repair step: a word written once and oddly, next to a word the recording is full of."""
import numpy as np
import pytest

import app.transcription as t
from app import project, repair
from app.english import _key

EVERYDAY = frozenset(_key(w) for w in "وزارة التربية في المدرسة قال ان هذا من على كان يوم شكرا جدا تكون مدرسة".split())


def everyday(word):
    return project._listed(word, EVERYDAY)


LINES = ["منظمتكم اشتغلت ويا وزارة التربية", "أشكرچ جدا على منظمتكم", "لمنظمتكم دور، وأشكرچ", "أشكرچ هواي وأشكرچ",
         "وأشكرت جدا إنه حتكون وزامة التربية", "تكون تكون تكون", "في منظمتكم مشتغلين", "سيارة سيارة"]


def test_spellings_one_letter_away():
    found = repair.near("وزامه")
    assert {"وزاره", "وزامهم", "زامه", "وزمه", "وزماه", "ووزامه"} <= found and "وزامه" not in found
    assert all(abs(len(x) - 5) <= 1 for x in found)


def test_what_is_attached_in_front():
    assert repair.splits("وبالمدرسة") == [("", "وبالمدرسة"), ("و", "بالمدرسة"), ("وب", "المدرسة"), ("وبال", "مدرسة")]
    assert repair.splits("بيت") == [("", "بيت")]                    # three letters must remain
    assert repair.splits("شكرا") == [("", "شكرا")]


def test_words_and_swapping():
    line = "قال: «وزامة» UNESCO 2024، مدرسة."
    assert repair.words(line) == [(0, "قال"), (1, "وزامة"), (4, "مدرسة")]
    assert repair.swap(line, 1, "وزارة") == "قال: «وزارة» UNESCO 2024، مدرسة."


def test_odd_words_and_what_they_may_be():
    said = repair.Words(LINES, everyday)
    assert said.count[_key("منظمتكم")] == 4                         # "لمنظمتكم" counts as one more use
    assert said.count[_key("أشكرچ")] == 4                           # and so do the two "وأشكرچ"
    assert said.odd("وأشكرت") and said.odd("وزامة") and said.odd("حتكون")
    assert not said.odd("لمنظمتكم")                                 # a word the recording uses, with "ل" in front
    assert not said.odd("وزارة") and not said.odd("والتربية")       # everyday words
    assert not said.odd("سيارة")                                    # twice: not a one-off
    assert not said.odd("ويا")                                      # too short to judge
    assert said.like("وأشكرت") == [("وأشكرچ", 4)]                   # what is attached in front is kept
    assert said.like("حتكون") == [("تكون", 3)]
    assert said.like("وزامة") == []                                 # "وزارة" is there only once
    assert said.like("وزامة", least=1) == [("وزارة", 1)]


def test_an_everyday_word_with_your_or_its_behind_it_is_no_slip():
    assert repair.carries("مدرستكم", everyday) and repair.carries("وزارتها", everyday)  # "ة" is written "ت" there
    assert repair.carries("قاله", everyday) and repair.carries("ومدرستي", everyday)
    assert not repair.carries("وزامتكم", everyday)                  # what is left must be an everyday word
    assert not repair.carries("المدرسةك", everyday)                 # a word with "ال" in front takes no such ending
    assert not repair.carries("منه", everyday)                      # three letters must remain
    said = repair.Words(LINES + ["منظماتكم"], lambda word: project._listed(word, EVERYDAY | {_key("منظمات")}))
    assert said.like("منظماتكم") == [("منظمتكم", 4)] and not said.odd("منظماتكم")  # one letter away, yet no slip
    assert repair.Words(LINES + ["منظماتكم"], everyday).odd("منظماتكم")  # (odd only if "منظمات" were no everyday word)


def test_the_iraqi_and_the_standard_way_of_saying_a_word():
    assert repair.dialect("نحچي", "نحكي") and repair.dialect("عليك", "عليچ")
    assert not repair.dialect("وأشكرت", "وأشكرچ") and not repair.dialect("وزامة", "وزارة")
    said = repair.Words(["نحكي ويا نحكي", "إحنا نحچي", "حضرتچ قال حضرتچ", "حضرتش"], everyday)
    assert said.odd("نحچي") and said.like("نحچي") == []             # said once the Iraqi way: left as said
    assert said.like("حضرتش") == [("حضرتچ", 2)]                     # a slip of an Iraqi word is still repaired


def test_words_the_later_steps_leave_as_they_are():
    assert repair.kept("ويا اليوانس يف، أيضا", "ويا اليونيسف، أيضا") == {0, 3}
    assert repair.kept("قال وزامة", "قال وزامة") == {0, 1}


class Fake:
    """Decoder stand-in: says what `said` holds per clip and finds a text as likely as `likely` says."""

    def __init__(self, world):
        self.world = world

    def encode(self, clip):
        return round(float(clip[0]) / t.RATE)

    def languages(self, start):
        return {"ar": .99}

    def decode(self, start, language, **_):
        return [self.world["said"][start]], -0.2

    def likelihood(self, start, frames, language, text, english_token=False):
        self.world["asked"].append((start, text))
        return self.world["likely"].get(text, -50.0)


def engine(monkeypatch, said, likely, **cfg):
    world = {"said": said, "likely": likely, "asked": []}
    monkeypatch.setattr(t, "speech_clips", lambda block, **_: [[k, k + 3] for k in sorted(said)])
    monkeypatch.setattr(project, "ordinary_words", lambda: EVERYDAY)
    e = t.Engine({"compute_type": "float16", "fallback_compute_type": "int8_float16", "model_path": "base",
                  "segmentation": {"x": 1}, "language_models": {"ar": "iraqi"}, **cfg})
    e.make_decoder = lambda *_, **__: Fake(world)
    return e, world, np.arange(60 * t.RATE, dtype=np.float64)


SAID = {1: "منظمتكم اشتغلت ويا وزارة التربية", 5: "أشكرچ جدا على منظمتكم", 9: "وزارة التربية وأشكرچ", 13: "أشكرچ هواي",
        17: "وأشكرت جدا إنه حتكون وزامة التربية", 21: "تكون وزارة تكون", 25: "تكون"}
LIKELY = {"وأشكرت جدا إنه حتكون وزامة التربية": -10.0,
          "وأشكرچ جدا إنه حتكون وزامة التربية": -11.2,      # nearly as likely: the model half heard it
          "وأشكرت جدا إنه تكون وزامة التربية": -19.0,       # the model heard the extra sound
          "وأشكرت جدا إنه حتكون وزارة التربية": -9.5}       # even likelier than what it wrote


def test_the_engine_takes_the_other_word_only_when_the_model_agrees(monkeypatch):
    e, w, audio = engine(monkeypatch, SAID, LIKELY, repair={"margin": 2.0})
    e.trace = []
    out = e.transcribe(audio)
    assert out[4] == "وأشكرچ جدا إنه حتكون وزارة التربية"            # two words repaired, the dialect form left
    assert out[:4] + out[5:] == [SAID[k] for k in sorted(SAID) if k != 17]
    assert {a for a, _ in w["asked"]} == {17}                       # only the clip with odd words is put to the model
    assert sorted((word, other, gain) for _, word, other, _, gain in e.trace) == [
        ("حتكون", "تكون", -9.0), ("وأشكرت", "وأشكرچ", -1.2), ("وزامة", "وزارة", 0.5)]


def test_the_margin_decides_and_no_settings_means_no_repair(monkeypatch):
    e, w, audio = engine(monkeypatch, SAID, LIKELY, repair={"margin": 0.6})
    assert e.transcribe(audio)[4] == "وأشكرت جدا إنه حتكون وزارة التربية"  # 1.2 less likely is too much now
    e, w, audio = engine(monkeypatch, SAID, LIKELY)
    assert e.transcribe(audio)[4] == SAID[17] and not w["asked"]


class Names:
    """Project stand-in: knows one name, and puts it together when it was written in two halves."""
    size, _everyday = 1, staticmethod(everyday)

    @staticmethod
    def apply(line):
        return line.replace("اليوانس يف", "اليونيسف")


HALVES = {1: "ويا اليوانس يف أيضا", 5: "قال اليونس", 9: "اليونس قال"}
NEARLY = {"ويا اليوانس يف أيضا": -10.0, "ويا اليونس يف أيضا": -10.5}


def test_half_of_a_name_is_left_to_the_step_that_joins_it(monkeypatch):
    e, w, audio = engine(monkeypatch, HALVES, NEARLY, repair={"margin": 2.0})
    assert e.transcribe(audio)[0] == "ويا اليونس يف أيضا"           # no documents: an odd word next to "اليونس"
    e, w, audio = engine(monkeypatch, HALVES, NEARLY, repair={"margin": 2.0})
    monkeypatch.setattr(project, "load", lambda cfg, previous=None: Names())
    assert e.transcribe(audio)[0] == "ويا اليونيسف أيضا" and not w["asked"]  # the name step has it: not even asked


def test_cancelling_stops_the_repair(monkeypatch):
    e, w, audio = engine(monkeypatch, SAID, LIKELY, repair={"margin": 2.0})
    calls = iter([False] * 15)  # finding the clips, 7 clips heard by the original model, 7 by the add-on; then stop
    with pytest.raises(t.Cancelled):
        e.segments(audio, should_cancel=lambda: next(calls, True))
    assert not w["asked"]
