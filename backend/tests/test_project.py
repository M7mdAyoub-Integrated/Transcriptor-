"""Project documents: the terms taken from them and the rules that write those terms into a transcript."""
import zipfile

import numpy as np
import pytest

import app.transcription as t
from app import project
from app.english import _key

# What a project's report looks like to the app: its name over and over, abbreviations, everyday words.
REPORT = " ".join([
    'برنامج "إيتعديل" ' * 60, "تحليل تتابعيا " * 6, "نظام معلومات إدارة التعديل (EMIS) " * 25, "التدريب أثناء الخدمة (INSET) " * 12,
    "منتدى المجتمع المدني (ICSEF) " * 12, "خطط قطاع التعديل (GESPs) " * 12, "التطوير المهني (CPD) " * 22, "تدريب المدربين (ToT) " * 3,
    "المقابلات (KIIs) و(KII) ", "الدعم النفسي (MHPSS) " * 12, "منظمة CSO واحدة ", "اليونيسف " * 40, "UNICEF UNICEF ",
    "ITADEEL " * 2, "شركة INTEGRATED " * 12, "شركة إنتغريتد " * 5, "دراسة GEROS " * 4, "TEACHER FRAMEWORK ", "وزارة التربية والتعديل في العراق "])
EVERYDAY = "برنامج نظام معلومات اداره التعديل تعديل التدريب اثناء الخدمه منتدي المجتمع المدني خطط قطاع التطوير المهني تدريب " \
           "المدربين المقابلات الدعم النفسي منظمه واحده اليونيسف شركه دراسه وزاره التربيه في العراق اي ان سي بي دي تي او ال " \
           "انا نسيت امس كسب جاسم مدرسه قال هذا من علي كان يوم تحليل تتابع يا".split()


@pytest.fixture
def p():
    return project.Project([REPORT], frozenset(_key(w) for w in EVERYDAY))


def test_terms_are_taken_from_the_documents(p):
    assert p.names == {"ايتعديل": "إيتعديل", "تتابعيا": "تتابعيا", "انتغريتد": "إنتغريتد"}  # not everyday Arabic
    assert p.main == {"ايتعديل"}                                   # the one the report is full of
    assert p.twins == {"itadeel": "إيتعديل"}                       # 60 times in Arabic letters, twice in Latin: Arabic
    assert p.roman == {"انتغريتد": "INTEGRATED"}                   # 5 times in Arabic letters, 12 times in Latin: Latin
    assert p.arabic == {"ITADEEL": "إيتعديل", "UNICEF": "يونيسف"}  # 40 times in Arabic letters, twice in Latin
    assert {s for s, _, _ in p.spelled} == {"MHPSS", "ICSEF", "INSET", "GEROS", "EMIS", "GESP", "CPD", "ToT", "KII", "CSO"}
    assert [len(names) for _, names, _ in p.spelled] == [5, 5, 5, 5, 4, 4, 3, 3, 3, 3]  # the longest are tried first
    assert {s for v in p.said.values() for _, s in v} == {"EMIS", "INSET", "ICSEF", "GESP", "INTEGRATED", "ITADEEL", "UNICEF"}
    assert p.size == 18


@pytest.mark.parametrize("said, written", [
    ("برنامج آي تعديل مهم", "برنامج إيتعديل مهم"),               # the name in two pieces
    ("ضمن أي تعديل،", "ضمن إيتعديل،"),                           # with another hamza; punctuation stays
    ("مع الآي تعديل.", "مع الإيتعديل."),                         # with the article
    ("و ال آي تعديل", "و الإيتعديل"),                            # article written apart
    ("بآي تعديل ولآي تعديل", "بإيتعديل ولإيتعديل"),
    ("برنامج ايتعديل", "برنامج إيتعديل"),                        # one piece, other hamza
    ("برنامج إيتعديل", "برنامج إيتعديل"),
    ("آي، تعديل", "آي، تعديل"),                                  # not across punctuation
    ("الأسعار تتابع يا أخي", "الأسعار تتابع يا أخي"),            # everyday words that only happen to make a rare word
    ("الـ ITADEEL و Itadeel", "الإيتعديل و إيتعديل"),            # the Latin form of a name the report writes in Arabic
])
def test_the_projects_name(p, said, written):
    assert p.apply(said) == written


@pytest.mark.parametrize("said, written", [
    ("حضرنا سي بي دي", "حضرنا CPD"),                             # spelled out
    ("السي بي دي", "الـ CPD"),
    ("تي او تي للمعلمين", "ToT للمعلمين"),
    ("كي آي آي", "KII"),                                         # "آي" is a letter name and nothing else
    ("إم إتش بي إس إس", "MHPSS"),
    ("منظمة سي اس او", "منظمة CSO"),                             # used once in the report: enough when spelled out
    ("سي، بي دي", "سي، بي دي"),
    ("ان ال اي", "ان ال اي"),                                    # everyday words that happen to be letter names
])
def test_abbreviations_spelled_out(p, said, written):
    assert p.apply(said) == written


@pytest.mark.parametrize("said, written", [
    ("نظام الإيمس", "نظام الـ EMIS"),                            # said as a word
    ("إيمز جديد", "EMIS جديد"),
    ("الاكسيف منتدى", "الـ ICSEF منتدى"),
    ("خطة الجيسب", "خطة الـ GESP"),
    ("شركة انتغريتد وإنتغريتد", "شركة INTEGRATED و INTEGRATED"),   # a name the report mostly writes in Latin letters
    ("اليونسي إف", "اليونيسف"),                                  # in two pieces; the report's Arabic spelling
    ("واليونسيف", "واليونيسف"),
])
def test_abbreviations_said_as_a_word(p, said, written):
    assert p.apply(said) == written


@pytest.mark.parametrize("line", [
    "التعديل مهم وتعديل البنات",                                  # everyday words that sound like the name
    "انا نسيت أمس",                                               # "نسيت" ~ INSET, "أمس" ~ EMIS
    "كسب التأييد",                                                # ~ GESP
    "جاسب قال",                                                   # a name: its long vowel is not GESP's
    "الكسبة",                                                     # no vowel written: an Arabic word
    "أنصف",                                                       # "ص" writes no English sound
    "ويناس",                                                      # "و" in front is "and"
    "اميس",                                                       # two consonants and the first vowel not written
    "المحبس",                                                     # ~ MHPSS, which nobody says as a word
    "كورسز",                                                      # ~ GEROS, used too little
    "اليونيسف واليونيسف",                                         # already as the report writes it
    "تغيير",                                                      # ~ TEACHER, used once
    "هذا يوم 5 من 10",
])
def test_everyday_words_are_left_alone(p, line):
    assert p.apply(line) == line


def test_a_name_the_list_of_everyday_words_spells_another_way():
    """That list holds names as the press writes them ("اليونسيف"); the documents' spelling is the one written."""
    p = project.Project([REPORT], frozenset(_key(w) for w in EVERYDAY + "اليونسيف يونس يف ينسف".split()))
    assert p.apply("مع اليونسيف وباليونسيف") == "مع اليونيسف وباليونيسف"   # the same letters in another order
    assert p.apply("ويا اليونس يف، أيضا") == "ويا اليونيسف، أيضا"         # and in two pieces that are words themselves
    assert p.apply("اليونس، يف") == "اليونس، يف"                           # not across punctuation
    for line in ("ينسف الجسر", "واليونس قال", "اليونيسف"):                 # words that only sound like it; the name itself
        assert p.apply(line) == line
    assert project._reordered("يونسيف", "يونيسف") and not project._reordered("يونيسف", "يونيسف")
    assert not project._reordered("ينسف", "يونيسف")


def test_the_form_of_a_name_can_be_settled_in_the_settings():
    words = frozenset(_key(w) for w in EVERYDAY)
    latin = project.Project([REPORT], words, prefer="latin")
    assert latin.apply("برنامج آي تعديل ومع الآي تعديل، إيتعديل") == "برنامج ITADEEL ومع الـ ITADEEL، ITADEEL"
    assert latin.apply("بآي تعديل وآي تعديل") == "بـ ITADEEL و ITADEEL"
    assert latin.apply("الـ ITADEEL") == "الـ ITADEEL" and latin.apply("اليونسي إف") == "اليونيسف"
    arabic = project.Project([REPORT.replace("ITADEEL " * 2, "ITADEEL " * 90)], words, prefer="arabic")
    assert arabic.apply("برنامج آي تعديل و ITADEEL") == "برنامج إيتعديل و إيتعديل"
    counted = project.Project([REPORT.replace("ITADEEL " * 2, "ITADEEL " * 90)], words)  # 90 Latin against 60 Arabic
    assert counted.apply("برنامج آي تعديل و ITADEEL") == "برنامج ITADEEL و ITADEEL"


def test_letter_case(p):
    assert p.apply("نظام Emis و Integrated") == "نظام EMIS و INTEGRATED"
    assert p.apply("نظام emis") == "نظام emis"  # all lower case may be an English word
    assert p.apply("Unicef و UNICEF") == "Unicef و UNICEF"  # the report writes it in Arabic: Latin letters are left as said


def test_sounds():
    assert project.fits(project.arabic_sounds("إيمس"), project.latin_sounds("EMIS")[0])
    assert not project.fits(project.arabic_sounds("ماس"), project.latin_sounds("EMIS")[0])       # no vowel in front
    assert not project.fits(project.arabic_sounds("ايماسو"), project.latin_sounds("EMIS")[0])    # a vowel EMIS has not
    assert any(project.fits(project.arabic_sounds("ادتك"), way) for way in project.latin_sounds("EdTech"))
    assert project.arabic_sounds("يونيسف") == ("nsf", {0: {"I", "U"}, 1: {"I"}})


def docx(path, *paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{x}</w:t></w:r></w:p>" for x in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
                   f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')


def test_documents_are_read_and_read_again_when_they_change(tmp_path):
    cfg = {"project": {"folder": str(tmp_path)}}
    assert project.load(cfg) is None and project.load({}) is None            # no documents, no folder named
    docx(tmp_path / "report.docx", REPORT)
    (tmp_path / "~$report.docx").write_bytes(b"Word's lock file")
    (tmp_path / "notes.pdf").write_bytes(b"%PDF")
    first = project.load(cfg)
    assert first.names["ايتعديل"] == "إيتعديل" and "emis" in first.cases     # with the real list of everyday words
    assert project.load(cfg, first) is first                                 # unchanged: nothing is read again
    (tmp_path / "guide.txt").write_text("دليل المقابلة: نظام (TCPD) ونظام (TCPD)", encoding="utf-8")
    second = project.load(cfg, first)
    assert second is not first and "TCPD" in [s for s, _, _ in second.spelled]
    (tmp_path / "broken.docx").write_bytes(b"not a zip file")
    assert project.load(cfg, second).size == second.size                     # an unreadable document is skipped


def test_the_list_of_everyday_words():
    words = project.ordinary_words()
    assert len(words) > 50_000 and all(_key(w) in words for w in ("التعديل", "أمس", "نسيت", "هسه", "اكو", "شلون"))
    assert _key("إيتعديل") not in words and _key("إيمس") not in words


def test_the_engine_writes_the_projects_terms(monkeypatch, tmp_path):
    docx(tmp_path / "report.docx", REPORT)
    world = {"languages": {1: {"ar": .99}, 10: {"en": .99}}}

    class Fake:
        def __init__(self, *_, **__):
            pass

        def encode(self, clip):
            return round(float(clip[0]) / t.RATE)

        def languages(self, start):
            return world["languages"][start]

        def decode(self, start, language, **_):
            return ["برنامج آي تعديل و Emis"] if language == "ar" else ["the Emis programme"], -0.2

    monkeypatch.setattr(t, "speech_clips", lambda block, **_: [[1, 5], [10, 14]])
    e = t.Engine({"compute_type": "float16", "fallback_compute_type": "int8_float16", "model_path": "base",
                  "segmentation": {"x": 1}, "language_models": {"ar": "iraqi"}, "project": {"folder": str(tmp_path)}})
    e.make_decoder = Fake
    assert e.transcribe(np.arange(20 * t.RATE, dtype=np.float64)) == ["برنامج إيتعديل و EMIS", "the Emis programme"]
    assert e.project.size == 18
    (tmp_path / "report.docx").unlink()                                      # documents taken away: back to plain
    assert e.transcribe(np.arange(20 * t.RATE, dtype=np.float64))[0] == "برنامج آي تعديل و Emis" and e.project is None
