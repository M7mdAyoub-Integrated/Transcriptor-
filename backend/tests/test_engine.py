"""The transcription engine: routing between the original model and language add-ons, and English-in-Latin logic."""
import gc
import weakref
from types import SimpleNamespace as N

import numpy as np
import pytest

import app.transcription as t
from app.english import graft, sounds_like

RATE = t.RATE
HINT = "هسه عدنا meeting ويا الـ team، لازم أخلص الـ project"


class Fake:
    """Decoder stand-in. A clip is identified by the time (in seconds) of its first sample."""

    def __init__(self, name, world):
        self.name, self.world = name, world
        gc.collect()
        world["overlap"] = world.get("overlap", False) or any(r() is not None for r in world.setdefault("alive", []))
        world["alive"].append(weakref.ref(self))  # the GPU holds one model: the previous one must be gone by now
        world["opened"].append(name)

    def encode(self, clip):
        return round(float(clip[0]) / RATE, 2)

    def languages(self, start):
        return self.world["languages"][start]

    def decode(self, start, language, hint=None, english_token=False, retry=True):
        self.world["decoded"].append((self.name, start, language, bool(hint), english_token))
        said = self.world.get("said", {}).get((self.name, start, bool(hint)))
        return ([said] if isinstance(said, str) else said if said is not None else [f"{self.name}:{language}:{start:g}"]), -0.2


def engine(monkeypatch, clips, languages, **cfg):
    world = {"opened": [], "decoded": [], "languages": dict(zip([c[0] for c in clips], languages))}
    monkeypatch.setattr(t, "speech_clips", lambda block, **_: [list(c) for c in clips])
    e = t.Engine({"compute_type": "float16", "fallback_compute_type": "int8_float16", "model_path": "base",
                  "segmentation": {"x": 1}, **cfg})
    e.make_decoder = lambda path, device, precision, **_: Fake(path.name, world)
    audio = np.arange(40 * RATE, dtype=np.float64)
    return e, world, audio


def test_each_clip_is_transcribed_by_the_model_for_its_language(monkeypatch):
    clips = [(1, 3), (4, 9), (10, 14), (15, 18), (20, 26)]
    languages = [{"en": .97}, {"ar": .95, "en": .03}, {"fr": .93}, {"fa": .5, "ar": .4, "en": .05}, {"ar": .99}]
    e, w, audio = engine(monkeypatch, clips, languages, language_models={"ar": "iraqi"})
    seen = []
    out = e.transcribe(audio, seen.append)
    assert out == ["base:en:1", "iraqi:ar:4", "base:fr:10", "iraqi:ar:15", "iraqi:ar:20"]  # order kept; weak Persian guess -> Arabic
    assert w["opened"] == ["base", "iraqi", "base"] and e.loaded == "base"                # one swap, then home again
    assert not w["overlap"]                                                                 # never two models at once
    assert seen == sorted(seen) and seen[-1] == 40


def test_other_languages_are_left_to_the_original_model(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9)], [{"tr": .9}, {"tr": .6, "az": .3}], language_models={"ar": "iraqi"})
    assert e.transcribe(audio) == ["base:tr:1", "base:tr:6"] and w["opened"] == ["base"]
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ur": .5, "ar": .3, "en": .1}], language_models={"ar": "iraqi"})
    assert e.transcribe(audio) == ["iraqi:ar:1"]  # nothing confident in the recording: the usual languages win


def test_without_addons_one_model_does_everything(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9)], [{"ar": .9}, {"en": .9}])
    assert e.transcribe(audio) == ["base:ar:1", "base:en:6"] and w["opened"] == ["base"]


def test_missing_addon_falls_back_to_the_original_model(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ar": .9}], language_models={"ar": "iraqi"})
    make = e.make_decoder

    def broken(path, device, precision, **k):
        if path.name == "iraqi":
            raise OSError("model files missing")
        return make(path, device, precision)
    e.make_decoder = broken
    assert e.transcribe(audio) == ["base:ar:1"] and e.loaded == "base" and e.state != "error"


def test_english_words_are_grafted_from_the_original_models_hinted_text(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9)], [{"ar": .9}, {"ar": .9}], language_models={"ar": "iraqi"},
                         english_graft=True, hint=HINT, arabic_with_english_token=True)
    w["said"] = {("base", 1.0, True): "احكيلي عن اخر project اشتغلت عليها او meeting",
                 ("iraqi", 1.0, False): ["احچيلي عن آخر بروجيكت", "اشتغلت عليه أو ميتينك"],
                 ("base", 6.0, True): "شنو رأيك بالـ application الجديد؟",          # the original model parroting the hint
                 ("iraqi", 6.0, False): "وين تسافر ويا منو"}
    assert e.transcribe(audio) == ["احچيلي عن آخر project", "اشتغلت عليه أو meeting", "وين تسافر ويا منو"]
    assert ("base", 1.0, "ar", True, False) in w["decoded"] and ("iraqi", 1.0, "ar", False, True) in w["decoded"]
    assert not any(name == "iraqi" and hinted for name, _, _, hinted, _ in w["decoded"])


def test_invented_subtitle_credits_are_dropped(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ar": .9}])
    w["said"] = {("base", 1.0, False): ["ترجمة نانسي قنقر", "شكراً للمشاهدة.", "شكرا إلك", ""]}
    assert e.transcribe(audio) == ["شكرا إلك"]


def test_cancel_and_failure_still_restore_the_home_model(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ar": .9}], language_models={"ar": "iraqi"})
    calls = iter([False, False, True])
    with pytest.raises(t.Cancelled):
        e.transcribe(audio, should_cancel=lambda: next(calls, True))
    assert e.loaded == "base"


def test_oom_falls_back_once():
    cfg = {"compute_type": "float16", "fallback_compute_type": "int8_float16", "model_path": "m", "segmentation": {}}
    e, tried = t.Engine(cfg), []

    def make(path, device, precision, **_):
        tried.append(precision)
        if precision == "float16":
            raise RuntimeError("CUDA failed with error out of memory")
        return object()
    e.make_decoder = make
    e.load()
    assert tried == ["float16", "int8_float16"] and e.state == "ready" and e.precision == "int8_float16"
    e2 = t.Engine(cfg)
    e2.make_decoder = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of memory"))
    with pytest.raises(RuntimeError):
        e2.load()
    assert e2.state == "error"


def test_clips_cover_long_audio_without_loss(monkeypatch):
    monkeypatch.setattr(t, "BLOCK", 10 * RATE)
    speech = [[1, 3], [4, 9], [9.5, 12], [15, 16], [24, 25]]

    def clips(block, **_):
        off = block[0] / RATE
        return [[max(a - off, 0), min(b - off, len(block) / RATE)] for a, b in speech if b > off and a < off + len(block) / RATE]
    monkeypatch.setattr(t, "speech_clips", clips)
    e = t.Engine({"compute_type": "x", "fallback_compute_type": "x", "segmentation": {"x": 1}})
    assert e._clips(np.arange(30 * RATE, dtype=np.float64), lambda: False) == [(int(a * RATE), int(b * RATE)) for a, b in speech]
    monkeypatch.setattr(t, "BLOCK", 600 * RATE)
    monkeypatch.setattr(t, "speech_clips", lambda block, **_: [[2, 72]])
    long = e._clips(np.zeros(80 * RATE, np.float32), lambda: False)
    assert long == [(2 * RATE, 30 * RATE), (30 * RATE, 58 * RATE), (58 * RATE, 72 * RATE)]  # Whisper sees 30 s at most


def test_prompt_layout_and_line_splitting():
    tok = N(sot_prev=1, sot=2, language=5, language_code="ar", task=7, encode=lambda s: [9, 9], tokenizer=N(token_to_id=lambda s: 77))
    me = N(m=N(max_length=448))
    assert t.Decoder.prompt(me, tok) == [2, 5, 7]
    assert t.Decoder.prompt(me, tok, english_token=True) == [2, 5, 77, 7]
    assert t.Decoder.prompt(me, tok, hint="x") == [1, 9, 9, 2, 5, 7]
    tok.language_code = "en"
    assert t.Decoder.prompt(me, tok, english_token=True) == [2, 5, 7]
    tok = N(timestamp_begin=100, eot=50, decode=lambda ts: " ".join(map(str, ts)))
    assert t.Decoder.lines(tok, [100, 1, 2, 105, 105, 3, 60, 110]) == ["1 2", "3"]
    assert t.Decoder.lines(tok, [4, 5]) == ["4 5"]


@pytest.mark.parametrize("arabic,mixed,result", [
    ("احكيلي عن اخر بروجيكت اشتغلت عليها او ميتينك", "احكيلي عن اخر project اشتغلت عليها او meeting", "احكيلي عن اخر project اشتغلت عليها او meeting"),
    ("رحنا للميتنغ البارحة ويا التيم،", "رحنا للـ meeting البارحة ويا الـ team", "رحنا للـ meeting البارحة ويا التيم،"),
    ("اللي هو لو اوف اتراكشن اللي هو الدعاء", "اللي هو law of attraction اللي هو الدعاء", "اللي هو law of attraction اللي هو الدعاء"),
    ("اخذت سكرين شوت وبعدين دزيته، بالواتساب", "أخذت screenshot وبعدين دزيته بالـ WhatsApp", "اخذت screenshot وبعدين دزيته، بالـ WhatsApp"),
    ("شنو طبيعة شغلك وشلون يمشي يومك", "شنو رأيك بالـ application الجديد؟", "شنو طبيعة شغلك وشلون يمشي يومك"),   # echo of the hint
    ("هذا كتاب عن الشغل والبيت", "هذا book عن الـ work والـ home", "هذا كتاب عن الشغل والبيت"),                  # translation
    ("بس آني رحت", "bus آني رحت", "بس آني رحت"),                                                               # too short to trust
])
def test_graft_copies_only_words_that_sound_the_same(arabic, mixed, result):
    assert graft(arabic, mixed) == result


def test_sounds_like():
    for arabic, english in (("ميتينك", "meeting"), ("بروجيكت", "project"), ("ايميل", "email"), ("اونلاين", "online"),
                            ("بودكاست", "podcast"), ("اكستشينج", "exchange"), ("كوانتم", "quantum"), ("بالواتساب", "WhatsApp")):
        assert sounds_like(arabic, english) is not None, (arabic, english)
    for arabic, english in (("شغل", "work"), ("بس", "bus"), ("كول", "call"), ("كتاب", "book"), ("مدير", "manager")):
        assert sounds_like(arabic, english) is None, (arabic, english)


@pytest.mark.parametrize("said,written", [
    ("اخر بروجيكت والميتينك، شنو الأبس", "اخر project والـ meeting، شنو الـ apps"),
    ("بالميتنغ ويا التيم", "بالـ meeting ويا الـ team"), ("دزيت ايميلات للمانجر", "دزيت emails للـ manager"),
    ("سكرين شوت", "screenshot"), ("الداتا بيس", "الـ database"), ("واتساب اونلاين", "WhatsApp online")])
def test_english_words_are_written_in_latin_letters(said, written):
    assert t.use_english_script(said, t.load_glossary()) == written


@pytest.mark.parametrize("arabic", [
    "شفت تيم بالشارع", "سوري", "هاي بوس كول", "غروب الشمس", "أوفر", "سكان المنطقة", "جات", "سيفي", "إي إي والله", "لو كان",
    "كوبي", "الكوفي", "بوست", "أكسل منه", "التيمم مكتب", "ميتينكم"])
def test_real_arabic_words_are_left_alone(arabic):
    assert t.use_english_script(arabic, t.load_glossary()) == arabic


def test_hinted_text_is_used_only_when_it_agrees_with_the_plain_text():
    plain = "احكيلي عن اخر بروجيكت اشتغلت عليها او ميتينك"
    assert t.only_script_differs(plain, "احكيلي عن اخر project اشتغلت عليها او meeting", HINT)
    assert t.only_script_differs("رحنا للميتنغ البارحة", "رحنا للـ meeting البارحة", HINT)
    assert not t.only_script_differs(plain, "لازم أخلص الـ project", HINT)                 # parrots the hint
    assert not t.only_script_differs(plain, "احكيلي عن اخر project", HINT)                  # cut off
    assert not t.only_script_differs(plain, "احكيلي عن آخر بروجيكت اشتغلت عليها أو ميتينك", HINT)  # nothing gained
    assert not t.only_script_differs(plain, "tell me about the last project you worked on", HINT)  # rewritten


def test_the_addons_own_hinted_text_is_used_when_it_agrees(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ar": .9}], language_models={"ar": "iraqi"}, english_graft=True, hint=HINT,
                         guarded_hint=True)
    w["said"] = {("base", 1.0, True): "رحنا للـ meeting البارحة ويا الشباب",
                 ("iraqi", 1.0, False): "رحنا للميتنغ البارحه ويه الفريند",
                 ("iraqi", 1.0, True): "رحنا للميتنغ البارحه ويه الـ friend"}
    assert e.transcribe(audio) == ["رحنا للـ meeting البارحه ويه الـ friend"]  # friend: add-on's hint; meeting: graft


def test_a_weak_guess_follows_the_rest_of_the_recording(monkeypatch):
    # A Turkish clip full of English names leans weakly to English: it must stay Turkish, not be decoded as English.
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9), (10, 14)], [{"tr": .95}, {"tr": .9}, {"en": .4, "tr": .35}],
                         language_models={"ar": "iraqi"})
    assert e.transcribe(audio) == ["base:tr:1", "base:tr:6", "base:tr:10"]
    # In an Arabic and English meeting the same weak guess is simply taken.
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9), (10, 14)], [{"ar": .95}, {"en": .9}, {"en": .4, "ar": .35}],
                         language_models={"ar": "iraqi"})
    assert e.transcribe(audio) == ["iraqi:ar:1", "base:en:6", "base:en:10"]


def test_quiet_speech_in_a_long_silence_is_rescued(monkeypatch):
    from faster_whisper import vad
    calls = []

    def fake(audio, options):
        calls.append(len(audio) // RATE)
        if len(audio) == 20 * RATE:                      # the whole recording: only the loud sentence is found
            return [{"start": 1 * RATE, "end": 5 * RATE}]
        return [{"start": 3 * RATE, "end": 9 * RATE}] if len(audio) == 15 * RATE else []
    monkeypatch.setattr(vad, "get_speech_timestamps", fake)
    clips = t.speech_clips(np.zeros(20 * RATE, np.float32), 500, 300, 3, 15)
    assert clips == [[1.0, 5.0], [8.0, 14.0]] and calls == [20, 15]  # the 1 s lead-in is too short to re-check


def test_segments_carry_times_and_are_cut_where_the_speaker_changes(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 9), (10, 14)], [{"en": .9}, {"en": .9}])
    assert e.segments(audio) == [(1.0, 9.0, ["base:en:1"]), (10.0, 14.0, ["base:en:10"])]
    w["languages"].update({5: {"en": .9}, 12: {"en": .9}})
    cuts = [0.2, 5.0, 9.3, 12.0, 13.8, 30.0]  # outside any clip, or too close to a clip's edge: ignored
    assert e.segments(audio, cuts=cuts) == [(1.0, 5.0, ["base:en:1"]), (5.0, 9.0, ["base:en:5"]),
                                            (10.0, 12.0, ["base:en:10"]), (12.0, 14.0, ["base:en:12"])]
    assert e.transcribe(audio) == ["base:en:1", "base:en:10"]  # lines only, as before


def test_cutting_never_leaves_a_sliver():
    half = t.PIECE
    assert t.split_at([(0, 10 * half)], [half - 1, half, 5 * half, 9 * half + 1]) == [(0, half), (half, 5 * half), (5 * half, 10 * half)]
    assert t.split_at([(0, 100), (200, 300)], []) == [(0, 100), (200, 300)]


def test_a_word_written_over_and_over_is_written_once():
    assert t.unloop("إي " * 111 + "إي.") == "إي."                                   # the model got stuck
    assert t.unloop("قال " + "ما هو؟ " * 9 + "نعم") == "قال ما هو؟ نعم"            # a phrase, punctuation and all
    assert t.unloop("لا لا لا لا لا، يعني يعني يعني") == "لا لا لا لا لا، يعني يعني يعني"  # people do repeat themselves
    assert t.unloop("a b c d " * 8) == "a b c d" and t.unloop("،  ،  ، ، ، ، ، ،") == "،  ،  ، ، ، ، ، ،"
    assert t.unloop("") == "" and t.unloop("كلمة") == "كلمة"


def test_letters_arabic_does_not_use_are_written_the_usual_way(monkeypatch):
    assert t.familiar("ٱستفادينا ونڨول، کتاب عربی.") == "استفادينا ونگول، كتاب عربي."
    assert t.familiar("حضرتچ گالت: الـ team") == "حضرتچ گالت: الـ team"                # the Iraqi letters stay
    e, w, audio = engine(monkeypatch, [(1, 5), (6, 9)], [{"ar": .99}, {"fa": .99}])
    w["said"] = {("base", 1, False): "ٱحنا نڨول", ("base", 6, False): "ٱین کتاب"}
    assert e.transcribe(audio) == ["احنا نگول", "ٱین کتاب"]                           # Arabic clips only


def test_a_loop_is_removed_from_the_transcript(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"en": .99}])
    w["said"] = {("base", 1, False): "yes " * 40 + "we did"}
    assert e.transcribe(audio) == ["yes we did"]


def test_two_pass_adds_the_untouched_addons_hesitation_sounds_to_the_trained_addons_words(monkeypatch):
    clips = [(1, 5), (6, 9), (10, 14)]
    e, w, audio = engine(monkeypatch, clips, [{"ar": .9}, {"en": .9}, {"ar": .9}], language_models={"ar": "tuned"},
                         hesitation_models={"ar": "iraqi"})
    w["said"] = {("tuned", 1, False): "كان عندي مشكلة", ("iraqi", 1, False): "كان امم عندي مشكله",
                 ("tuned", 10, False): "وبعدين رحنا", ("iraqi", 10, False): "ااا ااا ااا ااا ااا وبعدين"}
    seen = []
    out = e.transcribe(audio, seen.append)
    assert out == ["كان امم عندي مشكلة", "base:en:6", "وبعدين رحنا"]  # trained words kept; a looping decode adds nothing
    assert w["opened"] == ["base", "tuned", "iraqi", "base"] and not w["overlap"]
    assert seen == sorted(seen) and seen[-1] == 40


def test_two_pass_without_its_model_keeps_the_trained_text(monkeypatch):
    e, w, audio = engine(monkeypatch, [(1, 5)], [{"ar": .9}], language_models={"ar": "tuned"},
                         hesitation_models={"ar": "iraqi"})
    make = e.make_decoder

    def broken(path, device, precision, **k):
        if path.name == "iraqi":
            raise OSError("model files missing")
        return make(path, device, precision)
    e.make_decoder = broken
    assert e.transcribe(audio) == ["tuned:ar:1"] and e.loaded == "base" and e.state != "error"
