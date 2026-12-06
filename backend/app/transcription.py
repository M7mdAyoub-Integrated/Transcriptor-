import gc
import json
import logging
import os
import re
import sys
import zlib
from bisect import bisect_left, bisect_right
from pathlib import Path

import av
import numpy as np

from . import hesitation, project, repair
from .config import ROOT, engine_config
from .english import echoes, graft

log = logging.getLogger("app")

RATE = 16000
BLOCK = 600 * RATE
RESCUE = 2 * RATE  # stretches of "silence" at least this long are checked for quiet speech
OPEN_OPTIONS = {  # blocks playlist/network demuxers (HLS, concat...) that could read other files
    "protocol_whitelist": "file",
    "format_whitelist": "mp3,wav,w64,aac,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,amr",
}


class MediaError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class Cancelled(Exception):
    pass


def _open(path):
    try:
        return av.open(str(path), options=OPEN_OPTIONS)
    except (av.error.FFmpegError, ValueError, OSError) as e:
        raise MediaError("unsupported_media") from e


def probe(path, max_seconds):
    """Confirm an audio stream really decodes. Returns metadata duration or None."""
    with _open(path) as c:
        if not c.streams.audio:
            raise MediaError("no_audio")
        try:
            frame = next(c.decode(c.streams.audio[0]), None)
        except av.error.FFmpegError as e:
            raise MediaError("unsupported_media") from e
        if frame is None:
            raise MediaError("no_audio")
        duration = c.duration / 1_000_000 if c.duration and c.duration > 0 else None
        if duration and duration > max_seconds:
            raise MediaError("too_long")
        return duration


def decode(path, max_seconds, should_cancel=lambda: False):
    """Decode once to mono 16 kHz float32 with a hard sample bound, into a single growing buffer."""
    limit = int(max_seconds * RATE)
    buf, used, bad, good = np.empty(RATE * 60, np.float32), 0, 0, 0

    def new_resampler():
        return av.AudioResampler(format="s16", layout="mono", rate=RATE)
    resampler = new_resampler()

    def add(frames):
        nonlocal used
        for f in frames:
            n = f.samples
            if used + n > limit:
                raise MediaError("too_long")
            if used + n > len(buf):
                buf.resize(min(limit, int((used + n) * 1.5)), refcheck=False)
            buf[used:used + n] = f.to_ndarray()[0, :n]
            used += n

    with _open(path) as c:
        if not c.streams.audio:
            raise MediaError("no_audio")
        packets = c.demux(c.streams.audio[0])
        while True:
            if should_cancel():
                raise Cancelled
            try:
                frames = next(packets).decode()
            except (StopIteration, av.error.EOFError):
                break
            except av.error.InvalidDataError:
                bad += 1
                if bad > 50 and bad > good * 0.1:
                    raise MediaError("corrupt_media")
                continue
            except av.error.FFmpegError as e:
                raise MediaError("corrupt_media") from e
            for f in frames:
                f.pts = None
                try:
                    out = resampler.resample(f)
                except ValueError:  # mid-stream layout/rate change
                    add(resampler.resample(None))
                    resampler = new_resampler()
                    out = resampler.resample(f)
                add(out)
                good += 1
        if good:
            add(resampler.resample(None))
    if not used or (bad and bad > max(2, good * 0.1)):
        raise MediaError("corrupt_media" if bad else "no_audio")
    buf.resize(used, refcheck=False)
    buf /= 32768.0
    return buf


def add_cuda_dlls():
    for d in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
        if str(d) not in os.environ["PATH"]:
            os.environ["PATH"] = f"{d}{os.pathsep}{os.environ['PATH']}"
            os.add_dll_directory(str(d))


def is_oom(e):
    return "out of memory" in str(e).lower()


def speech_clips(audio, min_silence_ms, pad_ms, min_clip_s, max_clip_s):
    """Pause-bounded speech spans. Whisper picks one language per decoding window, so a 30 s window that mixes
    languages loses one of them; decoding each span separately gives every span its own detection."""
    from faster_whisper import vad
    options = vad.VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=pad_ms, max_speech_duration_s=max_clip_s)
    spans = [(x["start"], x["end"]) for x in vad.get_speech_timestamps(audio, options)]
    # A quiet speaker after a loud one can be missed when the detector hears the whole recording (seen: a sentence
    # 50 times quieter than its neighbours was dropped). Listen again, on its own, to every long stretch called silent.
    rescued, edge = [], 0
    for start, end in spans + [(len(audio), len(audio))]:
        if start - edge >= RESCUE:
            rescued += [(edge + x["start"], edge + x["end"]) for x in vad.get_speech_timestamps(audio[edge:start], options)]
        edge = end
    clips = []
    for start, end in sorted(spans + rescued):
        start, end = start / RATE, end / RATE
        # Very short spans are unreliable for language detection: attach them to the preceding span.
        short = clips and min(end - start, clips[-1][1] - clips[-1][0]) < min_clip_s
        if short and start - clips[-1][1] < 2 and end - clips[-1][0] <= max_clip_s:
            clips[-1][1] = end
        else:
            clips.append([start, end])
    return clips


CREDITS = {  # subtitle credits Whisper invents over silence or music; never spoken in a recording
    "ترجمة نانسي قنقر", "اشتركوا في القناة", "اشترك في القناة", "لا تنسوا الاشتراك في القناة", "شكرا للمشاهدة",
    "شكرا على المشاهدة", "المترجم للقناة", "thanks for watching", "thank you for watching",
    "subtitles by the amara org community", "please subscribe",
}


def _plain(text):
    text = re.sub("[ً-ٰٟـ]", "", text.lower()).translate(str.maketrans("أإآ", "ااا"))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def is_credit(text):
    return _plain(text) in CREDITS


def unloop(text, least=8):
    """Whisper can get stuck and write one word or phrase dozens of times (seen: one word 111 times in a row).
    Up to four words written `least` times or more in a row are written once. People repeat themselves too, but
    not like that: the longest real run in three hours of interviews was five."""
    words = text.split()
    keys = [_plain(w) for w in words]
    out, i = [], 0
    while i < len(words):
        for unit in (1, 2, 3, 4):
            n = 1
            while i + (n + 1) * unit <= len(words) and keys[i + n * unit:i + (n + 1) * unit] == keys[i:i + unit]:
                n += 1
            if n >= least and any(keys[i:i + unit]):
                out += words[i + (n - 1) * unit:i + n * unit]  # the last copy: it carries the closing punctuation
                i += n * unit
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out) if len(out) < len(words) else text


RARE = str.maketrans({"ٱ": "ا", "ڨ": "گ", "ک": "ك", "ی": "ي"})


def familiar(text):
    """Arabic text in the letters its readers know. The model now and then writes a letter in a form that Iraqi and
    standard Arabic do not use: "ٱ" for "ا" (the Quran's spelling; 20 words in three hours of interviews), the
    North African "ڨ" for "گ" (4 words), the Persian "ک" and "ی". The sound is the same; only the shape changes."""
    return text.translate(RARE)


LATIN = re.compile("[a-z]")
SPELLING = str.maketrans({"ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ء": None, "گ": "ك", "ق": "ك", "چ": "ج", "پ": "ب", "ڤ": "ف"})


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(prev + (x != y), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def only_script_differs(plain, hinted, hint):
    """True when the hinted decoding says the same Arabic words as the plain one and only writes more words in Latin
    letters. Rejects what a prompt can also cause: parroting the prompt, cut-off text, rewrites."""
    a, b, h = (_plain(x).translate(SPELLING).split() for x in (plain, hinted, hint))
    arabic_a, arabic_b = [w for w in a if not LATIN.search(w)], [w for w in b if not LATIN.search(w)]
    gained = (len(b) - len(arabic_b)) - (len(a) - len(arabic_a))
    if gained <= 0:
        return False
    grams = {tuple(h[i:i + 3]) for i in range(len(h) - 2)} - {tuple(a[i:i + 3]) for i in range(len(a) - 2)}
    if any(tuple(b[i:i + 3]) in grams for i in range(len(b) - 2)):
        return False
    # each gained Latin word may replace one Arabic-letter word; most of the Arabic must survive (not a translation)
    return len(arabic_b) * 2 >= len(arabic_a) and _distance(arabic_a, arabic_b) <= gained + 1 + len(arabic_a) // 8


SOUNDS = {"G": "[كغجگق]", "P": "[بپ]", "V": "[فڤ]"}
ARTICLE = r"[وف]?(?:بال|كال|لل|ال)"


def _expand(pattern):
    out, inside = [], False
    for ch in pattern:
        inside = ch == "[" or (inside and ch != "]")
        if ch == "ا":
            out.append("اأإآ" if inside else "[اأإآ]")
        elif ch == " ":
            out.append(r"\s")
        else:
            out.append(ch if inside else SOUNDS.get(ch, ch))
    return "".join(out)


def load_glossary(path=ROOT / "backend" / "english_words.json"):
    """Built-in safety net {English: Arabic-letter pattern} -> patterns for (anywhere, only after the article), words."""
    if not path.exists():
        return None
    table = [(k, v) for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k != "_"]
    table.sort(key=lambda kv: -len(kv[1]))  # longer spellings first: "screenshot" before "screen"

    def build(bound):
        parts = [f"(?P<w{n}>{_expand(v.lstrip('+'))})" for n, (_, v) in enumerate(table) if v.startswith("+") == bound]
        pre = f"(?P<pre>{ARTICLE})" if bound else f"(?P<pre>{ARTICLE}|[وف])?"
        return re.compile(rf"(?<!\w){pre}(?:{'|'.join(parts)})(?P<plural>ات)?(?!\w)")
    return build(False), build(True), [k for k, _ in table]


def use_english_script(text, glossary):
    """Write well-known English words in Latin letters when the model spelled them in Arabic letters."""
    if not glossary:
        return text
    free, bound, words = glossary

    def swap(m):
        word = next(words[int(k[1:])] for k, v in m.groupdict().items() if v and k[0] == "w")
        pre = m["pre"] or ""
        if pre.endswith(("ال", "لل")):
            pre += "ـ "
        elif pre:
            pre += " "
        return pre + word + ("s" if m["plural"] and not word.endswith("s") else "")
    return bound.sub(swap, free.sub(swap, text))


TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
SURE = 0.8  # a language outside the preferred ones is believed at once only when the detector is this confident
MAX_CLIP = 28 * RATE  # Whisper sees 30 s at most
PIECE = RATE // 2  # cutting a clip where the speaker changes never leaves a piece shorter than this


def split_at(clips, cuts):
    """Cut clips (sample ranges) at the given sample positions (sorted), so that no clip holds two speakers."""
    out = []
    for a, b in clips:
        for c in cuts[bisect_right(cuts, a):bisect_left(cuts, b)]:
            if c - a >= PIECE and b - c >= PIECE:
                out.append((a, c))
                a = c
        out.append((a, b))
    return out


class Decoder:
    """One loaded Whisper model. A clip is encoded once and can then be examined and decoded in several ways."""

    def __init__(self, path, device, precision, beam_size=5, temperatures=TEMPERATURES):
        import ctranslate2
        add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.storage, self.seed = ctranslate2.StorageView, ctranslate2.set_random_seed
        self.m = WhisperModel(str(path), device=device, compute_type=precision, num_workers=1, local_files_only=True)
        self.beam_size, self.temperatures, self._tokenizers = beam_size, tuple(temperatures), {}
        # A real encode + decoder step: proves cuBLAS/cuDNN resolve and memory suffices, not just that weights loaded.
        self.languages(self.encode(np.zeros(RATE, np.float32)))

    def tokenizer(self, language):
        if language not in self._tokenizers:
            from faster_whisper.tokenizer import Tokenizer
            from faster_whisper.transcribe import get_suppressed_tokens
            tok = Tokenizer(self.m.hf_tokenizer, self.m.model.is_multilingual, task="transcribe", language=language)
            self._tokenizers[language] = (tok, get_suppressed_tokens(tok, [-1]))
        return self._tokenizers[language]

    def encode(self, clip):
        from faster_whisper.audio import pad_or_trim
        features = self.m.feature_extractor(clip)
        frames = min(features.shape[-1] - 1, self.m.feature_extractor.nb_max_frames)
        return self.m.model.encode(self.storage.from_array(np.ascontiguousarray(pad_or_trim(features[:, :frames])[None])))

    def languages(self, encoded):
        return {token[2:-2]: p for token, p in self.m.model.detect_language(encoded)[0]}

    def prompt(self, tok, hint=None, english_token=False):
        """[previous-text slot with the hint] <|startoftranscript|> <|language|> [<|en|>] <|transcribe|>.
        The extra <|en|> lets English inside the other language come out in Latin letters (Peng et al. 2023)."""
        prompt = [tok.sot_prev] + tok.encode(" " + hint.strip())[-(self.m.max_length // 2 - 1):] if hint else []
        prompt += [tok.sot, tok.language]
        if english_token and tok.language_code != "en":
            prompt.append(tok.tokenizer.token_to_id("<|en|>"))
        return prompt + [tok.task]

    def decode(self, encoded, language, hint=None, english_token=False, retry=True):
        """-> (lines, average log-probability), with Whisper's usual temperature fallback (unless retry=False) and
        silence rule."""
        tok, suppress = self.tokenizer(language)
        prompt, every, calm = self.prompt(tok, hint, english_token), [], []
        self.seed(0)  # the retries draw at random: the same clip must come out the same every time it is transcribed
        for temperature in self.temperatures if retry else self.temperatures[:1]:
            how = ({"beam_size": self.beam_size} if temperature == 0 else
                   {"beam_size": 1, "num_hypotheses": 5, "sampling_topk": 0, "sampling_temperature": temperature})
            r = self.m.model.generate(encoded, [prompt], max_length=self.m.max_length, return_scores=True,
                                      return_no_speech_prob=True, suppress_blank=True, suppress_tokens=suppress,
                                      max_initial_timestamp_index=50, **how)[0]
            tokens = r.sequences_ids[0]
            text = tok.decode(tokens).strip().encode()
            result = (r.scores[0] * len(tokens) / (len(tokens) + 1), tokens, r.no_speech_prob)
            every.append(result)
            retry = bool(text) and len(text) / len(zlib.compress(text)) > 2.4  # repetitive
            if not retry:
                calm.append(result)
            if result[0] < -1.0:
                retry = r.no_speech_prob <= 0.6
            if not retry:
                break
        else:
            result = max(calm or every, key=lambda x: x[0])
        logprob, tokens, no_speech = result
        if no_speech > 0.6 and logprob <= -1.0:
            return [], logprob  # silence
        return self.lines(tok, tokens), logprob

    def likelihood(self, encoded, frames, language, text, english_token=False):
        """How likely the model finds this text for the clip: the sum of the log-probabilities of its tokens when the
        text is forced on the decoder. Only differences between two texts for the same clip mean something."""
        tok, _ = self.tokenizer(language)
        tokens = tok.encode(" " + text.strip())
        found = self.m.model.align(encoded, self.prompt(tok, None, english_token), [tokens], [frames])[0]
        return float(np.log(np.maximum(np.asarray(found.text_token_probs, dtype=np.float64), 1e-12)).sum())

    @staticmethod
    def lines(tok, tokens):
        """Text between timestamp tokens = one line."""
        out, current = [], []
        for t in list(tokens) + [tok.timestamp_begin]:
            if t >= tok.timestamp_begin:
                text = tok.decode(current).strip() if current else ""
                if text:
                    out.append(text)
                current = []
            elif t < tok.eot:
                current.append(t)
        return out


class Engine:
    """Owned by the single worker thread.

    The original multilingual Whisper is the home model: it detects the language of every clip and transcribes it.
    Only clips in a language that has a specially trained add-on (`language_models`) are transcribed by that add-on;
    the GPU holds one model at a time, so the add-on is swapped in once per recording and the home model restored."""

    make_decoder = Decoder

    def __init__(self, cfg=None):
        self.cfg = cfg or engine_config()
        self.glossary = load_glossary() if self.cfg.get("english_words", True) else None
        self.project = None  # the names and abbreviations of the project's own documents (project.py)
        self.trace = None  # a list here collects every word the repair step weighs (scripts/lab)
        self.decoder, self.loaded = None, None
        self.precision = self.cfg["compute_type"]
        self.state = "not_loaded"

    def _open(self, name):
        """name: "base", a language code that has an add-on, or "hes:" + such a code (its hesitation model)."""
        if self.decoder is not None and self.loaded == name:
            return self.decoder
        self.unload()  # one large model fits in 8 GB
        if name.startswith("hes:"):
            path, how = self.cfg["hesitation_models"][name[4:]], self.cfg.get("hesitation_decoding")
        else:
            path, how = self.cfg["model_path"] if name == "base" else self.cfg["language_models"][name], None
        self.decoder = self.make_decoder(ROOT / path, self.cfg.get("device", "cuda"), self.precision,
                                         **(how or self.cfg.get("decoding", {})))
        self.loaded = name
        return self.decoder

    def unload(self):
        self.decoder, self.loaded = None, None
        gc.collect()

    def _terms(self):
        """Read the project's documents, again whenever they change. A problem there never stops a transcription."""
        try:
            self.project = project.load(self.cfg, self.project)
        except Exception as e:
            log.error("project documents failed %s", type(e).__name__)
            self.project = None

    def load(self):
        self._terms()
        if self.decoder is not None:
            return
        self.state = "loading"
        fallback = False
        try:
            try:
                self._open("base")
            except RuntimeError as e:
                if not is_oom(e) or self.precision == self.cfg["fallback_compute_type"]:
                    raise
                fallback = True
            if fallback:  # outside the except block so the failed model is really released
                self.unload()
                self.precision = self.cfg["fallback_compute_type"]
                self._open("base")
            self.state = "ready"
        except Exception:
            self.unload()
            self.state = "error"
            raise

    def _home(self):
        if self.loaded == "base":
            return
        try:
            self._open("base")
        except Exception as e:
            log.error("home model reload failed %s", type(e).__name__)
            self.unload()
            self.state = "error"

    def _clips(self, audio, should_cancel, cuts=()):
        """Speech spans of the whole recording as sample ranges, cut where the speaker changes (`cuts`, seconds).
        VAD runs in bounded windows (flat memory)."""
        clips, pos, cuts = [], 0, sorted(int(c * RATE) for c in cuts)
        while pos < len(audio):
            if should_cancel():
                raise Cancelled
            block = audio[pos:pos + BLOCK]
            nxt = pos + len(block)
            found = speech_clips(block, **self.cfg["segmentation"])
            if nxt < len(audio) and len(found) > 1:  # the last span may be cut: redo it in the next window
                nxt = pos + int(found.pop()[0] * RATE)
            for start, end in found:
                for a, b in split_at([(pos + int(start * RATE), pos + int(end * RATE))], cuts):
                    while b - a > MAX_CLIP:
                        clips.append((a, a + MAX_CLIP))
                        a += MAX_CLIP
                    if b > a:
                        clips.append((a, b))
            pos = nxt
        return clips

    def _repair(self, audio, clips, lang, items, lines, english, should_cancel):
        """An odd word written once, one letter away from a word the recording uses several times, is put to the
        model again: the other word is taken if the model finds the clip nearly as likely with it (repair.py).
        A word the later steps rewrite (an English word, a piece of one of the project's names) is theirs."""
        settings, ordinary = self.cfg.get("repair"), project.ordinary_words()
        if not settings or ordinary is None:
            return
        everyday = self.project._everyday if self.project else (lambda word: project._listed(word, ordinary))
        terms = self.project.apply if self.project else str
        later = (lambda text: terms(use_english_script(text, self.glossary))) if lang == "ar" else str
        said = repair.Words((line for i in items for line in lines[i] or []), everyday)
        for i in items:
            texts = lines[i] or []
            found = [(n, k, word, said.like(word, settings.get("least_uses", 2)))
                     for n, text in enumerate(texts) for k, word in repair.words(text) if said.odd(word)]
            found = [f for f in found if f[3] and f[1] in repair.kept(texts[f[0]], later(texts[f[0]]))]
            if not found:
                continue
            if should_cancel():
                raise Cancelled
            a, b = clips[i]
            encoded, frames = self.decoder.encode(audio[a:b]), min((b - a) // 160, 3000)

            def likely(changed):
                return self.decoder.likelihood(encoded, frames, lang, " ".join(changed), english[i])
            own, new = likely(texts), list(texts)
            for n, k, word, others in found:
                scored = [(likely(texts[:n] + [repair.swap(texts[n], k, other)] + texts[n + 1:]) - own, other, uses)
                          for other, uses in others]
                if self.trace is not None:
                    self.trace += [(a / RATE, word, other, uses, round(gain, 2)) for gain, other, uses in scored]
                gain, other, _ = max(scored)
                if gain >= -settings.get("margin", 1.5):
                    new[n] = repair.swap(new[n], k, other)
            lines[i] = new

    def _hesitations(self, audio, clips, lang, items, lines, should_cancel, advance):
        """Two-pass (`hesitation_models`): an add-on trained on typed captions leaves out hesitation sounds, which the
        user keeps. The untouched add-on decodes the same clips and the sounds only it wrote go into the trained
        add-on's text (hesitation.py). If that model cannot be loaded, the trained add-on's text stays as it is."""
        try:
            self._open("hes:" + lang)
        except Exception as e:
            if is_oom(e):
                raise
            log.error("hesitation model for %s unavailable (%s)", lang, type(e).__name__)
            advance(len(items))
            return
        added = 0
        for i in items:
            if should_cancel():
                raise Cancelled
            if lines[i]:
                a, b = clips[i]
                other = self.decoder.decode(self.decoder.encode(audio[a:b]), lang)[0]
                lines[i], n = hesitation.put_back(lines[i], other, (b - a) / RATE)
                added += n
            advance(1)
        log.info("hesitation pass %s: %d sounds put back in %d clips", lang, added, len(items))

    def _run(self, audio, progress, should_cancel, cuts=()):
        cfg = self.cfg
        clips = self._clips(audio, should_cancel, cuts)
        addons, hint = cfg.get("language_models") or {}, cfg.get("hint")
        hes_models = cfg.get("hesitation_models") or {}  # two-pass: see _hesitations
        preferred = cfg.get("preferred_languages", ["ar", "en"])
        self._open("base")  # models are only ever reached through self.decoder, so unloading really frees them
        lines, language = [None] * len(clips), [None] * len(clips)
        mixed, later, unsure, heard = {}, {}, [], {}
        steps = 2 + bool(hes_models) if addons else 1
        done, total, seconds = 0, steps * len(clips), len(audio) / RATE

        def advance(n):
            nonlocal done
            done += n
            progress(seconds * done / total)

        def first_pass(i, lang, encoded):
            language[i] = lang
            if lang in addons:
                later.setdefault(lang, []).append(i)
                if cfg.get("english_graft") and hint:
                    # The original model, shown a code-switched example, writes English words in Latin letters. Its
                    # text is never used as such (it may parrot the example): it tells whether the clip has English
                    # in it, and matching words are grafted into the add-on's text later.
                    text = " ".join(self.decoder.decode(encoded, lang, hint=hint, retry=False)[0])
                    if LATIN.search(text.lower()) and not echoes(text, hint):
                        mixed[i] = text
                advance(1)
            else:
                lines[i] = self.decoder.decode(encoded, lang)[0]
                advance(steps)

        for i, (a, b) in enumerate(clips):
            if should_cancel():
                raise Cancelled
            encoded = self.decoder.encode(audio[a:b])
            scores = self.decoder.languages(encoded)
            top = max(scores, key=scores.get)
            second = max((x for x in scores if x != top), key=scores.get, default=top)
            # Certain enough, or a toss-up between two of the usual languages: take the detector's word.
            if scores[top] >= (0.5 if top in preferred else SURE) or (top in preferred and second in preferred):
                heard[top] = heard.get(top, 0) + b - a
                first_pass(i, top, encoded)
            else:
                unsure.append((i, scores))
        # A weak guess of an unexpected language: use the languages the rest of the recording is spoken in.
        main = [lang for lang, n in heard.items() if n >= 0.1 * sum(heard.values())] or preferred
        for i, scores in unsure:
            if should_cancel():
                raise Cancelled
            a, b = clips[i]
            first_pass(i, max(main, key=lambda lang: scores.get(lang, 0.0)), self.decoder.encode(audio[a:b]))

        for lang, items in later.items():
            try:
                self._open(lang)
            except Exception as e:
                if is_oom(e):
                    raise
                # the original model can still transcribe this language
                log.error("add-on model for %s unavailable (%s), using the original model", lang, type(e).__name__)
                self._open("base")
            english = bool(cfg.get("arabic_with_english_token", True)) and self.loaded != "base"
            for i in items:
                if should_cancel():
                    raise Cancelled
                a, b = clips[i]
                encoded = self.decoder.encode(audio[a:b])
                if i not in mixed:
                    text = self.decoder.decode(encoded, lang)[0]  # no sign of English: the add-on's plain decoding is its best
                else:
                    text = self.decoder.decode(encoded, lang, english_token=english)[0]
                    if cfg.get("guarded_hint") and text:
                        # The add-on's own hinted decoding, used only when it agrees with the plain one.
                        hinted = self.decoder.decode(encoded, lang, hint=hint, english_token=english, retry=False)[0]
                        if only_script_differs(" ".join(text), " ".join(hinted), hint):
                            text = hinted
                    if text:
                        text = [x.strip() for x in graft(" ⏎ ".join(text), mixed[i], hint).split("⏎")]
                lines[i] = text
                advance(1)
            self._repair(audio, clips, lang, items, lines, {i: english and i in mixed for i in items}, should_cancel)
            if lang in hes_models and self.loaded == lang:  # the trained add-on ran, not the original model instead
                self._hesitations(audio, clips, lang, items, lines, should_cancel, advance)
            elif hes_models:
                advance(len(items))

        out, terms = [], self.project.apply if self.project else str
        for (a, b), lang, texts in zip(clips, language, lines):
            texts = [familiar(terms(use_english_script(text, self.glossary))) if lang == "ar" else text
                     for text in map(unloop, texts or []) if text and not is_credit(text)]
            if texts:
                out.append((a / RATE, b / RATE, texts))
        return out

    def segments(self, audio, progress=lambda t: None, should_cancel=lambda: False, cuts=()):
        """-> [(start, end, [lines])] in seconds, one entry per stretch of speech. `cuts`: moments (seconds) where
        the speaker changes, so that no stretch holds two speakers."""
        self._terms()
        try:
            try:
                return self._run(audio, progress, should_cancel, cuts)
            except RuntimeError as e:
                if not is_oom(e) or self.precision == self.cfg["fallback_compute_type"]:
                    raise
            self.unload()
            self.precision = self.cfg["fallback_compute_type"]
            self.load()
            return self._run(audio, progress, should_cancel, cuts)
        finally:
            self._home()

    def transcribe(self, audio, progress=lambda t: None, should_cancel=lambda: False):
        """-> the lines of the recording, without times."""
        return [line for _, _, lines in self.segments(audio, progress, should_cancel) for line in lines]
