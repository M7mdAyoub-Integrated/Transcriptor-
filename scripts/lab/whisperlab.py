"""Experimental Whisper decoding on top of faster-whisper/CTranslate2 internals (lab only).

A strategy is a dict:
  segment      "whole" (utterance = one clip) | "vad" (production-style speech clips; needs "vad" options)
  lang         "auto2" (detected; weak third-language guesses fall back to ar/en) | "ar" | "en" | "auto"
  hint_ar/en   text placed in the previous-text slot for clips of that language
  dual         for Arabic clips use two language tokens <|ar|><|en|> (or "en-ar")
  timestamps   decode with timestamp tokens (default True)
  beam, patience, rep, no_repeat, temps
  prev         carry the previous clip's text of the same utterance as extra context
"""
import sys
import zlib
from pathlib import Path

import ctranslate2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.transcription import RATE, add_cuda_dlls, speech_clips  # noqa: E402

TEMPS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


class Lab:
    def __init__(self, model_path, compute="float16"):
        add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.m = WhisperModel(str(model_path), device="cuda", compute_type=compute, num_workers=1, local_files_only=True)
        self._tok, self._sup, self.cache = {}, {}, {}

    def tok(self, lang="ar"):
        from faster_whisper.tokenizer import Tokenizer
        if lang not in self._tok:
            self._tok[lang] = Tokenizer(self.m.hf_tokenizer, self.m.model.is_multilingual, task="transcribe", language=lang)
        return self._tok[lang]

    def encode(self, clip, key=None):
        """-> (encoder output on CPU, number of content frames). Cached by key so strategies share encodings."""
        if key is not None and key in self.cache:
            arr, frames, langs = self.cache[key]
            return ctranslate2.StorageView.from_array(arr), frames, langs
        from faster_whisper.audio import pad_or_trim
        f = self.m.feature_extractor(clip)
        frames = min(f.shape[-1] - 1, self.m.feature_extractor.nb_max_frames)
        feats = ctranslate2.StorageView.from_array(np.ascontiguousarray(pad_or_trim(f[:, :frames])[None]))
        enc = self.m.model.encode(feats, to_cpu=True)
        langs = {t[2:-2]: p for t, p in self.m.model.detect_language(enc)[0]} if self.m.model.is_multilingual else {"en": 1.0}
        if key is not None:
            self.cache[key] = (np.array(enc), frames, langs)
        return enc, frames, langs

    def prompt(self, tok, langs, hint=None, prev=None, timestamps=True):
        ctx = []
        if hint:
            ctx += tok.encode(" " + hint.strip())
        if prev:
            ctx += prev
        p = [tok.sot_prev] + ctx[-(self.m.max_length // 2 - 1):] if ctx else []
        p.append(tok.sot)
        p += [tok.tokenizer.token_to_id(f"<|{x}|>") for x in langs]
        p.append(tok.transcribe)
        if not timestamps:
            p.append(tok.no_timestamps)
        return p

    def generate(self, enc, prompt, tok, beam=5, patience=1.0, nbest=1, temps=TEMPS, rep=1.0, no_repeat=0):
        from faster_whisper.transcribe import get_suppressed_tokens
        sup = self._sup.get(id(tok)) or self._sup.setdefault(id(tok), get_suppressed_tokens(tok, [-1]))
        every, calm = [], []
        for t in temps:
            kw = ({"beam_size": beam, "patience": patience, "num_hypotheses": nbest} if t == 0 else
                  {"beam_size": 1, "num_hypotheses": 5, "sampling_topk": 0, "sampling_temperature": t})
            r = self.m.model.generate(enc, [prompt], repetition_penalty=rep, no_repeat_ngram_size=no_repeat,
                                      max_length=self.m.max_length, return_scores=True, return_no_speech_prob=True,
                                      suppress_blank=True, suppress_tokens=sup, max_initial_timestamp_index=50, **kw)[0]
            tokens = r.sequences_ids[0]
            text = tok.decode(tokens).strip()
            res = {"tokens": tokens, "text": text, "avg_logprob": r.scores[0] * len(tokens) / (len(tokens) + 1),
                   "no_speech": r.no_speech_prob, "temperature": t,
                   "cr": len(text.encode()) / len(zlib.compress(text.encode())) if text else 0.0,
                   "alts": [(ids, s) for ids, s in zip(r.sequences_ids, r.scores)] if t == 0 else []}
            every.append(res)
            retry = res["cr"] > 2.4
            if not retry:
                calm.append(res)
            if res["avg_logprob"] < -1.0:
                retry = not res["no_speech"] > 0.6
            if not retry:
                return res
        return max(calm or every, key=lambda x: x["avg_logprob"])

    def forced_logprob(self, enc, frames, start, candidates):
        """Teacher-forced total log-probability of each candidate token list after the same start sequence."""
        out = []
        for ids in candidates:  # one at a time: keeps batch semantics trivial
            r = self.m.model.align(enc, start, [ids], [frames])[0]
            out.append(float(np.sum(np.log(np.maximum(np.asarray(r.text_token_probs), 1e-12)))))
        return out


def pick_language(langs, mode):
    if mode in ("ar", "en"):
        return mode
    top = max(langs, key=langs.get)
    if mode == "auto" or top in ("ar", "en") or langs[top] >= 0.8:
        return top
    return max(("ar", "en"), key=lambda x: langs.get(x, 0.0))


def decode_clip(lab, clip, S, key=None, prev=None):
    enc, frames, langs = lab.encode(clip, key)
    lang = pick_language(langs, S.get("lang", "auto2"))
    tok = lab.tok(lang)
    dual = S.get("dual") if lang == "ar" else None
    seq = {"ar-en": ["ar", "en"], "en-ar": ["en", "ar"]}.get(dual, [lang])
    prompt = lab.prompt(tok, seq, S.get(f"hint_{lang}"), prev if S.get("prev") else None, S.get("timestamps", True))
    res = lab.generate(enc, prompt, tok, beam=S.get("beam", 5), patience=S.get("patience", 1.0), nbest=S.get("nbest", 1),
                       temps=S.get("temps", TEMPS), rep=S.get("rep", 1.0), no_repeat=S.get("no_repeat", 0))
    res.update(lang=lang, p_ar=round(langs.get("ar", 0.0), 3), p_en=round(langs.get("en", 0.0), 3), enc=enc, frames=frames,
               prompt=prompt, tok=tok)
    return res


def transcribe(lab, audio, S, key):
    """Utterance -> (text, per-clip info)."""
    if S.get("segment", "whole") == "whole":
        clips = [(0.0, len(audio) / RATE)]
    else:
        clips = speech_clips(audio, **S["vad"])
    texts, info, prev = [], [], None
    for n, (a, b) in enumerate(clips):
        r = decode_clip(lab, audio[int(a * RATE):int(b * RATE)], S, (key, S.get("segment", "whole"), str(S.get("vad")), n), prev)
        post = S.get("post")
        text = post(lab, r, S) if post else r["text"]
        if text:
            texts.append(text)
        prev = [t for t in r["tokens"] if t < r["tok"].eot][-100:] or None
        info.append({k: r[k] for k in ("lang", "p_ar", "p_en", "avg_logprob", "no_speech", "temperature", "cr")} | {"text": r["text"]})
    return " ".join(texts), info
