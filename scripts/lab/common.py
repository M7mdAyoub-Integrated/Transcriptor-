"""Shared helpers for the accuracy lab. Evaluation only: the app never imports this package."""
import json
import re
import sys
import time
import unicodedata
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SETS = ROOT / "benchmarks" / "sets"
LAB = ROOT / "runtime" / "lab"
RATE = 16000


@contextmanager
def gpu_lock():
    """One GPU job at a time across processes: the card has 8 GB and two models do not fit."""
    import msvcrt
    LAB.mkdir(parents=True, exist_ok=True)
    f = open(LAB / "gpu.lock", "a+b")
    told = False
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if not told:
                print("waiting for the GPU lock...", file=sys.stderr, flush=True)
                told = True
            time.sleep(2)
    try:
        yield
    finally:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.asarray(audio) * 32767).clip(-32768, 32767).astype(np.int16).tobytes())


def load_manifests(names):
    """names: comma separated set names (files in benchmarks/sets) -> list of utterance dicts with absolute audio."""
    items = []
    for name in names.split(","):
        for it in json.loads((SETS / f"{name}.json").read_text(encoding="utf-8")):
            it["path"] = str(SETS / it["audio"])
            items.append(it)
    return items


# ---- text normalisation -------------------------------------------------------------------------------------------
DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
NOISE_TAG = re.compile(r"\[[A-Za-z][A-Za-z _-]*\]")
BASE = str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "ااااي01234567890123456789")
# Spelling-convention folding: Iraqi g/ch/p/v letters and their everyday substitutes, ta marbuta, hamza seats.
FOLD = str.maketrans({"گ": "ك", "ق": "ك", "ڨ": "ك", "چ": "ج", "پ": "ب", "ڤ": "ف", "ة": "ه", "ؤ": "و", "ئ": "ي", "ء": None,
                      "ک": "ك", "ی": "ي"})


def clean_reference(text, dataset):
    """Dataset annotation conventions -> plain text."""
    if dataset == "lahgtna":
        text = NOISE_TAG.sub(" ", text)  # [exhale], [sigh]: noise annotations, not speech
    return text.replace("[", " ").replace("]", " ")  # mixat: brackets only mark English spans


def normalize(text, fold=False):
    """NFKC, lowercase, no Arabic diacritics/tatweel, no punctuation, alef/ya forms unified, Western digits.
    fold=True additionally merges spelling conventions (see FOLD) for a convention-tolerant score."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = DIACRITICS.sub("", t).translate(BASE)
    t = re.sub(r"(?<=\d)[,٬](?=\d)", "", t).replace("'", "").replace("’", "")
    if fold:
        t = t.translate(FOLD)
    return " ".join("".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in t).split())


LATIN = re.compile(r"[a-z]")


def is_latin(word):
    return bool(LATIN.search(word))


def lev(a, b):
    """Levenshtein distance (Myers bit-vector); a, b are sequences of hashables."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    peq = {}
    for i, c in enumerate(a):
        peq[c] = peq.get(c, 0) | (1 << i)
    m = len(a)
    mask, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & top:
            score += 1
        if mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv
    return score


def align(ref, hyp):
    """Word alignment -> list of (op, ref_word|None, hyp_word|None), op in = S D I."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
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
