"""Helpers shared by scripts/train (LoRA fine-tuning of the Arabic add-on). Lab only: the app never imports this.

Used from three environments, so torch / transformers are only imported inside the functions that need them:
  .venv (the app's)          prepare.py, evaluate.py ct2|score   numpy + av + faster-whisper, no torch
  runtime/lab/train-env      train.py, evaluate.py hf             torch (CUDA) + transformers + peft
  runtime/lab/tools          export.py                            CPU torch + transformers + ctranslate2
"""
import importlib.util
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Everything these scripts read is already on disk: never let a library reach out to the Hugging Face Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "runtime" / "lab"
WINDOWS = LAB / "ytcorpus" / "windows"  # written by the caption-window tool (not by these scripts)
YOUTUBE = ROOT / "youtube"
CACHE = LAB / "train_cache"
RUNS = LAB / "train_runs"
EVALS = LAB / "train_eval"
TUNED = LAB / "w3-iraqi-tuned"
# Hugging Face weights of oddadmix/whisper-large-v3-arabic-dialectal-v2 at revision 540fc225 (fp32, fetched for
# scripts/build_model.ps1). models/w3-iraqi is this checkpoint converted to CTranslate2 float16.
HF_BASE = ROOT / "models" / "src" / "oddadmix--whisper-large-v3-arabic-dialectal-v2"
# tokenizer.json, preprocessor_config.json and generation_config.json of openai/whisper-large-v3: the processing files
# models/w3-iraqi was built with (scripts/lab/soup.py), same vocabulary and architecture as the fine-tune.
PROCESSING = ROOT / "models" / "src" / "openai--whisper-large-v3"
APP_ADDON = ROOT / "models" / "w3-iraqi"
ALWAYS_TEST = ("qMIrVVnKYUE", "JWY4QQQdxgo")  # never trained on
RATE = 16000
FRAMES = 3000  # Whisper's encoder always sees 30 s = 3000 mel frames
MAX_TARGET = 448  # decoder positions

# The repo's scoring helpers (normalize, lev, align, gpu_lock) from scripts/lab/common.py. Loaded by file path so the
# lab folder's many module names (run, score, compare...) are not put on sys.path.
_spec = importlib.util.spec_from_file_location("lab_common", ROOT / "scripts" / "lab" / "common.py")
lab_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab_common)
normalize, lev, align, gpu_lock = lab_common.normalize, lab_common.lev, lab_common.align, lab_common.gpu_lock


def setup_console():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def full_speed(*_):
    """Opt this process out of Windows power throttling. Same as backend/app/config.py: a process without a window is
    otherwise kept on the efficiency cores (measured 4.5x slower here), and each process has to opt out for itself, so
    DataLoader workers call this too."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = Throttling(1, 1, 0)  # version 1; control "execution speed"; 0 = never throttle
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))


def gpu_free_gb():
    """(free, total) GiB of the GPU as the driver sees it, the app and the desktop included; None without nvidia-smi."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        free, total = (float(x) / 1024 for x in line.split(","))
        return free, total
    except Exception:
        return None


def need_gpu(gb, force=False):
    got = gpu_free_gb()
    if got is None:
        print("could not read free GPU memory (nvidia-smi); going on", flush=True)
        return
    free, total = got
    print(f"GPU memory: {free:.1f} GB free of {total:.1f} GB", flush=True)
    if free < gb and not force:
        sys.exit(f"Only {free:.1f} GB of GPU memory is free and this step needs about {gb:.1f} GB. Stop the app first "
                 "(Stop.bat; look at runtime\\app.log before, it may be transcribing) and close programs that use the "
                 "GPU (video wallpaper, streaming), or pass --force. On Windows a GPU that runs out of memory does not "
                 "fail: it spills into shared system memory and everything runs about 10x slower.")


# ---- manifests -----------------------------------------------------------------------------------------------------
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def key(row):
    return f"{row['id']}@{row['start']:.2f}-{row['end']:.2f}"


def spread(rows, limit):
    """`limit` rows spread evenly over the manifest (deterministic), all of them when limit is 0 or larger."""
    if not limit or limit >= len(rows):
        return list(rows)
    ordered = sorted(rows, key=lambda r: (r["id"], r["start"]))
    return [ordered[int(i * len(ordered) / limit)] for i in range(limit)]


# ---- scoring (scripts/lab/score.py conventions) --------------------------------------------------------------------
# Hesitation sounds as the app writes them (آآ, ااا, امم, Uh...), matched on normalize()d words. Single "ام"/"اه" are
# real words and are not counted.
HESITATION = re.compile(r"ا{2,}|ا*م{2,}|ا+ه{2,}|h*m{2,}|u+[hm]+|e+[hr]+m*|a+h+")
METRICS = {  # name: (errors, denominator)
    "wer": ("err", "words"), "werf": ("errf", "words"), "sdf": ("sdf", "words"),
    "cer": ("cerr", "chars"), "cerf": ("cerrf", "charsf"),
}


def utt_stats(ref, hyp):
    """WER on normalize()d words, WERf with spelling conventions folded, SDf = swapped + missing words only (folded;
    typed captions leave out fillers and repeats, so a word the model adds is often not an error), CER/CERf on the
    letters without spaces, and the number of hesitation sounds in the output."""
    rn, hn, rf, hf = normalize(ref), normalize(hyp), normalize(ref, True), normalize(hyp, True)
    rw, hw, rfw, hfw = rn.split(), hn.split(), rf.split(), hf.split()
    return {
        "n": 1, "words": len(rw), "err": lev(rw, hw), "errf": lev(rfw, hfw),
        "sdf": sum(op in "SD" for op, _, _ in align(rfw, hfw)),
        "chars": len(rn.replace(" ", "")), "cerr": lev(rn.replace(" ", ""), hn.replace(" ", "")),
        "charsf": len(rf.replace(" ", "")), "cerrf": lev(rf.replace(" ", ""), hf.replace(" ", "")),
        "hyp_words": len(hw), "hes": sum(bool(HESITATION.fullmatch(w)) for w in hw),
    }


def rates(total):
    out = {m: (100 * total[e] / total[d] if total.get(d) else None) for m, (e, d) in METRICS.items()}
    out["hes_k"] = 1000 * total["hes"] / total["hyp_words"] if total.get("hyp_words") else None
    out["rtf"] = total["time"] / total["dur"] if total.get("dur") and total.get("time") else None
    out["n"], out["words"] = total.get("n", 0), total.get("words", 0)
    return out


def score(rows, hyps):
    """rows: manifest rows (reference text); hyps: {key: {"text", "time"}} -> (groups, per_utt, missing).
    groups: {"ALL" | video id: rates}; per_utt: {key: stats}."""
    sums, per_utt, missing = {}, {}, 0
    for r in rows:
        h = hyps.get(key(r))
        if h is None:
            missing += 1
            continue
        s = utt_stats(r["text"], h["text"])
        s["dur"], s["time"] = r["end"] - r["start"], h.get("time", 0.0)
        per_utt[key(r)] = s
        for g in ("ALL", r["id"]):
            t = sums.setdefault(g, {})
            for k, v in s.items():
                t[k] = t.get(k, 0) + v
    return {g: rates(t) for g, t in sums.items()}, per_utt, missing


def bootstrap(a, b, metric="sdf", n=2000, seed=7):
    """Paired bootstrap over windows: metric(b) - metric(a) in points -> (median, 2.5%, 97.5%, P(b better))."""
    err, den = METRICS[metric]
    keys = sorted(set(a) & set(b))
    if len(keys) < 10:
        return None
    rnd, deltas = random.Random(seed), []
    for _ in range(n):
        pick = [keys[rnd.randrange(len(keys))] for _ in keys]
        d = sum(a[k][den] for k in pick) or 1
        deltas.append(100 * (sum(b[k][err] for k in pick) - sum(a[k][err] for k in pick)) / d)
    deltas.sort()
    return deltas[n // 2], deltas[int(n * .025)], deltas[int(n * .975)], sum(x < 0 for x in deltas) / n


HEADER = f"{'label':26s} {'scope':12s} {'n':>5s} {'words':>6s} {'WER':>6s} {'WERf':>6s} {'SDf':>6s} {'CER':>6s} {'CERf':>6s} {'hes/k':>6s} {'RTF':>6s}"


def fmt(label, scope, r):
    f = lambda v, p=1: f"{v:6.{p}f}" if v is not None else "     -"  # noqa: E731
    return (f"{label[:26]:26s} {scope[:12]:12s} {r['n']:5d} {r['words']:6d} {f(r['wer'])} {f(r['werf'])} {f(r['sdf'])} "
            f"{f(r['cer'])} {f(r['cerf'])} {f(r['hes_k'])} {f(r['rtf'], 3)}")


# ---- Whisper input and output (training environment) ---------------------------------------------------------------
class Tok:
    """Whisper's tokenizer read straight from tokenizer.json with the `tokenizers` library, the way faster-whisper (and
    so the app) uses it. Text is encoded with a leading space, as Whisper writes it and as the app encodes hints."""

    def __init__(self, processing=PROCESSING):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(Path(processing) / "tokenizer.json"))
        tid = self.t.token_to_id
        self.eot, self.sot, self.ar = tid("<|endoftext|>"), tid("<|startoftranscript|>"), tid("<|ar|>")
        self.transcribe, self.notimestamps = tid("<|transcribe|>"), tid("<|notimestamps|>")
        self.ts0 = self.notimestamps + 1  # <|0.00|>; one step = 0.02 s, <|30.00|> = ts0 + 1500
        assert None not in (self.eot, self.sot, self.ar, self.transcribe, self.notimestamps), "not a Whisper tokenizer"

    def encode(self, text, lead=True):
        """lead=False starts the text without a space: the Arabic add-on writes its first word that way after
        <|0.00|> (it puts 0.92 on 'و', not ' و'); later words always start with a space."""
        return self.t.encode((" " if lead else "") + text.strip(), add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode([i for i in ids if i < self.eot]).strip()

    @property
    def space(self):
        """Ids of the pieces that start with a space (the start of a word)."""
        if not hasattr(self, "_space"):
            self._space = {i for i in range(self.eot) if self.t.id_to_token(i).startswith("Ġ")}
        return self._space

    def starts(self, body):
        """Body index of each word's first piece (0 for the first word, with or without its space), then len(body):
        the gaps before each word of the text and the gap at its end."""
        return sorted({0} | {k for k, t in enumerate(body) if t in self.space}) + [len(body)]

    def target(self, text, dur, timestamps, lead=True):
        """-> (decoder input ids, labels). The prompt tokens the app always supplies (<|ar|> <|transcribe|> and
        <|notimestamps|>) carry no loss. With timestamps the clip is one segment <|0.00|> text <|dur|>, the form the
        app's timestamp decoding produces. Body piece k is predicted at label index 3 + k in both forms."""
        body = self.encode(text, lead)
        if timestamps:
            end = self.ts0 + min(1500, int(round(min(dur, 30.0) / 0.02)))
            seq, free = [self.sot, self.ar, self.transcribe, self.ts0] + body + [end, self.eot], 2
        else:
            seq, free = [self.sot, self.ar, self.transcribe, self.notimestamps] + body + [self.eot], 3
        labels = seq[1:]
        return seq[:-1], [-100] * free + labels[free:]


class Features:
    """Log-mel input built the way the app builds it (faster-whisper, backend/app/transcription.py Decoder.encode): the
    mel of the clip itself plus 160 zero samples, the last frame dropped, then zero-padded in the log-mel domain to
    3000 frames. Hugging Face's default pads the audio with silence to 30 s first, which shows the encoder different
    values after the speech; training on the app's form keeps the adapter matched to how the add-on is used."""

    def __init__(self, processing=PROCESSING):
        from transformers import WhisperFeatureExtractor
        self.fe = WhisperFeatureExtractor.from_pretrained(str(processing))

    def __call__(self, audio):
        audio = np.concatenate([np.asarray(audio, np.float32), np.zeros(160, np.float32)])
        f = self.fe(audio, sampling_rate=RATE, padding="longest", return_tensors="np").input_features[0]
        f = f[:, :min(f.shape[-1] - 1, FRAMES)]
        out = np.zeros((f.shape[0], FRAMES), np.float32)
        out[:, :f.shape[1]] = f
        return out


class _LengthNotice(logging.Filter):
    """Drops transformers' per-call notice that max_new_tokens overrides the model's max_length (448): harmless."""

    def filter(self, rec):
        return "seem to have been set" not in rec.getMessage()


def hf_transcribe(model, rows, feats, tok, batch=4, beams=1, timestamps=True, max_new=440, progress=0):
    """Decode manifest rows with a Hugging Face Whisper model (LoRA layers included if injected).
    -> {key: {"text", "time"}}; time = seconds per window."""
    import torch
    gen = model.generation_config
    if isinstance(gen.eos_token_id, (list, tuple)):  # the fine-tune stores [50257]; transformers 5.24's timestamp
        gen.eos_token_id = int(gen.eos_token_id[0])  # rule slices scores with it and needs a plain id
    lg = logging.getLogger("transformers.generation.utils")
    if not any(isinstance(f, _LengthNotice) for f in lg.filters):
        lg.addFilter(_LengthNotice())
    p = next(model.parameters())
    cuda = p.device.type == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    out, t0 = {}, time.perf_counter()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.from_numpy(np.stack([feats(np.load(r["audio"])) for r in chunk])).to(p.device, dtype)
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast(p.device.type, dtype=torch.float16, enabled=cuda):
            seqs = model.generate(input_features=x, language="ar", task="transcribe", return_timestamps=timestamps,
                                  num_beams=beams, do_sample=False, max_new_tokens=max_new, use_cache=True)
        if not torch.is_tensor(seqs):
            seqs = seqs["sequences"]
        dt = (time.perf_counter() - t) / len(chunk)
        for r, s in zip(chunk, seqs.tolist()):
            out[key(r)] = {"text": tok.decode(s), "time": round(dt, 3)}
        if progress and (i // batch) % progress == progress - 1:
            print(f"  decoded {min(i + batch, len(rows))}/{len(rows)} in {time.perf_counter() - t0:.0f}s", flush=True)
    return out
