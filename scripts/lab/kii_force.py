"""Does the speech model itself prefer another word at one place of an interview? Feasibility probe for repairing words.

  python scripts/lab/kii_force.py k1 WORD ALTERNATIVE [ALTERNATIVE ...]

Finds the first paragraph of the transcript that holds WORD, decodes that stretch again with the Arabic add-on and
prints, for the clip holding WORD, the log-probability the model gives its own text and the same text with each
alternative in WORD's place (forced decoding, CTranslate2 `align`). Stop the app first."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.transcription import RATE, Engine, decode  # noqa: E402

full_speed()
sys.stdout.reconfigure(encoding="utf-8")
name, word, others = sys.argv[1], sys.argv[2], sys.argv[3:]
table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
src = ROOT / table[name]
head = None
for line in (ROOT / "transcripts" / (src.stem + ".txt")).read_text(encoding="utf-8-sig").splitlines():
    m = re.match(r"^Speaker \d+ \[(\d+):(\d+):(\d+)\]", line)
    if m:
        head = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
    elif word in line.split() or any(t.strip("،.؟!") == word for t in line.split()):
        break
else:
    sys.exit("word not found")
audio = decode(src, 4 * 3600)[max(0, head - 3) * RATE:(head + 60) * RATE]
e = Engine()
e._open("ar")
d = e.decoder
tok, _ = d.tokenizer("ar")
start = [tok.sot, tok.language, tok.task]


def force(encoded, frames, text):
    tokens = tok.encode(" " + text.strip())
    r = d.m.model.align(encoded, start, [tokens], [frames])[0]
    return float(np.sum(np.log(np.maximum(np.array(r.text_token_probs), 1e-12)))), len(tokens), len(r.text_token_probs)


for a, b in e._clips(audio, lambda: False):
    encoded = d.encode(audio[a:b])
    lines, logprob = d.decode(encoded, "ar")
    text = " ".join(lines)
    if word not in [t.strip("،.؟!") for t in text.split()]:
        continue
    frames = min((b - a) // 160, 3000)
    own, n, m = force(encoded, frames, text)
    print(f"clip {(b - a) / RATE:.1f}s, {len(text.split())} words; decoder's own average log-probability {logprob:.3f}; "
          f"forced: {own:.2f} over {n} tokens ({m} probabilities) = {own / n:.3f} per token")
    print("  text:", text)
    for other in others:
        swapped = " ".join(other + t[len(t.rstrip('،.؟!')):] if t.strip("،.؟!") == word else t for t in text.split())
        got, n2, _ = force(encoded, frames, swapped)
        print(f"  {word} -> {other}: {got:.2f}  (difference {got - own:+.2f})")
    break
else:
    print("no clip holds the word in this run")
