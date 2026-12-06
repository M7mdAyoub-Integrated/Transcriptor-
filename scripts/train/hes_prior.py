"""Keep the hesitation sounds: score, with the untouched add-on, how likely one is at every word gap of the training text.

Typed captions have no hesitation sounds (آآ, ااا, امم...), so plain fine-tuning teaches the add-on to skip them: run r1
went from 1.4 to 0.0 per 1000 words on the test windows, and run r2, with the 19 sounds the add-on itself writes in the
training windows put back (hesitations.py), was at 0.0 after half an epoch too. Half of those 19 come first in their
window, straight after the pause, where the add-on writes its first word without a space ('أ' 0.83 before أممم); r1 and
r2 trained every window to start with a space, so they relearnt the start of every window and lost the hesitations
there. Train with --no-lead-space (train.py) and score with the same setting (the default here).

This script reads each training window with the untouched add-on (Hugging Face weights, fed the caption) and works
out, at every gap between two caption words, at the start and at the end, the chance that it would write a hesitation
sound there: the chance of the whole piece sequence of each spelling (ااا, امم, آآ, إمم, أمم: the first piece from the
caption pass, the rest from a second pass with the first pieces appended), because real words start with the same
pieces (7% of the caption words: احنا, اذا, أكثر, آني...). Gaps where the chance is at least --insert get the sound
written into the text, in the most likely spelling; the others with at least --floor are kept in the row as
"hes_soft": [[word index, first piece id, chance], ...]. train.py trains those gaps towards the add-on's own chance of a
hesitation instead of towards none, and every other position exactly as before.

  runtime\\lab\\train-env\\Scripts\\python.exe scripts\\train\\hes_prior.py [--train ...] [--out ...] [--limit N]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (CACHE, HESITATION, HF_BASE, PROCESSING, Features, Tok, full_speed, gpu_lock, need_gpu,  # noqa: E402
                    normalize, read_jsonl, setup_console, write_jsonl)

SPELL = ["ااا", "امم", "آآ", "إمم", "أمم"]


def paths(tok, lead):
    """-> [(spelling, piece ids)]: the pieces that make each spelling unmistakably a hesitation, as the add-on writes
    it at the start of the text (lead False: no space) or after a word (lead True)."""
    enc = lambda s: tok.t.encode(s, add_special_tokens=False).ids  # noqa: E731
    sp = " " if lead else ""
    out = [("ااا", enc(sp + "ااا")[:2]), ("امم", enc(sp + "امم")), ("آآ", enc(sp + "آآ")[:3]),
           ("إمم", enc(sp + "إمم")), ("أمم", enc(sp + "أمم"))]
    assert all(2 <= len(p) <= 3 for _, p in out), out
    return out


def is_hes(w):
    return bool(HESITATION.fullmatch(normalize(w).strip() or "-"))


def main():
    setup_console()
    full_speed()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, default=CACHE / "train_hes.jsonl")
    p.add_argument("--out", type=Path, default=CACHE / "train_prior.jsonl")
    p.add_argument("--base", type=Path, default=HF_BASE)
    p.add_argument("--processing", type=Path, default=PROCESSING)
    p.add_argument("--lead-space", dest="lead", action="store_true", help="texts start with a space (r1, r2)")
    p.add_argument("--insert", type=float, default=0.5, help="write the sound into the text at this chance or more")
    p.add_argument("--floor", type=float, default=0.02, help="smallest chance kept as a soft target")
    p.add_argument("--first", type=float, default=0.01, help="smallest first-piece chance worth a second pass")
    p.add_argument("--limit", type=int, default=0, help="only the first N windows (a test)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    from transformers import WhisperForConditionalGeneration

    tok, feats = Tok(a.processing), Features(a.processing)
    start_paths, mid_paths = paths(tok, a.lead), paths(tok, True)
    rows = read_jsonl(a.train)
    if a.limit:
        rows = rows[:a.limit]
    out = []
    st = {"windows": len(rows), "words": 0, "gaps": 0, "second": 0, "expected": 0.0, "expected_start": 0.0,
          "inserted": 0, "inserted_start": 0, "soft": 0, "skipped": 0, "spellings": {}}
    with gpu_lock():
        need_gpu(4.0, a.force)
        t0 = time.perf_counter()
        model = WhisperForConditionalGeneration.from_pretrained(str(a.base), dtype=torch.float16).cuda().eval()
        dec_model, head = model.model.decoder, model.proj_out
        print(f"{a.base.name} loaded in {time.perf_counter() - t0:.0f}s", flush=True)
        t0 = time.perf_counter()
        for n, r in enumerate(rows, 1):
            words = r["text"].split()
            body = tok.encode(r["text"], a.lead)
            starts = tok.starts(body)
            st["words"] += len(words)
            if len(starts) != len(words) + 1:  # a word without its own first piece: leave the window as it is
                st["skipped"] += 1
                out.append(r)
                continue
            dec, _ = tok.target(r["text"], r["dur"], True, a.lead)  # timestamp form, the form the app decodes in
            x = torch.from_numpy(feats(np.load(r["audio"])))[None].cuda().half()
            gap_p = {}  # gap index -> [(chance, spelling, first piece)]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                enc = model.get_encoder()(x).last_hidden_state
                hid = dec_model(input_ids=torch.tensor([dec], device="cuda"), encoder_hidden_states=enc,
                                use_cache=False).last_hidden_state[0]
                pos = torch.tensor([3 + k for k in starts], device="cuda")
                first = head(hid[pos]).float().softmax(-1)  # the next piece at each gap
                cand = []  # (gap, body index, spelling, pieces, chance of the first piece)
                for g, k in enumerate(starts):
                    for name, ps in (start_paths if g == 0 else mid_paths):
                        p1 = float(first[g, ps[0]])
                        if p1 >= a.first:
                            cand.append((g, k, name, ps, p1))
                st["gaps"] += len(starts)
                st["second"] += len(cand)
                for c0 in range(0, len(cand), 24):
                    chunk = cand[c0:c0 + 24]
                    seqs = [dec[:4 + k] + ps[:-1] for _, k, _, ps, _ in chunk]
                    ids = torch.full((len(seqs), max(map(len, seqs))), tok.eot, dtype=torch.long, device="cuda")
                    for j, s in enumerate(seqs):
                        ids[j, :len(s)] = torch.tensor(s, device="cuda")
                    h2 = dec_model(input_ids=ids, encoder_hidden_states=enc.expand(len(seqs), -1, -1),
                                   use_cache=False).last_hidden_state
                    for j, (g, k, name, ps, p1) in enumerate(chunk):
                        q = head(h2[j, 4 + k:3 + k + len(ps)]).float().softmax(-1)  # predicts ps[1:]
                        pv = p1
                        for i, t in enumerate(ps[1:]):
                            pv *= float(q[i, t])
                        gap_p.setdefault(g, []).append((pv, name, ps[0]))
            new, soft, shift = [], [], 0
            for g in range(len(words) + 1):
                ops = gap_p.get(g, [])
                pg = sum(o[0] for o in ops)
                st["expected"] += pg
                st["expected_start"] += pg if g == 0 else 0
                near_hes = (g < len(words) and is_hes(words[g])) or (g > 0 and is_hes(words[g - 1]))
                if ops and pg >= a.insert and not near_hes:
                    best = max(ops)
                    new.append(best[1])
                    st["spellings"][best[1]] = st["spellings"].get(best[1], 0) + 1
                    st["inserted"] += 1
                    st["inserted_start"] += g == 0
                    shift += 1
                elif ops and pg >= a.floor and not near_hes:
                    soft.append([g + shift, max(ops)[2], round(min(pg, 0.95), 4)])
                if g < len(words):
                    new.append(words[g])
            st["soft"] += len(soft)
            row = {**r, "text": " ".join(new)}
            row.pop("hes_soft", None)
            if soft:
                row["hes_soft"] = soft
            out.append(row)
            if n % 200 == 0 or n == len(rows):
                spent = time.perf_counter() - t0
                print(f"  {n}/{len(rows)} {spent:.0f}s (~{spent / n * (len(rows) - n) / 60:.0f} min left)", flush=True)
    write_jsonl(a.out, out)
    w = max(st["words"], 1)
    print(f"{st['windows']} windows, {st['words']} caption words, {st['gaps']} gaps ({st['second']} second passes, "
          f"{st['skipped']} windows skipped)\nthe untouched add-on expects {st['expected']:.1f} hesitation sounds "
          f"({1000 * st['expected'] / w:.2f} per 1000 words; {st['expected_start']:.1f} at the start of a window); "
          f"written into the text: {st['inserted']} ({st['inserted_start']} at the start; "
          f"{1000 * st['inserted'] / w:.2f} per 1000) {st['spellings']}; kept as soft targets: {st['soft']} gaps"
          f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
