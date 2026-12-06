"""A check of speaker labels on real stereo recordings that needs no transcript: where each voice sits.

  python scripts/lab/kii_position.py [--count 2] [k1 k2 ...]      (recordings: runtime/lab/kii/map.json)

A stereo recorder between two people hears each of them louder on one channel. That left-right balance is not used by
the speaker step (it listens to the two channels mixed), so it is independent evidence: if the labels are right, the
pieces of one speaker share one balance, clearly different from the other speaker's. Reported per recording: each
speaker's share of the speech and typical balance in dB, and the share of speech whose balance is nearer its own
speaker's than any other's ("agrees"). Only pieces of 1.5 s or more are counted. Numbers only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import speakers as who  # noqa: E402
from app.transcription import RATE  # noqa: E402
from kii_probe import level, stereo  # noqa: E402


def balance(both, segments):
    """[(seconds, left minus right in dB, speaker)] for every piece of 1.5 s or more"""
    left, right = both
    return [(b - a, level(left[int(a * RATE):int(b * RATE)]) - level(right[int(a * RATE):int(b * RATE)]), k)
            for a, b, k in segments if b - a >= 1.5]


def agreement(pieces):
    """-> ({speaker: (share of speech in %, median balance)}, % of speech nearer its own speaker's balance)"""
    total = sum(s for s, _, _ in pieces)
    centre = {k: float(np.median([d for _, d, x in pieces if x == k])) for k in {k for *_, k in pieces}}
    agrees = sum(s for s, d, k in pieces if min(centre, key=lambda x: abs(d - centre[x])) == k)
    table = {k: (round(100 * sum(s for s, _, x in pieces if x == k) / total, 1), round(centre[k], 1)) for k in centre}
    return dict(sorted(table.items(), key=lambda kv: -kv[1][0])), round(100 * agrees / total, 1)


def local_agreement(both, segments, window=300.0):
    """The same test inside 5-minute windows, because a recorder or a person can move during an interview (seen: one
    speaker's balance went from +6 to 0 to -5 dB within one recording). Only windows in which at least two speakers
    have ten seconds each can be judged. -> (% of judged speech that agrees, % of all speech that could be judged)"""
    left, right = both
    pieces = [(a, b - a, level(left[int(a * RATE):int(b * RATE)]) - level(right[int(a * RATE):int(b * RATE)]), k)
              for a, b, k in segments if b - a >= 1.5]
    agrees = judged = 0.0
    for start in np.arange(0, both.shape[1] / RATE, window):
        part = [(s, d, k) for a, s, d, k in pieces if start <= a < start + window]
        centre = {k: float(np.median([d for _, d, x in part if x == k])) for k in {k for *_, k in part}
                  if sum(s for s, _, x in part if x == k) >= 10}
        if len(centre) < 2:
            continue
        for s, d, k in part:
            if k in centre:
                judged += s
                agrees += s * (min(centre, key=lambda x: abs(d - centre[x])) == k)
    return round(100 * agrees / max(judged, 1e-9), 1), round(100 * judged / max(sum(s for _, s, _, _ in pieces), 1e-9), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--cached", action="store_true", help="reuse the speaker step's output from an earlier run")
    a = p.parse_args()
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    diarizer = who.Speakers()
    for name in a.names or sorted(table):
        both = stereo(ROOT / table[name])
        cache = ROOT / f"runtime/lab/kii/raw_{name}_{a.count}.json"
        raw = json.loads(cache.read_text()) if a.cached else diarizer.raw(both.mean(axis=0), a.count or None)
        speakers, agrees = agreement(balance(both, raw))
        print(name, "speakers (share %, balance dB):", speakers, "agrees over the whole recording:", agrees, "%",
              "| within 5-minute windows (agrees %, judged %):", local_agreement(both, raw), flush=True)
        cache.write_text(json.dumps(raw))


if __name__ == "__main__":
    main()
