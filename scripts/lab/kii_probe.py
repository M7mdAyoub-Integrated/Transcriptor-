"""What the app's hearing does with real recordings, measured without a transcript (processor only, no speech model).

  python scripts/lab/kii_probe.py [k1 k2 ...]     recordings are listed in runtime/lab/kii/map.json {id: file}

Prints numbers only, never words: length, how different the two stereo channels are, how much speech the voice
detector keeps, what the speaker step finds, and how much of the speech found by one is missing from the other
(speech the speaker step hears but the voice detector drops would be missing from the transcript)."""
import json
import sys
import time
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import speakers as who  # noqa: E402
from app.config import full_speed  # noqa: E402
from app.transcription import RATE, Engine  # noqa: E402

full_speed()


def stereo(path):
    """-> float32 array (channels, samples) at 16 kHz"""
    with av.open(str(path)) as c:
        stream = c.streams.audio[0]
        layout = "stereo" if stream.channels >= 2 else "mono"
        resampler = av.AudioResampler(format="s16", layout=layout, rate=RATE)
        parts = []
        for frame in c.decode(stream):
            frame.pts = None
            parts += [f.to_ndarray().reshape(-1, 1 if layout == "mono" else 2).T for f in resampler.resample(frame)]
        parts += [f.to_ndarray().reshape(-1, 1 if layout == "mono" else 2).T for f in resampler.resample(None)]
    return np.concatenate(parts, axis=1).astype(np.float32) / 32768.0


def level(x):
    return 10 * np.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def covered(spans, by):
    """Seconds of `spans` [(a, b)] that lie inside none of `by` [(a, b)] (both sorted)."""
    missing, j = 0.0, 0
    for a, b in spans:
        at = a
        while j < len(by) and by[j][1] <= a:
            j += 1
        k = j
        while k < len(by) and by[k][0] < b:
            if by[k][0] > at:
                missing += by[k][0] - at
            at = max(at, by[k][1])
            k += 1
        if at < b:
            missing += b - at
    return missing


def probe(name, path, out):
    t = time.time()
    both = stereo(path)
    mono = both.mean(axis=0)
    minutes = mono.size / RATE / 60
    row = {"minutes": round(minutes, 1), "channels": int(both.shape[0])}
    engine = Engine()
    clips = [(a / RATE, b / RATE) for a, b in engine._clips(mono, lambda: False)]
    lengths = np.array([b - a for a, b in clips])
    row["vad"] = {"speech_pct": round(100 * lengths.sum() / (mono.size / RATE), 1), "clips": len(clips),
                  "median_s": round(float(np.median(lengths)), 1), "p90_s": round(float(np.percentile(lengths, 90)), 1)}
    diarizer = who.Speakers()
    t1 = time.time()
    raw = diarizer.raw(mono, None)
    row["speakers_seconds"] = round(time.time() - t1, 1)
    turns = who.turns(raw)
    talk = {}
    for a, b, k in raw:
        talk[k] = talk.get(k, 0.0) + b - a
    total = sum(talk.values())
    order = sorted(talk, key=talk.get, reverse=True)
    spans = sorted((a, b) for a, b, _ in raw)
    merged = []
    for a, b in spans:  # union of everything the speaker step calls speech
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    heard = sum(b - a for a, b in merged)
    turn_lengths = np.array([b - a for a, b, _ in turns]) if turns else np.zeros(1)
    row["speakers"] = {"found": len(talk), "share_pct": [round(100 * talk[k] / total, 1) for k in order],
                       "turns": len(turns), "median_turn_s": round(float(np.median(turn_lengths)), 1),
                       "turns_under_3s_pct": round(100 * float((turn_lengths < 3).mean()), 1),
                       "speech_pct": round(100 * heard / (mono.size / RATE), 1)}
    row["dropped_by_voice_detector"] = {"seconds": round(covered(merged, clips), 1),
                                        "pct_of_speaker_speech": round(100 * covered(merged, clips) / max(heard, 1), 1)}
    row["kept_but_no_speaker"] = {"seconds": round(covered(clips, merged), 1)}
    if both.shape[0] == 2:
        left, right = both
        row["stereo"] = {"correlation": round(float(np.corrcoef(left[::7], right[::7])[0, 1]), 3),
                         "left_minus_right_db_by_speaker": {}}
        for k in order[:4]:  # does each voice sit closer to one microphone?
            diffs = [level(left[int(a * RATE):int(b * RATE)]) - level(right[int(a * RATE):int(b * RATE)])
                     for a, b, s in raw if s == k and b - a >= 1.5]
            if diffs:
                row["stereo"]["left_minus_right_db_by_speaker"][f"speaker{order.index(k) + 1}"] = {
                    "median": round(float(np.median(diffs)), 1), "p10": round(float(np.percentile(diffs, 10)), 1),
                    "p90": round(float(np.percentile(diffs, 90)), 1), "pieces": len(diffs)}
    row["seconds"] = round(time.time() - t, 1)
    out[name] = row
    print(name, json.dumps(row), flush=True)


def main():
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    out = {}
    for name in sys.argv[1:] or sorted(table):
        probe(name, ROOT / table[name], out)
    (ROOT / "runtime/lab/kii/probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
