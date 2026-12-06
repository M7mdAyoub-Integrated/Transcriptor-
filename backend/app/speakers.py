"""Who spoke when.

The recording goes to a separate process (speaker_worker.py: pyannote's segmentation model, a voice-print model and
clustering, run by sherpa-onnx on the CPU). What comes back is tidied into speaker turns; the engine cuts its clips
where the speaker changes, and every transcribed stretch is given the speaker who talks most inside it."""
import json
import os
import queue
import subprocess
import sys
import threading
from bisect import bisect_left
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .config import ROOT, engine_config
from .transcription import Cancelled

WORKER = Path(__file__).resolve().parents[1] / "speaker_worker.py"
MOST = 8  # speakers a user may ask for


class SpeakerError(Exception):
    pass


def turns(segments, shortest=1.0):
    """Raw output [(start, end, speaker)] -> turns that do not overlap, in time order, neighbours always different.

    People talking over each other: the turn changes in the middle of the overlap, and speech wholly inside someone
    else's turn stays with that turn. A turn shorter than `shortest` seconds (a "mm", a detector hiccup) is given to
    the nearest neighbour: neither a voice nor words can be told reliably from so little sound."""
    out = []
    for start, end, who in sorted(segments):
        if out and start < out[-1][1]:
            if end <= out[-1][1]:
                continue
            start = out[-1][1] = (start + out[-1][1]) / 2
        if end > start:
            out.append([start, end, who])

    def joined(items):
        merged = []
        for start, end, who in items:
            if merged and merged[-1][2] == who:
                merged[-1][1] = end
            else:
                merged.append([start, end, who])
        return merged

    out = joined(out)
    while len(out) > 1:
        i = min(range(len(out)), key=lambda n: out[n][1] - out[n][0])
        if out[i][1] - out[i][0] >= shortest:
            break
        before = out[i][0] - out[i - 1][1] if i else float("inf")
        after = out[i + 1][0] - out[i][1] if i + 1 < len(out) else float("inf")
        near = i - 1 if before <= after else i + 1
        out[near][0], out[near][1] = min(out[near][0], out[i][0]), max(out[near][1], out[i][1])
        del out[i]
        out = joined(out)
    return [tuple(x) for x in out]


def changes(found):
    """Moments (seconds) at which the speaker changes: the middle of the pause between two turns."""
    return [(a[1] + b[0]) / 2 for a, b in zip(found, found[1:])]


def speaker(start, end, found):
    """Who talks most between start and end; the nearest turn when nobody was heard there; None without turns.
    `found`: turns in time order, as returned by turns()."""
    first = last = max(bisect_left(found, (start,)) - 1, 0)  # the last turn that begins before `start`
    share = {}
    while last < len(found) and found[last][0] < end:
        a, b, who = found[last]
        if b > start:
            share[who] = share.get(who, 0.0) + min(end, b) - max(start, a)
        last += 1
    if share:
        return max(share, key=share.get)
    nearest = min(found[first:last + 1], key=lambda t: max(t[0] - end, start - t[1]), default=None)
    return nearest[2] if nearest else None


class Speakers:
    def __init__(self, cfg=None):
        self.cfg = (engine_config() if cfg is None else cfg).get("speakers") or {}
        self.ready = (all((ROOT / self.cfg.get(k, "missing")).is_file() for k in ("segmentation", "embedding"))
                      and find_spec("sherpa_onnx") is not None)

    def request(self, count):
        c = self.cfg
        return {"segmentation": str(ROOT / c["segmentation"]), "embedding": str(ROOT / c["embedding"]),
                "speakers": int(count) if count else -1, "threshold": c.get("threshold", 0.5),
                "threads": c.get("threads") or max(1, min(6, (os.cpu_count() or 2) // 2)),  # measured: no gain beyond six
                "min_on": c.get("min_on", 0.3), "min_off": c.get("min_off", 0.5), "shift": c.get("shift", 0.1),
                "same_voice": c.get("same_voice"), "least_share": c.get("least_share", 0.0)}

    def raw(self, audio, count=None, progress=lambda fraction: None, should_cancel=lambda: False):
        """-> [(start, end, speaker)] exactly as the diarizer reports them. count: how many speakers, None = find out."""
        audio = np.ascontiguousarray(audio, dtype="<f4")
        try:
            proc = subprocess.Popen([sys.executable, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            raise SpeakerError from e
        lines, result = queue.Queue(), None

        def feed():
            try:
                proc.stdin.write((json.dumps(self.request(count)) + "\n").encode())
                data = memoryview(audio).cast("B")
                for i in range(0, len(data), 1 << 20):
                    proc.stdin.write(data[i:i + (1 << 20)])
                proc.stdin.close()
            except (OSError, ValueError):
                pass  # the worker has gone; the reader below reports it

        def read():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        helpers = [threading.Thread(target=f, daemon=True) for f in (feed, read)]
        for t in helpers:
            t.start()
        try:
            while True:
                if should_cancel():
                    raise Cancelled
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                kind, _, body = line.decode("ascii", "replace").strip().partition(" ")
                try:
                    if kind == "P":
                        progress(float(body))
                    elif kind == "R":
                        result = [(float(a), float(b), int(k)) for a, b, k in json.loads(body)]
                except ValueError:
                    pass  # a line cut short because the worker died: reported below as a failure
            if proc.wait() != 0 or result is None:
                raise SpeakerError
            return result
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for t in helpers:
                t.join(5)
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass

    def turns(self, audio, count=None, progress=lambda fraction: None, should_cancel=lambda: False):
        return turns(self.raw(audio, count, progress, should_cancel), self.cfg.get("shortest_turn_seconds", 1.0))
