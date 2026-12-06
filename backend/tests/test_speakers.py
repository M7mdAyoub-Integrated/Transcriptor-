"""Telling speakers apart: turn tidying and the worker process."""
import threading
import time

import numpy as np
import pytest

from app import speakers as who
from app.transcription import Cancelled

FAKE = '''
import json, sys, time
cfg = json.loads(sys.stdin.buffer.readline())
data = sys.stdin.buffer.read()
kind = cfg["segmentation"]
if "junk" in kind:
    print("native library chatter")
    print("P 0.25", flush=True)
if "hang" in kind:
    print("P 0.5", flush=True)
    time.sleep(120)
if "crash" in kind:
    sys.exit(3)
if "silent" in kind:
    sys.exit(0)
if "refuse" in kind:
    print("E model_files")
    sys.exit(2)
print("P 1.0", flush=True)
import array
samples = array.array("f", data)
print("R " + json.dumps([[0.0, len(samples) / 16000, cfg["speakers"]], [1.5, 2.5, int(sum(samples))]]), flush=True)
'''


@pytest.fixture
def worker(tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(FAKE)
    monkeypatch.setattr(who, "WORKER", script)
    return lambda kind: who.Speakers({"speakers": {"segmentation": kind, "embedding": "x"}})


def test_turns_do_not_overlap_and_short_ones_join_a_neighbour():
    raw = [(10.0, 20.0, 1), (0.0, 10.5, 0), (12.0, 14.0, 0), (20.2, 20.6, 0), (21.0, 30.0, 1), (30.5, 31.2, 2), (40.0, 45.0, 0)]
    assert who.turns(raw) == [(0.0, 10.25, 0), (10.25, 31.2, 1), (40.0, 45.0, 0)]
    # talking over each other: split in the middle; speech inside another turn is dropped; "mm" (0.4 s) and a 0.7 s
    # stranger are given to the nearest turn
    assert who.turns(raw, shortest=0.3) == [(0.0, 10.25, 0), (10.25, 20.0, 1), (20.2, 20.6, 0), (21.0, 30.0, 1),
                                             (30.5, 31.2, 2), (40.0, 45.0, 0)]
    assert who.turns([]) == [] and who.turns([(1.0, 1.2, 4)]) == [(1.0, 1.2, 4)]  # a lone short turn is all there is
    assert who.turns([(0.0, 0.5, 0), (0.6, 5.0, 1)]) == [(0.0, 5.0, 1)]


def test_changes_and_who_speaks():
    found = [(0.0, 10.0, 0), (11.0, 20.0, 1), (20.0, 30.0, 0)]
    assert who.changes(found) == [10.5, 20.0] and who.changes(found[:1]) == []
    assert who.speaker(2, 8, found) == 0 and who.speaker(9, 14, found) == 1  # most of the stretch
    assert who.speaker(8, 22, found) == 1 and who.speaker(5, 28, found) == 0  # speakers add up across turns
    assert who.speaker(10.2, 10.4, found) == 0 and who.speaker(10.6, 10.9, found) == 1  # in a pause: the nearest turn
    assert who.speaker(40, 41, found) == 0 and who.speaker(1, 2, []) is None


def test_the_recording_reaches_the_worker_and_the_answer_comes_back(worker):
    audio = np.zeros(48000, np.float64)
    audio[7], audio[40000] = 3.0, 4.0  # any float type, any layout: sent as float32
    seen = []
    assert worker("junk").raw(audio[::1], 3, seen.append) == [(0.0, 3.0, 3), (1.5, 2.5, 7)]
    assert seen == [0.25, 1.0]
    assert worker("ok").raw(audio, None) == [(0.0, 3.0, -1), (1.5, 2.5, 7)]  # -1: find out how many
    assert worker("ok").turns(audio, 2) == [(0.0, 3.0, 2)]
    big = np.ones(3_000_000, np.float32)  # larger than any pipe buffer
    assert worker("ok").raw(big, 2)[1][2] == 3_000_000


@pytest.mark.parametrize("kind", ["crash", "silent", "refuse"])
def test_a_failing_worker_is_an_error_not_a_hang(worker, kind):
    with pytest.raises(who.SpeakerError):
        worker(kind).raw(np.zeros(16000, np.float32))


def test_cancel_stops_the_worker_at_once(worker):
    stop, started = threading.Event(), time.time()
    with pytest.raises(Cancelled):
        worker("hang").raw(np.zeros(16000, np.float32), None, lambda f: stop.set(), stop.is_set)
    assert time.time() - started < 20


def test_missing_models_are_reported():
    missing = who.Speakers({"speakers": {"segmentation": "models/none.onnx", "embedding": "models/none.onnx"}})
    assert not missing.ready and not who.Speakers({}).ready
    with pytest.raises(who.SpeakerError):  # the real worker refuses model files that are not there
        missing.raw(np.zeros(16000, np.float32))


def test_speakers_with_one_voice_are_joined():
    from speaker_worker import same_voices
    a, b, c = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.96, 0.28, 0.0]  # c sounds like a (likeness 0.96), not like b
    assert same_voices({0: (a, 600.0), 1: (b, 300.0), 2: (c, 40.0)}, same=0.6) == {0: 0, 2: 0, 1: 1}
    assert same_voices({0: (a, 600.0), 1: (b, 300.0), 2: (c, 40.0)}, same=0.99) == {0: 0, 1: 1, 2: 2}
    # too little speech to stand alone: joins the voice it is most like, however unlike
    assert same_voices({0: (a, 600.0), 1: (b, 300.0), 2: ([0.0, 0.6, 0.8], 5.0)}, same=0.99, least=10) == {0: 0, 1: 1, 2: 1}
    assert same_voices({7: (a, 9.0)}, same=0.5, least=10) == {7: 7} and same_voices({}, same=0.5) == {}
    # the larger speaker keeps its number, and a chain of likenesses ends in one person
    d = [0.8, 0.6, 0.0]
    assert same_voices({3: (a, 10.0), 4: (c, 500.0), 5: (d, 20.0)}, same=0.75) == {4: 4, 3: 4, 5: 4}
