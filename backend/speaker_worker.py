"""Who spoke when, for one recording. Runs in its own process (started by app/speakers.py) so that the server never
loads a second ONNX runtime next to the one the voice detector uses, and so that a cancel can stop it at once.

stdin : one line of JSON settings, then the recording as raw little-endian float32 mono 16 kHz samples.
stdout: "P <fraction done>" lines, then "R <json [[start, end, speaker], ...]>" (seconds), or "E <code>"."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # started with -I: nothing is on the path by default
from app.config import full_speed  # noqa: E402  (standard library only)


def voice_prints(extractor, audio, segments, most=60.0, piece=10.0):
    """One voice print per speaker, from up to a minute of that speaker's longest pieces of speech.
    -> {speaker: (unit vector as a list, seconds of speech)}; a speaker with no piece of a second or more gets none."""
    import numpy as np
    out = {}
    for who in sorted({k for *_, k in segments}):
        mine = sorted(((b - a, a, b) for a, b, k in segments if k == who), reverse=True)
        used, centre = 0.0, None
        for length, a, b in mine:
            if length < 1.0 or used >= most:
                break
            if length > piece:
                a, b = (a + b - piece) / 2, (a + b + piece) / 2
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate=16000, waveform=audio[int(a * 16000):int(b * 16000)])
            stream.input_finished()
            e = np.array(extractor.compute(stream), dtype=np.float64)
            centre = e * (b - a) / (np.linalg.norm(e) or 1.0) + (0 if centre is None else centre)
            used += b - a
        if centre is not None:
            out[who] = ((centre / np.linalg.norm(centre)).tolist(), sum(x[0] for x in mine))
    return out


def same_voices(prints, same, least=0.0):
    """Which speakers are one person -> {speaker: the speaker it becomes}.

    On a long recording the diarizer's clustering splits one person into several speakers (seen: seven speakers in a
    two-person interview). A voice print averaged over a minute of speech is far steadier than the short pieces that
    clustering compares, so: the two most alike prints are joined while their likeness (cosine) is at least `same`,
    and a speaker with less than `least` seconds of speech joins the voice it is most like whatever the likeness."""
    import numpy as np
    groups = {k: [np.array(v) * seconds, seconds, [k]] for k, (v, seconds) in prints.items()}
    while len(groups) > 1:
        keys = list(groups)
        unit = {k: groups[k][0] / np.linalg.norm(groups[k][0]) for k in keys}
        likeness, a, b = max(((float(unit[a] @ unit[b]), a, b) for i, a in enumerate(keys) for b in keys[i + 1:]),
                             key=lambda x: x[0])
        if likeness < same:
            small = [k for k in keys if groups[k][1] < least]
            if not small:
                break
            b = min(small, key=lambda k: groups[k][1])
            a = max((k for k in keys if k != b), key=lambda k: float(unit[b] @ unit[k]))
        keep, gone = (a, b) if groups[a][1] >= groups[b][1] else (b, a)
        for n in range(3):
            groups[keep][n] = groups[keep][n] + groups[gone][n]
        del groups[gone]
    return {member: keep for keep, group in groups.items() for member in group[2]}


def main():
    full_speed()  # no window: Windows would run this on the efficiency cores, several times slower
    reply = os.fdopen(os.dup(1), "w", encoding="ascii")  # ours alone:
    quiet = os.open(os.devnull, os.O_WRONLY)             # whatever the native library prints goes nowhere
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)

    def say(text):
        reply.write(text + "\n")
        reply.flush()

    source = sys.stdin.buffer
    cfg = json.loads(source.readline())
    import numpy as np
    audio = np.frombuffer(source.read(), dtype="<f4")
    import sherpa_onnx as s
    config = s.OfflineSpeakerDiarizationConfig(
        segmentation=s.OfflineSpeakerSegmentationModelConfig(
            pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=cfg["segmentation"],
                                                                     window_shift_ratio=cfg["shift"]),
            num_threads=cfg["threads"]),
        embedding=s.SpeakerEmbeddingExtractorConfig(model=cfg["embedding"], num_threads=cfg["threads"]),
        clustering=s.FastClusteringConfig(num_clusters=cfg["speakers"], threshold=cfg["threshold"]),
        min_duration_on=cfg["min_on"], min_duration_off=cfg["min_off"])
    if not config.validate():
        say("E model_files")
        return 2
    diarizer = s.OfflineSpeakerDiarization(config)
    if diarizer.sample_rate != 16000:
        say("E sample_rate")
        return 2
    last = -1

    def report(done, total):
        nonlocal last
        step = 200 * done // max(total, 1)
        if step != last:
            last = step
            say(f"P {done / max(total, 1):.4f}")
        return 0

    found = diarizer.process(audio, callback=report).sort_by_start_time()
    segments = [[round(x.start, 3), round(x.end, 3), int(x.speaker)] for x in found]
    if cfg["speakers"] < 0 and cfg.get("same_voice"):  # the app counts the speakers: join the ones that are one voice
        prints = voice_prints(s.SpeakerEmbeddingExtractor(config.embedding), audio, segments)
        least = cfg.get("least_share", 0.0) * sum(seconds for _, seconds in prints.values())
        becomes = same_voices(prints, cfg["same_voice"], least)
        segments = [[a, b, becomes.get(k, k)] for a, b, k in segments]
    say("R " + json.dumps(segments))
    return 0


if __name__ == "__main__":
    sys.exit(main())
