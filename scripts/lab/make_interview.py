"""Two-voice Arabic "interviews" for checking speaker labels on Arabic speech, built from single clips.

No public Arabic conversation with speaker labels could be read without an account. So voices are grouped with a
voice-print model the app does not use (NeMo TitaNet-large): clips whose prints are very close count as one person,
and two groups whose prints are far apart on average become the two sides of a conversation. Clips of the two sides
alternate, 0.3-1.1 s apart, four a side.
Caveats: the two sides come from different source recordings, so they differ in room and microphone as well, which
makes them easier to tell apart than two people sharing one microphone; and each "turn" is a whole clip of 5-25 s,
without interruptions or short answers.
(The Iraqi clips cannot be used: by the same test nearly all of them are one voice.)

  python scripts/lab/make_interview.py sa_test satalk
  python scripts/lab/make_interview.py fleurs_hold,fleurs_tune fltalk
     ->  benchmarks/diar/<name>/<name>_NN.bin (WAV), refs.json, texts.json {recording: reference text}"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RATE, ROOT, clean_reference, load_manifests, read_wav, write_wav  # noqa: E402

SAME, COHESION, DIFFERENT, PER_SIDE, MOST = 0.70, 0.50, 0.35, 4, 3


def prints(items):
    import sherpa_onnx as s
    extractor = s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(
        model=str(ROOT / "runtime/lab/speakers/dl/nemo_en_titanet_large.onnx"), num_threads=4))
    out = []
    for it in items:
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=RATE, waveform=read_wav(it["path"]))
        stream.input_finished()
        e = np.array(extractor.compute(stream), np.float32)
        out.append(e / np.linalg.norm(e))
    return np.stack(out)


def main(names, label):
    items, seen = [], set()
    for it in load_manifests(names):
        if it["ref"] not in seen and it["dur"] >= 5 and it.get("group") != "english":
            seen.add(it["ref"])
            items.append(it)
    e = prints(items)
    sim = e @ e.T
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i):
            if sim[i, j] >= SAME:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(root(i), []).append(i)
    people = [g for g in groups.values() if len(g) >= PER_SIDE and min(sim[a, b] for a in g for b in g) >= COHESION]
    people.sort(key=lambda g: -len(g))
    print(len(items), "clips ->", len(people), "voices:", [len(g) for g in people])
    out = ROOT / "benchmarks" / "diar" / label
    out.mkdir(parents=True, exist_ok=True)
    refs, texts, used, rng = {}, {}, set(), np.random.default_rng(7)
    for a in range(len(people)):
        for b in range(a + 1, len(people)):
            apart = float(np.mean([sim[i, j] for i in people[a] for j in people[b]]))
            if a in used or b in used or apart >= DIFFERENT:
                continue
            used |= {a, b}
            for n in range(min(MOST, min(len(people[a]), len(people[b])) // PER_SIDE)):
                audio, ref, words, t = [], [], [], 0.0
                for i, j in zip(people[a][n * PER_SIDE:(n + 1) * PER_SIDE], people[b][n * PER_SIDE:(n + 1) * PER_SIDE]):
                    for side, k in ((0, i), (1, j)):
                        clip = read_wav(items[k]["path"])
                        gap = np.zeros(int(RATE * rng.uniform(0.3, 1.1)), np.float32)
                        ref.append((round(t, 2), round(t + len(clip) / RATE, 2), side))
                        words.append(clean_reference(items[k]["ref"], items[k]["dataset"]))
                        audio += [clip, gap]
                        t += (len(clip) + len(gap)) / RATE
                name = f"{label}_{len(refs):02d}"
                write_wav(out / f"{name}.bin", np.concatenate(audio))
                refs[name], texts[name] = ref, " ".join(words)
                print(name, f"{t:.0f}s", "voices", a, b, f"mean similarity {apart:.2f}")
    (out / "refs.json").write_text(json.dumps(refs))
    (out / "texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
