"""Cut the kept caption windows out of the YouTube audio and write train / test manifests for train.py.

  .venv\\Scripts\\python.exe scripts\\train\\prepare.py [--test-ids ID,ID] [--hold-out-channels] [--stats]

Reads   runtime/lab/ytcorpus/windows/<id>.json   {"id", "offset", "windows": [{"start", "end", "text", "cer", "keep"}]}
          (times already shifted onto the audio; only windows with keep = true are used)
        youtube/<id>.m4a | .mp3 ...                 the audio (and <id>.ar.captions.json beside it, for the channel name)
Writes  runtime/lab/train_cache/<id>/<start_ms>-<end_ms>.npy   16 kHz mono float32, decoded like the app does (PyAV)
        runtime/lab/train_cache/train.jsonl, test.jsonl          {"audio", "id", "start", "end", "dur", "text", "cer", "channel"}
        runtime/lab/train_cache/prepare.json                     counts and hours per split
Whole videos are held out for testing: qMIrVVnKYUE and JWY4QQQdxgo always, plus --test-ids. Runs on the CPU only.
"""
import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import ALWAYS_TEST, CACHE, RATE, WINDOWS, YOUTUBE, full_speed, setup_console, write_jsonl  # noqa: E402

AUDIO_EXT = (".m4a", ".mp3", ".webm", ".opus", ".ogg", ".mp4", ".aac", ".wav", ".flac")
TAG = re.compile(r"\[[^\]\n]{0,40}\]|♪+|>>+")  # caption annotations: [موسيقى], [Music], speaker-change marks
DASH = re.compile(r"(?:^|\s)[-–—]+(?=\s|$)")  # a dash standing alone marks a new speaker in captions, not speech


def clean(text):
    text = html.unescape(text or "").replace("\n", " ")
    text = DASH.sub(" ", TAG.sub(" ", text))
    return " ".join(text.split())


def decode_audio(path):
    """Whole file -> mono 16 kHz float32, with the same PyAV resampler settings as the app (s16 mono 16 kHz, /32768;
    backend/app/transcription.py decode), so training sees the samples the app would see."""
    import av
    chunks, bad = [], 0

    def new():
        return av.AudioResampler(format="s16", layout="mono", rate=RATE)

    def add(frames):
        for f in frames:
            chunks.append(f.to_ndarray()[0, :f.samples].copy())

    res = new()
    with av.open(str(path), options={"protocol_whitelist": "file"}) as c:
        if not c.streams.audio:
            raise ValueError("no audio stream")
        for packet in c.demux(c.streams.audio[0]):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                bad += 1
                continue
            for f in frames:
                f.pts = None
                try:
                    out = res.resample(f)
                except ValueError:  # mid-stream layout/rate change
                    add(res.resample(None))
                    res = new()
                    out = res.resample(f)
                add(out)
        add(res.resample(None))
    if not chunks:
        raise ValueError("no audio decoded")
    if bad:
        print(f"  {path.name}: skipped {bad} damaged packets", flush=True)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def find_audio(vid, dirs):
    for d in dirs:
        for ext in AUDIO_EXT:
            p = d / f"{vid}{ext}"
            if p.is_file():
                return p
    return None


def channel_of(vid, audio, dirs):
    for d in ([audio.parent] if audio else []) + list(dirs):
        p = d / f"{vid}.ar.captions.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8")).get("channel") or ""
            except (OSError, ValueError):
                return ""
    return ""


def load_windows(path, a):
    """-> (video id, kept windows as dicts, counts of what was dropped)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    vid = data.get("id") or path.stem
    kept, dropped = [], {"not kept": 0, "cer": 0, "empty": 0, "length": 0}
    for w in data.get("windows", []):
        if not w.get("keep"):
            dropped["not kept"] += 1
            continue
        if a.max_cer is not None and w.get("cer") is not None and w["cer"] > a.max_cer:
            dropped["cer"] += 1
            continue
        text = clean(w.get("text"))
        start, end = float(w["start"]), float(w["end"])
        if not text:
            dropped["empty"] += 1
            continue
        if start < 0 or not a.min_dur <= end - start <= a.max_dur:
            dropped["length"] += 1
            continue
        kept.append({"start": round(start, 3), "end": round(end, 3), "text": text, "cer": w.get("cer")})
    kept.sort(key=lambda w: w["start"])
    return vid, kept, dropped, data.get("offset")


def main():
    setup_console()
    full_speed()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", type=Path, default=WINDOWS, help="folder of <id>.json window files")
    p.add_argument("--audio-dir", type=Path, action="append", help=f"where <id>.m4a/.mp3 are (repeatable; default {YOUTUBE})")
    p.add_argument("--cache", type=Path, default=CACHE, help="where the .npy windows and the manifests go")
    p.add_argument("--test-ids", default="", help="more video ids to hold out for testing, comma separated "
                                                  f"(always held out: {', '.join(ALWAYS_TEST)})")
    p.add_argument("--hold-out-channels", action="store_true",
                   help="also hold out every video from the channels of the test videos (same voices)")
    p.add_argument("--max-cer", type=float, help="also drop kept windows whose cer is above this")
    p.add_argument("--min-dur", type=float, default=1.0)
    p.add_argument("--max-dur", type=float, default=30.0, help="Whisper sees 30 s at most")
    p.add_argument("--stats", action="store_true", help="only count what would be used; decode nothing")
    p.add_argument("--force", action="store_true", help="cut the windows again even if cached")
    a = p.parse_args()
    dirs = a.audio_dir or [YOUTUBE]
    files = sorted(a.windows.glob("*.json"))
    if not files:
        sys.exit(f"no window files in {a.windows}")
    test_ids = set(ALWAYS_TEST) | {x.strip() for x in a.test_ids.split(",") if x.strip()}

    videos = []
    for path in files:
        try:
            vid, kept, dropped, offset = load_windows(path, a)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"skip {path.name}: unreadable window file ({type(e).__name__}: {e})")
            continue
        audio = find_audio(vid, dirs)
        videos.append({"id": vid, "windows": kept, "dropped": dropped, "offset": offset, "audio": audio,
                       "channel": channel_of(vid, audio, dirs)})
    test_channels = {v["channel"] for v in videos if v["id"] in test_ids and v["channel"]}
    for v in videos:
        same = v["channel"] in test_channels
        v["split"] = "test" if v["id"] in test_ids or (a.hold_out_channels and same) else "train"
        if same and v["split"] == "train":
            print(f"note: {v['id']} is from the same channel as a test video ({v['channel']}); "
                  "--hold-out-channels would move it to test")

    rows = {"train": [], "test": []}
    t0 = time.perf_counter()
    for v in videos:
        if not v["windows"]:
            print(f"{v['id']}: no usable windows {v['dropped']}")
            continue
        if v["audio"] is None:
            print(f"{v['id']}: no audio file in {', '.join(map(str, dirs))}; skipped")
            continue
        out_dir = a.cache / v["id"]
        todo = {npy_name(w) for w in v["windows"] if a.force or not (out_dir / npy_name(w)).is_file()}
        audio = None
        if todo and not a.stats:
            try:
                audio = decode_audio(v["audio"])
            except Exception as e:
                print(f"{v['id']}: audio failed to decode ({type(e).__name__}: {e}); skipped")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
        n_before = len(rows[v["split"]])
        for w in v["windows"]:
            path = out_dir / npy_name(w)
            if audio is not None and path.name in todo:
                s, e = int(round(w["start"] * RATE)), int(round(w["end"] * RATE))
                if e > len(audio) + RATE // 2:
                    print(f"  {v['id']} {w['start']:.2f}-{w['end']:.2f}: past the end of the audio "
                          f"({len(audio) / RATE:.1f} s); skipped")
                    continue
                np.save(path, np.ascontiguousarray(audio[s:min(e, len(audio))], np.float32))
            elif not a.stats and not path.is_file():
                continue
            rows[v["split"]].append({"audio": str(path.resolve()), "id": v["id"], "start": w["start"], "end": w["end"],
                                     "dur": round(w["end"] - w["start"], 3), "text": w["text"], "cer": w["cer"],
                                     "channel": v["channel"]})
        n = len(rows[v["split"]]) - n_before
        hours = sum(r["dur"] for r in rows[v["split"]][n_before:]) / 3600
        dropped = {k: c for k, c in v["dropped"].items() if c}
        print(f"{v['id']} [{v['split']}] {n} windows, {hours:.2f} h{'  dropped ' + str(dropped) if dropped else ''}"
              f"{'  (' + v['channel'] + ')' if v['channel'] else ''}", flush=True)

    summary = {"made": time.strftime("%Y-%m-%d %H:%M"), "windows_dir": str(a.windows), "test_ids": sorted(test_ids),
               "hold_out_channels": a.hold_out_channels, "max_cer": a.max_cer}
    for split, rs in rows.items():
        summary[split] = {"windows": len(rs), "hours": round(sum(r["dur"] for r in rs) / 3600, 3),
                          "videos": sorted({r["id"] for r in rs}), "words": sum(len(r["text"].split()) for r in rs)}
        print(f"{split}: {len(rs)} windows, {summary[split]['hours']:.2f} h, {len(summary[split]['videos'])} videos, "
              f"{summary[split]['words']} words")
    missing_test = sorted(test_ids - set(summary["test"]["videos"]))
    if missing_test:
        print(f"note: held-out videos without usable windows yet: {', '.join(missing_test)}")
    if a.stats:
        print("--stats: nothing written")
        return
    a.cache.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        write_jsonl(a.cache / f"{split}.jsonl", rs)
    (a.cache / "prepare.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {a.cache / 'train.jsonl'} and test.jsonl in {time.perf_counter() - t0:.0f}s")


def npy_name(w):
    return f"{int(round(w['start'] * 1000)):08d}-{int(round(w['end'] * 1000)):08d}.npy"


if __name__ == "__main__":
    main()
