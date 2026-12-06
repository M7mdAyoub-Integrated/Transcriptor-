"""Both versions of every clip of a stretch of the real interviews, for a second reading (see fuse.py).

  python scripts/lab/kii_clips.py [--start 20] [--minutes 4] [k1 k2 ...]   -> runtime/lab/kii/clips.json

a = what the app writes for the clip (the whole engine), b = the original model's own Arabic transcript of the same
clip. The file holds interview text: it stays in runtime/lab/kii and is deleted after use. Prints counts only.
Stop the app first: the graphics card holds one large model."""
import argparse
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import full_speed  # noqa: E402
from app.transcription import RATE, Engine, decode, use_english_script  # noqa: E402

full_speed()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--start", type=float, default=20)
    p.add_argument("--minutes", type=float, default=4)
    p.add_argument("--wav", action="store_true", help="save each clip as a WAV file instead of the original model's text")
    a = p.parse_args()
    table = json.loads((ROOT / "runtime/lab/kii/map.json").read_text(encoding="utf-8"))
    engine = Engine()
    engine.load()
    out = []
    for name in a.names or sorted(table):
        audio = decode(ROOT / table[name], 4 * 3600)[int(a.start * 60 * RATE):int((a.start + a.minutes) * 60 * RATE)]
        segments = engine.segments(audio)  # ends with the original model loaded again
        for n, (start, end, lines) in enumerate(segments):
            clip = audio[int(start * RATE):int(end * RATE)]
            row = {"id": f"{name}_{n:04d}", "start": round(a.start * 60 + start, 2), "end": round(a.start * 60 + end, 2),
                   "a": " ".join(lines)}
            if a.wav:  # for a model that runs in another environment: the clip itself, no second text yet
                row["wav"] = f"runtime/lab/kii/wav/{row['id']}.wav"
                (ROOT / row["wav"]).parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(ROOT / row["wav"]), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes((clip * 32767).clip(-32768, 32767).astype("int16").tobytes())
            else:
                other = " ".join(engine.decoder.decode(engine.decoder.encode(clip), "ar")[0])
                row["b"] = use_english_script(other, engine.glossary)
            out.append(row)
        print(name, len(segments), "clips", flush=True)
    (ROOT / "runtime/lab/kii/clips.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
