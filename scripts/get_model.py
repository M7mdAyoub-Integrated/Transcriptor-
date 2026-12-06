"""Download the pinned Large V3 revision once."""
from pathlib import Path
REV = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
target = Path(__file__).parents[1] / "models" / "faster-whisper-large-v3"
sizes = {"model.bin": 3087284237, "config.json": 2394, "tokenizer.json": 2480617, "vocabulary.json": 1068114, "preprocessor_config.json": 340}
if all((target / n).is_file() and (target / n).stat().st_size == s for n, s in sizes.items()):
    print("Model present", REV)
else:
    from huggingface_hub import snapshot_download
    snapshot_download("Systran/faster-whisper-large-v3", revision=REV, local_dir=target, allow_patterns=list(sizes))

# Every model the app is configured to load (backend/config.json): the original one and the language add-ons.
import json
import sys
root = Path(__file__).parents[1]
cfg = json.loads((root / "backend" / "config.json").read_text(encoding="utf-8"))
for path in [cfg["model_path"], *(cfg.get("language_models") or {}).values()]:
    if not (root / path / "model.bin").is_file():
        sys.exit(f"Speech model {path} is missing. Build the Iraqi add-on with: powershell -File scripts\build_model.ps1 (see README).")
    print("Model present:", path)

# Speaker labels (optional): two small models published by the sherpa-onnx project, each checked against a pinned
# SHA-256. The first is pyannote's segmentation model 3.0 (MIT licence) inside an archive; the second the 3D-Speaker
# project's CAM++ voice-print model (Apache-2.0), the most accurate of five tried (BENCHMARK.md, round 5). Without
# them the app still works and the page simply does not offer speaker labels.
import hashlib
import io
import tarfile
import urllib.request

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SPEAKER_MODELS = {  # config key: (address, SHA-256 of the download, SHA-256 of the model file)
    "segmentation": (f"{RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                     "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
                     "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
    "embedding": (f"{RELEASES}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                  "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
                  "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


for key, (address, download_sha, model_sha) in SPEAKER_MODELS.items():
    path = root / (cfg.get("speakers") or {}).get(key, f"models/speakers/{key}.onnx")
    if path.is_file() and digest(path.read_bytes()) == model_sha:
        print("Speaker model present:", path.name)
        continue
    try:
        with urllib.request.urlopen(address, timeout=120) as r:
            data = r.read()
        if digest(data) != download_sha:
            raise ValueError("unexpected download")
        if address.endswith(".tar.bz2"):  # take the two members we need by name; nothing is unpacked onto disk
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
                members = {m.name.rsplit("/", 1)[-1]: m for m in archive.getmembers() if m.isfile()}
                licence = archive.extractfile(members["LICENSE"]).read()
                data = archive.extractfile(members["model.onnx"]).read()
            if digest(data) != model_sha:
                raise ValueError("unexpected model")
            path.parent.mkdir(parents=True, exist_ok=True)
            (path.parent / "SEGMENTATION_LICENSE.txt").write_bytes(licence)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print("Speaker model downloaded:", path.name)
    except Exception as e:
        print(f"Speaker model {path.name} could not be fetched ({type(e).__name__}); speaker labels stay switched off.")
