"""Download the two pinned checkpoints used to build the Iraqi-trained model (about 9 GB, safetensors only)."""
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    # Apache-2.0 fine-tune of Whisper large-v3 on 13 Arabic dialects, 20 h of Iraqi speech among them
    "oddadmix/whisper-large-v3-arabic-dialectal-v2": ("540fc225947aae2c0e990f05374f5f18d0a95066", ["*.json", "model.safetensors"]),
    "openai/whisper-large-v3": ("06f233fe06e710322aca913c1bc4249a0d71fce1", [
        "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json", "model.safetensors"]),
}
for repo, (revision, patterns) in SOURCES.items():
    print(snapshot_download(repo, revision=revision, local_dir=ROOT / "models" / "src" / repo.replace("/", "--"),
                            allow_patterns=patterns), flush=True)
