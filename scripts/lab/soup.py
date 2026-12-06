"""Weight-space interpolation between a base checkpoint and a fine-tune of it (WiSE-FT), then CTranslate2 conversion.

  runtime/lab/tools/Scripts/python scripts/lab/soup.py --alpha 0.5 --name w3-iq-soup50
alpha = 1 converts the fine-tune itself, alpha = 0 reproduces the base. Needs CPU torch + transformers (tools venv)."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="models/src/openai--whisper-large-v3")
    p.add_argument("--tuned", default="models/src/oddadmix--whisper-large-v3-arabic-dialectal-v2")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--quantization", default="float16")
    a = p.parse_args()
    base_dir, tuned_dir, dst = ROOT / a.base, ROOT / a.tuned, ROOT / "models" / "src" / a.name
    base, tuned = load_file(base_dir / "model.safetensors"), load_file(tuned_dir / "model.safetensors")
    only_tuned = [k for k in tuned if k not in base]
    only_base = [k for k in base if k not in tuned]
    shape = [k for k in tuned if k in base and base[k].shape != tuned[k].shape]
    print(f"tensors: base {len(base)}, tuned {len(tuned)}, only tuned {only_tuned[:5]}, only base {only_base[:5]}, shape mismatch {shape[:5]}")
    if shape:
        sys.exit("architectures differ")
    out, moved = {}, 0.0
    for k, t in tuned.items():
        b = base.get(k)
        if b is not None and t.is_floating_point():
            mixed = torch.lerp(b.float(), t.float(), a.alpha)
            moved += float((t.float() - b.float()).abs().mean())
            out[k] = mixed.half()
        else:
            out[k] = t.half() if t.is_floating_point() else t
    for k in only_base:
        out[k] = base[k]
    print(f"mean |tuned-base| per tensor: {moved / max(1, len(tuned)):.6f}")
    del base, tuned
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, dst / "model.safetensors", metadata={"format": "pt"})
    del out
    for f in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json"):
        if (base_dir / f).exists():  # same architecture and vocabulary: the base's known-good processing files
            shutil.copy(base_dir / f, dst / f)
    cfg = json.loads((dst / "config.json").read_text())
    cfg["torch_dtype"] = cfg["dtype"] = "float16"
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    target = ROOT / "models" / a.name
    subprocess.run([sys.executable, "-m", "ctranslate2.converters.transformers", "--model", str(dst), "--output_dir", str(target),
                    "--quantization", a.quantization, "--copy_files", "tokenizer.json", "preprocessor_config.json", "--force"], check=True)
    shutil.rmtree(dst)  # keep only the converted model
    print("converted:", target, [f.name for f in target.iterdir()])


if __name__ == "__main__":
    main()
