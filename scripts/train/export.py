"""Merge a LoRA adapter into the add-on's Hugging Face weights and convert the result to CTranslate2 float16, in a NEW
folder the app does not use (default runtime/lab/w3-iraqi-tuned). It never writes under models/.

  runtime\\lab\\tools\\Scripts\\python.exe scripts\\train\\export.py --adapter runtime\\lab\\train_runs\\r1\\best

Runs on the CPU (about 10 GB of RAM, a few minutes), so the app may keep running. The lab tools environment already has
what it needs (torch CPU, transformers 5.24.1, safetensors, ctranslate2 4.9.1: the stack that built models/w3-iraqi);
the merge is done here on the weights themselves (W + alpha/r * B @ A per adapted layer, in fp32), so PEFT is not
needed. Built like scripts/lab/soup.py built models/w3-iraqi: merged weights in fp16 plus the processing files of
openai/whisper-large-v3 (generation_config, tokenizer, preprocessor), converted with --copy_files tokenizer.json
preprocessor_config.json. The result is then compared file by file with models/w3-iraqi: everything except model.bin
should be identical, and the model is loaded once with CTranslate2 as a check.
"""
import argparse
import filecmp
import gc
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import APP_ADDON, HF_BASE, LAB, PROCESSING, ROOT, TUNED, full_speed, setup_console  # noqa: E402

# Files the app's loader (faster-whisper WhisperModel) needs: CTranslate2's model.bin, config.json and vocabulary.json,
# tokenizer.json (else it fetches one from the Hub) and preprocessor_config.json (else 80 mel bins: wrong for large-v3).
NEEDED = ("model.bin", "config.json", "vocabulary.json", "tokenizer.json", "preprocessor_config.json")
PROCESSING_FILES = ("generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                    "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json")
LORA_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")


def merge(base_dir, adapter_dir):
    """-> (fp16 state dict of base + adapter, report). Refuses adapter features this simple merge does not cover."""
    import torch
    from safetensors.torch import load_file
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type", "LORA") != "LORA":
        sys.exit(f"not a LoRA adapter: {cfg.get('peft_type')}")
    for flag in ("use_dora", "fan_in_fan_out", "lora_bias", "rank_pattern", "alpha_pattern", "modules_to_save",
                 "target_parameters", "trainable_token_indices"):
        if cfg.get(flag):
            sys.exit(f"adapter uses {flag}={cfg[flag]!r}; this merge only covers plain LoRA (as train.py makes)")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (math.sqrt(r) if cfg.get("use_rslora") else r)
    pairs = {}
    for k, t in load_file(str(adapter_dir / "adapter_model.safetensors")).items():
        m = LORA_KEY.fullmatch(k)
        if not m:
            sys.exit(f"unexpected tensor in the adapter: {k}")
        pairs.setdefault(m[1], {})[m[2]] = t
    if not pairs:
        sys.exit("the adapter holds no LoRA weights")
    print(f"adapter: {len(pairs)} layers, r {r}, alpha {alpha:g}, scale {scale:g}", flush=True)
    sd = load_file(str(base_dir / "model.safetensors"))
    rel = []
    for module, ab in sorted(pairs.items()):
        name = module + ".weight"
        w = sd.get(name)
        if w is None or set(ab) != {"A", "B"}:
            sys.exit(f"adapter layer {module} has no matching weight in the base model (or lacks A/B)")
        A, B = ab["A"].float(), ab["B"].float()  # A: (r, in), B: (out, r)
        if A.shape != (r, w.shape[1]) or B.shape != (w.shape[0], r):
            sys.exit(f"shape mismatch at {module}: W {tuple(w.shape)}, A {tuple(A.shape)}, B {tuple(B.shape)}")
        delta = (B @ A) * scale
        w32 = w.float()
        rel.append(float(delta.norm() / w32.norm()))
        sd[name] = w32 + delta
    for k in list(sd):  # fp16, one tensor at a time to keep the peak memory down
        if sd[k].is_floating_point():
            sd[k] = sd[k].to(torch.float16)
    report = {"layers": len(pairs), "r": r, "alpha": alpha, "scale": scale,
              "relative_change_mean": sum(rel) / len(rel), "relative_change_max": max(rel)}
    print(f"merged: |dW|/|W| mean {report['relative_change_mean']:.4f}, max {report['relative_change_max']:.4f}")
    return sd, report, cfg


def compare(out, ref):
    """File-by-file comparison with the app's add-on folder -> (lines, problems)."""
    lines, problems = [], []
    for name in sorted({p.name for p in ref.iterdir() if p.is_file()} | {p.name for p in out.iterdir() if p.is_file()}):
        a, b = ref / name, out / name
        if not b.exists():
            state = "MISSING"
            if name in NEEDED:
                problems.append(f"{name} missing")
        elif not a.exists():
            state = "only in the new folder"
        elif name == "model.bin":
            state = f"{b.stat().st_size / 1e9:.3f} GB (add-on {a.stat().st_size / 1e9:.3f} GB)"
            if abs(b.stat().st_size - a.stat().st_size) > 0.01 * a.stat().st_size:
                problems.append("model.bin size differs by more than 1%")
        elif filecmp.cmp(a, b, shallow=False):
            state = "identical"
        elif name.endswith(".json") and json.loads(a.read_text(encoding="utf-8")) == json.loads(b.read_text(encoding="utf-8")):
            state = "same content"
        else:
            state = "DIFFERENT"
            problems.append(f"{name} differs from the add-on's")
        lines.append(f"  {name:28s} {state}")
    return lines, problems


def main():
    setup_console()
    full_speed()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path, required=True, help="PEFT adapter folder (train_runs/<name>/best)")
    p.add_argument("--out", type=Path, default=TUNED, help="new CTranslate2 model folder")
    p.add_argument("--base", type=Path, default=HF_BASE, help="Hugging Face weights the adapter was trained on")
    p.add_argument("--processing", type=Path, default=PROCESSING, help="tokenizer / preprocessor / generation files")
    p.add_argument("--reference", type=Path, default=APP_ADDON, help="folder to compare the result with")
    p.add_argument("--stage", type=Path, default=LAB / "export_stage", help="temporary merged fp16 checkpoint")
    p.add_argument("--keep-stage", action="store_true")
    p.add_argument("--no-load-check", action="store_true")
    p.add_argument("--force", action="store_true", help="replace an earlier export in --out")
    a = p.parse_args()
    out, stage = a.out.resolve(), a.stage.resolve()
    models = (ROOT / "models").resolve()
    for path in (out, stage):
        if path == models or models in path.parents:
            sys.exit(f"refusing to write under {models}: export somewhere else, then copy it there yourself")
    if out.exists() and any(out.iterdir()):
        if not a.force:
            sys.exit(f"{out} already exists; pass --force to replace it")
        if not (out / "export.json").is_file():
            sys.exit(f"{out} was not made by export.py; refusing to replace it")
    for f in ("config.json", "model.safetensors"):
        if not (a.base / f).is_file():
            sys.exit(f"{a.base / f} missing")
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        if not (a.adapter / f).is_file():
            sys.exit(f"{a.adapter / f} missing")
    import ctranslate2
    import transformers

    t0 = time.perf_counter()
    sd, report, cfg = merge(a.base, a.adapter)
    trained_on = cfg.get("base_model_name_or_path")
    if trained_on and Path(trained_on).name != a.base.name:
        print(f"warning: the adapter was trained on {trained_on}, merging into {a.base}")
    from safetensors.torch import save_file
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    save_file(sd, str(stage / "model.safetensors"), metadata={"format": "pt"})
    del sd
    gc.collect()
    # The weights' own architecture config (identical to large-v3's), stored as fp16; generation config, tokenizer and
    # preprocessor from openai/whisper-large-v3 exactly as models/w3-iraqi was built (scripts/lab/soup.py).
    conf = json.loads((a.base / "config.json").read_text(encoding="utf-8"))
    conf["torch_dtype"] = conf["dtype"] = "float16"
    (stage / "config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")
    for f in PROCESSING_FILES:
        if (a.processing / f).exists():
            shutil.copy(a.processing / f, stage / f)
    print(f"merged checkpoint written in {time.perf_counter() - t0:.0f}s; converting to CTranslate2 float16", flush=True)
    if out.exists():
        shutil.rmtree(out)
    ctranslate2.converters.TransformersConverter(
        str(stage), copy_files=["tokenizer.json", "preprocessor_config.json"], load_as_float16=True,
    ).convert(str(out), quantization="float16", force=True)
    if not a.keep_stage:
        shutil.rmtree(stage)
    info = {"made": time.strftime("%Y-%m-%d %H:%M"), "adapter": str(a.adapter.resolve()), "base": str(a.base.resolve()),
            "processing": str(a.processing.resolve()), "quantization": "float16", "merge": report,
            "adapter_config": cfg, "versions": {"ctranslate2": ctranslate2.__version__,
                                                "transformers": transformers.__version__}}
    lines, problems = compare(out, a.reference)
    if not a.no_load_check:
        try:
            m = ctranslate2.models.Whisper(str(out), device="cpu", compute_type="int8")
            info["load_check"] = f"loads in CTranslate2 (multilingual={m.is_multilingual}, mels={m.n_mels})"
            del m
        except Exception as e:
            info["load_check"] = f"FAILED: {type(e).__name__}: {e}"
            problems.append("CTranslate2 could not load the model")
        print(info["load_check"])
    info["comparison"], info["problems"] = lines, problems
    (out / "export.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{out} vs {a.reference}:\n" + "\n".join(lines))
    print(f"done in {time.perf_counter() - t0:.0f}s")
    if problems:
        sys.exit("PROBLEMS: " + "; ".join(problems))
    print(f"next: evaluate.py ct2 --tuned {out} (app environment, app stopped). The app itself is unchanged.")


if __name__ == "__main__":
    main()
