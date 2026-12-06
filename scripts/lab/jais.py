"""Trial of Jais-ASR (IFM, Apache-2.0) as the Arabic speech model. Runs in its own environment (runtime/lab/gpu) and
its own model folder (models/lab/jais-asr); the app is not involved.

  runtime\\lab\\gpu\\Scripts\\python scripts\\lab\\jais.py sets mixat_hold iq200 ... [--label jais] [--language ar]
        -> runtime/lab/out/<label>.json   {"utts": {clip id: {"text", "lang", "refused", "time"}}}
  runtime\\lab\\gpu\\Scripts\\python scripts\\lab\\jais.py kii [--language ar]
        -> adds "j" (this model's text) to every clip of runtime/lab/kii/clips.json

The model has 5.7 billion parameters (11.4 GB); an 8 GB card holds it only with the text decoder's layers in 4-bit
(bitsandbytes NF4) and the word table in main memory. The audio encoder and the output layer stay in 16-bit.
Stop the app first: the graphics card cannot hold both."""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "lab" / "jais-asr"
SETS = ROOT / "benchmarks" / "sets"


class WordTable(torch.nn.Module):
    """The 1.3 GB table of word vectors, kept in main memory; only the looked-up rows go to the graphics card."""

    def __init__(self, table, device):
        super().__init__()
        self.table, self.device = table, device

    @property
    def weight(self):
        return self.table.weight

    def forward(self, ids):
        return self.table(ids.to(self.table.weight.device)).to(self.device)


def load():
    processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               llm_int8_skip_modules=["audio_tower", "embed_audio", "lm_head"],
                               llm_int8_enable_fp32_cpu_offload=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, quantization_config=quant,
        device_map={"": 0, "model.language_model.embed_tokens": "cpu"}).eval()
    # The loader leaves the table as an empty placeholder when it is not on the card: read it from the file ourselves.
    from safetensors import safe_open
    key = "model.language_model.embed_tokens.weight"
    shard = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(str(MODEL / shard), framework="pt", device="cpu") as f:
        table = torch.nn.Embedding.from_pretrained(f.get_tensor(key), freeze=True)
    model.set_input_embeddings(WordTable(table, torch.device("cuda:0")))
    return processor, model


def read(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def transcribe(processor, model, waves, language, batch=4):
    """-> [(text, language label, refused)] in the order given"""
    prompt = processor.tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "audio"}]}], tokenize=False,
                                                     add_generation_prompt=True, code_switch=True)
    order = sorted(range(len(waves)), key=lambda i: len(waves[i]))
    out = [None] * len(waves)
    for n in range(0, len(order), batch):
        part = order[n:n + batch]
        inputs = processor(text=[prompt] * len(part), audio=[waves[i] for i in part], sampling_rate=[16000] * len(part),
                           padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            made = model.generate(**inputs, do_sample=False, max_new_tokens=256, language=language)
        for i, r in zip(part, processor.post_process_transcription(made, input_lengths=inputs["input_ids"].shape[1])):
            out[i] = (r.text, r.language, bool(r.refused))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["sets", "kii"])
    p.add_argument("names", nargs="*")
    p.add_argument("--label", default="jais")
    p.add_argument("--language", default="ar")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ids", help="JSON file with the list of clip ids to run (others are skipped)")
    a = p.parse_args()
    wanted = set(json.loads(Path(a.ids).read_text())) if a.ids else None
    t = time.time()
    processor, model = load()
    print(f"loaded in {time.time() - t:.0f}s, graphics memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    if a.what == "kii":
        path = ROOT / "runtime" / "lab" / "kii" / "clips.json"
        clips = json.loads(path.read_text(encoding="utf-8"))
        waves = [read(ROOT / c["wav"]) for c in clips]
        t = time.time()
        for c, (text, lang, refused) in zip(clips, transcribe(processor, model, waves, a.language, a.batch)):
            c["j"], c["j_lang"] = text, lang
        spent, audio = time.time() - t, sum(len(w) for w in waves) / 16000
        path.write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")
        print(f"{len(clips)} clips, {audio / 60:.1f} min of speech in {spent:.0f}s = {spent / audio:.2f} per audio second, "
              f"peak graphics memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB, "
              f"languages {sorted({c['j_lang'] for c in clips}, key=str)}")
        return
    utts = {}
    for name in a.names:
        items = [it for it in json.loads((SETS / f"{name}.json").read_text(encoding="utf-8")) if wanted is None or it["id"] in wanted]
        waves = [read(SETS / it["audio"]) for it in items]
        t = time.time()
        got = transcribe(processor, model, waves, a.language, a.batch)
        spent, audio = time.time() - t, sum(len(w) for w in waves) / 16000
        for it, (text, lang, refused) in zip(items, got):
            utts[it["id"]] = {"text": text, "lang": lang, "refused": refused, "time": spent * (len(read(SETS / it["audio"])) / 16000) / audio}
        print(f"{name}: {len(items)} clips, {audio / 60:.1f} min in {spent:.0f}s = {spent / audio:.2f} per audio second, "
              f"refused {sum(r for _, _, r in got)}, peak graphics memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        out = ROOT / "runtime" / "lab" / "out" / f"{a.label}.json"
        out.write_text(json.dumps({"label": a.label, "sets": ",".join(a.names), "model": "IFM/Jais-ASR 4-bit", "utts": utts},
                                  ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
