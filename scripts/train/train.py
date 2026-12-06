"""LoRA fine-tuning of the Arabic add-on on the YouTube caption windows (from prepare.py), sized for the 8 GB RTX 4060.

  runtime\\lab\\train-env\\Scripts\\python.exe scripts\\train\\train.py --name r1 [options]

Base: the Hugging Face weights of oddadmix/whisper-large-v3-arabic-dialectal-v2 that are already on disk (models/src),
loaded in fp16 and frozen. Trained: LoRA adapters in fp32 (rank 32, alpha 64, dropout 0.05) on the q/k/v/out
projections of the decoder's self- and cross-attention; --fc adds the decoder's feed-forward layers, --lora-encoder
puts adapters on the encoder's attention too. Otherwise the encoder stays frozen and runs without gradients
(--freeze-encoder, the default), which saves most of the memory and about half the time. Language Arabic, task
transcribe; half of the windows are trained in Whisper's timestamp form, the form the app decodes in (--timestamps).
Evaluates on the held-out videos, keeps the best adapter (lowest SDf: swapped + missing words, spelling folded) in
runtime/lab/train_runs/<name>/best (PEFT format; export.py merges it) and logs loss and WER to log.jsonl there.
Needs the GPU to itself: stop the app first. Ctrl+C saves the state, --resume continues from it.
"""
import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (CACHE, HEADER, HF_BASE, MAX_TARGET, PROCESSING, RUNS, Features, Tok, fmt, full_speed,  # noqa: E402
                    gpu_lock, hf_transcribe, need_gpu, read_jsonl, score, setup_console, spread)

GiB = 2 ** 30


class Windows(torch.utils.data.Dataset):
    """Item idx = epoch * len(rows) + row. The epoch only decides, reproducibly, whether that pass over the window is
    trained with or without timestamps."""

    def __init__(self, rows, feats, tok, ts_frac, seed, lead=True):
        self.rows, self.feats, self.tok, self.ts_frac, self.seed, self.lead = rows, feats, tok, ts_frac, seed, lead

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx % len(self.rows)]
        timestamps = random.Random(self.seed * 1_000_003 + idx).random() < self.ts_frac
        dec, lab = self.tok.target(r["text"], r["dur"], timestamps, self.lead)
        soft = []  # (label index, first piece of a hesitation sound, the untouched add-on's chance of it) from hes_prior.py
        if r.get("hes_soft"):
            starts = self.tok.starts(self.tok.encode(r["text"], self.lead))
            soft = [(3 + starts[w], t, p) for w, t, p in r["hes_soft"] if w < len(starts)]
        return self.feats(np.load(r["audio"])), dec, lab, soft


def collate(items, pad):
    x = torch.from_numpy(np.stack([it[0] for it in items]))
    n = max(len(it[1]) for it in items)
    dec = torch.full((len(items), n), pad, dtype=torch.long)
    lab = torch.full((len(items), n), -100, dtype=torch.long)
    sb, si, stk, sp = [], [], [], []
    for j, (_, d, lb, soft) in enumerate(items):
        dec[j, :len(d)] = torch.tensor(d)
        lab[j, :len(lb)] = torch.tensor(lb)
        for i, t, p in soft:
            if i < len(lb) and lb[i] != -100:
                sb.append(j), si.append(i), stk.append(t), sp.append(p)
    soft = (torch.tensor(sb, dtype=torch.long), torch.tensor(si, dtype=torch.long), torch.tensor(stk, dtype=torch.long),
            torch.tensor(sp, dtype=torch.float32))
    return x, dec, lab, soft


def batch_plan(n, epochs, batch, seed):
    """All micro-batches of the run as lists of dataset indices, in a new order every epoch."""
    plan = []
    for e in range(epochs):
        order = [e * n + int(i) for i in np.random.default_rng(seed + e).permutation(n)]
        plan += [order[i:i + batch] for i in range(0, n, batch)]
    return plan


def lora_targets(fc, encoder):
    """Regex (PEFT full-matches it against module names) for the layers that get adapters."""
    extra = "|fc1|fc2" if fc else ""
    pats = [r"model\.decoder\.layers\.\d+\.(?:(?:self_attn|encoder_attn)\.(?:q|k|v|out)_proj" + extra + ")"]
    if encoder:
        pats.append(r"model\.encoder\.layers\.\d+\.(?:self_attn\.(?:q|k|v|out)_proj" + extra + ")")
    return "|".join(pats)


def build(a, device):
    """-> (whisper model with adapters injected, peft wrapper, trainable params)."""
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration
    cuda = device.type == "cuda"
    model = WhisperForConditionalGeneration.from_pretrained(str(a.base), dtype=torch.float16 if cuda else torch.float32)
    model.config.use_cache = False
    kw = {"use_reentrant": False}  # non-reentrant: works although the frozen inputs carry no gradient
    if hasattr(model, "activation_checkpointing_enable"):  # transformers >= 5.2x
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)
    model.to(device)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
                     target_modules=lora_targets(a.fc, a.encoder == "lora"))
    peft_model = get_peft_model(model, cfg)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # fp32 master weights for the adapters; the base stays fp16
    return model, peft_model, params


def loss_on(model, x, dec, lab, encoder_grad, soft=None):
    """Mean cross-entropy over the label positions. At the gaps in soft (batch, label index, piece, chance) the target
    is the caption's piece with 1 - chance and the hesitation's first piece with the chance, so training keeps the
    untouched add-on's chance of a hesitation sound there instead of pushing it to zero."""
    from transformers.modeling_outputs import BaseModelOutput
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        with torch.set_grad_enabled(encoder_grad and torch.is_grad_enabled()):
            enc = model.get_encoder()(x).last_hidden_state
        logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=enc), decoder_input_ids=dec,
                       use_cache=False).logits
    if soft is None or not soft[0].numel():
        return F.cross_entropy(logits.float().flatten(0, 1), lab.flatten(), ignore_index=-100)
    logp = F.log_softmax(logits.float(), -1)
    valid = lab != -100
    nll = -logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    b, i, t, p = soft
    nll = nll.index_put((b, i), (1 - p) * nll[b, i] - p * logp[b, i, t])
    return nll[valid].sum() / valid.sum()


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=time.strftime("r%Y%m%d-%H%M"), help="run folder under runtime/lab/train_runs")
    p.add_argument("--train", type=Path, default=CACHE / "train.jsonl")
    p.add_argument("--test", type=Path, default=CACHE / "test.jsonl")
    p.add_argument("--base", type=Path, default=HF_BASE, help="Hugging Face Whisper folder (fp32 or fp16 weights)")
    p.add_argument("--processing", type=Path, default=PROCESSING, help="folder with tokenizer.json + preprocessor_config.json")
    p.add_argument("--runs", type=Path, default=RUNS)
    g = p.add_argument_group("LoRA")
    g.add_argument("--rank", type=int, default=32)
    g.add_argument("--alpha", type=float, default=64)
    g.add_argument("--dropout", type=float, default=0.05)
    g.add_argument("--fc", action="store_true", help="also adapt fc1/fc2 (decoder, and encoder with --lora-encoder)")
    e = g.add_mutually_exclusive_group()
    e.add_argument("--freeze-encoder", dest="encoder", action="store_const", const="frozen",
                   help="(default) encoder untouched, run without gradients")
    e.add_argument("--lora-encoder", dest="encoder", action="store_const", const="lora",
                   help="adapters on the encoder's self-attention too (+~0.7 GB, about 2x slower per step)")
    p.set_defaults(encoder="frozen")
    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, help="default by data size: 6 below 3 h, 4 below 6 h, else 3")
    g.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (linear warm-up, then linear decay to 0)")
    g.add_argument("--warmup", type=float, default=0.1, help="fraction of the steps")
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--batch", type=int, default=2, help="windows per forward pass")
    g.add_argument("--accum", type=int, default=8, help="passes per optimizer step (effective batch = batch x accum)")
    g.add_argument("--timestamps", type=float, default=0.5, help="share of windows trained in timestamp form")
    g.add_argument("--no-lead-space", dest="lead", action="store_false",
                   help="start the text without a space, the way the add-on writes its first word after <|0.00|> "
                        "(r1 and r2 started with a space and lost the hesitation sounds at the start of a clip)")
    g.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("evaluation")
    g.add_argument("--evals-per-epoch", type=float, default=1)
    g.add_argument("--eval-limit", type=int, default=150, help="test windows decoded per evaluation (0 = all)")
    g.add_argument("--eval-batch", type=int, default=4)
    g.add_argument("--select", choices=["sdf", "werf", "wer", "cerf", "cer"], default="sdf", help="metric for 'best'")
    g.add_argument("--patience", type=int, default=3, help="stop after this many evaluations without improvement")
    g.add_argument("--no-eval-start", action="store_true", help="skip the evaluation of the untouched model")
    g = p.add_argument_group("running")
    g.add_argument("--workers", type=int, default=2, help="DataLoader worker processes (0 = in the main process)")
    g.add_argument("--log-every", type=int, default=10, help="optimizer steps between log lines")
    g.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke test)")
    g.add_argument("--min-free-gb", type=float, help="GPU memory that must be free (default 5.5, 6.5 with --lora-encoder)")
    g.add_argument("--no-cap", action="store_true", help="do not cap this process at the GPU memory free at start")
    g.add_argument("--force", action="store_true", help="start although less GPU memory is free")
    g.add_argument("--resume", action="store_true", help="continue the run from its last.pt")
    g.add_argument("--device", default="cuda", help="cuda; cpu only for dry runs of the code with a tiny model")
    return p.parse_args()


def main():
    setup_console()
    full_speed()
    a = parse()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = a.runs / a.name
    if out.exists() and not a.resume and any(out.iterdir()):
        sys.exit(f"{out} exists: choose another --name or pass --resume")
    if a.resume and not (out / "last.pt").is_file():
        sys.exit(f"nothing to resume in {out}")

    tok, feats = Tok(a.processing), Features(a.processing)
    rows = read_jsonl(a.train)
    test_rows = read_jsonl(a.test) if a.test.is_file() else []
    leak = {r["id"] for r in rows} & {r["id"] for r in test_rows}
    if leak:
        sys.exit(f"videos in both train and test: {sorted(leak)}")
    train_rows = [r for r in rows if len(tok.encode(r["text"])) + 6 <= MAX_TARGET]
    if len(train_rows) < len(rows):
        print(f"dropped {len(rows) - len(train_rows)} windows whose text is too long for Whisper's 448-token decoder")
    if not train_rows:
        sys.exit("no training windows")
    hours = sum(r["dur"] for r in train_rows) / 3600
    epochs = a.epochs or (6 if hours < 3 else 4 if hours < 6 else 3)
    plan = batch_plan(len(train_rows), epochs, a.batch, a.seed)
    total = math.ceil(len(plan) / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, round(a.warmup * total))
    per_epoch = math.ceil(len(train_rows) / a.batch / a.accum)
    eval_every = max(1, round(per_epoch / a.evals_per_epoch)) if test_rows else 0
    eval_rows = spread(test_rows, a.eval_limit)
    eval_ts = a.timestamps > 0
    print(f"train: {len(train_rows)} windows, {hours:.2f} h, {len({r['id'] for r in train_rows})} videos | "
          f"test: {len(test_rows)} windows ({len(eval_rows)} per evaluation), "
          f"{sum(r['dur'] for r in test_rows) / 3600:.2f} h, {len({r['id'] for r in test_rows})} videos")
    print(f"{epochs} epochs = {total} optimizer steps of {a.batch}x{a.accum} windows, lr {a.lr:g} (warm-up {warm}), "
          f"evaluation every {eval_every or '-'} steps, encoder {a.encoder}, LoRA r{a.rank}/a{a.alpha:g}"
          f"{' +fc' if a.fc else ''}")
    n_soft = sum(len(r.get("hes_soft", [])) for r in train_rows)
    if n_soft or not a.lead:
        print(f"text starts {'with' if a.lead else 'without'} a space; hesitation prior: {n_soft} gaps in "
              f"{sum(bool(r.get('hes_soft')) for r in train_rows)} windows keep the untouched add-on's chance of a "
              f"hesitation sound (hes_prior.py)")
    if not test_rows:
        print("warning: no test windows: nothing measures the adapter; the last one is kept")

    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        sys.exit("CUDA is not available in this Python environment: install the CUDA build of torch (README)")

    def log(rec):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with gpu_lock() if cuda else nullcontext():  # the lab's one-GPU-job-at-a-time lock (scripts/lab/common.py)
        if cuda:
            need_gpu(a.min_free_gb or (6.5 if a.encoder == "lora" else 5.5), a.force)
            free0, total_mem = torch.cuda.mem_get_info()
            if not a.no_cap:  # a clean out-of-memory error instead of a silent spill into shared memory (10x slower)
                torch.cuda.set_per_process_memory_fraction(max(0.1, min(1.0, (free0 - 0.4 * GiB) / total_mem)))
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        model, peft_model, params = build(a, device)
        n_train = sum(p.numel() for p in params)
        print(f"model loaded in {time.perf_counter() - t0:.0f}s: {n_train / 1e6:.1f} M trainable parameters"
              + (f", {torch.cuda.memory_allocated() / GiB:.2f} GB on the GPU, "
                 f"{torch.cuda.mem_get_info()[0] / GiB:.2f} GB still free" if cuda else ""), flush=True)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        step, best, bad, base = 0, None, 0, None
        if a.resume:
            st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
            if st["plan"] != [len(train_rows), epochs, a.batch, a.accum, a.seed]:
                sys.exit("the data or batch settings differ from the run being resumed")
            named = dict(peft_model.named_parameters())
            for n, t in st["lora"].items():
                named[n].data.copy_(t)
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            step, best, bad, base = st["step"], st["best"], st["bad"], st["base"]
            print(f"resumed at step {step}", flush=True)
        else:
            info = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                    "train_windows": len(train_rows), "train_hours": round(hours, 3), "test_windows": len(test_rows),
                    "epochs": epochs, "steps": total, "trainable": n_train,
                    "versions": versions(), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu"}
            (out / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

        def save_state():
            torch.save({"lora": {n: p.detach().cpu() for n, p in peft_model.named_parameters() if p.requires_grad},
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "best": best, "bad": bad, "base": base,
                        "plan": [len(train_rows), epochs, a.batch, a.accum, a.seed]}, out / "last.pt")

        def evaluate(label):
            peft_model.eval()
            if cuda:
                torch.cuda.empty_cache()
            t = time.perf_counter()
            hyps = hf_transcribe(model, eval_rows, feats, tok, batch=a.eval_batch, timestamps=eval_ts)
            peft_model.train()
            res = score(eval_rows, hyps)[0]["ALL"]
            print(HEADER + "\n" + fmt(label, "ALL", res) + f"   ({time.perf_counter() - t:.0f}s)", flush=True)
            log({"eval": label, "step": step, **{k: res[k] for k in ("n", "words", "wer", "werf", "sdf", "cer", "cerf", "hes_k")}})
            return res, hyps

        def save_json(name, hyps):
            (out / name).write_text(json.dumps({"label": name, "test": str(a.test), "utts": hyps}, ensure_ascii=False,
                                               indent=1), encoding="utf-8")

        ds = Windows(train_rows, feats, tok, a.timestamps, a.seed, a.lead)
        todo = plan[step * a.accum:total * a.accum]
        kw = {"num_workers": a.workers, "pin_memory": cuda, "collate_fn": partial(collate, pad=tok.eot)}
        if a.workers:
            kw.update(worker_init_fn=full_speed, persistent_workers=True, prefetch_factor=4)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=todo, **kw)
        peft_model.train()
        enc_grad = a.encoder == "lora"
        run_loss, run_n, n_log, t_log, micro = 0.0, 0, 0, time.perf_counter(), 0
        stop = None
        try:
            if eval_rows and not a.resume and not a.no_eval_start:
                res, hyps = evaluate("untouched (step 0)")
                base, best = res, res[a.select]
                save_json("eval_base.json", hyps)
                t_log = time.perf_counter()
            for x, dec, lab, soft in loader:
                x = x.to(device, torch.float16 if cuda else torch.float32, non_blocking=True)
                dec, lab = dec.to(device, non_blocking=True), lab.to(device, non_blocking=True)
                soft = tuple(s.to(device, non_blocking=True) for s in soft)
                loss = loss_on(model, x, dec, lab, enc_grad, soft)
                scaler.scale(loss / a.accum).backward()
                run_loss, run_n, micro = run_loss + loss.item(), run_n + 1, micro + 1
                if micro % a.accum and micro < len(todo):
                    continue
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step, n_log = step + 1, n_log + 1
                if step % a.log_every == 0 or step in (1, total):
                    dt = (time.perf_counter() - t_log) / n_log
                    rec = {"step": step, "epoch": round(step / per_epoch, 3), "loss": round(run_loss / run_n, 4),
                           "lr": sched.get_last_lr()[0], "grad_norm": round(gnorm, 3), "sec_per_step": round(dt, 2),
                           "peak_gb": round(torch.cuda.max_memory_reserved() / GiB, 2) if cuda else 0.0}
                    print(f"step {step}/{total} epoch {rec['epoch']:.2f} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
                          f"{dt:.1f}s/step (~{dt * (total - step) / 60:.0f} min left) GPU peak {rec['peak_gb']:.2f} GB",
                          flush=True)
                    log(rec)
                    run_loss, run_n, n_log, t_log = 0.0, 0, 0, time.perf_counter()
                if eval_every and (step % eval_every == 0 or step == total):
                    t_eval = time.perf_counter()
                    res, hyps = evaluate(f"step {step}")
                    if best is None or res[a.select] < best:
                        best, bad = res[a.select], 0
                        peft_model.save_pretrained(str(out / "best"))
                        save_json("eval_best.json", hyps)
                        (out / "best.json").write_text(json.dumps({"step": step, **res}, indent=1), encoding="utf-8")
                        print(f"  new best {a.select} {best:.2f} -> saved {out / 'best'}", flush=True)
                    else:
                        bad += 1
                        if bad >= a.patience:
                            stop = f"no improvement in {bad} evaluations"
                    save_state()
                    t_log += time.perf_counter() - t_eval  # step times exclude evaluations
                if stop or step >= total:
                    break
        except KeyboardInterrupt:
            save_state()
            sys.exit(f"stopped at step {step}; continue with --resume --name {a.name}")
        except torch.cuda.OutOfMemoryError:
            save_state()
            sys.exit("out of GPU memory. Close programs that use the GPU, or use --batch 1 --accum 16 (same effective "
                     "batch; the batch settings must match to --resume) or --eval-batch 2, and drop --lora-encoder / "
                     "--fc if set.")
        save_state()
        peft_model.save_pretrained(str(out / "last"))
        if not eval_every:
            peft_model.save_pretrained(str(out / "best"))
    print(f"done after {step} steps{' (' + stop + ')' if stop else ''}.")
    if base is not None:
        print(f"untouched model {a.select} {base[a.select]:.2f}; best {best:.2f}")
    if not (out / "best").is_dir():
        print(f"no adapter beat the untouched model on the test windows: nothing worth exporting "
              f"(the final adapter is in {out / 'last'})")
        return
    print(f"adapter: {out / 'best'}\nnext: evaluate.py hf --adapter {out / 'best'}   then export.py --adapter {out / 'best'}")


def versions():
    out = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("transformers", "peft", "accelerate"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


if __name__ == "__main__":
    main()
