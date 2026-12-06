# LoRA fine-tuning of the Arabic add-on (prepared, not yet run)

These scripts teach the Arabic add-on (`models\w3-iraqi` = `oddadmix/whisper-large-v3-arabic-dialectal-v2`, Apache-2.0)
from YouTube videos whose captions were typed by people. They use small LoRA adapters and run on the RTX 4060 (8 GB).
The result is a new CTranslate2 model in `runtime\lab\w3-iraqi-tuned`. The scripts never change the app, its
settings or anything under `models\`. Putting the tuned model into use is a separate decision (step 8).

| file | runs in | GPU | does |
|---|---|---|---|
| `prepare.py` | app `.venv` | no | cuts the kept caption windows out of the audio, writes train/test manifests |
| `train.py` | `runtime\lab\train-env` (new) | yes, alone | LoRA training, evaluation on held-out videos, keeps the best adapter |
| `evaluate.py` | `hf`: train-env; `ct2`/`score`: app `.venv` | yes | WER/CER of the add-on before vs after |
| `export.py` | `runtime\lab\tools` (exists) | no | merges the adapter, converts to CTranslate2 float16 in a new folder |
| `shared.py` | all | - | paths, scoring (imports `normalize`, `lev`, `align`, `gpu_lock` from `scripts\lab\common.py`), features, tokenizer |

## What is on this PC (checked 2026-12-02, read-only)

| | app `.venv` (Python 3.12.13) | `runtime\lab\tools` (made by `build_model.ps1`) |
|---|---|---|
| torch | **missing** | 2.15.0+cpu (no CUDA) |
| CUDA | CTranslate2 sees 1 GPU (float16, int8...) | `torch.cuda.is_available()` = False |
| transformers | **missing** | 5.24.1 |
| peft | **missing** | **missing** |
| accelerate | **missing** | **missing** |
| ctranslate2 | 4.9.1 | 4.9.1 |
| av (PyAV) | 19.0.2 | - |
| numpy | 2.5.5 | 2.5.5 |
| also | faster-whisper 1.2.1, tokenizers 0.23.3, huggingface_hub 2.4.0, nvidia-cublas-cu12 12.9, nvidia-cudnn-cu12 9.28 | safetensors 0.8.0, tokenizers 0.23.3, sentencepiece |

GPU: RTX 4060, 8,188 MiB. Driver 610.88 supports CUDA up to 13.3.

Model weights are already on disk, so no model download is needed:
- `models\src\oddadmix--whisper-large-v3-arabic-dialectal-v2`: Hugging Face repo `oddadmix/whisper-large-v3-arabic-dialectal-v2`
  at revision `540fc225947aae2c0e990f05374f5f18d0a95066` (fetched for `build_model.ps1`). It holds `model.safetensors`
  (6,174,112,552 bytes, fp32), the config, generation-config and processor JSON files, and `tokenizer.json` (3.9 MB).
  If it is ever deleted, `runtime\lab\tools\Scripts\python.exe scripts\lab\fetch_sources.py` fetches it again:
  6.18 GB for this repo plus 3.09 GB for openai/whisper-large-v3.
- `models\src\openai--whisper-large-v3`: the tokenizer, preprocessor and generation files that `models\w3-iraqi` was
  built with. The training uses these too.

## Downloads and installs needed first (your OK)

Make one new environment, `runtime\lab\train-env`, so that the app's `.venv` stays exactly as it is.

| package | version | from | download |
|---|---|---|---|
| torch | 2.15.0+cu132 (CUDA 13.2 build; the only CUDA build of 2.15.0 for Windows/Python 3.12) | download.pytorch.org/whl/cu132 | `torch-2.15.0+cu132-cp312-cp312-win_amd64.whl` = 2,108,273,925 bytes (2.11 GB); roughly 4-5 GB once installed |
| torch's small dependencies | setuptools 78.1.0, sympy 1.14.0, networkx 3.7, typing_extensions 4.16.0, fsspec 2026.9.0, filelock 4.2.4, jinja2 3.1.6, markupsafe 3.0.3, mpmath 1.3.0 | same index | 10.8 MB together |
| peft | 0.22.0 (needs transformers >= 5.17, Python >= 3.11) | PyPI | `peft-0.22.0-py3-none-any.whl` = 886,740 bytes |
| transformers | 5.24.1 (what built `w3-iraqi`; 5.25.0 is a day old) | PyPI | 0: already in `runtime\uv-cache` |
| accelerate | 1.16.0 (required by peft) | PyPI | 0: in the uv cache (389,390 bytes otherwise) |
| numpy, safetensors, tokenizers, huggingface_hub, regex, pyyaml, tqdm, psutil, typer... | as pinned below | PyPI | 0: in the uv cache. If uv picks a newer patch of an unpinned helper, that is a few small wheels (under 5 MB) |

Total: about **2.12 GB** to download, and about 5 GB on D:. Drive C: has only 14 GB free, so keep the two `UV_*`
variables below set. They put uv's cache and Python on D:, as `scripts\setup.ps1` does.

```powershell
cd D:\transcript
$env:UV_PYTHON_INSTALL_DIR = "$PWD\runtime\python"; $env:UV_CACHE_DIR = "$PWD\runtime\uv-cache"
uv venv --python 3.12 runtime\lab\train-env
uv pip install --python runtime\lab\train-env\Scripts\python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install --python runtime\lab\train-env\Scripts\python.exe transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 numpy==2.5.5 safetensors==0.8.0 tokenizers==0.23.3 huggingface_hub==2.4.0 regex==2026.11.24 pyyaml==6.0.4 tqdm==4.70.1 psutil==7.2.2
runtime\lab\train-env\Scripts\python.exe -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__)"
```

Nothing else is needed. `export.py` runs in the existing `runtime\lab\tools` environment, which has no PEFT and
doesn't need it: export.py does the merge itself. The scripts set `HF_HUB_OFFLINE=1`, so they never contact the
Hugging Face Hub.

## Steps

The window files come from the other tool and are not made here: `runtime\lab\ytcorpus\windows\<id>.json`, plus
`youtube\<id>.m4a` or `.mp3`.

1. **Cut the windows** (CPU only; the app can keep running). Measured here: a 19-minute MP3 was decoded and cut in under
   2 s, and the samples are identical to what the app's own decoder produces.
   ```powershell
   .venv\Scripts\python.exe scripts\train\prepare.py --stats      # counts and hours only
   .venv\Scripts\python.exe scripts\train\prepare.py              # writes runtime\lab\train_cache\
   ```
   `qMIrVVnKYUE` and `JWY4QQQdxgo` are always test-only. Hold out more videos with `--test-ids ID1,ID2`.
   `--hold-out-channels` also moves every video from a test video's channel (same voices) into the test set; without it
   the script prints a note for each one. `--max-cer 0.4` also drops kept windows whose caption/audio mismatch is high.
   The audio is cached as float32 `.npy`, about 0.23 GB per hour of audio.
2. **Free the GPU.** Look at `runtime\app.log` to make sure nothing is being transcribed, then run `Stop.bat`. Close
   programs that use the GPU, such as the video wallpaper or Parsec.
3. **Smoke test, about 5 minutes.** It shows the real memory use and seconds per step.
   ```powershell
   runtime\lab\train-env\Scripts\python.exe scripts\train\train.py --name smoke --max-steps 3 --eval-limit 8
   ```
   Then delete `runtime\lab\train_runs\smoke`.
4. **Train.**
   ```powershell
   runtime\lab\train-env\Scripts\python.exe scripts\train\train.py --name r1
   ```
   Ctrl+C saves the state, and `--resume --name r1` continues. The log is `runtime\lab\train_runs\r1\log.jsonl`
   (loss, learning rate, seconds per step, GPU peak, and every evaluation). The best adapter goes to `...\r1\best`.
   Options: `--fc` adds the decoder's feed-forward layers; `--lora-encoder` also adapts the encoder's attention (the
   encoder is frozen by default, `--freeze-encoder`); `--epochs`, `--lr`, `--rank`, `--batch`/`--accum`, `--timestamps`.
5. **Compare with the Hugging Face weights** (optional, quick, before exporting; still in the training environment):
   ```powershell
   runtime\lab\train-env\Scripts\python.exe scripts\train\evaluate.py hf --adapter runtime\lab\train_runs\r1\best --prefix r1-
   ```
6. **Export** (CPU, about 10 GB of RAM, a few minutes; the app can run again):
   ```powershell
   runtime\lab\tools\Scripts\python.exe scripts\train\export.py --adapter runtime\lab\train_runs\r1\best
   ```
   This writes `runtime\lab\w3-iraqi-tuned`. It refuses to write anywhere under `models\`. It then compares the result
   with `models\w3-iraqi`: `config.json`, `tokenizer.json`, `preprocessor_config.json` and `vocabulary.json` must be
   identical, and only `model.bin` may differ. Last, it loads the model once with CTranslate2.
7. **Measure it the way the app uses it.** This is the number to decide on: the app's own decoder (its features, beam 5,
   temperature fallback, timestamps). Run it with the app stopped:
   ```powershell
   .venv\Scripts\python.exe scripts\train\evaluate.py ct2 --prefix r1-
   .venv\Scripts\python.exe scripts\train\evaluate.py score runtime\lab\train_eval\r1-ct2-w3-iraqi.json runtime\lab\train_eval\r1-ct2-w3-iraqi-tuned.json
   ```
   The columns: WER; WERf (spelling-tolerant: گ/ق/ك, چ/ج, ة/ه and hamza seats folded); SDf (swapped + missing words
   only, folded); CER and CERf; hes/k (hesitation sounds per 1000 output words); RTF. Each column is given for all test
   windows and per video. The paired bootstrap shows the change against the first model with a 95% interval.
8. **Put it into use** (your decision; nothing above does this). First make a restore point
   (`.venv\Scripts\python.exe scripts\snapshot.py before-tuned`). Copy `runtime\lab\w3-iraqi-tuned` to
   `models\w3-iraqi-tuned`, set `"ar": "models/w3-iraqi-tuned"` in `backend\config.json`, and start the app.
   To go back, set it to `"models/w3-iraqi"` again.

## GPU memory plan (8 GB card; the desktop alone takes about 1.5-2 GB)

| | default (encoder frozen) | `--lora-encoder` |
|---|---|---|
| CUDA context and kernels | ~0.5 GB | ~0.5 GB |
| base weights, fp16, frozen (1.54 B parameters) | 3.1 GB | 3.1 GB |
| LoRA rank 32: fp32 weights + gradients + AdamW | 21.0 M params, 0.34 GB (`--fc`: 34 M, 0.55 GB) | +10.5 M, +0.17 GB |
| activations, batch 2, gradient checkpointing | ~0.5 GB (the encoder runs without gradients) | ~1.0-1.2 GB |
| logits and loss (2 x ~250 tokens x 51,866 vocabulary, fp32) | ~0.3 GB | ~0.3 GB |
| evaluation inside training (generate, batch 4: ~1 GB cross-attention cache; training memory is idle then) | ~1.2 GB | ~1.2 GB |
| **expected peak** | **~5 GB** | **~5.7-6 GB** |

- With the app stopped, about 6 GB should be free. `train.py` refuses to start with less than 5.5 GB free (6.5 GB with
  `--lora-encoder`; override with `--min-free-gb` or `--force`).
- It caps itself at the memory that was free at start, minus 0.4 GB. On Windows, a GPU that runs out of memory does not
  fail: it silently spills into shared system memory and everything runs about 10x slower. With the cap you get a
  clean error instead, which saves the state and suggests `--batch 1 --accum 16` (same effective batch) or
  `--eval-batch 2`. `--no-cap` turns the cap off.
- It takes the lab's GPU lock (`runtime\lab\gpu.lock`, the one `scripts\lab` uses), so two lab GPU jobs never overlap.
  The app does not use that lock, so stop the app yourself.

## Time (estimates; the smoke test prints the real seconds per step)

- Training with the encoder frozen: about 0.4-0.8 s per window per epoch.
  - 10 h of windows (~1,800 windows of ~20 s): 12-25 min per epoch. 3 epochs plus 4 evaluations of 150 windows
    (3-5 min each) take about 1-1.7 h.
  - 2 h of windows: 6 epochs plus 7 evaluations take about 45-65 min.
  - `--lora-encoder` roughly doubles the training part. A busy desktop GPU (wallpaper, streaming) slows everything.
- Export: 3-6 min on the CPU.
- Evaluate: `ct2` takes about 0.5-1 s per window per model (beam 5), so the whole test set takes a few minutes per
  model. `hf` greedy takes about 1 s per window.

## Defaults and why

- **Data split.** Whole videos are held out, so no voice or episode is in both sets. `train.py` refuses manifests that
  share a video.
- **LoRA.** Rank 32, alpha 64, dropout 0.05 on the decoder's self- and cross-attention q/k/v/out projections. That is
  21 M trainable parameters, 1.4% of the model.
  - The encoder is frozen and runs under `no_grad`, which saves most of the memory and half the time.
  - The adapters are fp32 under fp16 autocast with a gradient scaler. The base weights stay fp16. The decoder uses
    non-reentrant gradient checkpointing.
- **Optimiser.** AdamW with a peak learning rate of 2e-4, warm-up over 10% of the steps, linear decay to 0, weight
  decay 0.01 and gradient clipping at 1.0. The effective batch is 16 (2 x 8).
- **Epochs.** By training hours: 6 below 3 h, 4 below 6 h, otherwise 3.
  - Evaluation runs at the start (the untouched model) and once per epoch, on 150 test windows.
  - Training stops after 3 evaluations without improvement.
- **Best adapter.** The best one is chosen by SDf: swapped + missing words, spelling folded. Typed captions leave out
  fillers and repeats, so plain WER would reward a model for dropping the hesitations you decided to keep. `--select
  werf` or `wer` switches the measure. If no evaluation beats the untouched model, no `best` is written, and the run
  says so.
- **Input features are built exactly as the app builds them.**
  - The app computes the log-mel of the clip, then zero-pads it to 3000 frames. Hugging Face's default first pads the
    audio with 30 s of silence instead.
  - Checked here: the training features differ from faster-whisper's by at most 0.00003. Hugging Face's default would
    differ by up to 1.16 in the padded part.
- **Targets.** Arabic, transcribe, with the leading space Whisper writes.
  - Half the windows are trained in timestamp form, `<|0.00|> text <|end|>`, because the app decodes with timestamps.
    The other half use `<|notimestamps|>`, the form the add-on was originally trained in.
  - The prompt tokens get no loss. Windows whose text is longer than the 448-token decoder are dropped.
- **Evaluation during training** uses greedy Hugging Face decoding, as a quick proxy. `evaluate.py ct2` decodes the way
  the app does and is the number to go by.

## Known limits and open points

- **Not run on the GPU yet**, as asked. Checked on the CPU with a tiny randomly-initialised Whisper (no downloads)
  and a small stand-in for PEFT that copies its LoRA layers, names and saved format:
  - the data loader with 2 worker processes and the label building;
  - the loss and its gradients through the checkpointed layers, with the encoder frozen and with it trained;
  - `generate` with and without timestamps;
  - all of `train.py` (`--device cpu`, which exists only for such dry runs): the start evaluation, the steps, the log,
    saving `last`, and `--resume` (adapter, AdamW and schedule state carried over);
  - `evaluate.py hf` with that adapter, and `export.py` from it;
  - the merge maths (exact) and the CTranslate2 conversion, whose `config.json`, `tokenizer.json`,
    `preprocessor_config.json` and `vocabulary.json` came out byte-identical to `models\w3-iraqi`;
  - the app-decoder evaluation path and the scoring.

  Not yet checked: real PEFT (not installed), the CUDA/fp16 path, and the real speed and memory. The smoke test
  covers those.
- **Hesitations.** The captions tidy speech (fillers, repeats, sometimes an ad), so the adapter may learn to leave out
  hesitations you want kept. Check the `hes/k` column of the `ct2` evaluation: it should not drop.
- **Small test set.** It is two videos (19 min Iraqi; 90 min with a Saudi host and an Iraqi guest), so read the
  per-video rows and the bootstrap intervals.
- **Timestamp share.** The 0.5 share is a judgment call. Windows carry no inner timings, so each one is a single
  segment. If the tuned model writes fewer line breaks in the app, retrain with `--timestamps 0`.
- **Bug found and handled.** The fine-tune's `generation_config.json` stores `eos_token_id` as a list, which crashes
  transformers 5.24.1's timestamp decoding. `shared.hf_transcribe` turns it into a plain id.

## What the scripts write

`runtime\lab\train_cache\` (cached windows and manifests), `runtime\lab\train_runs\<name>\` (`run.json`, `log.jsonl`,
`best\`, `last\`, `last.pt`, evaluation outputs), `runtime\lab\train_eval\` (decoded test sets),
`runtime\lab\export_stage\` (temporary, deleted after export) and `runtime\lab\w3-iraqi-tuned\`.

The scripts only read `models\src\...` and `models\w3-iraqi`.
