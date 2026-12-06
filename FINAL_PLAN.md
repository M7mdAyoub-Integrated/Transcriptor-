# Integrated Transcription — Final Implementation Plan

**Executor:** Claude Code, running locally on Windows 11  
**Purpose:** One-shot implementation with controlled Claude usage and maximum practical, validated transcription accuracy  
**Revision:** 2026-11-25 — definitive RTX 4060 / Netlify Drop edition. Supersedes every earlier plan and prompt. No supplementary instructions are needed.

## 1. Execution contract and credit budget

Read this file once in full. It is the single source of truth. Ignore any conflicting earlier project instructions. The user may invoke this file with the single command “Read FINAL_PLAN.md and implement it.” Implement the product, install the necessary compatible dependencies, verify real GPU transcription, test, fix reproducible defects and launch the local application. Do not return another plan in place of execution.

### Agent limit — mandatory

- Default: one main Claude Code agent performs all work, including coding, shell commands, debugging and testing.
- Hard instruction: at most **three agent instances total for this task, including the main agent**. At most two subagent invocations over the entire run, not two per phase. Do not start replacement agents, nested agents, agent teams, parallel sessions or automatic multi-agent workflows.
- If necessary, the only optional subagents are (1) a focused GPU dependency diagnosis and (2) a focused security/correctness review after implementation. Use each at most once. Prefer no subagents. Give each a narrow task and ask for a concise result, not a duplicate implementation.
- Do not run a separate research, planning, design, coding or QA agent merely because a new phase starts. No model switching to more expensive Claude models without explicit approval.

### Token, time and scope discipline

- Inspect the project once using a short directory listing, relevant manifests and environment checks. Reuse existing correct code, caches and dependencies. Never scan unrelated drives or personal directories.
- Use direct shell commands and deterministic scripts rather than asking an LLM to analyze large logs, audio or transcript files. Summarize command output, retain full diagnostics locally only when useful and keep sensitive content out of logs.
- Restrict research to official documentation for the chosen stack and specific blockers. No broad survey of ASR engines, research papers or competing models. Do not repeatedly reread this document or complete source files when targeted reads suffice.
- Build the straightforward implementation first. Do not redesign it or introduce a new framework in the middle of the run. Use concise phase updates and one short final report. Avoid long chain-of-planning outputs and redundant documentation.
- Do not run Claude or another paid LLM from application code, benchmark scripts or tests. Actual speech recognition and benchmark scoring are local computation and must not consume transcription API credits.
- Accuracy experiments: at most three configurations on a short shared validation set (section 8), and at most two finalist runs on a separate short holdout set. No exhaustive grid searches, no model ensembles by default, no repeated full-length transcription merely to compare settings.
- If an optional experiment fails, attempt one focused fix or skip it and document why. For essential setup failures, use the actual error to attempt up to two focused remediation cycles before reporting the blocker; do not repeat identical failing commands. Run targeted tests after changes, then one final full regression suite.
- Aim to complete the application within one continuous session, subject to tool permissions and actual runtime limits. Do not promise a fixed token or credit cost. If a real permission or usage limit intervenes, leave working files and a short continuation checkpoint rather than pretending completion.
- Do not bypass approval prompts, change billing settings, enable paid APIs, disable security protections, install unrelated software, or make destructive changes. Ask only when genuinely necessary (e.g., administrator approval, required driver changes, accessing private recordings, or network exposure).

## 2. Product scope and target hardware

Product name: **Integrated Transcription**. A single responsive web page that accepts one recording, automatically transcribes the original spoken language(s) and automatically initiates one UTF-8 TXT download. The primary audience uses Iraqi Arabic and English, including code-switching in meetings and interviews. Other Whisper-supported languages should work without configuration.

Target host only for this version: Windows 11 Pro x64, NVIDIA RTX 4060 (expected 8 GB VRAM; verify), Intel Core i7 12th generation, 32 GB DDR4. Do not optimize for or install a second profile for the GTX 1050 Ti. Users' browsers do not need a GPU or local software. Default local development/test URL: `http://127.0.0.1:8080`. The user will deploy the frontend independently to Netlify or another static hosting provider; Claude must not perform hosting setup or deployment.

The following are **out of scope**: dashboard, sidebar, navigation, accounts or login UI for localhost, user profiles, history, database, Redis, Celery, cloud storage, transcript preview/editor, playback, translation, summarization, language/model/settings selectors, custom vocabulary input, diarization, dark-mode toggle, PDF/SRT/VTT/ZIP/JSON exports, Buzz integration, Docker, WSL and public deployment. No permanent production audio, transcript or job data. No paid transcription APIs or external LLMs.

## 3. Architecture and technology

Keep the stack deliberately small and native to Windows:

| Layer | Choice |
|---|---|
| UI | React, TypeScript, Vite, plain CSS with centralized tokens; use existing Tailwind if already installed, do not add it just for this page |
| Backend | Python, FastAPI, Uvicorn, python-multipart |
| Speech recognition | Faster Whisper, CTranslate2, multilingual Large V3 |
| Audio decoding | PyAV (bundled FFmpeg libraries; no global FFmpeg unless a verified requirement arises) |
| Execution | One Uvicorn process, one dedicated transcription worker thread, bounded in-memory FIFO and synchronized job registry |
| Storage | Private project runtime/temp directory; model cache separate |
| Tests | pytest, FastAPI TestClient; one browser smoke test using existing tooling or lightweight Playwright if needed |
| Automation | PowerShell scripts with Setup.bat, Start.bat and Stop.bat wrappers |

Build the Vite frontend locally (`npm run build`) and package the finished static assets into a separate project-root folder named `NETLIFY_READY`. The folder must contain `index.html` at its root, compiled JavaScript and CSS, all permitted local assets/fonts, and a small public `config.json` with an `apiBaseUrl` setting. No source files, Node dependencies, Python backend, model weights, environment secrets, logs or user files may be included. Provide a repeatable `BuildFrontend.bat` that builds and refreshes this folder safely. Netlify must not need a build command, Git repository, CLI, account credentials, or serverless function. The user will drag this folder directly into Netlify Drop.

For local end-to-end verification only, FastAPI may serve the ordinary `frontend/dist` build with same-origin API requests. Centralize all frontend API calls in one helper. Load the public runtime `config.json` once before initializing the UI; use an explicit local-only same-origin configuration for localhost testing. The `NETLIFY_READY` package must default to an unconfigured remote API origin if none was supplied, must not target localhost on remote visitors' devices, and must display a clear backend-not-configured message with uploads disabled until a valid HTTPS API origin is supplied. Accept only a valid HTTPS origin for hosted mode; never put credentials or job tokens in configuration. The user can set `apiBaseUrl` in `NETLIFY_READY/config.json` before dropping the folder into Netlify, without rebuilding or editing JavaScript. If the URL changes after upload, edit the config and redeploy the static folder; no frontend compilation is required. Support an optional public backend-origin environment variable at packaging time for convenience, but keep runtime config authoritative. Fetch config without stale browser caching and handle missing or malformed configuration safely. Do not deploy or configure a remote gateway; the user owns those tasks. Include only a short README instruction for preparing the folder and setting the eventual API origin. Use one server process without auto-reload in production; avoid multiple queues/GPU workers. Keep the event loop responsive: decoding, validation and GPU work run outside it; bound validation concurrency. Use a thread-safe lock for shared job state and avoid holding locks during inference, streaming or expensive disk I/O. Single GPU worker owns the model for the lifetime of the process; load once, reuse across jobs. Do not introduce a broker or separate service unless a reproducible blocker requires it.

## 4. Exact branding and page design

Use these exact colors, centrally defined. No gradients or unrelated default blue/purple accents.

```css
:root {
  --integrated-orange: #F26E22;
  --integrated-orange-deep: #B4470A;
  --integrated-charcoal: #47474A;
  --integrated-ink: #1C1C1C;
  --integrated-paper: #F7F4EF;
  --integrated-white: #FFFFFF;
  --integrated-grey: #8C8C8E;
  --integrated-grey-light: #C9C9CC;
  --integrated-sand: #E2DED7;
  --font-primary: "Gill Sans MT", "Gill Sans", "Noto Sans Arabic", sans-serif;
}
html, body, button, input, textarea, select {
  font-family: var(--font-primary);
}
```

**Typography:** Gill Sans MT is mandatory as the preferred face; use regular 400 and bold 700 where available. Check for already licensed project webfonts. Self-host WOFF2 only when web embedding is permitted. An installed Windows font is not automatically licensed for redistribution. Never extract or redistribute an unlicensed system font. If licensed assets are absent, use the declared fallback stack, optionally self-host a properly licensed Noto Sans Arabic fallback with its license, and report this limitation. No external font requests at runtime. Use proper `dir="auto"`/`bdi` treatment for mixed-script filenames. Do not replace the supplied palette to solve typography issues.

Layout: paper page background, simple centered brand header (official logo only if supplied and authorized; otherwise text wordmark and waveform icon), centered white content card approximately 650–750px wide, sand borders, 6–12px corners, restrained shadow and generous whitespace. Use ink for text, charcoal for secondary labels, orange for accents and the primary action, deep orange for hover/link text, sand for progress track. Standard orange button uses ink text; deep orange hover uses white text. Keep focus visible, contrast WCAG AA where applicable, labels accessible, touch targets comfortable and mobile layout free of overflow. Do not rely on color alone. No unnecessary decorative graphics.

Suggested copy:

- Brand: Integrated Transcription
- Heading: Turn audio into text.
- Subtitle: Upload your recording. We'll take care of the rest.
- Drop area: Drag and drop your audio / Browse files
- Information: Automatic language detection — Arabic, English and mixed-language recordings.
- Primary action: Start transcription
- Privacy: Files are processed locally and stored temporarily, then automatically deleted.
- Footer: Powered by Whisper · Integrated Transcription

Only one product route, with conditional content states. No language or model selectors, no advanced settings. User does not need to know GPU/inference details; show progress, elapsed time and approximate remaining time if available. Avoid fake statistics.

## 5. User workflow and state machine

| State | Behavior |
|---|---|
| Idle | Accessible file picker and drag/drop; display real supported formats and limits; Start disabled |
| Selected | Display safe filename and size, duration if available; remove/change file; consent confirmation that user may process recording |
| Uploading | Real network progress (XHR upload events), cancellation, prevent duplicate submits |
| Queued | Show actual queue position, cancel option; no fictitious wait estimate |
| Preparing | Validate/decode audio; show indeterminate indicator when work cannot be measured |
| Loading model | Show real model initialization stage, when applicable |
| Transcribing | Actual approximate processed audio percentage, stage, elapsed time and optional ETA; cancel |
| Checking quality | Only if validated targeted second pass is active; separate progress or indeterminate stage |
| Generating TXT | Finalize output; do not show completion prematurely |
| Completed | Automatically initiate TXT download once; show result name, Download manually and Transcribe another file |
| Failed/cancelled/expired | Clear inline reason and a reset or re-upload action; no old jobs/history |

Manage state in one React component plus a small hook/API helper; no router, global state library or persistence. Stop polling on unmount/terminal state, retry a small number of transient network failures, never automatically submit duplicate uploads. Job token held only in tab memory; no localStorage, history or analytics. Reloading loses the session; indicate that users should keep the page open until download. Use 1–2 second polling, cancellation via a genuine request, an accessible live status region and modest progress animations only between real values.

## 6. Media ingestion and resource bounds

- Accept MP3, WAV, M4A, AAC, FLAC, OGG, OPUS, MP4, MKV and WEBM if actual codecs decode successfully. One upload per browser workflow. No URLs or remote file fetching.
- Configurable defaults: 2,000,000,000 bytes per file, 4 hours of decoded audio, 3 queued jobs plus 1 active job, at most 2 simultaneous receiving/validating uploads, 8 GB aggregate reserved temporary storage and a 10 GB minimum free disk reserve. Reduce defaults if host resources require it and disclose changed limits in UI/report. Reserve capacity atomically before accepting large uploads; release on every terminal path. Do not rely on Content-Length or filename extension for validation.
- Stream uploads to an isolated per-job path using bounded chunks; enforce byte limit during ingestion including chunked/multipart requests. Configure parser/server limits and bounded spooling; ensure multipart temporary files are private, closed and removed. Reject invalid or empty media, missing audio streams, corrupted or unsupported data, excessive duration, disk pressure and queue saturation. Derive duration from validated decode/stream metadata and enforce actual decoded duration when metadata is unreliable. Do not fully decode into RAM merely to inspect metadata.
- Use UUIDs for directories, never user filenames as paths. Limit filename length, remove control characters and path separators, sanitize output stem while preserving Arabic/English names. Never execute uploads.
- Faster Whisper may decode an entire file internally. For long recordings on 32 GB RAM, measure peak memory; impose a hard decoded-sample/duration bound and avoid duplicate full-size decoded arrays. Use bounded audio windows only if required by measured memory or validated accuracy; add short overlap and timestamp-based deduplication if implemented. Do not pretend the underlying decoder is streaming when it is not.
- Document long-file limits as tested versus configured, not guaranteed. Check disk space before and during uploads and do not queue unlimited files. Cancel abandoned uploads and release reservations even on exceptions.

## 7. Transcription baseline — accuracy first, not architecture first

Start with one engine and one model: Faster Whisper **Large V3** using the RTX 4060. Do not install Whisper.cpp, OpenAI Whisper/PyTorch, Turbo, language-specific models or other ASR engines unless Large V3 on Faster Whisper is genuinely blocked and the user approves expanding scope. Use only local inference. Download the model once, pin its repository revision where practical, cache locally, then load with local-only behavior. Record the exact tested package versions and model revision.

Recommended starting implementation (confirm parameters against the installed version):

```python
from faster_whisper import WhisperModel

model = WhisperModel(
    str(local_model_path),
    device="cuda",
    compute_type="float16",
    num_workers=1,
    local_files_only=True,
)
segments, info = model.transcribe(
    audio_path,
    language=None,
    multilingual=True,
    task="transcribe",
    beam_size=5,
    temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    vad_filter=True,
    condition_on_previous_text=False,
    word_timestamps=False,
)
for segment in segments:
    # Consume the lazy generator; update measured progress and check cancellation.
    # Use segment.text and timestamps without rewriting the spoken content.
    pass
```

This is an initial candidate, not a claimed optimum. Segment-level language detection and conditioning behavior must be tested on the installed version; disabling previous-text conditioning is a reasonable mixed-language starting point but may reduce context continuity. Language detection is automatic, not a guarantee of exact dialect or within-sentence switching. Do not force Arabic/English, use a globally biased prompt, translate, paraphrase or correct speech into formal Arabic. Keep normal punctuation produced by ASR. Start without batching, noise reduction, external denoising or word-level alignment. A larger beam or extra pass is not automatically more accurate. If FP16 runs out of VRAM, retry once with `int8_float16` using the same Large V3 model, after unloading the failed model and verifying memory release; clearly record the active precision. Never silently switch to CPU or a smaller model. An inference failure must result in a useful error, cleanup and a responsive server.

## 8. Bounded accuracy optimization and objective selection

**Goal:** best measured Iraqi Arabic/English accuracy within a small, reproducible experiment budget, not a claim of 100% accuracy. Keep all evaluation local; use licensed public fixtures or explicitly authorized human-verified reference recordings only. Never upload private meetings to a service, and do not use the user's files without permission. Synthetic audio may test functionality but cannot prove Iraqi dialect accuracy.

### Dataset and budget

Use a compact shared validation set (approximately 5–10 minutes total) containing Iraqi dialect, Arabic-English mixed sentences, clear English/Arabic, and difficult speech if trustworthy references are readily available. Split by recording/speaker into tuning and independent held-out clips (about 3–5 extra minutes). Do not spend credits generating a corpus or hunting many datasets: use readily available authorized fixtures, at most a focused search of two promising sources. No reference transcript generated by another AI is ground truth. If trustworthy bilingual references are unavailable, run the functional and speed tests, select the baseline provisionally and explicitly report that accuracy selection is unverified. Do not block delivery or invent data. Provide a local script for later evaluation on user-authorized fixtures.

### Candidate configurations — at most three

| ID | Model and precision | Language handling | Decoding / quality strategy |
|---|---|---|---|
| A | Large V3, FP16 (or verified INT8-FP16 fallback) | Auto, segment multilingual | Beam 5, previous text off, default VAD; baseline |
| B | Same as A | Auto, segment multilingual | Beam 5, previous text on; compare continuity, translation and repetition |
| C | Same as best of A/B | Auto only; choose one controlled change | Either targeted re-decode of flagged spans or beam 10 / standard automatic language detection, depending on observed validation errors |

Do not test all C alternatives. Choose one justified experiment using the validation data. If A/B are already adequate or no reliable reference exists, skip C. If the baseline requires INT8-FP16 due to OOM, use it consistently for candidates rather than downloading another model. Run A and B once on the same validation set, C once if justified. Retain at most two finalists and evaluate each once on the independent holdout; use holdout to assess generalization, not tune repeatedly. Pick the candidate on validation results, report holdout performance and revert to the simpler stable baseline if the apparent gains fail to generalize. No repeated full-corpus runs, no exhaustive grid search, no multiple simultaneous models.

Optional C targeted pass: flag suspicious segments using average log probability, repetition/compression indicators or clear speech gaps; these are imperfect diagnostics, not calibrated word accuracy. Re-decode only bounded uncertain windows (maximum 10% of audio duration and 10 windows per recording by default) from original audio with short context and one changed parameter. Use time-aligned comparison, do not splice conflicting words blindly, and keep the baseline if no trustworthy selection signal exists. Enable it in production only if reference-based evaluation demonstrates benefit. Do not use an LLM to reconstruct dialogue. Mark clearly unintelligible sections when supported by audio/recognition evidence; do not invent missing words or insert uncertainty markers indiscriminately.

### Scoring and final choice

Use a small deterministic Python evaluator, preferably existing tools or simple edit-distance logic; score raw WER, normalized WER and CER, with documented Arabic Unicode/punctuation/diacritic normalization that preserves dialect and English terms. Report substitutions, insertions/deletions, hallucination/repetition observations and English-term accuracy where annotated. Report Iraqi/mixed subsets separately; use the same reference and segmentation for all candidates. Measure warm transcription elapsed time, real-time factor, peak process RAM and GPU memory where available; capture model loading separately. Sample GPU telemetry locally with `nvidia-smi`, and disclose sampling/measurement limitations. Choose a stable configuration minimizing Iraqi/mixed WER and meaningful omissions/inventions, with English preservation as a priority; for small or inconclusive differences choose the simpler configuration. No claim of statistical significance from a tiny sample. No speed target justifies degrading validated accuracy. Store only the chosen internal config and aggregate benchmark metrics, not production transcripts. No model/engine/precision selection in the UI.

## 9. Job API, ownership and lifecycle

Use JSON responses with consistent safe error codes. Keep API deliberately small:

| Method/path | Behavior |
|---|---|
| GET `/api/health` | Minimal readiness and public configured upload limits; no detailed system info |
| POST `/api/transcribe` | Multipart audio upload and permission confirmation; reserve resources; return 202 with job ID and random capability token |
| GET `/api/jobs/{id}/status` | State, progress (nullable), elapsed/ETA (nullable), queue position, result filename if completed; requires capability |
| GET `/api/jobs/{id}/download` | Protected TXT attachment; requires capability; only completed/unexpired |
| POST `/api/jobs/{id}/cancel` | Idempotent cancellation; worker cooperatively stops, cleans up; requires capability |
| DELETE `/api/jobs/{id}` | Reset/expire and safely remove job; requires capability |

Generate token via `secrets.token_urlsafe(32)` or equivalent; compare safely (store hash when feasible). Send as `Authorization: Bearer <token>` on all job-specific calls, not URL parameters or log fields. UUID alone is not authorization. Return a uniform 404/authorization response for inaccessible jobs to avoid enumeration. Do not expose any job list. Keep state in memory only. Use atomic state transitions, cancellation events and a bounded FIFO. Cancellation of queued work removes or skips it and releases its resources; active cancellation is cooperative at segment/checkpoint boundaries and may not be instant. A running native call cannot be safely killed by deleting its file or forcibly stopping a thread. Keep the GPU slot occupied until work actually stops. Reap failed/expired jobs and release capacity. On restart old jobs cannot be resumed.

Progress = approximate furthest valid processed timestamp / original duration, monotonic and capped below 100% until TXT is atomically ready. VAD silence, lazy decoding and reprocessing can distort progress; use separate stages and indeterminate status when unknown. ETA based on observed throughput only after enough samples, nullable for unstable stages. A worker failure must not crash the API; startup readiness must not falsely indicate a working GPU.

## 10. TXT delivery and privacy lifecycle

Generate only plain UTF-8 text (UTF-8 BOM is acceptable for Windows compatibility, document choice). Use natural segment line breaks, no timestamps, no speaker labels or translations. Write to a temporary output then atomically rename. Derive safe Unicode `.txt` filename from the original recording. Serve `Content-Disposition: attachment` with ASCII fallback and UTF-8 `filename*`, `Content-Type: text/plain; charset=utf-8`, `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.

Frontend fetches the protected result with Bearer header, checks response, creates a Blob URL and programmatically triggers an anchor download once per completed job; revoke Blob URLs when safe and release references. Do not put tokens in a URL. Show manual retry if blocked or download fails; do not claim browser saving succeeded merely because fetch succeeded. Respect actual browser download behavior. Reset clears the job token and explicitly deletes job data after active download streams finish. No previews or stored browser transcripts.

Temporary storage per job under a dedicated private app-owned root. Uploaded audio and intermediate audio/text are deleted immediately after successful TXT finalization, cancellation or failure, after handles close. Keep successful result **10 minutes** from completion for fallback downloads; manual reset can delete sooner. Active streams hold a reference/lease; expiry denies new downloads but waits for stream closure before deleting. Metadata only in RAM; remove expired/failed/cancelled data within a short bounded TTL. A periodic cleanup loop handles expiry and abandoned sessions; on startup remove stale app-owned job folders and abandoned upload spool files after obtaining exclusive instance ownership. Do not touch models, source code or unrelated files. Avoid following symlinks/junctions during cleanup. On graceful shutdown stop accepting new jobs, cancel queued/active work, wait safely and clean; if forced termination leaves files, startup cleanup handles them. Ordinary deletion is not guaranteed secure erasure from SSDs/backups; do not claim that it is.

Use no persistent history, external analytics, transcript logging, uploaded-file logging, or localStorage. Log operational stage/error codes and anonymized aggregate metrics only; do not log raw filenames, tokens, text, private audio or exception payloads that expose them. Exclude runtime, model caches, `.venv`, and secrets from source control. Clearly disclose temporary storage and keep benchmark fixtures separate from real uploads.

## 11. Security and deployment boundaries

Default backend loopback only, no LAN/public exposure, no firewall/router changes, no automatic tunnels. Support an explicit backend `ALLOWED_ORIGINS` configuration for a future hosted frontend, empty by default. Validate Host and browser Origin on state-changing endpoints to protect localhost from unrelated web pages/DNS rebinding. Allow only exact configured origins, necessary HTTP methods and request headers (including Authorization and Content-Type); expose Content-Disposition for cross-origin downloads. Support OPTIONS preflight, no wildcard origins, no permissive credential policy. Validate explicit origins rather than relying on CORS alone as authorization. Use safe DOM rendering, no raw HTML injection, restrictive static file serving, no public runtime directory, path traversal checks and reasonable security headers. Limit request sizes, upload admission, rate and queue/storage usage. Require permission confirmation for recordings. Restrict docs/debug endpoints and avoid exposing stack traces. The localhost app assumes trusted local OS access; bearer capabilities isolate individual browser jobs, not malicious local administrators.

The user will host the static frontend independently. Do not create hosting accounts, deploy to Netlify or another provider, buy a domain, configure DNS, open ports or set up a tunnel. For hosted use, the user must later supply a reachable HTTPS backend origin and an authenticated gateway/private network that protects uploads and all job endpoints. A hosted page cannot reach the owner’s PC by calling localhost on another user’s device. CORS and job capability tokens alone do not authorize new uploads. Require gateway authentication before admitting any remote requests; do not embed shared gateway credentials in the static bundle. Gateway login/session and cross-origin authentication behavior depend on the user’s eventual gateway choice; document that integration boundary rather than assuming a job token is a gateway credential or implementing a provider-specific login flow. Do not enable cross-origin credentialed requests by default. If gateway authentication, CORS, TLS or network configuration is not ready, keep the service local-only and report that remote operation is not verified. Verify end-to-end upload limits and per-user resource isolation before enabling remote access. Audio is sent from the browser to the RTX 4060 backend (potentially through a separately approved secure transport gateway), not stored by the static frontend host or sent to external transcription services. No automatic telemetry.

## 12. Setup, project layout and Windows automation

Inspect existing files first. Suggested minimal layout (reuse equivalents if present):

```text
integrated-transcription/
  frontend/                 # Vite React TS, components, API helper, CSS
  NETLIFY_READY/            # generated static deploy folder, index.html at root
  BuildFrontend.bat         # local build and packaging only
  backend/app/              # main, config, jobs, transcription, storage
  backend/tests/            # unit/integration tests
  backend/requirements.txt  # pinned compatible packages
  scripts/                  # setup, start, stop, diagnostics, benchmark, test
  runtime/                  # ignored private temp/logs/instance data
  models/                   # ignored cached model files
  Setup.bat
  Start.bat
  Stop.bat
  README.md
  BENCHMARK.md
  .gitignore
```

Phase 1 environment: inspect `nvidia-smi`, Python and Node/npm versions, actual VRAM and available disk/RAM. Reuse compatible software. Prefer Python 3.11 or 3.12 x64 if compatible with pinned packages and a supported Node LTS for Vite; check wheels before selecting versions. Create a project-local virtual environment. Use npm lockfile and a pinned Python dependency list/lock. Avoid installing extra libraries solely for cosmetic features. No global modifications unless needed and permitted.

Faster Whisper upstream documentation specifies CUDA 12 cuBLAS and cuDNN 9 for recent CTranslate2 versions; match the exact installed versions and Windows DLL availability, not just the `nvidia-smi` CUDA capability label. Prefer existing compatible runtime DLLs or official NVIDIA sources and project-local PATH/DLL resolution inherited by the actual server. Verify supported CUDA compute types using CTranslate2 and run a real model transcription, consuming all segments; a successful import or `nvidia-smi` alone is not proof. Do not install PyTorch as a CUDA fix. Avoid unnecessary GPU driver upgrades; request approval if essential. Download one Large V3 model, reuse existing verified cache, no Turbo or other downloads by default. Use an explicit local model path and verify transcription with no runtime network dependency.

`Setup.bat` calls `scripts/setup.ps1`: check requirements, create venv/runtime, install missing dependencies, configure CUDA safely, cache model, build frontend and generate NETLIFY_READY, run short GPU diagnostic, run tests. Idempotent: no needless reinstalls, overwritten secrets or repeated downloads. Handle exit codes honestly. `Start.bat`: acquire exclusive app instance, verify setup, start one Uvicorn instance, check health/readiness, open localhost URL. Do not run Vite dev server in production. `Stop.bat`: stop only verified app-owned process(es) via PID/identity tracking and graceful shutdown where possible; never kill all Python/Node tasks. Handle stale PID safely and refuse to delete active instance files. If port 8080 occupied, report or pick a configurable alternative and use the same actual URL in startup scripts. Provide `diagnostics.ps1` and `test.ps1`, plus local benchmark runner. `BuildFrontend.bat` must be independent of GPU/model setup and regenerate only the verified frontend output directory; preserve a valid user-supplied public API origin across rebuilds or accept it as an explicit argument. Never recursively delete an arbitrary path. No permanent services, scheduled tasks or startup-at-login without permission.

## 13. Tests and acceptance gates

Use small deterministic test fixtures and mock the ASR engine for routine tests. Mock tests do not replace actual GPU inference. Do not run a full lengthy recording for every test. Test:

- Upload validation, oversized/chunked uploads, unsupported/corrupted media, disk and queue bounds; partial upload cleanup.
- FIFO, one active GPU job, atomic claiming, token isolation and unauthorized status/download/cancel/delete, cancellation transitions and worker failures.
- Real progress fields, completion only after file ready, Unicode TXT and filename, download authorization, cache headers, expiry and retry, active stream cleanup, restart cleanup.
- Host/origin handling, configured cross-origin preflight and download headers, rejection of unapproved origins, frontend API base configuration, safe paths, no static exposure of runtime files, no sensitive logging, no persistent user data.
- Verify `NETLIFY_READY/index.html` exists at the root, all referenced static assets resolve, no secrets or backend files are packaged, and runtime API configuration works without a rebuild. Verify missing remote configuration disables uploads rather than falling back to localhost. Test the packaged static site locally; do not deploy.
- Frontend select/drop, Start disabled when invalid, real upload progress, status polling, cancellation, auto-download only once, manual fallback, reset, error states; keyboard/mobile layout, exact palette and Gill Sans MT fallback.
- One real end-to-end GPU test using authorized short audio: start application, upload, transcribe, poll, download bytes, check actual nonempty transcript/expected phrase, verify encoding and cleanup. Confirm process GPU memory activity, chosen compute type and real measured runtime. A licensed short bilingual recording is preferable; if unavailable, report bilingual accuracy not verified.
- One browser smoke flow with actual browser if available; verify download initiation and downloaded bytes, then reset. If browser automation unavailable, state what HTTP-level tests cover and what remains untested. Run one final test suite after targeted fixes. Long-recording throughput may be projected from short test only if labeled estimate; do not claim a 50-minute actual benchmark unless measured on a real 50-minute file.

Definition of done: production build, verified NETLIFY_READY static folder and API start, GPU inference verified or genuine blocker documented, actual upload-to-TXT path tested, privacy/cleanup/security tests pass, branding matches, selected configuration documented, scripts work, app launched locally. Do not invent success. No placeholder UI or unfinished required controls.

## 14. Execution order and minimal reporting

1. Inspect project and environment, choose compatible dependencies. Do not spawn agents by default.
2. Implement minimal backend, bounded temp/queue/authorization, and baseline inference. Write targeted tests.
3. Implement single-page branded frontend and download flow. Build production assets in `frontend/dist` and package the final `NETLIFY_READY` folder. Verify both the local test configuration and static package configuration. Do not deploy.
4. Install/verify GPU runtime and cached model; execute real short transcription. Fix specific blockers only.
5. Run bounded accuracy experiments (section 8) when trusted references exist; integrate one winner or explicitly provisional baseline. Run final integration, browser smoke and regression tests; launch local application.
6. Write a concise README (setup/start/stop, actual requirements, privacy, known limitations, the exact NETLIFY_READY folder path, BuildFrontend.bat, config.json API origin and backend CORS/gateway requirements), one `BENCHMARK.md` (hardware, dependencies, candidate parameters, dataset/reference status, scores, runtime, memory, chosen config, caveats), and a short final summary. No separate lengthy architecture or optimization report. Store the production config in one config file or environment defaults, not in duplicated documents.

Final response should contain only: local test URL, project path, startup file, absolute NETLIFY_READY folder path and one-line config.json API origin instructions, tested GPU/model/precision, candidate comparison if measured, chosen configuration and why, test counts/results, actual agent count, blockers/limitations (including font licensing and missing reference data if applicable). Distinguish implemented, tested, unverified and blocked. Do not claim credit usage was zero or provide invented cost measurements. Do not leave the user with unnecessary manual steps.

## 15. Focused implementation references

Consult only as needed for the chosen stack and specific blockers:

- Faster Whisper official setup and benchmarks: https://github.com/SYSTRAN/faster-whisper
- Actual transcription options: https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py
- CTranslate2 installation and quantization: https://opennmt.net/CTranslate2/installation.html and https://opennmt.net/CTranslate2/quantization.html
- Large V3 model: https://huggingface.co/Systran/faster-whisper-large-v3
- NVIDIA cuDNN installation: https://docs.nvidia.com/deeplearning/cudnn/installation/latest/
- FastAPI upload handling: https://fastapi.tiangolo.com/tutorial/request-files/
- Netlify Drop instructions (only if needed): https://docs.netlify.com/start/quickstarts/netlify-drop-quickstart/
- Claude Code subagent documentation: https://code.claude.com/docs/en/sub-agents

**Begin implementation now. Use the main agent alone unless one of the two narrow exceptions is needed. Optimize for validated accuracy, simplicity, privacy and minimum Claude usage. Do not expand scope or rerun expensive experiments without evidence they are needed.**
