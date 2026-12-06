import hashlib
import hmac
import logging
import os
import secrets
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from . import layout, storage
from . import speakers as who
from .config import engine_config
from .transcription import Cancelled, MediaError, decode, is_oom

log = logging.getLogger("app")
TERMINAL = {"completed", "failed", "cancelled", "expired"}
KINDS = {"txt": "text/plain; charset=utf-8",
         "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


class ApiError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


MESSAGES = {
    "unsupported_media": "This file could not be read as a supported recording.",
    "corrupt_media": "This recording appears to be damaged.",
    "no_audio": "No audio was found in this file.",
    "too_long": "This recording is longer than the allowed limit.",
    "no_speech": "No speech was detected in this recording.",
    "gpu_memory": "The graphics card ran out of memory. Please try again shortly.",
    "model_unavailable": "The speech model could not be loaded.",
    "speakers_failed": "The speakers could not be told apart. Turn off speaker labels and try again.",
    "transcription_failed": "Transcription failed. Please try again.",
}


@dataclass(eq=False)
class Job:
    id: str
    token_hash: bytes
    name: str = ""
    timestamps: bool = False
    speakers: int | None = None  # None: do not tell speakers apart; 0: find out how many; n: that many
    state: str = "receiving"
    reserved: int = 0
    duration: float | None = None
    processed: float = 0.0
    created: float = field(default_factory=time.monotonic)
    started: float | None = None
    stage_start: float | None = None
    ended: float | None = None
    last_seen: float | None = None
    error: str | None = None
    deleted: bool = False
    leases: int = 0
    worker_owned: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)


class Manager:
    def __init__(self, settings, engine, speakers=None):
        self.s, self.engine = settings, engine
        self.speakers = speakers or who.Speakers()
        self.layout = engine_config().get("layout") or {}
        self.lock = threading.Condition()  # re-entrant
        self.jobs: dict[str, Job] = {}
        self.queue: deque[Job] = deque()
        self.stopping = False
        self.upload_times: deque[float] = deque()
        self.threads = []

    # ---- lifecycle
    def start(self):
        storage.clean_stale(self.s.jobs_dir)
        for target in (self._worker, self._cleaner):
            t = threading.Thread(target=target, daemon=True, name=target.__name__)
            t.start()
            self.threads.append(t)

    def stop(self, timeout=60):
        with self.lock:
            self.stopping = True
            for j in list(self.jobs.values()):
                self._cancel(j)
            self.lock.notify_all()
        deadline = time.monotonic() + timeout
        for t in self.threads:
            t.join(max(0, deadline - time.monotonic()))
        if not any(t.is_alive() for t in self.threads):
            storage.clean_stale(self.s.jobs_dir)

    # ---- admission
    def accepting(self):
        with self.lock:
            live = [j for j in self.jobs.values() if j.state not in TERMINAL or j.worker_owned]
            return (not self.stopping and len(live) < self.s.max_jobs
                    and sum(j.state == "receiving" for j in live) < self.s.max_receiving)

    def admit(self, declared: int | None):
        size = min(self.s.max_bytes if declared is None else declared, self.s.max_bytes) + 1_000_000
        with self.lock:
            now = time.monotonic()
            while self.upload_times and now - self.upload_times[0] > 60:
                self.upload_times.popleft()
            if self.stopping:
                raise ApiError(503, "shutting_down", "The service is shutting down.")
            if len(self.upload_times) >= self.s.uploads_per_minute:
                raise ApiError(429, "rate_limited", "Too many uploads. Please wait a minute.")
            if not self.accepting():
                raise ApiError(503, "busy", "The service is busy. Please try again shortly.")
            if sum(j.reserved for j in self.jobs.values()) + size > self.s.max_temp_bytes:
                raise ApiError(503, "storage_full", "Temporary storage is full. Please try again shortly.")
            pending = sum(j.reserved for j in self.jobs.values() if j.state == "receiving")
            if shutil.disk_usage(self.s.jobs_dir).free - size - pending < self.s.min_free_bytes:
                raise ApiError(507, "disk_low", "Not enough disk space to accept this recording.")
            self.upload_times.append(now)
            token = secrets.token_urlsafe(32)
            job = Job(str(uuid.uuid4()), hashlib.sha256(token.encode()).digest(), reserved=size)
            self.jobs[job.id] = job
        try:
            self.dir(job).mkdir(parents=True)
        except OSError:
            self.abort(job)
            raise
        return job, token

    def dir(self, job):
        return self.s.jobs_dir / job.id

    def abort(self, job):
        """The upload never became a job."""
        storage.remove_job_dir(self.s.jobs_dir, job.id)
        with self.lock:
            self.jobs.pop(job.id, None)

    def enqueue(self, job, name, duration, size, timestamps=False, speakers=None):
        with self.lock:
            if self.stopping:
                raise ApiError(503, "shutting_down", "The service is shutting down.")
            job.name, job.duration, job.reserved = name, duration, size + 1_000_000
            job.timestamps, job.speakers = timestamps, speakers
            job.state, job.created = "queued", time.monotonic()
            self.queue.append(job)
            self.lock.notify_all()

    # ---- ownership
    def get(self, job_id, token):
        digest = hashlib.sha256((token or "").encode("utf-8", "replace")).digest()
        with self.lock:
            job = self.jobs.get(job_id)
            ok = hmac.compare_digest(digest, job.token_hash if job else b"\0" * 32)
            if not job or not ok or job.deleted or job.state == "receiving":
                raise ApiError(404, "not_found", "This job is not available.")
            job.last_seen = time.monotonic()
            self._expire(job)
            return job

    def status(self, job):
        with self.lock:
            now, progress, eta = time.monotonic(), None, None
            if job.state in ("speakers", "transcribing") and job.duration and job.processed:
                progress = round(min(job.processed / job.duration, 0.99), 4)
                spent = now - job.stage_start
                if spent > 5 and job.processed > 30:
                    eta = round(max(0, (job.duration - job.processed) * spent / job.processed))
            elif job.state == "completed":
                progress = 1.0
            done = job.state == "completed"
            return {
                "state": job.state, "progress": progress, "etaSeconds": eta,
                "elapsedSeconds": round((job.ended or now) - job.started, 1) if job.started else None,
                "queuePosition": self.queue.index(job) + 1 if job in self.queue else None,
                "durationSeconds": round(job.duration, 1) if job.duration else None,
                "filename": storage.result_name(job.name) if done else None,
                "expiresInSeconds": max(0, round(self.s.result_ttl - (now - job.ended))) if done else None,
                "error": {"code": job.error, "message": MESSAGES[job.error]} if job.error else None,
            }

    def read_result(self, job, kind="txt"):
        """Transcripts are small: the lease covers the disk read; the response is then served from RAM."""
        if kind not in KINDS:
            raise ApiError(400, "bad_request", "Unknown transcript format.")
        with self.lock:
            self._expire(job)
            if job.state == "expired":
                raise ApiError(410, "expired", "The transcript has expired and was deleted.")
            if job.state != "completed" or job.deleted:
                raise ApiError(409, "not_ready", "The transcript is not available.")
            job.leases += 1
        try:
            return (self.dir(job) / f"result.{kind}").read_bytes(), storage.result_name(job.name, kind), KINDS[kind]
        finally:
            with self.lock:
                job.leases -= 1
            self._reap(job)

    def cancel(self, job):
        with self.lock:
            self._cancel(job)
        self._reap(job)

    def delete(self, job):
        with self.lock:
            self._cancel(job)
            job.deleted = True
        self._reap(job)

    def _cancel(self, job):
        if job.state in TERMINAL or job.state == "receiving":
            return
        job.cancel.set()
        if job.worker_owned:
            job.state = "cancelling"
        else:
            if job in self.queue:
                self.queue.remove(job)
            job.state, job.ended = "cancelled", time.monotonic()

    def _expire(self, job):
        if job.state == "completed" and time.monotonic() - job.ended > self.s.result_ttl:
            job.state, job.ended = "expired", time.monotonic()

    def _reap(self, job):
        """Delete files once nothing uses them. Capacity is released only after real deletion."""
        with self.lock:
            if job.worker_owned or job.leases or job.state not in TERMINAL:
                return
            if job.state == "completed" and not job.deleted:
                return
        if storage.remove_job_dir(self.s.jobs_dir, job.id):  # slow I/O outside the lock; idempotent
            with self.lock:
                job.reserved = 0
                if job.deleted or time.monotonic() - job.ended > self.s.terminal_ttl:
                    self.jobs.pop(job.id, None)

    def _cleaner(self):
        while True:
            with self.lock:
                if self.stopping:
                    return
                self.lock.wait(5)
                jobs = list(self.jobs.values())
            for j in jobs:
                try:
                    self.sweep(j)
                except Exception as e:
                    log.error("cleanup error %s", type(e).__name__)

    def sweep(self, j):
        with self.lock:
            self._expire(j)
            if j.state not in TERMINAL:
                idle = time.monotonic() - (j.last_seen or j.created)
                if idle > (self.s.abandoned_ttl if j.last_seen else self.s.unseen_ttl):
                    self._cancel(j)
        self._reap(j)

    # ---- worker
    def _worker(self):
        try:
            self.engine.load()
            log.info("model ready precision=%s", getattr(self.engine, "precision", "?"))
        except Exception as e:
            log.error("model load failed %s", type(e).__name__)
        while True:
            with self.lock:
                while not self.queue and not self.stopping:
                    self.lock.wait(1)
                if self.stopping:
                    break
                job = self.queue.popleft()
                job.worker_owned, job.state, job.started = True, "preparing", time.monotonic()
            try:
                self._run(job)
            except Cancelled:
                self._finish(job, None)
            except MediaError as e:
                self._finish(job, e.code)
            except Exception as e:
                log.error("job failed %s", type(e).__name__)
                self._finish(job, "gpu_memory" if is_oom(e) or isinstance(e, MemoryError) else "transcription_failed")
            self._reap(job)
        self.engine.unload()

    def _stage(self, job, state):
        with self.lock:
            if job.cancel.is_set():
                raise Cancelled
            job.state, job.stage_start, job.processed = state, time.monotonic(), 0.0

    def _run(self, job):
        source = self.dir(job) / "upload"
        audio = decode(source, self.s.max_seconds, job.cancel.is_set)
        job.duration = len(audio) / 16000

        def progress(t):
            job.processed = max(job.processed, min(t, job.duration))
        turns = None
        if job.speakers is not None:
            self._stage(job, "speakers")
            try:
                turns = self.speakers.turns(audio, job.speakers or None, lambda f: progress(f * job.duration), job.cancel.is_set)
            except who.SpeakerError:
                raise MediaError("speakers_failed")
        if self.engine.state != "ready":
            self._stage(job, "loading_model")
            try:
                self.engine.load()
            except Exception as e:
                raise MediaError("gpu_memory" if is_oom(e) else "model_unavailable")
        self._stage(job, "transcribing")
        segments = self.engine.segments(audio, progress, job.cancel.is_set, who.changes(turns or []))
        del audio
        self._stage(job, "generating")
        items = layout.paragraphs(segments, turns, **self.layout)
        if not items:
            raise MediaError("no_speech")
        told = len({p.speaker for p in items})
        note = f"Recording length {layout.clock(job.duration)}" + (f" · {told} speaker{'s' * (told > 1)}" if turns is not None else "")
        results = {"txt": layout.text(items, job.timestamps, **self.layout),
                   "docx": layout.docx(items, storage.result_stem(job.name), job.timestamps, note, **self.layout)}
        for kind, body in results.items():
            tmp = self.dir(job) / "result.tmp"
            tmp.write_bytes(body)
            os.replace(tmp, self.dir(job) / f"result.{kind}")
        source.unlink(missing_ok=True)
        with self.lock:
            if job.cancel.is_set():
                raise Cancelled
            job.reserved = 1_000_000
            job.state, job.ended, job.worker_owned = "completed", time.monotonic(), False
        log.info("job done audio=%.0fs elapsed=%.1fs", job.duration, job.ended - job.started)

    def _finish(self, job, error):
        with self.lock:
            job.state = "cancelled" if job.cancel.is_set() else "failed"
            job.error = error if job.state == "failed" else None
            job.ended, job.worker_owned = time.monotonic(), False
        log.info("job ended state=%s code=%s", job.state, job.error)
