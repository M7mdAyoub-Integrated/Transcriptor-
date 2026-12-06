import asyncio
import re
import shutil
from contextlib import asynccontextmanager
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import ClientDisconnect

from . import storage
from .config import EXTENSIONS, Settings
from .jobs import MESSAGES, ApiError, Manager
from .transcription import Engine, MediaError, probe

CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
       "connect-src 'self'; media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def error(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status)


class Guard:
    """Host + Origin validation and security headers (DNS-rebinding / CSRF protection)."""

    def __init__(self, app, settings):
        self.app, self.s = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return
        h = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope["headers"]}
        host, origin = h.get("host", "").lower(), h.get("origin")
        allowed = ({f"http://{x}" for x in self.s.local_hosts} | {f"https://{x}" for x in self.s.allowed_hosts}
                   | set(self.s.allowed_origins))
        blocked = None
        if host not in self.s.local_hosts | set(self.s.allowed_hosts):
            blocked = error(421, "bad_host", "Request refused.")
        elif origin is not None and origin not in allowed:
            blocked = error(403, "bad_origin", "Request refused.")
        elif scope["method"] not in ("GET", "HEAD", "OPTIONS") and origin is None \
                and h.get("sec-fetch-site") in ("cross-site", "same-site"):
            blocked = error(403, "bad_origin", "Request refused.")

        async def secure(message):
            if message["type"] == "http.response.start":
                hd = message["headers"]
                hd += [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                       (b"x-frame-options", b"DENY"), (b"content-security-policy", CSP.encode())]
                if not any(k.lower() == b"cache-control" for k, _ in hd):
                    hd.append((b"cache-control", b"no-store" if scope["path"].startswith("/api/") else b"no-cache"))
            await send(message)
        await (blocked or self.app)(scope, receive, secure)


class Upload:
    """Streaming multipart reader: 'file' goes straight to the private job path; no shared spool files."""

    def __init__(self, boundary, path, limit):
        self.path, self.limit = path, limit
        self.fields, self.filename, self.size, self.done = {}, None, 0, False
        self.fh, self.part, self.seen, self.parts = None, None, set(), 0
        self.parser = MultipartParser(boundary, {
            "on_part_begin": self.begin, "on_part_data": self.data, "on_part_end": self.end,
            "on_header_field": self.hfield, "on_header_value": self.hvalue, "on_header_end": self.hend,
            "on_headers_finished": self.ready, "on_end": self.finish})

    @staticmethod
    def bad():
        return ApiError(400, "bad_request", "The upload was malformed.")

    def begin(self):
        self.parts += 1
        self.headers, self.hf, self.hv, self.hlen, self.part = {}, b"", b"", 0, None

    def _header(self, d, s, e):
        self.hlen += e - s
        if self.hlen > 8192:
            raise self.bad()
        return d[s:e]

    def hfield(self, d, s, e):
        self.hf += self._header(d, s, e)

    def hvalue(self, d, s, e):
        self.hv += self._header(d, s, e)

    def hend(self):
        self.headers[self.hf.lower()] = self.hv
        self.hf = self.hv = b""

    def ready(self):
        _, o = parse_options_header(self.headers.get(b"content-disposition", b""))
        name = o.get(b"name", b"").decode("utf-8", "replace")
        if name in self.seen:
            raise self.bad()
        self.seen.add(name)
        if name == "file" and b"filename" in o:
            self.filename = storage.safe_name(o[b"filename"].decode("utf-8", "replace"))
            if self.filename.rpartition(".")[2].lower() not in EXTENSIONS:
                raise ApiError(415, "unsupported_type", "This file type is not supported.")
            self.fh = open(self.path, "xb")
        elif name in ("consent", "timestamps", "speakers"):
            self.fields[name] = b""
        else:
            raise self.bad()
        self.part = name

    def data(self, d, s, e):
        if self.part == "file":
            self.size += e - s
            if self.size > self.limit:
                raise ApiError(413, "too_large", "This file is larger than the allowed limit.")
            self.fh.write(d[s:e])
        else:
            self.fields[self.part] += d[s:e]
            if len(self.fields[self.part]) > 64:
                raise self.bad()

    def end(self):
        if self.part == "file":
            self.close()

    def finish(self):
        self.done = True

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None


async def receive_upload(request, up, s, m):
    stream, total, checked = request.stream().__aiter__(), 0, 0
    while True:
        try:
            chunk = await asyncio.wait_for(anext(stream), s.upload_idle)
        except StopAsyncIteration:
            break
        except TimeoutError:
            raise ApiError(408, "upload_timeout", "The upload stalled.")
        total += len(chunk)
        if total > s.max_bytes + 65536:
            raise ApiError(413, "too_large", "This file is larger than the allowed limit.")
        if m.stopping:
            raise ApiError(503, "shutting_down", "The service is shutting down.")
        if total - checked > 64_000_000:
            checked = total
            if shutil.disk_usage(s.jobs_dir).free < s.min_free_bytes:
                raise ApiError(507, "disk_low", "Not enough disk space to accept this recording.")
        if not chunk:
            continue
        try:
            await asyncio.to_thread(up.parser.write, chunk)
        except ApiError:
            raise
        except OSError:
            raise ApiError(507, "storage_error", "The recording could not be stored.")
        except Exception:
            raise Upload.bad()
    if not up.done or up.filename is None:
        raise Upload.bad()
    if up.fields.get("consent") != b"true":
        raise ApiError(400, "consent_required", "Please confirm that you may process this recording.")
    if not up.size:
        raise ApiError(400, "empty_file", "This file is empty.")


def options(fields, m):
    """-> (time stamps wanted, speakers: None = do not tell apart, 0 = find out how many, n = that many)"""
    stamps, count = fields.get("timestamps", b"false"), fields.get("speakers", b"off").decode("ascii", "replace")
    if stamps not in (b"true", b"false") or not re.fullmatch("off|auto|[2-8]", count):
        raise Upload.bad()
    if count != "off" and not m.speakers.ready:
        raise ApiError(400, "speakers_unavailable", "Speaker labels are not installed on this server.")
    return stamps == b"true", None if count == "off" else 0 if count == "auto" else int(count)


def create_app(settings=None, engine=None, speakers=None):
    s = settings or Settings()
    m = Manager(s, engine or Engine(), speakers)

    @asynccontextmanager
    async def lifespan(_):
        m.start()
        yield
        await asyncio.to_thread(m.stop)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.manager = m
    validating = asyncio.Semaphore(s.max_receiving)

    @app.exception_handler(ApiError)
    async def api_error(_, e):
        return error(e.status, e.code, e.message)

    @app.exception_handler(404)
    async def not_found(_, e):
        return error(404, "not_found", "Not found.")

    @app.exception_handler(Exception)
    async def unexpected(_, e):
        return error(500, "internal", "Something went wrong. Please try again.")

    def job_for(request, job_id):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        return m.get(job_id, token if scheme.lower() == "bearer" else "")

    @app.get("/config.json")
    async def local_config():
        return {"apiBaseUrl": "", "localSameOrigin": True}

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model": m.engine.state, "ready": m.engine.state == "ready", "accepting": m.accepting(),
                "speakers": m.speakers.ready, "projectTerms": getattr(getattr(m.engine, "project", None), "size", 0),
                "limits": {"maxBytes": s.max_bytes, "maxSeconds": s.max_seconds, "extensions": EXTENSIONS,
                           "resultMinutes": s.result_ttl / 60}}

    @app.post("/api/transcribe")
    async def transcribe(request: Request):
        ctype, opts = parse_options_header(request.headers.get("content-type", ""))
        boundary = opts.get(b"boundary")
        if ctype != b"multipart/form-data" or not boundary or len(boundary) > 200:
            raise Upload.bad()
        length = request.headers.get("content-length", "")
        declared = int(length) if re.fullmatch(r"\d{1,18}", length) else None
        if declared is not None and declared > s.max_bytes + 65536:
            raise ApiError(413, "too_large", "This file is larger than the allowed limit.")
        job, token = await asyncio.to_thread(m.admit, declared)
        path, up, queued = m.dir(job) / "upload", None, False
        try:
            up = Upload(boundary, path, s.max_bytes)
            await receive_upload(request, up, s, m)
            stamps, count = options(up.fields, m)
            async with validating:
                try:
                    duration = await asyncio.to_thread(probe, path, s.max_seconds)
                except MediaError as e:
                    raise ApiError(422, e.code, MESSAGES[e.code])
            m.enqueue(job, up.filename, duration, up.size, stamps, count)
            queued = True
            return JSONResponse({"jobId": job.id, "token": token}, 202)
        except ClientDisconnect:
            return Response(status_code=499)
        finally:
            if not queued:
                if up:
                    up.close()
                m.abort(job)

    @app.get("/api/jobs/{job_id}/status")
    def status(job_id: str, request: Request):
        return m.status(job_for(request, job_id))

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str, request: Request, format: str = "txt"):
        body, name, kind = m.read_result(job_for(request, job_id), format)
        plain = re.sub(r"[^A-Za-z0-9 ._()-]", "_", name)
        return Response(body, media_type=kind, headers={
            "Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(name, safe='')}",
            "Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str, request: Request):
        job = job_for(request, job_id)
        m.cancel(job)
        return m.status(job)

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str, request: Request):
        m.delete(job_for(request, job_id))
        return Response(status_code=204)

    if s.dist.is_dir():
        app.mount("/", StaticFiles(directory=s.dist, html=True))

    if s.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(s.allowed_origins), allow_credentials=False,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"],
                           expose_headers=["Content-Disposition"])
    app.add_middleware(Guard, settings=s)
    return app
