import io
import logging
import threading
import time
import wave
import zipfile
from xml.etree import ElementTree

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import storage
from app.config import Settings, _origins
from app.main import create_app
from app.speakers import SpeakerError
from app.transcription import Cancelled, MediaError, decode, probe


class FakeEngine:
    def __init__(self):
        self.state, self.calls, self.active, self.max_active = "not_loaded", 0, 0, 0
        self.gate, self.fail, self.lines, self.order = threading.Event(), None, ["مرحبا hello", "سطر"], []
        self.parts, self.cuts = None, None
        self.gate.set()

    def load(self):
        self.state = "ready"

    def unload(self):
        pass

    def segments(self, audio, progress, should_cancel, cuts=()):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.order.append(len(audio))
        self.cuts = list(cuts)
        try:
            progress(len(audio) / 16000 / 2)
            while not self.gate.wait(0.01):
                if should_cancel():
                    raise Cancelled
            if self.fail:
                raise self.fail
            progress(1e9)
            return self.parts if self.parts is not None else [(0.5, 1.0, self.lines)] if self.lines else []
        finally:
            self.active -= 1


class FakeSpeakers:
    ready = True

    def __init__(self):
        self.found, self.asked, self.fail = [(0.0, 0.7, 5), (0.7, 9.0, 2)], [], None

    def turns(self, audio, count, progress, should_cancel):
        self.asked.append(count)
        progress(0.5)
        if self.fail:
            raise self.fail
        return self.found


def wav(path, seconds=1.0):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.sin(np.arange(int(16000 * seconds)) / 10) * 9000).astype(np.int16).tobytes())
    return path.read_bytes()


@pytest.fixture
def env(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<p>ok")
    s = Settings(runtime=tmp_path / "rt", dist=dist, port=8080, allowed_origins=("https://site.example",),
                 allowed_hosts=("api.example",), min_free_bytes=0)
    e = FakeEngine()
    with TestClient(create_app(s, e, FakeSpeakers()), base_url="http://127.0.0.1:8080") as c:
        yield c, s, e, tmp_path


def post(c, data, name="a.wav", consent="true", fields=None, **kw):
    form = {**({"consent": consent} if consent else {}), **(fields or {})}
    return c.post("/api/transcribe", files={"file": (name, data)}, data=form, **kw)


def document(body):
    """Paragraphs of a Word file as [(style, right-to-left?, text, [(run text, flagged right-to-left?)])]."""
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert z.testzip() is None and {"[Content_Types].xml", "_rels/.rels", "word/styles.xml"} <= set(z.namelist())
        for name in z.namelist():
            ElementTree.fromstring(z.read(name))  # every part is well-formed XML
        root = ElementTree.fromstring(z.read("word/document.xml"))
    out = []
    for p in root.iter(w + "p"):
        style = p.find(f"{w}pPr/{w}pStyle")
        runs = [(r.find(w + "t").text, r.find(f"{w}rPr/{w}rtl") is not None) for r in p.iter(w + "r")]
        out.append((style.get(w + "val") if style is not None else None, p.find(f"{w}pPr/{w}bidi") is not None,
                    "".join(t for t, _ in runs), runs))
    return out


def auth(r):
    j = r.json()
    return f"/api/jobs/{j['jobId']}", {"Authorization": f"Bearer {j['token']}"}


def until(c, url, h, *states, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get(url + "/status", headers=h).json()
        if s["state"] in states:
            return s
        time.sleep(0.02)
    raise AssertionError(s)


def dirs(s):
    return list(s.jobs_dir.iterdir())


def gone(s, n=0):
    end = time.time() + 5
    while time.time() < end and len(dirs(s)) != n:
        time.sleep(0.02)
    assert len(dirs(s)) == n


def test_happy_path_unicode_download_and_cleanup(env):
    c, s, e, tmp = env
    r = post(c, wav(tmp / "x.wav"), "اجتماع meeting.wav")
    assert r.status_code == 202
    url, h = auth(r)
    st = until(c, url, h, "completed")
    assert st["filename"] == "اجتماع meeting.txt" and st["progress"] == 1
    assert sorted(p.name for p in dirs(s)[0].iterdir()) == ["result.docx", "result.txt"]  # source audio already deleted
    d = c.get(url + "/download", headers=h)
    assert d.content == "\ufeffمرحبا hello سطر\r\n".encode()  # no options: plain paragraphs
    assert d.headers["content-type"] == "text/plain; charset=utf-8"
    assert d.headers["cache-control"] == "no-store" and d.headers["x-content-type-options"] == "nosniff"
    cd = d.headers["content-disposition"]
    assert cd.startswith("attachment;") and "filename*=UTF-8''%D8%A7" in cd and cd.isascii()
    assert c.get(url + "/download", headers=h).status_code == 200  # manual retry
    w = c.get(url + "/download?format=docx", headers=h)
    assert w.headers["content-type"].endswith("wordprocessingml.document") and ".docx" in w.headers["content-disposition"]
    assert [(style, rtl, words) for style, rtl, words, _ in document(w.content)] == [
        ("Title", True, "اجتماع meeting"), ("Note", True, "Recording length 00:00:01"), (None, True, "مرحبا hello سطر")]
    assert c.get(url + "/download?format=pdf", headers=h).status_code == 400
    assert e.cuts == [] and c.app.state.manager.speakers.asked == []  # speakers are told apart only on request
    assert c.delete(url, headers=h).status_code == 204
    gone(s)
    assert c.get(url + "/status", headers=h).status_code == 404


def test_time_stamps_and_speakers_on_request(env):
    c, s, e, tmp = env
    who = c.app.state.manager.speakers
    e.parts = [(0.0, 0.6, ["مرحبا hello"]), (0.8, 2.0, ["سطر"]), (62.0, 63.0, ["more"])]
    url, h = auth(post(c, wav(tmp / "x.wav"), fields={"timestamps": "true", "speakers": "auto"}))
    until(c, url, h, "completed")
    assert who.asked == [None] and e.cuts == [0.7]  # the engine cuts its clips where the speaker changes
    assert c.get(url + "/download", headers=h).content.decode("utf-8-sig") == (
        "Speaker 1 [00:00:00]\r\nمرحبا hello\r\n\r\nSpeaker 2 [00:00:00]\r\nسطر\r\n\r\nSpeaker 2 [00:01:02]\r\nmore\r\n")
    doc = document(c.get(url + "/download?format=docx", headers=h).content)
    assert [x[:3] for x in doc[1:]] == [
        ("Note", True, "Recording length 00:00:01 · 2 speakers"), ("Turn", True, "Speaker 1   00:00:00"),
        (None, True, "مرحبا hello"), ("Turn", True, "Speaker 2   00:00:00"), (None, True, "سطر"),
        ("Turn", False, "Speaker 2   00:01:02"), (None, False, "more")]
    assert doc[3][3] == [("مرحبا ", True), ("hello", False)]  # in an Arabic paragraph only the English word runs the other way
    url, h = auth(post(c, wav(tmp / "x.wav"), fields={"speakers": "3"}))
    until(c, url, h, "completed")
    assert who.asked[-1] == 3
    assert c.get(url + "/download", headers=h).content.decode("utf-8-sig").startswith("Speaker 1\r\nمرحبا hello\r\n\r\nSpeaker 2\r\n")


def test_bad_options_and_speaker_failures(env):
    c, s, e, tmp = env
    who, data = c.app.state.manager.speakers, wav(tmp / "x.wav")
    for fields in ({"timestamps": "yes"}, {"speakers": "9"}, {"speakers": "1"}, {"speakers": "many"}, {"format": "docx"}):
        assert post(c, data, fields=fields).status_code == 400
    who.ready = False
    assert post(c, data, fields={"speakers": "2"}).json()["error"]["code"] == "speakers_unavailable"
    assert c.get("/api/health").json()["speakers"] is False
    assert post(c, data, fields={"speakers": "off", "timestamps": "false"}).status_code == 202  # still usable without
    who.ready, who.fail = True, SpeakerError()
    url, h = auth(post(c, data, fields={"speakers": "2"}))
    assert until(c, url, h, "failed")["error"]["code"] == "speakers_failed"
    who.fail = Cancelled()
    url, h = auth(post(c, data, fields={"speakers": "2"}))
    assert until(c, url, h, "failed", "cancelled")["state"] == "failed"  # nobody cancelled: reported as a failure
    gone(s, 1)  # only the job that completed keeps its results


def test_token_isolation(env):
    c, s, e, tmp = env
    data = wav(tmp / "x.wav")
    a, ha = auth(post(c, data))
    b, hb = auth(post(c, data))
    until(c, a, ha, "completed")
    missing = c.get("/api/jobs/00000000-0000-4000-8000-000000000000/status", headers=ha)
    for h in ({}, hb, {"Authorization": "Bearer x"}, {"Authorization": "Basic x"}):
        for m, p in (("GET", "/status"), ("GET", "/download"), ("POST", "/cancel"), ("DELETE", "")):
            r = c.request(m, a + p, headers=h)
            assert r.status_code == 404 and r.json() == missing.json()
    assert c.get("/api/jobs").status_code == 404
    assert c.get(a + "/download", headers=ha).status_code == 200


@pytest.mark.parametrize("name,data,consent,status", [
    ("a.exe", b"x", "true", 415), ("a.wav", b"", "true", 400), ("a.mp3", b"not audio at all" * 50, "true", 422),
    ("a.wav", b"#EXTM3U\n#EXTINF:1,\nfile:///c:/x.wav\n", "true", 422), ("a.wav", b"x", None, 400), ("a.wav", b"x", "no", 400)])
def test_rejections_leave_nothing(env, name, data, consent, status):
    c, s, e, _ = env
    r = post(c, data, name, consent)
    assert r.status_code == status and set(r.json()["error"]) == {"code", "message"}
    assert not dirs(s) and not c.app.state.manager.jobs


def test_oversize_declared_and_chunked(env):
    c, s, e, tmp = env
    s.max_bytes = 10_000
    assert post(c, b"x" * 90_000).status_code == 413
    s.max_bytes = 100_000

    def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
        for _ in range(40):
            yield b"x" * 4000
        yield b"\r\n--b--\r\n"
    r = c.post("/api/transcribe", content=body(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413 and not dirs(s) and not c.app.state.manager.jobs


def test_malformed_and_partial_multipart(env):
    c, s, e, _ = env
    H = {"Content-Type": "multipart/form-data; boundary=b"}
    part = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
    for body in (b"junk", part + b"half", part + b"x\r\n" + part + b"y\r\n--b--\r\n"):
        assert c.post("/api/transcribe", content=body, headers=H).status_code == 400
    assert c.post("/api/transcribe", content=b"x").status_code == 400
    assert not dirs(s) and not c.app.state.manager.jobs


def test_duration_limits_and_decode(env):
    c, s, e, tmp = env
    p = tmp / "l.wav"
    data = wav(p, 3)
    assert len(decode(p, 10)) == 48000
    with pytest.raises(MediaError, match="too_long"):
        decode(p, 2)
    with pytest.raises(Cancelled):
        decode(p, 10, lambda: True)
    s.max_seconds = 2
    assert post(c, data).json()["error"]["code"] == "too_long"


def test_video_without_audio_rejected(tmp_path):
    import av
    p = tmp_path / "v.mp4"
    with av.open(str(p), "w") as o:
        v = o.add_stream("mpeg4", rate=10)
        v.width = v.height = 64
        v.pix_fmt = "yuv420p"
        for _ in range(5):
            o.mux(v.encode(av.VideoFrame(64, 64, "yuv420p")))
        o.mux(v.encode(None))
    with pytest.raises(MediaError, match="no_audio"):
        probe(p, 100)


@pytest.mark.parametrize("ext,codec", [("mp3", "libmp3lame"), ("m4a", "aac"), ("aac", "aac"), ("flac", "flac"), ("ogg", "libopus"),
                                       ("opus", "libopus"), ("mp4", "aac"), ("mkv", "aac"), ("webm", "libopus"),
                                       ("mov", "aac"), ("3gp", "aac")])
def test_formats_decode(tmp_path, ext, codec):
    import av
    p = tmp_path / f"a.{ext}"
    with av.open(str(p), "w", format={"m4a": "ipod", "aac": "adts", "mkv": "matroska"}.get(ext)) as o:
        st = o.add_stream(codec, rate=48000)
        st.layout = "mono"
        rs = av.AudioResampler(format=st.format, layout="mono", rate=48000, frame_size=st.codec_context.frame_size or 1024)
        f = av.AudioFrame.from_ndarray((np.sin(np.arange(96000) / 20) * 9000).astype(np.int16)[None], "s16", "mono")
        f.sample_rate = 48000
        for x in rs.resample(f):
            o.mux(st.encode(x))
        o.mux(st.encode(None))
    probe(p, 100)
    assert 1.8 < len(decode(p, 100)) / 16000 < 2.3


def test_amr_decodes(tmp_path):
    """Some Android recorders save AMR (narrowband, 8 kHz). There is no AMR encoder here, so the file is made by hand:
    the "#!AMR" header, then 100 frames of 20 ms in mode 7 (12.2 kbit/s), each a one-byte header and 31 data bytes."""
    p = tmp_path / "a.amr"
    p.write_bytes(b"#!AMR\n" + (bytes([0x3C]) + bytes(31)) * 100)
    probe(p, 100)
    assert 1.8 < len(decode(p, 100)) / 16000 < 2.3


def test_fifo_single_worker_queue_bound_and_cancel(env):
    c, s, e, tmp = env
    e.gate.clear()
    jobs = [auth(post(c, wav(tmp / "x.wav", 1 + i))) for i in range(4)]
    st = until(c, *jobs[0], "transcribing")
    assert 0 < st["progress"] < 1 and st["elapsedSeconds"] is not None
    assert [c.get(u + "/status", headers=h).json()["queuePosition"] for u, h in jobs[1:]] == [1, 2, 3]
    assert c.get("/api/health").json()["accepting"] is False
    r = post(c, wav(tmp / "x.wav"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "busy"
    u, h = jobs[1]
    assert c.get(u + "/download", headers=h).status_code == 409
    assert c.post(u + "/cancel", headers=h).json()["state"] == "cancelled"
    assert c.post(u + "/cancel", headers=h).json()["state"] == "cancelled"  # idempotent
    assert c.get(jobs[2][0] + "/status", headers=jobs[2][1]).json()["queuePosition"] == 1
    gone(s, 3)
    e.gate.set()
    for x in (0, 2, 3):
        until(c, *jobs[x], "completed")
    assert e.max_active == 1 and e.order == [16000, 48000, 64000]


def test_cancel_active_and_delete_active(env):
    c, s, e, tmp = env
    e.gate.clear()
    u, h = auth(post(c, wav(tmp / "x.wav")))
    until(c, u, h, "transcribing")
    c.post(u + "/cancel", headers=h)
    until(c, u, h, "cancelled")
    gone(s)
    u, h = auth(post(c, wav(tmp / "x.wav")))
    until(c, u, h, "transcribing")
    c.delete(u, headers=h)
    gone(s)
    e.gate.set()
    u, h = auth(post(c, wav(tmp / "x.wav")))
    until(c, u, h, "completed")


def test_worker_failure_recovers_without_leaking(env, caplog):
    c, s, e, tmp = env
    caplog.set_level(logging.DEBUG)
    e.fail = RuntimeError("secret path C:/x اجتماع")
    u, h = auth(post(c, wav(tmp / "x.wav"), "confidential.wav"))
    st = until(c, u, h, "failed")
    assert st["error"]["code"] == "transcription_failed" and "secret" not in str(st)
    gone(s)
    e.fail, e.lines = None, []
    u2, h2 = auth(post(c, wav(tmp / "x.wav")))
    assert until(c, u2, h2, "failed")["error"]["code"] == "no_speech"
    e.lines = ["SPOKEN"]
    u3, h3 = auth(post(c, wav(tmp / "x.wav")))
    until(c, u3, h3, "completed")
    ours = " ".join(r.getMessage() for r in caplog.records if r.name == "app")
    for secret in ("secret", "confidential", "SPOKEN", h["Authorization"][7:]):
        assert secret not in ours


def test_expiry_abandonment_and_lease(env):
    c, s, e, tmp = env
    m = c.app.state.manager
    u, h = auth(post(c, wav(tmp / "x.wav")))
    until(c, u, h, "completed")
    job = m.jobs[u.rsplit("/", 1)[1]]
    job.leases = 1  # a download in progress
    job.ended -= s.result_ttl + 1
    assert c.get(u + "/download", headers=h).status_code == 410
    m.sweep(job)
    assert len(dirs(s)) == 1
    job.leases = 0
    m.sweep(job)
    assert not dirs(s)
    assert c.get(u + "/status", headers=h).json()["state"] == "expired"
    job.ended -= s.terminal_ttl + 1
    m.sweep(job)
    assert job.id not in m.jobs
    e.gate.clear()
    u, h = auth(post(c, wav(tmp / "x.wav")))
    job = m.jobs[u.rsplit("/", 1)[1]]
    job.created -= s.unseen_ttl + 1
    m.sweep(job)
    gone(s)


def test_storage_disk_and_rate_bounds(env):
    c, s, e, tmp = env
    data = wav(tmp / "x.wav")
    s.max_temp_bytes = 1000
    assert post(c, data).json()["error"]["code"] == "storage_full"
    s.max_temp_bytes, s.min_free_bytes = 10 ** 10, 10 ** 18
    assert post(c, data).status_code == 507
    s.min_free_bytes, s.uploads_per_minute = 0, 1
    assert post(c, data).status_code == 202
    assert post(c, data).status_code == 429


def test_restart_cleanup_is_contained(tmp_path):
    root, keep = tmp_path / "jobs", tmp_path / "outside"
    keep.mkdir()
    (keep / "f").write_text("x")
    stale = root / "00000000-0000-4000-8000-000000000001"
    stale.mkdir(parents=True)
    (stale / "upload").write_text("x")
    (root / "notours").mkdir()
    import _winapi
    junction = root / "00000000-0000-4000-8000-000000000002"
    _winapi.CreateJunction(str(keep), str(junction))
    storage.clean_stale(root)
    assert not stale.exists() and (root / "notours").exists() and (keep / "f").exists()
    with pytest.raises(ValueError):
        storage.remove_job_dir(root, "../outside")


def test_host_and_origin(env):
    c, s, e, tmp = env
    assert c.get("/api/health", headers={"Host": "evil.example"}).status_code == 421
    assert c.get("/api/health", headers={"Host": "api.example"}).status_code == 200
    data = wav(tmp / "x.wav")
    for o in ("https://evil.example", "null", "http://site.example", "https://site.example.evil"):
        assert post(c, data, headers={"Origin": o}).status_code == 403
    assert post(c, data, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert post(c, data, headers={"Origin": "http://127.0.0.1:8080"}).status_code == 202
    r = post(c, data, headers={"Origin": "https://site.example"})
    assert r.status_code == 202 and r.headers["access-control-allow-origin"] == "https://site.example"
    assert "Content-Disposition" in r.headers["access-control-expose-headers"]
    assert "access-control-allow-credentials" not in r.headers
    pre = {"Access-Control-Request-Method": "DELETE", "Access-Control-Request-Headers": "authorization"}
    ok = c.options("/api/jobs/x", headers={"Origin": "https://site.example", **pre})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "https://site.example"
    assert "access-control-allow-origin" not in c.options("/api/jobs/x", headers={"Origin": "https://evil.example", **pre}).headers


def test_origin_config_rejects_wildcards(monkeypatch):
    for bad in ("*", "http://site.example", "https://site.example/path", "https://*.example"):
        monkeypatch.setenv("ALLOWED_ORIGINS", bad)
        with pytest.raises(ValueError):
            _origins()


def test_static_exposure_and_headers(env):
    c, s, e, tmp = env
    s.runtime.joinpath("app.log").write_text("x")
    r = c.get("/")
    assert r.text == "<p>ok" and "default-src 'none'" in r.headers["content-security-policy"]
    assert c.get("/config.json").json() == {"apiBaseUrl": "", "localSameOrigin": True}
    for p in ("/docs", "/openapi.json", "/runtime/app.log", "/../rt/app.log", "/%2e%2e/rt/app.log", "/..%5crt%5capp.log",
              "/project/report.docx", "/../project/report.docx"):
        assert c.get(p).status_code == 404
    health = c.get("/api/health").json()
    assert set(health) == {"status", "model", "ready", "accepting", "speakers", "projectTerms", "limits"}
    assert health["projectTerms"] == 0  # a number only: the project's documents and terms are never served


@pytest.mark.parametrize("raw,safe,out", [
    ("..\\..\\a.wav", "a.wav", "a.txt"), ("/etc/مقابلة.mp3", "مقابلة.mp3", "مقابلة.txt"), ("a\r\nb\u202e.wav", "ab.wav", "ab.txt"),
    ("con.wav", "con.wav", "_con.txt"), ("", "recording", "recording.txt"), ("x" * 400 + ".wav", "x" * 140 + ".wav", "x" * 140 + ".txt")])
def test_names(raw, safe, out):
    assert storage.safe_name(raw) == safe and storage.result_name(safe) == out


def test_wav_with_non_utf8_tags(tmp_path):
    p = tmp_path / "t.wav"
    data = wav(p)
    tag = b"LIST\x10\x00\x00\x00INFOINAM\x04\x00\x00\x00\xe3\xd1\xcd\x00"
    p.write_bytes(data[:4] + (len(data) - 8 + len(tag)).to_bytes(4, "little") + data[8:12] + tag + data[12:])
    assert probe(p, 10) and len(decode(p, 10)) == 16000
