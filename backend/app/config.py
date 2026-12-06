"""Runtime settings. Production decoding options live in backend/config.json."""
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Phones: iPhone voice memos are m4a and iPhone videos mov; Android recorders save m4a, 3gp or amr; WhatsApp opus.
EXTENSIONS = ("mp3", "wav", "m4a", "aac", "flac", "ogg", "opus", "amr", "mp4", "mov", "3gp", "mkv", "webm")


def _csv(name):
    return tuple(v.strip().rstrip("/").lower() for v in os.environ.get(name, "").split(",") if v.strip())


def _origins():
    values = _csv("ALLOWED_ORIGINS")
    for v in values:
        if not re.fullmatch(r"https://[a-z0-9.-]+(:\d+)?|http://(localhost|127\.0\.0\.1)(:\d+)?", v):
            raise ValueError(f"ALLOWED_ORIGINS entry is not an exact origin: {v}")
    return values


@dataclass
class Settings:
    runtime: Path = ROOT / "runtime"
    dist: Path = ROOT / "frontend" / "dist"
    port: int = field(default_factory=lambda: int(os.environ.get("PORT", "8080")))
    allowed_origins: tuple = field(default_factory=_origins)
    allowed_hosts: tuple = field(default_factory=lambda: _csv("ALLOWED_HOSTS"))
    max_bytes: int = 2_000_000_000
    max_seconds: float = 4 * 3600
    max_jobs: int = 4  # 1 active + 3 waiting
    max_receiving: int = 2
    max_temp_bytes: int = 8_000_000_000
    min_free_bytes: int = 10_000_000_000
    result_ttl: float = 600
    terminal_ttl: float = 300
    unseen_ttl: float = 120
    abandoned_ttl: float = 1800
    upload_idle: float = 30
    uploads_per_minute: int = 20

    @property
    def jobs_dir(self):
        return self.runtime / "jobs"

    @property
    def local_hosts(self):
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}


def engine_config():
    return json.loads((ROOT / "backend" / "config.json").read_text(encoding="utf-8"))


def full_speed():
    """Windows runs programs that have no window on screen at reduced speed, on the efficiency cores (measured here:
    the same calculation took 4.5 times longer). Opt this process out of that. A process must do it for itself: the
    virtual environment's python.exe is only a launcher, so a handle from the parent reaches the wrong process."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = Throttling(1, 1, 0)  # version 1; control "execution speed"; 0 = never throttle
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))  # 4: power throttling
