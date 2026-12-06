"""Starts exactly one server process. Stop gracefully by creating runtime/stop.request (see scripts/stop.ps1)."""
import asyncio
import json
import logging
import msvcrt
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ["HF_HUB_OFFLINE"] = "1"  # no runtime network dependency
import psutil
import uvicorn

from app.config import Settings, full_speed
from app.main import create_app


def main():
    full_speed()  # the server has no window, and Windows would otherwise run it on the efficiency cores
    s = Settings()
    s.runtime.mkdir(exist_ok=True)
    lock = open(s.runtime / "instance.lock", "a+b")
    try:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("Integrated Transcription is already running.")
        return 3
    handler = RotatingFileHandler(s.runtime / "app.log", maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("app").addHandler(handler)
    logging.getLogger("app").setLevel(logging.INFO)
    logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)  # tracebacks may carry user data
    logging.getLogger("uvicorn.error").addHandler(handler)
    stop, info = s.runtime / "stop.request", s.runtime / "instance.json"
    stop.unlink(missing_ok=True)
    info.write_text(json.dumps({"pid": os.getpid(), "created": psutil.Process().create_time(), "port": s.port,
                                "url": f"http://127.0.0.1:{s.port}"}))
    server = uvicorn.Server(uvicorn.Config(
        create_app(s), host="127.0.0.1", port=s.port, access_log=False, log_config=None,
        server_header=False, proxy_headers=False, ws="none", timeout_graceful_shutdown=20))

    async def serve():
        async def watch():
            while not server.should_exit:
                server.should_exit = stop.exists()
                await asyncio.sleep(0.5)
        task = asyncio.create_task(watch())
        await server.serve()
        task.cancel()
    try:
        asyncio.run(serve())
    finally:
        info.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)
    return 0 if server.started else 1


if __name__ == "__main__":
    sys.exit(main())
