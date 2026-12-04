"""
The FROZEN V2 box.

`frozen_v2/` in the repo root is a physical copy of the original V3 code (git
commit 622fdd2, Aug 1) -- the version that was posting the 80%+ results. It is
NOT edited as the live code evolves: all experiments go into backend/ (V3.5).

This module runs that copy as its own process (its own port, its own saved
state, its own paper book, its own AI loop) and passes requests for /v2o/* to
it, so both versions run side by side on the same deploy:

    /bot        -> V3.5  (live code, experiments happen here)
    /v2o/bot    -> V2    (frozen original V3)

Only a handful of lines in the copy differ from commit 622fdd2 (state
directory, API base path, nav links); frozen_v2/verify_frozen.py prints them.
"""
import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from fastapi import Request, Response

ROOT = Path(__file__).resolve().parent.parent
FROZEN_BACKEND = ROOT / "frozen_v2" / "backend"
PORT = int(os.environ.get("FROZEN_PORT", "8101"))
ENABLED = os.environ.get("FROZEN_BOX", "1") != "0" and FROZEN_BACKEND.is_dir()

_proc: subprocess.Popen = None
_client: httpx.AsyncClient = None
_HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive",
        "upgrade", "proxy-authorization", "te", "trailer", "content-encoding"}


def _frozen_env() -> dict:
    env = dict(os.environ)
    env["PORT"] = str(PORT)
    # Own saved state / ML models. With a /data volume (Railway) the live box owns
    # /data, so the frozen box gets its own subfolder; without one, the copy's own
    # code folder is already separate.
    if os.path.isdir("/data"):
        d = Path("/data/v2_frozen")
        (d / "ml_models").mkdir(parents=True, exist_ok=True)
        env["ULTRAMAX_DATA_DIR"] = str(d)
        # first launch: start from the models the live box already trained
        for src in Path("/data/ml_models").glob("*.pkl.gz"):
            dst = d / "ml_models" / src.name
            if not dst.exists():
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    pass
    # Two boxes must not both ping the same Telegram chat with look-alike alerts.
    env["TELEGRAM_BOT_TOKEN"] = ""
    return env


def _spawn():
    global _proc
    _proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(FROZEN_BACKEND), env=_frozen_env(),
    )
    print(f"🧊 frozen V2 box started (pid {_proc.pid}, port {PORT})")


async def _watchdog():
    """Restart the frozen box if it ever dies (with a pause so a crash loop can't spin)."""
    while True:
        await asyncio.sleep(30)
        if _proc is not None and _proc.poll() is not None:
            print(f"⚠ frozen V2 box exited ({_proc.returncode}); restarting")
            await asyncio.sleep(10)
            _spawn()


async def start():
    global _client
    if not ENABLED:
        print("frozen V2 box disabled")
        return
    _client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=300.0)
    _spawn()
    asyncio.create_task(_watchdog())


async def stop():
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
    if _client is not None:
        await _client.aclose()


async def proxy(path: str, request: Request) -> Response:
    if not ENABLED or _client is None:
        return Response("frozen V2 box is disabled", status_code=503)
    try:
        r = await _client.request(
            request.method, "/" + path,
            params=request.query_params,
            content=await request.body(),
            headers={k: v for k, v in request.headers.items() if k.lower() not in _HOP},
        )
    except httpx.ConnectError:
        return Response("frozen V2 box is starting up -- retry in a few seconds", status_code=503)
    return Response(content=r.content, status_code=r.status_code,
                    headers={k: v for k, v in r.headers.items() if k.lower() not in _HOP},
                    media_type=r.headers.get("content-type"))
