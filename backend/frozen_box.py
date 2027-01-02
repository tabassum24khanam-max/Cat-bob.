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
import time
import sys
from pathlib import Path

import httpx
from fastapi import Request, Response

import config
import trade_ledger

FROZEN_COMMIT = "622fdd2"   # the code frozen_v2/ was copied from

ROOT = Path(__file__).resolve().parent.parent
FROZEN_BACKEND = ROOT / "frozen_v2" / "backend"
PORT = int(os.environ.get("FROZEN_PORT", "8101"))
ENABLED = os.environ.get("FROZEN_BOX", "1") != "0" and FROZEN_BACKEND.is_dir()

_WANT_FILE = os.path.join(trade_ledger.STORAGE_DIR, ".frozen_wanted")
# V2 and the app together take up to 700 MB (measured 2 January 2027). Railway's free plan has 500: there V2 would knock over every other bot, again and again.
NEEDS = 900_000_000
LIMITS = ['/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes']     # where a server writes down how much memory it may use
_proc: subprocess.Popen = None
_client: httpx.AsyncClient = None
_HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive",
        "upgrade", "proxy-authorization", "te", "trailer", "content-encoding"}


def _frozen_env() -> dict:
    env = dict(os.environ)
    env.update({k: getattr(config, k) for k in config.KEYS})      # cleaned: a key pasted with quotes works here too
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
    # Count, cap and brake the frozen box's AI requests too (it never imports llm_gate).
    # Done from outside via Python's sitecustomize hook: frozen_v2/ is not edited.
    here = Path(__file__).resolve().parent
    env["PYTHONPATH"] = str(here / "frozen_guard") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["AI_GUARD_FILE"] = str(here / "ai_guard.py")
    env["AI_GUARD_DIR"] = trade_ledger.USAGE_DIR
    env["AI_GUARD_TAG"] = "v2_frozen"
    return env


def _spawn():
    global _proc
    _proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(FROZEN_BACKEND), env=_frozen_env(),
    )
    print(f"🧊 frozen V2 box started (pid {_proc.pid}, port {PORT})")


def server_mb() -> int:
    """How much memory this server may use, in MB. 0 = no limit, or it does not say."""
    for f in LIMITS:
        try:
            n = int(open(f).read())
            return round(n / 1e6) if n < 1e12 else 0
        except Exception:
            pass
    return 0


def why_not() -> str:
    """Why V2 can not run on this server, '' if it can."""
    mb = server_mb()
    return f"V2 needs a server with 1 GB of memory, this one has {mb} MB. It stays off, so it can not stop the other bots." if 0 < mb < NEEDS / 1e6 else ''


def alive() -> bool:
    return _proc is not None and _proc.poll() is None


def wanted() -> bool:
    return os.path.exists(_WANT_FILE)


def _set_wanted(v: bool):
    try:
        if v:
            os.makedirs(os.path.dirname(_WANT_FILE), exist_ok=True)
            open(_WANT_FILE, "w").write(str(int(time.time())))
        elif os.path.exists(_WANT_FILE):
            os.unlink(_WANT_FILE)
    except Exception:
        pass


async def ensure_running(timeout: int = 90) -> bool:
    """Turn the V2 FROZEN box on (it is OFF by default to save Railway memory/CPU) and wait
    until it answers. Remembers that it is wanted, so it comes back after a server restart."""
    global _client
    if not ENABLED or why_not():
        return False
    if _client is None:
        _client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=300.0)
    _set_wanted(True)
    if not alive():
        _spawn()
    for _ in range(timeout * 2):
        try:
            r = await _client.get("/health", timeout=3)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    return False


async def stop_process():
    """Turn the V2 box OFF (frees its memory and loops). Its saved state stays on the volume."""
    global _proc
    _set_wanted(False)
    if alive():
        _proc.terminate()
        for _ in range(40):
            if _proc.poll() is not None:
                break
            await asyncio.sleep(0.25)
        if _proc.poll() is None:
            _proc.kill()
    _proc = None


async def _watchdog():
    """Restart the frozen box if it ever dies while it is wanted (pause so a crash loop can't spin)."""
    while True:
        await asyncio.sleep(30)
        if wanted() and _proc is not None and _proc.poll() is not None:
            print(f"⚠ frozen V2 box exited ({_proc.returncode}); restarting")
            await asyncio.sleep(10)
            _spawn()


async def _ledger_poller():
    """frozen_v2/ cannot be edited, so it cannot write the durable trade ledger itself.
    Every minute, read its closed trades from its own /trade/log endpoint and save any new
    ones to the ledger (box 'v2_frozen'). Entry time / confidence / regime are filled in from
    its forensic open-events when they can be matched; otherwise they stay empty."""
    from trading_engine import ROUND_TRIP_COST_BPS
    from config import get_asset_type
    await asyncio.sleep(75)
    while True:
        try:
            if _client is not None and alive():
                r = await _client.get("/trade/log", params={"limit": 500}, timeout=20)
                trades = r.json().get("trades", []) if r.status_code == 200 else []
                new = [t for t in trades if t.get("id") and not trade_ledger.seen("v2_frozen", t["id"])]
                opens = []
                if new:
                    try:
                        e = await _client.get("/forensic/log", params={"limit": 5000, "type": "trade_open"}, timeout=20)
                        opens = e.json().get("events", []) if e.status_code == 200 else []
                    except Exception:
                        opens = []
                for t in new:
                    direction = t.get("direction")
                    d = 1 if direction == "BUY" else -1
                    entry, exit_ = t.get("entry"), t.get("exit")
                    if not entry or not exit_:
                        continue
                    ret = (exit_ - entry) / entry * d
                    pct = ret * 100 - ROUND_TRIP_COST_BPS.get(get_asset_type(t.get("asset", "")), 6) / 100.0
                    size = None
                    if abs(ret) > 1e-9:
                        size = round((t.get("pnl", 0) + t.get("fee", 0)) / ret, 2)
                    match = None
                    for ev in reversed(opens):
                        dd = ev.get("data", {})
                        if (ev.get("asset") == t.get("asset") and dd.get("direction") == direction
                                and abs((dd.get("entry_price") or 0) - entry) < 1e-9):
                            match = ev
                            break
                    conf = regime = entry_time = None
                    if match:
                        dd = match["data"]
                        conf = dd.get("confidence")
                        entry_time = int(match.get("ts", 0) / 1000) or None
                        regime = (((dd.get("autopsy") or {}).get("quant") or {}).get("inputs_snapshot") or {}).get("regime")
                    trade_ledger.record({
                        "id": t["id"], "box": "v2_frozen", "asset": t.get("asset"), "side": direction,
                        "entry_time": entry_time, "exit_time": t.get("ts"),
                        "entry_price": entry, "exit_price": exit_, "size_usd": size,
                        "pnl_usd": t.get("pnl"), "pnl_pct_net": round(pct, 4), "exit_reason": t.get("reason"),
                        "confidence": conf, "regime": regime, "ai_mode": None,
                        "commit": FROZEN_COMMIT, "source": "poller",
                    })
        except Exception as ex:
            print(f"⚠ frozen ledger poller: {type(ex).__name__}: {str(ex)[:100]}")
        await asyncio.sleep(60)


async def start():
    global _client
    if not ENABLED:
        print("frozen V2 box disabled")
        return
    _client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=300.0)
    if why_not():
        print(why_not())
    elif wanted():        # it was running when the server last stopped: bring it back
        _spawn()
    else:
        print("frozen V2 box is OFF (starts when you press START COMPARISON on Home)")
    asyncio.create_task(_watchdog())
    asyncio.create_task(_ledger_poller())


async def stop():
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
    if _client is not None:
        await _client.aclose()


async def proxy(path: str, request: Request) -> Response:
    if not ENABLED or _client is None:
        return Response("frozen V2 box is disabled", status_code=503)
    if not alive():
        return Response("V2 FROZEN is off. Press START COMPARISON on Home to turn it on.", status_code=503)
    # SECURITY: the frozen app's public /predict lends out the server's AI key to any visitor.
    # frozen_v2/ must not be edited, so refuse those paths here (the frozen bot itself does not use them).
    if os.environ.get("ALLOW_PUBLIC_PREDICT", "") != "1" and path.strip("/").split("?")[0] in (
            "predict", "backtest", "ml/retrain", "ml/sync-and-retrain", "ml/backfill", "ml/train-historical", "retrain"):
        return Response("blocked: this endpoint is disabled on the public server", status_code=403)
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
