"""
AI guard: the lowest-level counter and brake for every AI request, in EVERY process
(the live box imports it; the frozen V2 box gets it through frozen_guard/sitecustomize.py,
so frozen_v2/ itself is never edited).

It sits on httpx's `send`, which every post/request/stream goes through, so it sees
each real HTTP attempt: retries, fallbacks, failures and requests that raise.

  1. COUNT: one line per attempt in <dir>/raw-YYYY-MM-DD.jsonl (append-only, shared by
     all processes). Tokens and $ are read from DeepSeek's own `usage` in the reply.
  2. CAP: when today's spend of ALL processes together reaches AI_DAILY_CAP_USD,
     no request leaves the server (local 503).
  3. BRAKE: on "no money / bad key" (DeepSeek 402 or 401, OpenAI 401 or 429
     insufficient_quota) that provider is blocked for BRAKE_MINUTES in all processes.
     After that one request may try again. A small key-check probe (max_tokens 1)
     always passes, so /keys/health can tell when the key is topped up; a 200 from
     the provider lifts the brake at once.

Blocked requests come back as HTTP 503 with header x-ai-guard, never reach the
provider and cost nothing. This file imports only the standard library and httpx.
"""
import json
import os
import threading
import time
from datetime import datetime, timezone

import httpx

DAILY_CAP_USD = float(os.environ.get("AI_DAILY_CAP_USD", "2.0") or 0)
BRAKE_MINUTES = float(os.environ.get("AI_BRAKE_MINUTES", "30") or 30)

PRICES = {   # USD per 1M tokens: (peak, off-peak)
    "flash": {"hit": (0.006, 0.003), "miss": (0.30, 0.15), "out": (1.20, 0.60)},
    "pro":   {"hit": (0.044, 0.022), "miss": (1.32, 0.66), "out": (3.96, 1.98)},
}

_dir = None
_tag = "live"
_lock = threading.Lock()
_orig_async_send = None
_orig_sync_send = None
_scan = {"day": None, "offset": 0, "rows": []}
_scan_ts = 0.0
_brake_cache = {"ts": 0.0, "data": {}}
on_brake = None          # optional callback(provider, status, text) set by the live box


def _now():
    return time.time()


def _day(t=None):
    return datetime.fromtimestamp(t or _now(), tz=timezone.utc).strftime("%Y-%m-%d")


def _is_peak(t=None):
    d = datetime.fromtimestamp(t or _now(), tz=timezone.utc)
    return d.weekday() < 5 and (1 <= d.hour < 4 or 6 <= d.hour < 10)


def price_usd(model, hit, miss, out, t=None):
    tier = PRICES["pro" if "pro" in (model or "") else "flash"]
    i = 0 if _is_peak(t) else 1
    return (hit * tier["hit"][i] + miss * tier["miss"][i] + out * tier["out"][i]) / 1e6


def provider_of(url):
    u = str(url)
    if "chat/completions" not in u and "/v1/messages" not in u and "/completions" not in u:
        return None
    if "api.deepseek.com" in u:
        return "deepseek"
    if "api.openai.com" in u:
        return "openai"
    ds = os.environ.get("DEEPSEEK_CHAT_URL", "")
    if ds and u.startswith(ds.split("/chat/")[0]) and "127.0.0.1:9" not in ds:
        return "deepseek"
    return "other"


# ── shared files ────────────────────────────────────────────────────────────
def _raw_path(day=None):
    return os.path.join(_dir, f"raw-{day or _day()}.jsonl")


def _brake_path():
    return os.path.join(_dir, "brake.json")


def _append(row):
    if not _dir:
        return
    try:
        line = json.dumps(row, separators=(",", ":")) + "\n"
        with _lock, open(_raw_path(), "a") as f:
            f.write(line)
    except Exception:
        pass


def _rows_today():
    """All processes' rows for today, read incrementally (cached ~5 s)."""
    global _scan_ts
    if not _dir:
        return []
    day = _day()
    with _lock:
        if _scan["day"] != day:
            _scan.update(day=day, offset=0, rows=[])
        if _now() - _scan_ts < 5:
            return _scan["rows"]
        _scan_ts = _now()
        try:
            with open(_raw_path(day)) as f:
                f.seek(_scan["offset"])
                chunk = f.read()
            done = chunk.rfind("\n") + 1      # only whole lines
            for ln in chunk[:done].splitlines():
                try:
                    _scan["rows"].append(json.loads(ln))
                except Exception:
                    pass
            _scan["offset"] += len(chunk[:done].encode())
        except FileNotFoundError:
            pass
        except Exception:
            pass
        return _scan["rows"]


def today_usd():
    return sum(r.get("usd", 0) for r in _rows_today())


def _brakes():
    if not _dir:
        return {}
    if _now() - _brake_cache["ts"] < 2:
        return _brake_cache["data"]
    try:
        data = json.load(open(_brake_path()))
    except Exception:
        data = {}
    _brake_cache.update(ts=_now(), data=data)
    return data


def _set_brake(provider, until, why):
    if not _dir:
        return
    try:
        with _lock:
            try:
                data = json.load(open(_brake_path()))
            except Exception:
                data = {}
            if until:
                data[provider] = {"until": until, "why": why, "set_at": int(_now()), "by": _tag}
            else:
                data.pop(provider, None)
            tmp = _brake_path() + f".{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, _brake_path())
        _brake_cache.update(ts=_now(), data=data)
    except Exception:
        pass


def brake_status():
    now = _now()
    return {p: {**v, "minutes_left": round((v["until"] - now) / 60, 1)}
            for p, v in _brakes().items() if v.get("until", 0) > now}


def clear_brake(provider=None):
    for p in ([provider] if provider else list(_brakes())):
        _set_brake(p, 0, "")


# ── the hook ────────────────────────────────────────────────────────────────
def _body(request):
    try:
        return json.loads(request.content or b"{}")
    except Exception:
        return {}


def _is_probe(body):
    return body.get("max_tokens") == 1


def _blocked(request, provider, why, body):
    _append({"ts": int(_now()), "box": _tag, "prov": provider, "model": body.get("model"),
             "status": "blocked", "why": why, "usd": 0})
    return httpx.Response(503, headers={"x-ai-guard": "blocked"},
                          json={"error": {"message": f"blocked by ai_guard: {why}"}},
                          request=request)


def _precheck(request):
    """Returns (provider, body, blocked_response_or_None)."""
    provider = provider_of(request.url)
    if not provider:
        return None, None, None
    body = _body(request)
    if _is_probe(body):
        return provider, body, None
    b = _brakes().get(provider)
    if b and b.get("until", 0) > _now():
        return provider, body, _blocked(request, provider, f"{provider} brake on ({b.get('why')})", body)
    if DAILY_CAP_USD > 0 and provider == "deepseek" and today_usd() >= DAILY_CAP_USD:
        return provider, body, _blocked(request, provider, f"daily AI cap ${DAILY_CAP_USD:.2f} reached", body)
    return provider, body, None


def _after(provider, body, resp=None, exc=None, t0=None):
    now = _now()
    row = {"ts": int(now), "box": _tag, "prov": provider, "model": body.get("model"),
           "ms": int((now - (t0 or now)) * 1000), "usd": 0}
    if exc is not None:
        row.update(status="error", err=type(exc).__name__)
        _append(row)
        return
    row["status"] = resp.status_code
    if resp.status_code == 200:
        try:
            data = resp.json()
            u = data.get("usage") or {}
            hit = int(u.get("prompt_cache_hit_tokens") or 0)
            miss = u.get("prompt_cache_miss_tokens")
            miss = int(miss if miss is not None else max(0, int(u.get("prompt_tokens") or 0) - hit))
            out = int(u.get("completion_tokens") or 0)
            row.update(hit=hit, miss=miss, out=out,
                       finish=((data.get("choices") or [{}])[0]).get("finish_reason"))
            if provider == "deepseek":
                row["usd"] = round(price_usd(body.get("model"), hit, miss, out, now), 6)
        except Exception:
            pass
        if provider in _brakes():
            _set_brake(provider, 0, "")      # money is back: lift the brake
    else:
        try:
            txt = resp.text[:300]
        except Exception:
            txt = ""
        row["err"] = txt[:160]
        no_money = (resp.status_code in (401, 402) or
                    (provider == "openai" and resp.status_code == 429 and "insufficient_quota" in txt))
        if no_money and provider in ("deepseek", "openai"):
            why = f"HTTP {resp.status_code} {'no balance' if resp.status_code != 401 else 'bad key'}"
            _set_brake(provider, now + BRAKE_MINUTES * 60, why)
            print(f"🛑 AI GUARD [{_tag}]: {provider} said {why} -> no more {provider} requests "
                  f"for {BRAKE_MINUTES:.0f} min (all boxes)", flush=True)
            if on_brake:
                try:
                    on_brake(provider, resp.status_code, txt)
                except Exception:
                    pass
    _append(row)


async def _guarded_async_send(self, request, *args, **kwargs):
    provider, body, blocked = _precheck(request)
    if not provider:
        return await _orig_async_send(self, request, *args, **kwargs)
    if blocked is not None:
        return blocked
    t0 = _now()
    try:
        resp = await _orig_async_send(self, request, *args, **kwargs)
    except Exception as e:
        _after(provider, body, exc=e, t0=t0)
        raise
    if not kwargs.get("stream"):
        try:
            await resp.aread()
        except Exception:
            pass
    _after(provider, body, resp=resp, t0=t0)
    return resp


def _guarded_sync_send(self, request, *args, **kwargs):
    provider, body, blocked = _precheck(request)
    if not provider:
        return _orig_sync_send(self, request, *args, **kwargs)
    if blocked is not None:
        return blocked
    t0 = _now()
    try:
        resp = _orig_sync_send(self, request, *args, **kwargs)
    except Exception as e:
        _after(provider, body, exc=e, t0=t0)
        raise
    if not kwargs.get("stream"):
        try:
            resp.read()
        except Exception:
            pass
    _after(provider, body, resp=resp, t0=t0)
    return resp


def install(state_dir, tag="live"):
    """Patch httpx once. Idempotent."""
    global _dir, _tag, _orig_async_send, _orig_sync_send
    _dir, _tag = state_dir, tag
    try:
        os.makedirs(state_dir, exist_ok=True)
    except Exception:
        pass
    if _orig_async_send is None:
        _orig_async_send = httpx.AsyncClient.send
        httpx.AsyncClient.send = _guarded_async_send
        _orig_sync_send = httpx.Client.send
        httpx.Client.send = _guarded_sync_send


def is_guard_block(resp) -> bool:
    try:
        return bool(resp.headers.get("x-ai-guard"))
    except Exception:
        return False


def summary(day=None):
    """Every attempt today, all boxes: by box and by hour (UTC)."""
    day = day or _day()
    if day == _day():
        rows = list(_rows_today())
    else:
        rows = []
        try:
            for ln in open(_raw_path(day)):
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        except Exception:
            pass

    def blank():
        return {"requests_sent": 0, "ok": 0, "failed": 0, "blocked_locally": 0,
                "in_hit": 0, "in_miss": 0, "out": 0, "usd": 0.0}
    by_box, by_hour, tot = {}, {}, blank()
    for r in rows:
        hour = datetime.fromtimestamp(r.get("ts", 0), tz=timezone.utc).strftime("%H:00")
        for t in (tot, by_box.setdefault(f"{r.get('box')}/{r.get('prov')}", blank()),
                  by_hour.setdefault(hour, blank())):
            if r.get("status") == "blocked":
                t["blocked_locally"] += 1
                continue
            t["requests_sent"] += 1
            if r.get("status") == 200:
                t["ok"] += 1
            else:
                t["failed"] += 1
            t["in_hit"] += r.get("hit", 0)
            t["in_miss"] += r.get("miss", 0)
            t["out"] += r.get("out", 0)
            t["usd"] += r.get("usd", 0)
    for t in [tot, *by_box.values(), *by_hour.values()]:
        t["usd"] = round(t["usd"], 4)
        n = t["ok"]
        t["avg_tokens_per_ok_request"] = round((t["in_hit"] + t["in_miss"] + t["out"]) / n) if n else 0
    return {"day": day, "daily_cap_usd": DAILY_CAP_USD, "all_boxes": tot, "by_box": by_box,
            "by_hour_utc": dict(sorted(by_hour.items())), "brakes": brake_status()}
