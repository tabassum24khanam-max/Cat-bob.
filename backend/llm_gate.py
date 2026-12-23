"""
One choke point for every LLM call the LIVE backend makes (V3.5 and BOT/HYBRID).
The frozen V2 box is a separate process and never imports this.

What it does
  1. MODE per call (contextvar, so two books can run different modes at once):
       full      -> request untouched (DeepSeek thinking stays ON, as today)
       efficient -> DeepSeek thinking OFF + a low temperature, nothing else changed
       off       -> no LLM call is made at all (a 503 is returned locally)
  2. COST METER: reads DeepSeek's real `usage` from every reply (cache-hit /
     cache-miss input, output, reasoning tokens, finish_reason) and prices it
     with the official peak/off-peak table. Saved to disk, day by day, split by
     mode and by agent.

Only requests to api.deepseek.com are modified or priced. Other providers
(Groq, OpenRouter, ...) pass through untouched and are logged with $0 (price
unknown) so the call counts still show.
"""
import contextvars
import json
import os
import time
from datetime import datetime, timezone

import httpx

import trade_ledger

MODE = contextvars.ContextVar("llm_mode", default="full")
BOOK = contextvars.ContextVar("llm_book", default="main")
ASSET = contextvars.ContextVar("llm_asset", default="")

EFFICIENT_TEMPERATURE = 0.2
# Hard daily spending cap for this server's own AI calls (USD, from the cost meter). When today's
# metered spend reaches it, every further call is refused locally until midnight UTC. 0 = no cap.
# Set Railway variable AI_DAILY_CAP_USD to change it.
DAILY_CAP_USD = float(os.environ.get("AI_DAILY_CAP_USD", "2.0") or 0)
FULL_MIN_MAX_TOKENS = 8000   # room for DeepSeek's thinking + the answer in FULL mode

# Official deepseek prices, USD per 1M tokens: (peak, off-peak)
PRICES = {
    "flash": {"hit": (0.006, 0.003), "miss": (0.30, 0.15), "out": (1.20, 0.60)},
    "pro":   {"hit": (0.044, 0.022), "miss": (1.32, 0.66), "out": (3.96, 1.98)},
}

_stats = {}          # {day: {book|mode|label: {...}}}
_orig_post = None
_state_path = None
_last_save = 0.0


def _is_peak(now=None):
    """Peak = 01-04 and 06-10 UTC, Mon-Fri (Chinese public holidays ignored)."""
    t = datetime.fromtimestamp(now or time.time(), tz=timezone.utc)
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


def price_usd(model, hit, miss, out, now=None):
    tier = PRICES["pro" if "pro" in (model or "") else "flash"]
    i = 0 if _is_peak(now) else 1
    return (hit * tier["hit"][i] + miss * tier["miss"][i] + out * tier["out"][i]) / 1e6


def label_of(payload):
    """Which agent made this call, from its own prompt."""
    msgs = payload.get("messages", []) or []
    sysm = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
    user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    if "JSON array of integers" in sysm:
        return "news_filter"
    if "quantitative trading analyst" in sysm:
        return "quant"
    if "financial news analyst" in sysm:
        return "news"
    if "news check of a trading desk" in sysm:
        return "picks"
    if "Head of an autonomous trading desk" in user:
        return "judge"
    if "final decision agent" in user:
        return "judge_classic"
    if payload.get("max_tokens") == 1:
        return "key_check"
    return "other"


def _is_deepseek(url):
    return "api.deepseek.com" in str(url)


def _day():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def today_usd():
    """Today's spend. Uses ai_guard (every request, every box) when it is running,
    so the cap sees retries, failures and the V2 FROZEN box too."""
    own = sum(b["usd"] for b in _stats.get(_day(), {}).values())
    try:
        import ai_guard
        if ai_guard._dir:
            return max(own, ai_guard.today_usd())
    except Exception:
        pass
    return own


def _bucket(book, mode, label):
    d = _stats.setdefault(_day(), {})
    return d.setdefault(f"{book}|{mode}|{label}", {
        "calls": 0, "in_hit": 0, "in_miss": 0, "out": 0, "reasoning": 0,
        "usd": 0.0, "cut_off": 0, "failed": 0})


def _save(force=False):
    global _last_save
    if not _state_path or (not force and time.time() - _last_save < 15):
        return
    _last_save = time.time()
    try:
        keep = sorted(_stats)[-45:]
        with open(_state_path, "w") as f:
            json.dump({k: _stats[k] for k in keep}, f)
    except Exception:
        pass


def _log_call(book, mode, label, model, usage, finish, ok, deepseek, status, hit=0, miss=0, out=0, reasoning=0, usd=0.0):
    """One line per LLM call on the volume: /data/ai_usage/YYYY-MM-DD.jsonl"""
    now = time.time()
    trade_ledger.log_ai_call({
        "ts": int(now), "book": book, "mode": mode, "agent": label, "asset": ASSET.get(), "model": model,
        "prompt_tokens": int((usage or {}).get("prompt_tokens") or (hit + miss)),
        "input_cached": hit, "input_uncached": miss, "output_tokens": out, "reasoning_tokens": reasoning,
        "finish_reason": finish, "usd": round(usd, 6), "priced": bool(deepseek), "peak_hours": _is_peak(now),
        "ok": ok, "http_status": status,
    })


def record(book, mode, label, model, usage, finish, ok, deepseek, status=None):
    b = _bucket(book, mode, label)
    b["calls"] += 1
    if not ok:
        b["failed"] += 1
        _log_call(book, mode, label, model, usage, finish, False, deepseek, status)
        return
    if finish == "length":
        b["cut_off"] += 1
    usage = usage or {}
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(0, int(usage.get("prompt_tokens") or 0) - hit)
    out = int(usage.get("completion_tokens") or 0)
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    b["in_hit"] += hit
    b["in_miss"] += int(miss)
    b["out"] += out
    b["reasoning"] += reasoning
    usd = price_usd(model, hit, int(miss), out) if deepseek else 0.0
    if deepseek:
        b["usd"] += usd
    _log_call(book, mode, label, model, usage, finish, True, deepseek, 200, hit, int(miss), out, reasoning, usd)
    _save()


async def _gated_post(self, url, *args, **kwargs):
    if "chat/completions" not in str(url):
        return await _orig_post(self, url, *args, **kwargs)

    mode, book = MODE.get(), BOOK.get()
    payload = kwargs.get("json")
    payload = payload if isinstance(payload, dict) else {}
    label = label_of(payload)
    deepseek = _is_deepseek(url)

    if DAILY_CAP_USD > 0 and deepseek and label != "key_check" and today_usd() >= DAILY_CAP_USD:
        _bucket(book, mode, label)["failed"] += 1
        _log_call(book, mode, label, payload.get("model"), None, "blocked_daily_cap", False, deepseek, 503)
        return httpx.Response(503, json={"error": f"daily AI spend cap ${DAILY_CAP_USD:.2f} reached (llm_gate)"},
                              request=httpx.Request("POST", str(url)))

    if mode == "off" and label != "key_check":
        # Hard backstop: AI OFF means no request leaves this server.
        _bucket(book, mode, label)["failed"] += 1
        _log_call(book, mode, label, payload.get("model"), None, "blocked_off", False, deepseek, 503)
        return httpx.Response(503, json={"error": "AI is OFF (llm_gate)"},
                              request=httpx.Request("POST", str(url)))

    if mode == "efficient" and deepseek and payload:
        payload = dict(payload)
        payload["thinking"] = {"type": "disabled"}
        payload.setdefault("temperature", EFFICIENT_TEMPERATURE)
        kwargs["json"] = payload
    elif deepseek and payload and label == "key_check":
        # the 1-token key probe can't finish while thinking: just check the key, no thinking
        payload = dict(payload)
        payload["thinking"] = {"type": "disabled"}
        kwargs["json"] = payload
    elif deepseek and payload and not (payload.get("thinking") or {}).get("type") == "disabled":
        # FULL (thinking ON): DeepSeek counts its hidden thinking inside max_tokens. Live
        # data (Dec 11) showed 5/7 headline-filter, 3/6 news and 2/7 quant answers cut off
        # mid-thought (finish_reason=length) -> paid for, thrown away, analyst "dead".
        # Give room to finish. Billing is per token actually used, so a higher cap does
        # not cost more; it stops paying for broken answers.
        payload = dict(payload)
        payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), FULL_MIN_MAX_TOKENS)
        kwargs["json"] = payload
        # the agents' own 15-30 s time limits were set for short answers; thinking needs longer
        kwargs["timeout"] = httpx.Timeout(connect=15.0, read=180.0, write=15.0, pool=15.0)

    try:
        resp = await _orig_post(self, url, *args, **kwargs)
    except Exception:
        record(book, mode, label, payload.get("model"), None, None, False, deepseek, status="exception")
        raise

    try:
        ok = resp.status_code == 200
        data = resp.json() if ok else {}
        finish = ((data.get("choices") or [{}])[0]).get("finish_reason")
        record(book, mode, label, payload.get("model"), data.get("usage"), finish, ok, deepseek, status=resp.status_code)
    except Exception:
        pass
    return resp


def install(state_dir):
    """Patch httpx once and load saved stats. Idempotent."""
    global _orig_post, _state_path, _stats
    if _orig_post is not None:
        return
    _state_path = os.path.join(state_dir, "ai_cost.json")
    try:
        os.makedirs(state_dir, exist_ok=True)
        if os.path.exists(_state_path):
            _stats = json.load(open(_state_path))
    except Exception:
        _stats = {}
    _orig_post = httpx.AsyncClient.post
    httpx.AsyncClient.post = _gated_post


def summary(day=None):
    """{'day':..., 'by_mode': {mode: {...totals}}, 'by_label': {...}, 'by_book': {...}}"""
    day = day or _day()
    rows = _stats.get(day, {})
    by_mode, by_label, by_book = {}, {}, {}

    def add(d, key, b):
        t = d.setdefault(key, {"calls": 0, "in_hit": 0, "in_miss": 0, "out": 0,
                               "reasoning": 0, "usd": 0.0, "cut_off": 0, "failed": 0})
        for k in t:
            t[k] += b[k]

    for key, b in rows.items():
        book, mode, label = key.split("|")
        add(by_mode, mode, b)
        add(by_label, label, b)
        add(by_book, book, b)
    for d in (by_mode, by_label, by_book):
        for t in d.values():
            t["usd"] = round(t["usd"], 4)
    return {"day": day, "daily_cap_usd": DAILY_CAP_USD, "cap_reached": bool(DAILY_CAP_USD > 0 and today_usd() >= DAILY_CAP_USD),
            "by_mode": by_mode, "by_label": by_label, "by_book": by_book,
            "peak_now": _is_peak(), "days_saved": sorted(_stats)[-7:]}


def totals_all_days():
    out = {}
    for day, rows in _stats.items():
        out[day] = round(sum(b["usd"] for b in rows.values()), 4)
    return out
