"""
Hourly snapshots: a saved picture of every box's numbers, on its own clock.

Every SNAPSHOT_MINUTES (Railway variable, default 60) — whatever the trading
interval is — while any bot is running, the server records what each dashboard
shows: money, win rates (last 20 and all-time), open trades with live P&L, the
last closed trades, the last cycle's decisions, Ghost Lab / twin books and the
AI spend. Saved to /data/snapshots/YYYY-MM-DD.jsonl and shown at /snapshots.

This is separate from the trade ledger (which records each closed trade): a
snapshot is "what the screen looked like" at that hour, kept forever.
"""
import json
import os
import time
from datetime import datetime, timezone

import trade_ledger

SNAP_DIR = os.path.join(trade_ledger.STORAGE_DIR, 'snapshots')
EVERY_MIN = max(5, int(os.environ.get('SNAPSHOT_MINUTES', '60') or 60))


def _day(ts=None):
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime('%Y-%m-%d')


def box_view(st: dict) -> dict:
    """The parts of a /autotrader/status reply that a screenshot would show."""
    if not isinstance(st, dict):
        return {'error': 'unavailable'}
    a = st.get('all_time') or {}
    hb = st.get('heartbeat') or {}
    pos = []
    for h in (st.get('position_health') or []):
        pos.append({k: h.get(k) for k in ('asset', 'direction', 'entry_price', 'current_price',
                                          'unrealized_pnl_pct', 'unrealized_pnl_usd', 'age_minutes')})
    recent = [{k: t.get(k) for k in ('asset', 'direction', 'entry', 'exit', 'pnl', 'reason', 'ts')}
              for t in (st.get('recent_trades') or [])[-10:]]
    return {
        'status': st.get('status'), 'enabled': st.get('enabled'),
        'ai_mode': st.get('ai_mode'), 'compare_mode': st.get('compare_mode'),
        'engine_mode': st.get('engine_mode'),
        'assets': st.get('assets'), 'interval_minutes': st.get('interval_minutes'),
        'cycles': st.get('total_cycles'), 'trades_opened': st.get('trades_opened'),
        'equity': hb.get('equity'), 'mtm_equity': st.get('mtm_equity'),
        'unrealized': st.get('unrealized_pnl'), 'day_pnl': hb.get('daily_pnl'),
        'win_rate_last20': st.get('win_rate'), 'true_win_rate_last20': st.get('true_win_rate'),
        'win_rate_all_time_real': a.get('win_rate_real'), 'win_rate_all_time_closed': a.get('win_rate_closed'),
        'closed_trades_all_time': a.get('closed_trades'), 'profit_factor': a.get('profit_factor'),
        'expectancy_usd': a.get('expectancy_usd'),
        'open_positions': pos, 'recent_trades': recent,
        'last_cycles': (st.get('cycle_log') or [])[-2:],
    }


def save(snap: dict):
    try:
        os.makedirs(SNAP_DIR, exist_ok=True)
        with open(os.path.join(SNAP_DIR, _day(snap.get('ts')) + '.jsonl'), 'a') as f:
            f.write(json.dumps(snap, default=str) + '\n')
    except Exception as e:
        print(f"⚠ snapshot save failed: {e}")


def days() -> list:
    try:
        return sorted((f[:-6] for f in os.listdir(SNAP_DIR) if f.endswith('.jsonl')), reverse=True)
    except FileNotFoundError:
        return []


def read_day(day: str) -> list:
    out = []
    try:
        for line in open(os.path.join(SNAP_DIR, day + '.jsonl')):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except FileNotFoundError:
        pass
    return out
