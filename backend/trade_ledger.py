"""
Durable record of every closed paper trade, for every box.

One JSON line per closed trade, in /data/trades/YYYY-MM-DD.jsonl (UTC day of the
exit). /data is the Railway volume: if it is mounted, deploys and restarts never
touch these files. If it is NOT mounted, this falls back to backend/data/trades
(which a deploy wipes) and /storage/status says so loudly.

Boxes:  v35 (main book)  |  v35_shadow (FULL-vs-EFFICIENT compare book)
        botv2 (BOT/HYBRID)  |  v2_frozen (collected by frozen_box.py's poller,
        because frozen_v2/ must not be edited)
        v35_ghost_unanimous | v35_ghost_confident | v35_ghost_fastlock (Ghost Lab,
        free side-books on V3.5's own AI answers, see ghost_lab.py)
"""
import asyncio
import json
import os
import subprocess
import time
from datetime import datetime, timezone, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
VOLUME = '/data' if os.path.isdir('/data') else None
STORAGE_DIR = VOLUME or os.path.join(_HERE, 'data')
LEDGER_DIR = os.path.join(STORAGE_DIR, 'trades')
USAGE_DIR = os.path.join(STORAGE_DIR, 'ai_usage')
_BOOT_FILE = os.path.join(STORAGE_DIR, '.ultramax_boot.json')
_BACKUP_STATE = os.path.join(LEDGER_DIR, '.backup_state.json')

_seen = set()       # (box, id) already written
_loaded = False
writes = 0          # closed trades written since boot: main.py saves the bots' memory when this moves
_commit = None
on_close = []       # called with every closed trade that was written


def _utc_day(ts=None):
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime('%Y-%m-%d')


def commit():
    """Short git commit of the running code (Railway sets RAILWAY_GIT_COMMIT_SHA)."""
    global _commit
    if _commit:
        return _commit
    c = os.environ.get('RAILWAY_GIT_COMMIT_SHA') or os.environ.get('GIT_COMMIT')
    if not c:
        try:
            c = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=_HERE,
                                        stderr=subprocess.DEVNULL, timeout=3).decode().strip()
        except Exception:
            c = 'unknown'
    _commit = c[:7] if c != 'unknown' else c
    return _commit


def _ensure_dirs():
    os.makedirs(LEDGER_DIR, exist_ok=True)
    os.makedirs(USAGE_DIR, exist_ok=True)


def _load_seen():
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        _ensure_dirs()
        for fn in os.listdir(LEDGER_DIR):
            if fn.endswith('.jsonl'):
                for line in open(os.path.join(LEDGER_DIR, fn)):
                    try:
                        r = json.loads(line)
                        _seen.add((r.get('box'), r.get('id')))
                    except Exception:
                        pass
    except Exception:
        pass


def seen(box: str, trade_id) -> bool:
    _load_seen()
    return (box, trade_id) in _seen


def record(entry: dict) -> bool:
    """Append one closed trade. Returns True if written (False = duplicate/failed)."""
    try:
        _load_seen()
        key = (entry.get('box'), entry.get('id'))
        if entry.get('id') and key in _seen:
            return False
        _ensure_dirs()
        entry.setdefault('commit', commit())
        entry.setdefault('recorded_at', int(time.time()))
        path = os.path.join(LEDGER_DIR, _utc_day(entry.get('exit_time')) + '.jsonl')
        with open(path, 'a') as f:
            f.write(json.dumps(entry, default=str) + '\n')
            f.flush()
        _seen.add(key)
        globals()['writes'] = writes + 1
        for f in on_close:
            try:
                f(entry)
            except Exception as e:
                print(f'trade_ledger listener: {e}')
        return True
    except Exception as e:
        print(f"⚠ trade_ledger.record failed: {e}")
        return False


def read_day(day: str) -> list:
    path = os.path.join(LEDGER_DIR, day + '.jsonl')
    out = []
    try:
        for line in open(path):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except FileNotFoundError:
        pass
    return out


def read_all() -> list:
    out = []
    try:
        for fn in sorted(os.listdir(LEDGER_DIR)):
            if fn.endswith('.jsonl'):
                out.extend(read_day(fn[:-6]))
    except FileNotFoundError:
        pass
    return out


def returns(box: str) -> list:
    """Net % of every closed trade this box ever made, oldest first. V3.5's picks (picker.py) are not in it: they are no AI trades."""
    return [r['pnl_pct_net'] for r in read_all() if r.get('box') == box and r.get('kind') != 'pick' and r.get('pnl_pct_net') is not None]


def stats() -> dict:
    """All-time closed-trade stats per box, from the ledger (win = net pnl > 0). V3.5's picks have their own line: v35_picks."""
    boxes = {}
    for r in read_all():
        b = boxes.setdefault(r.get('box', '?') + ('_picks' if r.get('kind') == 'pick' else ''), {'n': 0, 'wins': 0, 'losses': 0, 'flat': 0,
                                                 'sum_pct': 0.0, 'wp': [], 'lp': [], 'pnl_usd': 0.0, 'gw': 0.0, 'gl': 0.0,
                                                 'first': None, 'last': None,
                                                 'gap_n': 0, 'gap_abs': 0.0, 'gap_max': 0.0, 'delay_sum': 0.0})
        pnl = r.get('pnl_usd') or 0.0
        b['n'] += 1
        b['pnl_usd'] += pnl
        _p = r.get('pnl_pct_net') or 0.0
        b['sum_pct'] += _p
        (b['wp'] if _p > 0 else b['lp']).append(_p)
        if pnl > 0:
            b['wins'] += 1; b['gw'] += pnl
        elif pnl < 0:
            b['losses'] += 1; b['gl'] += -pnl
        else:
            b['flat'] += 1
        g = r.get('check_gap_pct')
        if g is not None:
            b['gap_n'] += 1; b['gap_abs'] += abs(g); b['gap_max'] = max(b['gap_max'], abs(g))
            b['delay_sum'] += r.get('open_delay_s') or 0.0
        t = r.get('exit_time')
        if t:
            b['first'] = min(b['first'] or t, t); b['last'] = max(b['last'] or t, t)
    for b in boxes.values():
        b['win_rate'] = round(b['wins'] / b['n'] * 100, 1) if b['n'] else None
        b['avg_return_pct'] = round(b['sum_pct'] / b['n'], 3) if b['n'] else None
        b['profit_factor'] = round(b['gw'] / b['gl'], 2) if b['gl'] > 0 else None
        b['pnl_usd'] = round(b['pnl_usd'], 2)
        wp, lp = b.pop('wp'), b.pop('lp')
        b['avg_win_pct'] = round(sum(wp) / len(wp), 3) if wp else None
        b['avg_loss_pct'] = round(sum(lp) / len(lp), 3) if lp else None
        b['fill_gap_avg_abs_pct'] = round(b['gap_abs'] / b['gap_n'], 4) if b['gap_n'] else None
        b['fill_gap_max_abs_pct'] = round(b['gap_max'], 4) if b['gap_n'] else None
        b['open_delay_avg_s'] = round(b['delay_sum'] / b['gap_n'], 1) if b['gap_n'] else None
        del b['sum_pct'], b['gw'], b['gl'], b['gap_abs'], b['gap_max'], b['delay_sum']
    return boxes


# ── storage health ───────────────────────────────────────────────────────────

def boot():
    """Count this start in a marker file. If the marker survives a redeploy
    (boots goes up while first_seen stays old), storage really is persistent."""
    try:
        _ensure_dirs()
        d = {}
        if os.path.exists(_BOOT_FILE):
            d = json.load(open(_BOOT_FILE))
        now = int(time.time())
        d.setdefault('first_seen', now)
        d['boots'] = int(d.get('boots', 0)) + 1
        d['last_boot'] = now
        d['commit'] = commit()
        json.dump(d, open(_BOOT_FILE, 'w'))
        return d
    except Exception as e:
        return {'error': str(e)}


def storage_status(extra=None) -> dict:
    marker = {}
    try:
        marker = json.load(open(_BOOT_FILE))
    except Exception:
        pass
    mount = os.environ.get('RAILWAY_VOLUME_MOUNT_PATH')
    files = {}
    for label, p in (('trades', LEDGER_DIR), ('ai_usage', USAGE_DIR)):
        try:
            fs = [f for f in os.listdir(p) if f.endswith('.jsonl')]
            files[label] = {'files': len(fs), 'bytes': sum(os.path.getsize(os.path.join(p, f)) for f in fs)}
        except Exception:
            files[label] = {'files': 0, 'bytes': 0}
    problems = []
    if not VOLUME:
        problems.append("NO VOLUME at /data: trade history, the database and bot memory are wiped on every deploy. "
                        "Railway -> your service -> Volumes -> add a volume, mount path /data.")
    if mount and mount != '/data':
        problems.append(f"A volume is mounted at {mount}, but ULTRAMAX only looks in /data. Change the mount path to /data.")
    notes = []
    if not (os.environ.get('TELEGRAM_BOT_TOKEN') and os.environ.get('TELEGRAM_CHAT_ID')):
        notes.append("Telegram is not set up, so no daily Telegram backup is sent (optional; the trade files are still saved on the volume).")
    out = {
        'volume_mounted': bool(VOLUME), 'storage_dir': STORAGE_DIR,
        'railway_volume_mount_path': mount,
        'boots_seen_by_marker': marker.get('boots'), 'first_seen': marker.get('first_seen'),
        'persistent_proven': bool(VOLUME and (marker.get('boots') or 0) >= 2),
        'commit': commit(), 'files': files,
        'telegram_configured': bool(os.environ.get('TELEGRAM_BOT_TOKEN') and os.environ.get('TELEGRAM_CHAT_ID')),
        'last_backup_day': (_read_backup_state().get('last_sent_day')),
        'problems': problems, 'notes': notes,
    }
    if extra:
        out.update(extra)
    return out


# ── daily Telegram backup ────────────────────────────────────────────────────

def _read_backup_state():
    try:
        return json.load(open(_BACKUP_STATE))
    except Exception:
        return {}


def _write_backup_state(d):
    try:
        _ensure_dirs()
        json.dump(d, open(_BACKUP_STATE, 'w'))
    except Exception:
        pass


def day_file(day: str):
    p = os.path.join(LEDGER_DIR, day + '.jsonl')
    return p if os.path.exists(p) else None


async def send_day(day: str, send_document, send_message, ai_spend_text: str = '') -> dict:
    """Send one day's trade file to Telegram. Returns {'ok': bool, 'reason': str}."""
    rows = read_day(day)
    by_box = {}
    for r in rows:
        by_box[r.get('box', '?')] = by_box.get(r.get('box', '?'), 0) + 1
    caption = (f"ULTRAMAX trade backup {day}: {len(rows)} closed trades "
               f"({', '.join(f'{k} {v}' for k, v in sorted(by_box.items())) or 'none'}). commit {commit()}"
               + (f"\n{ai_spend_text}" if ai_spend_text else ''))
    p = day_file(day)
    if not p:
        ok = await send_message(f"ULTRAMAX: no closed trades on {day}. commit {commit()}"
                                + (f"\n{ai_spend_text}" if ai_spend_text else ''))
        return {'ok': bool(ok), 'reason': 'no trades that day (sent a note)' if ok else 'telegram send failed or not configured'}
    ok = await send_document(p, caption)
    return {'ok': bool(ok), 'reason': 'sent' if ok else 'telegram send failed or not configured', 'rows': len(rows)}


def backup_due(now: datetime, last_sent_day) -> 'str | None':
    """The UTC day that should be sent right now, or None. Yesterday is sent once, any time
    after 00:10 UTC; a missed day (server was down) is caught up the next time it runs."""
    if (now.hour, now.minute) < (0, 10):
        return None
    yesterday = (now - timedelta(days=1)).strftime('%Y-%m-%d')
    return yesterday if last_sent_day != yesterday else None


async def daily_backup_loop(send_document, send_message, spend_text_fn=None):
    """Every 5 min: once it is past 00:10 UTC and yesterday has not been sent, send it."""
    await asyncio.sleep(90)
    while True:
        try:
            now = datetime.now(timezone.utc)
            st = _read_backup_state()
            yesterday = backup_due(now, st.get('last_sent_day'))
            if yesterday:
                spend = ''
                try:
                    spend = spend_text_fn(yesterday) if spend_text_fn else ''
                except Exception:
                    pass
                res = await send_day(yesterday, send_document, send_message, spend)
                if res['ok']:
                    st['last_sent_day'] = yesterday
                    st['last_sent_at'] = int(time.time())
                    _write_backup_state(st)
                    print(f"📨 daily backup for {yesterday} sent")
                else:
                    print(f"⚠ daily backup for {yesterday} NOT sent: {res['reason']}")
        except Exception as e:
            print(f"⚠ daily backup loop: {e}")
        await asyncio.sleep(300)


# ── per-call AI usage log ────────────────────────────────────────────────────

def log_ai_call(row: dict):
    try:
        _ensure_dirs()
        with open(os.path.join(USAGE_DIR, _utc_day() + '.jsonl'), 'a') as f:
            f.write(json.dumps(row, default=str) + '\n')
    except Exception:
        pass
