"""
DIP BOT. Trades volatile US stocks. No AI, $0 to run. Paper money only.

  buy   a stock that is above its 200-day average (still trending up) but was just sold off hard (RSI2 under 5)
  sell  the morning after it closes back above its 5-day average, or after 10 trading days
Decided on finished daily bars, filled near the next open, as tested. 10% of the money per trade, 10 trades at most.

Tested (docs_edge_search.txt section 8): rule fixed on data up to 2020, then run once on 2021-2026: 463 trades,
62% winners, +0.31% a trade after costs, profit factor 1.10. Better than random days (56%, +0.12%) but NOT proven:
it could still be luck, and 2025-2026 lost money. No stop: the worst single trade was -35%. Never real money on this alone.
"""
import asyncio
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

import trade_ledger
from config import VOLATILE

RSI_BELOW, MAX_DAYS, SLOTS, COST = 5.0, 10, 10, 0.0020
BUY_UNTIL = 10 * 60 + 30          # New York time: buys only in the first hour, like the test (next open)
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'dip_state.json')
TICK_S = 300
MARKET_OPEN = lambda: False       # main.py plugs in the real market calendar
NY = ZoneInfo('America/New_York')

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'bought_day': '',
     'watch': [], 'last_tick': 0, 'last_error': ''}
_wake = None


def load():
    try:
        S.update(json.load(open(STATE_FILE)))
    except FileNotFoundError:
        pass
    except Exception as e:
        S['last_error'] = f'could not read saved state: {e}'


def save():
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(S, f)
    os.replace(tmp, STATE_FILE)


def signal(closes: list) -> dict:
    """RSI2 and averages at the last FINISHED close (dividend and split adjusted)."""
    u = w = 0.0
    for i in range(1, len(closes)):
        x = closes[i] - closes[i - 1]
        a, b = max(x, 0), max(-x, 0)
        u, w = (a, b) if i == 1 else (u + .5 * (a - u), w + .5 * (b - w))
    n = len(closes)
    return {'rsi2': 100 * u / (u + w + 1e-12), 'above200': n >= 200 and closes[-1] > sum(closes[-200:]) / 200,
            'above5': n >= 5 and closes[-1] > sum(closes[-5:]) / 5}


def value(p) -> float:
    return p['size'] * (p['now'] / p['entry'] - 1)


def step(mk: dict, now: float) -> list:
    """One round. mk: {asset: {'days': [finished days], 'closes': [...], 'price': live, 'splits': [(ts, ratio)]}}."""
    ny = datetime.fromtimestamp(now, NY)
    today, minute, notes, sold = ny.strftime('%Y-%m-%d'), ny.hour * 60 + ny.minute, [], set()
    sig = {a: signal(m['closes']) for a, m in mk.items() if len(m['closes']) > 20}
    for a, p in list(S['positions'].items()):
        m = mk.get(a)
        if not m or a not in sig or not m['price']:
            continue
        for t, ratio in m['splits']:
            if t > p['split_seen']:
                p['entry'] /= ratio
                p['split_seen'] = t
        p['now'] = m['price']
        held = sum(d >= p['day'] for d in m['days'])
        if held and (sig[a]['above5'] or held >= MAX_DAYS):
            pnl = value(p) - p['size'] * COST
            S['equity'] += pnl
            del S['positions'][a]
            sold.add(a)
            trade_ledger.record({'id': p['id'], 'box': 'dip', 'asset': a, 'side': 'BUY', 'entry_time': p['t'], 'exit_time': int(now),
                                 'entry_price': p['entry'], 'exit_price': m['price'], 'size_usd': p['size'], 'pnl_usd': round(pnl, 2),
                                 'pnl_pct_net': round(pnl / p['size'] * 100, 4), 'ai_mode': 'none',
                                 'exit_reason': 'bounced' if sig[a]['above5'] else 'ten_days'})
            notes.append(f'SELL {a} {pnl:+.2f}')
    dips = sorted((s['rsi2'], a) for a, s in sig.items() if s['above200'] and s['rsi2'] < RSI_BELOW)
    S['watch'] = [a for _, a in dips]
    if S['enabled'] and S['bought_day'] != today and 570 <= minute < BUY_UNTIL:
        for r, a in dips:
            if len(S['positions']) >= SLOTS or a in S['positions'] or a in sold or not mk[a]['price']:
                continue
            S['positions'][a] = {'id': f'dip_{int(now)}_{a}', 't': int(now), 'day': today, 'entry': mk[a]['price'], 'now': mk[a]['price'],
                                 'size': round(S['equity'] / SLOTS, 2), 'split_seen': int(now), 'rsi2': round(r, 1)}
            notes.append(f'BUY {a} rsi2 {r:.1f}')
        S['bought_day'] = today
    S['last_tick'] = int(now)
    return notes


async def market(now: float) -> dict:
    today, out, bad = datetime.fromtimestamp(now, NY).strftime('%Y-%m-%d'), {}, []
    async with httpx.AsyncClient(headers={'User-Agent': 'Mozilla/5.0'}) as c:
        gate = asyncio.Semaphore(5)

        async def one(a):
            async with gate:
                try:
                    r = await c.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{a}',
                                    params={'range': '2y', 'interval': '1d', 'events': 'split'}, timeout=20)
                    r.raise_for_status()
                    d = r.json()['chart']['result'][0]
                    rows = [(datetime.fromtimestamp(t, NY).strftime('%Y-%m-%d'), x) for t, x in
                            zip(d['timestamp'], d['indicators']['adjclose'][0]['adjclose']) if x]
                    rows = [x for x in rows if x[0] < today]
                    sp = ((d.get('events') or {}).get('splits') or {}).values()
                    out[a] = {'days': [x[0] for x in rows], 'closes': [x[1] for x in rows], 'price': float(d['meta']['regularMarketPrice']),
                              'splits': [(int(x['date']), float(x['numerator']) / float(x['denominator'])) for x in sp]}
                except Exception as e:
                    bad.append(f'{a} ({str(e)[:40]})')
        await asyncio.gather(*(one(a) for a in VOLATILE))
    S['last_error'] = ('no price for ' + ', '.join(bad[:3]) + (f' and {len(bad) - 3} more' if len(bad) > 3 else '')) if bad else ''
    if len(out) < len(VOLATILE) / 2:
        raise RuntimeError(S['last_error'] or 'no market data')
    return out


async def loop():
    """Runs while started, and keeps selling what it owns by the rules after STOP."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(10)
    while True:
        try:
            if (S['enabled'] or S['positions']) and MARKET_OPEN():
                now = time.time()
                notes = step(await market(now), now)
                save()
                if notes:
                    print('DIP BOT:', '; '.join(notes))
        except Exception as e:
            S['last_error'] = str(e)[:150]
            print(f'DIP BOT: {e}')
        try:
            await asyncio.wait_for(_wake.wait(), TICK_S)
        except asyncio.TimeoutError:
            pass
        _wake.clear()


def start():
    S['enabled'] = True
    save()
    if _wake:
        _wake.set()


def stop():
    S['enabled'] = False
    save()


def status() -> dict:
    op = [{'asset': a, 'pct': round((p['now'] / p['entry'] - 1) * 100, 2), 'size': p['size'], 'since': p['day']} for a, p in S['positions'].items()]
    live = sum(value(p) for p in S['positions'].values())
    fees = sum(p['size'] * COST for p in S['positions'].values())
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(S['equity'] + live - fees, 2),
            'start_equity': S['start_equity'], 'open': op, 'dips_now': S['watch'], 'watching': len(VOLATILE),
            'market_open': bool(MARKET_OPEN()), 'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
