"""
DIP BOT. Trades US stocks: ordinary ones from every sector plus volatile ones. No AI, $0 to run. Paper money only.

  buy   a stock that is above its 200-day average (still trending up) but was just sold off hard (RSI2 under 5)
  sell  the morning after it closes back above its 5-day average, or after 10 trading days
Decided on finished daily bars, filled near the next open, as tested. 10% of the money per trade (5% for volatile
stocks, their losses are about 3 times bigger), 10 trades at most.

Tested after costs (docs_edge_search.txt sections 8 and 9):
  44 ordinary stocks  2005-2020: 2645 trades, 67.6% wins, profit factor 1.66.  2021-2026: 940 trades, 61.4%, 1.25.
  29 volatile stocks  to 2020:    581 trades, 64.0% wins, profit factor 1.48.  2021-2026: 463 trades, 62.2%, 1.10 (not proven).
The rule beat random days in all four. It got weaker over time, and there is no stop (worst trades -28% and -44%).
Whole account with these limits: about +7% a year 2005-2020, only +1.2% a year 2021-2026.
Paper money until its live record agrees.
"""
import asyncio
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

import trade_ledger
from config import GENERAL, VOLATILE

STOCKS = GENERAL + VOLATILE

RSI_BELOW, MAX_DAYS, SLOTS = 5.0, 10, 10
BUY_FROM, BUY_UNTIL = 9 * 60 + 35, 10 * 60 + 30          # New York time: buys only in the first hour, like the test (next open)
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'dip_state.json')
TICK_S = 300
MARKET_OPEN = lambda: False       # main.py plugs in the real market calendar
NY = ZoneInfo('America/New_York')

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'bought_day': '', 'scan_day': '',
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


def cost(asset) -> float:
    return 0.0020 if asset in VOLATILE else 0.0010       # round trip, same as in the tests


def value(p) -> float:
    return p['size'] * (p['now'] / p['entry'] - 1)


def step(mk: dict, now: float, full: bool = True) -> list:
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
            pnl = value(p) - p['size'] * cost(a)
            S['equity'] += pnl
            del S['positions'][a]
            sold.add(a)
            trade_ledger.record({'id': p['id'], 'box': 'dip', 'asset': a, 'side': 'BUY', 'entry_time': p['t'], 'exit_time': int(now),
                                 'entry_price': p['entry'], 'exit_price': m['price'], 'size_usd': p['size'], 'pnl_usd': round(pnl, 2),
                                 'pnl_pct_net': round(pnl / p['size'] * 100, 4), 'ai_mode': 'none',
                                 'exit_reason': 'bounced' if sig[a]['above5'] else 'ten_days'})
            notes.append(f'SELL {a} {pnl:+.2f}')
    dips = sorted((s['rsi2'], a) for a, s in sig.items() if s['above200'] and s['rsi2'] < RSI_BELOW)
    if full:
        S['watch'], S['scan_day'] = [a for _, a in dips], today
    if full and S['enabled'] and S['bought_day'] != today and BUY_FROM <= minute < BUY_UNTIL:
        for r, a in dips:
            if len(S['positions']) >= SLOTS or a in S['positions'] or a in sold or not mk[a]['price']:
                continue
            S['positions'][a] = {'id': f'dip_{int(now)}_{a}', 't': int(now), 'day': today, 'entry': mk[a]['price'], 'now': mk[a]['price'],
                                 'size': round(S['equity'] / SLOTS * (0.5 if a in VOLATILE else 1), 2), 'split_seen': int(now), 'rsi2': round(r, 1)}
            notes.append(f'BUY {a} rsi2 {r:.1f}')
        S['bought_day'] = today
    S['last_tick'] = int(now)
    return notes


async def market(now: float, assets: list) -> dict:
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
                    # right after the open Yahoo can still show yesterday's price: never trade on that
                    fresh = datetime.fromtimestamp(d['meta']['regularMarketTime'], NY).strftime('%Y-%m-%d') == today
                    sp = ((d.get('events') or {}).get('splits') or {}).values()
                    out[a] = {'days': [x[0] for x in rows], 'closes': [x[1] for x in rows], 'price': float(d['meta']['regularMarketPrice']) if fresh else None,
                              'splits': [(int(x['date']), float(x['numerator']) / float(x['denominator'])) for x in sp]}
                except Exception as e:
                    bad.append(f'{a} ({str(e)[:40]})')
        await asyncio.gather(*(one(a) for a in assets))
    S['last_error'] = ('no price for ' + ', '.join(bad[:3]) + (f' and {len(bad) - 3} more' if len(bad) > 3 else '')) if bad else ''
    if sum(bool(x['price']) for x in out.values()) < len(assets) / 2:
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
            now = time.time()
            ny = datetime.fromtimestamp(now, NY)
            # every stock once a day, then only the ones it owns
            full = S['enabled'] and S['scan_day'] != ny.strftime('%Y-%m-%d')
            want = STOCKS if full else list(S['positions'])
            if want and MARKET_OPEN() and ny.hour * 60 + ny.minute >= BUY_FROM:
                notes = step(await market(now, want), now, full)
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
    S['scan_day'] = ''
    save()
    if _wake:
        _wake.set()


def stop():
    S['enabled'] = False
    save()


def status() -> dict:
    op = [{'asset': a, 'pct': round((p['now'] / p['entry'] - 1) * 100, 2), 'size': p['size'], 'since': p['day']} for a, p in S['positions'].items()]
    live = sum(value(p) for p in S['positions'].values())
    fees = sum(p['size'] * cost(a) for a, p in S['positions'].items())
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(S['equity'] + live - fees, 2),
            'start_equity': S['start_equity'], 'open': op, 'dips_now': S['watch'], 'watching': len(STOCKS),
            'market_open': bool(MARKET_OPEN()), 'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
