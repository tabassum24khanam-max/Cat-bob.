"""
DIP BOT. No AI, $0 to run. Paper money only.

Ten minutes before the US market closes it reads the whole S&P 500, the volatile list and 5 index funds, and buys hard dips:
  stocks  above their 200-day average (still trending up) but just sold off hard (RSI2 under 5), and only while the market
          is scared: the VIX fear index above its own 1-year middle. Wildest stocks first. 10% of the money each
          (5% for volatile stocks that are not in the index).
  funds   SPY QQQ IWM DIA MDY, same dip with RSI2 under 10, in any mood. 20% of the money each.
  sell    the morning after a close back above the 5-day average, or after 10 trading days.
Never more than 100% of the money, nothing borrowed. No stop-loss: on 2005-2020 stops of 8 to 15% cost 1 to 2% a year and did
not make the worst drop smaller (a sold-off stock is sold just before it bounces). Worst single trades: -28% to -41%.

Why it changed (docs_edge_search.txt sections 10 to 13): the old version bought the next morning, in any mood. After 2021 its
stocks only rose with the market. On calm days a dip does not bounce, and half of the bounce is gone by the next morning.
  ~444 stocks never used to build the rule, 2021-2026: 3985 trades, 66.6% wins, profit factor 1.49. The old rule: 63.2%, 1.24.
  Whole account, exactly as built here: 2005-2012 +9.9% a year, 71% wins. 2013-2020 +12.5%, 67% wins.
  2021-2026, with the real index members of each year: +9.1% a year, 64% wins, worst drop 20%. The old version: +1.8%.
Just holding SPY made more in those years (+13.7% a year, worst drop 24.5%). Paper money until its live record agrees.
"""
import asyncio
import json
import os
import statistics
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

import trade_ledger
from config import VOLATILE
from sp500 import SP500
from us_calendar import closes_at

INDEX = ['SPY', 'QQQ', 'IWM', 'DIA', 'MDY']
MEMBERS, FEAR = set(SP500), '^VIX'
STOCKS = SP500 + [a for a in VOLATILE if a not in MEMBERS]

RSI_STOCK, RSI_INDEX, MAX_DAYS = 5.0, 10.0, 10
KILL = .25                                               # down this much from its best: something is wrong, stop buying until START is pressed again
OPEN, BUY_BEFORE = 9 * 60 + 31, 10                       # New York minutes: sells from 9:31, buys in the last 10 minutes
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'dip_state.json')
TICK_S = 300
NY = ZoneInfo('America/New_York')

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'peak': 0.0, 'killed': False,
     'scan_day': '', 'scan': None, 'last_tick': 0, 'last_error': ''}
_wake = None


def load():
    try:
        S.update({k: v for k, v in json.load(open(STATE_FILE)).items() if k in S})
        for p in S['positions'].values():
            p.setdefault('seen', p['t'])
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


# ── the rules: no network and no clock in here, so research/test_dip.py replays exactly this code ──

def rsi2(c: list) -> float:
    u = w = 0.0
    c = c[-80:]
    for i in range(1, len(c)):
        x = c[i] - c[i - 1]
        a, b = max(x, 0), max(-x, 0)
        u, w = (a, b) if i == 1 else (u + .5 * (a - u), w + .5 * (b - w))
    return 100 * u / (u + w + 1e-12)


def wildness(h: list, l: list, c: list) -> float:
    """Average daily range of about the last 14 days, as a part of the price (ATR14)."""
    r = None
    for i in range(1, len(c)):
        x = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        r = x if r is None else r + (x - r) / 14
    return r / c[-1]


def weight(a) -> float:
    return .20 if a in INDEX else .10 if a in MEMBERS else .05


def cost(a) -> float:
    return .0006 if a in INDEX else .0010 if a in MEMBERS else .0020      # buy and sell together, same as in the tests


def value(p) -> float:
    return p['size'] * (p['now'] / p['entry'] - 1)


def mood(vix: dict) -> dict:
    """Is the market more scared than usual? VIX against the middle of its last 252 days, today included."""
    if not vix or not vix['price'] or len(vix['c']) < 200:
        return {'vix': None, 'vix_middle': None, 'scared': False}
    mid = statistics.median(vix['c'][-251:] + [vix['price']])
    return {'vix': round(vix['price'], 2), 'vix_middle': round(mid, 2), 'scared': vix['price'] > mid}


def pick(mk: dict, scared: bool) -> tuple:
    """Every dip right now: (what to buy, in order; the stock dips left alone because the market is calm)."""
    stocks, funds = [], []
    for a, m in mk.items():
        if not m['price'] or len(m['c']) < 200 or a == FEAR:
            continue
        c = m['c'][-251:] + [m['price']]
        if not m['price'] > sum(c[-200:]) / 200:
            continue
        r = rsi2(c)
        if a in INDEX and r < RSI_INDEX:
            funds.append((INDEX.index(a), a, r))
        elif a not in INDEX and r < RSI_STOCK:
            h, l = m['h'][-251:] + [max(m['high'] or 0, m['price'])], m['l'][-251:] + [min(m['low'] or m['price'], m['price'])]
            stocks.append((-wildness(h, l, c), a, r))
    stocks, funds = [(a, r) for _, a, r in sorted(stocks)], [(a, r) for _, a, r in sorted(funds)]
    return (stocks + funds, []) if scared else (funds, stocks)


def buy(order: list, mk: dict, now: float) -> list:
    notes, P = [], S['positions']
    money = S['equity'] + sum(value(p) for p in P.values())
    used = sum(p['size'] + value(p) for p in P.values())
    S['peak'] = max(S['peak'], money)
    if money < S['peak'] * (1 - KILL):
        S['killed'] = True
    if S['killed']:
        return ['no buying: down 25% from its best']
    for a, r in order:
        size, price = round(money * weight(a), 2), (mk.get(a) or {}).get('price')
        if a in P or not price or used + size > money * 1.0001:
            continue
        P[a] = {'id': f'dip_{int(now)}_{a}', 't': int(now), 'day': datetime.fromtimestamp(now, NY).strftime('%Y-%m-%d'), 'entry': price, 'now': price,
                'size': size, 'seen': int(now), 'rsi2': round(r, 1)}
        used += size
        notes.append(f'BUY {a} rsi2 {r:.1f}')
    return notes


def update(mk: dict, now: float) -> list:
    """Fresh prices for what it owns, and sells whatever finished its rule at the last close."""
    notes = []
    for a, p in list(S['positions'].items()):
        m, why = mk.get(a), None
        if m and m['price']:
            for t, kind, x in m['events']:                # splits and dividends since the buy
                if t > p['seen']:
                    p['entry'] = p['entry'] / x if kind == 'split' else p['entry'] - x
                    p['seen'] = t
            p['now'] = m['price']
            held = sum(d > p['day'] for d in m['days'])
            why = None if not held else 'bounced' if m['c'][-1] > sum(m['c'][-5:]) / 5 else 'ten_days' if held >= MAX_DAYS else None
        elif now - p['t'] > 30 * 86400:
            why = 'no_price'                              # bought out or delisted: closed at the last price it had
        if why:
            pnl = value(p) - p['size'] * cost(a)
            S['equity'] += pnl
            del S['positions'][a]
            trade_ledger.record({'id': p['id'], 'box': 'dip', 'asset': a, 'side': 'BUY', 'entry_time': p['t'], 'exit_time': int(now),
                                 'entry_price': p['entry'], 'exit_price': p['now'], 'size_usd': p['size'], 'pnl_usd': round(pnl, 2),
                                 'pnl_pct_net': round(pnl / p['size'] * 100, 4), 'ai_mode': 'none', 'exit_reason': why})
            notes.append(f'SELL {a} {pnl:+.2f}')
    S['last_tick'] = int(now)
    return notes


# ── reading the market ──

def read(d: dict, today: str = '') -> dict:
    """One Yahoo answer: the finished days, and today's price so far. Without `today`, its last market day counts as today."""
    day = lambda t: datetime.fromtimestamp(t, NY).strftime('%Y-%m-%d')
    q, adj, meta, ev = d['indicators']['quote'][0], d['indicators']['adjclose'][0]['adjclose'], d['meta'], d.get('events') or {}
    live = day(meta['regularMarketTime'])                 # right after the open Yahoo can still show yesterday: never trade on that
    today = today or live
    rows = [(day(t), h * a / c, l * a / c, a) for t, h, l, c, a in zip(d['timestamp'], q['high'], q['low'], q['close'], adj) if h and l and c and a][-300:]
    done, now = [r for r in rows if r[0] < today], [r for r in rows if r[0] == today]
    return {'days': [r[0] for r in done], 'h': [r[1] for r in done], 'l': [r[2] for r in done], 'c': [r[3] for r in done],
            'price': float(meta['regularMarketPrice']) if live == today else None, 'high': now[-1][1] if now else None, 'low': now[-1][2] if now else None,
            'events': sorted([(int(x['date']), 'split', float(x['numerator']) / float(x['denominator'])) for x in (ev.get('splits') or {}).values()]
                             + [(int(x['date']), 'dividend', float(x['amount'])) for x in (ev.get('dividends') or {}).values()])}


async def market(assets: list, today: str = '') -> dict:
    out, bad = {}, {}
    async with httpx.AsyncClient(headers={'User-Agent': 'Mozilla/5.0'}, timeout=20) as c:
        gate = asyncio.Semaphore(6)

        async def one(a):
            for n in range(3):
                async with gate:
                    try:
                        r = await c.get(f'https://query{1 + n % 2}.finance.yahoo.com/v8/finance/chart/{a.replace("^", "%5E")}',
                                        params={'range': '2y', 'interval': '1d', 'events': 'split,div'})
                        r.raise_for_status()
                        out[a] = read(r.json()['chart']['result'][0], today)
                        bad.pop(a, None)
                        return
                    except Exception as e:
                        bad[a] = str(e)[:40]
                await asyncio.sleep(1 + 2 * n)
        await asyncio.gather(*(one(a) for a in assets))
    S['last_error'] = f'could not read {", ".join(list(bad)[:3])}' + (f' and {len(bad) - 3} more' if len(bad) > 3 else '') if bad else ''
    return out


async def scan(trade: bool = True) -> dict:
    """The daily check. trade=False only looks: it uses the last market day when the market is shut, and changes nothing."""
    now = time.time()
    today = datetime.fromtimestamp(now, NY).strftime('%Y-%m-%d') if trade else ''
    everything = list(dict.fromkeys(STOCKS + INDEX + [FEAR] + list(S['positions'])))
    mk = await market(everything, today)
    n = sum(bool(x['price']) for x in mk.values())
    if n < len(everything) / 2:
        raise RuntimeError(f'only {n} of {len(everything)} prices could be read')
    m = mood(mk.get(FEAR))
    order, calm = pick(mk, m['scared'])
    out = {'t': int(now), 'read': n, 'of': len(everything), **m,
           'dips': [a for a, _ in order], 'left_alone': [a for a, _ in calm], 'bought': []}
    if trade:
        notes = update(mk, now)
        want = [a for a, _ in order[:40]]
        if want:
            try:
                mk.update({a: x for a, x in (await market(want, today)).items() if x['price']})      # the price it really buys at: read again now
            except Exception:
                pass                                                                                 # the first reading is a minute old at most
        notes += buy(order, mk, time.time())
        out['bought'] = [n.split()[1] for n in notes if n.startswith('BUY')]
        S['scan'], S['scan_day'] = out, today
        save()
        print('DIP BOT check:', json.dumps(out), '; '.join(notes))
    return out


def next_check(now: float):
    """When the next daily check is due (unix time)."""
    d = datetime.fromtimestamp(now, NY)
    for k in range(12):
        x = d + timedelta(days=k)
        day, shut = x.strftime('%Y-%m-%d'), closes_at(x.strftime('%Y-%m-%d'))
        if shut and day != S['scan_day'] and (k or d.hour * 60 + d.minute < shut - 1):
            return int(x.replace(hour=(shut - BUY_BEFORE) // 60, minute=(shut - BUY_BEFORE) % 60, second=0, microsecond=0).timestamp())


async def loop():
    """Buys only while started. After STOP it keeps selling what it owns by the rules."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(10)
    while True:
        wait = TICK_S
        try:
            now = time.time()
            ny = datetime.fromtimestamp(now, NY)
            today, minute = ny.strftime('%Y-%m-%d'), ny.hour * 60 + ny.minute
            shut = closes_at(today)
            if shut and OPEN <= minute < shut:
                due = S['enabled'] and S['scan_day'] != today and shut - BUY_BEFORE <= minute < shut - 1
                wait = 30 if due else TICK_S                                                         # a check that failed is tried again quickly
                if due:
                    await scan()
                    wait = TICK_S
                elif S['positions']:
                    mk = await market(list(S['positions']), today)
                    if not all((mk.get(a) or {}).get('price') for a in S['positions']):
                        wait = 60                                                                    # just after the open some prices are still yesterday's
                    notes = update(mk, now)
                    save()
                    if notes:
                        print('DIP BOT:', '; '.join(notes))
            for t in (OPEN, (shut or 0) - BUY_BEFORE):                                               # be on time for the open and for the check
                if shut and 0 < t * 60 - (minute * 60 + ny.second) < wait:
                    wait = t * 60 - (minute * 60 + ny.second) + 1
        except Exception as e:
            S['last_error'] = str(e)[:150]
            print(f'DIP BOT: {e}')
        try:
            await asyncio.wait_for(_wake.wait(), wait)
        except asyncio.TimeoutError:
            pass
        _wake.clear()


def start():
    S['enabled'] = True
    if S['killed']:
        S['killed'], S['peak'] = False, 0.0
    save()
    if _wake:
        _wake.set()


def stop():
    S['enabled'] = False
    save()


def status() -> dict:
    P = S['positions']
    now, live, fees = time.time(), sum(value(p) for p in P.values()), sum(p['size'] * cost(a) for a, p in P.items())
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(S['equity'] + live - fees, 2), 'start_equity': S['start_equity'],
            'open': [{'asset': a, 'pct': round((p['now'] / p['entry'] - 1) * 100, 2), 'size': p['size'], 'since': p['day']} for a, p in P.items()],
            'watching': len(STOCKS), 'funds': len(INDEX), 'next_check': next_check(now), 'scan': S['scan'],
            'killed': S['killed'], 'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
