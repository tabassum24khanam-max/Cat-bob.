"""
NIGHT & DAY BOT. No AI, $0 to run. Paper money only.

The same money works twice a day:
  night   ten minutes before the US close it puts about 1,800 stocks and funds in a line and buys the best 40, the same amount of
          each. Best = the forecast minus what buying and selling this name really costs (night_cost.json, made from the official
          monthly files by research/night_cost.py, new every three months). All of them are sold at the next official open.
  day     at 10:00 it puts them in a line again, but takes only funds: it buys the best 5 and bets against the worst 5. All are
          closed at 15:50, just before the night part buys.

What puts a stock at the good end: a model of 900 small decision trees for the night and 900 for the day (night_model.npz). They were
trained on 4.9 million stock-evenings and 4.9 million stock-mornings, 2003 to March 2026, with every crash and every stock that never
opened again. They only see prices and volume known at that moment: how the stock usually does at night and by day (5 to 120 days),
today's gap, move and last half hour, its size, its swing, how far it is from its year high.

How much money: each part aims at a swing of 10% a year. Money used = 10% / the higher of (what today's picks did together on the last
60 days, the last 20 results of this part), never over 100%. In wild times it plays small.

Tested on years the model had never seen (docs_edge_search.txt, sections 25 to 29), after costs:
                    a year   worst drop   months up
  2015 - Mar 2026    +31%       20%          78%       10 of 11 years up, 2022 -8%. Single trades win only 52%: it wins as a group.
  Apr - Dec 2026     +6% in nine months, worst drop 8%
Without the night part or without the day part the numbers are about half. The day part lives from the 2x and 3x funds. Paper money until
its live record agrees.
"""
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np

import trade_ledger
from config import VOLATILE
from sp500 import SP500
from us_calendar import closes_at

NIGHT_N, DAY_N = 40, 5                                   # how many it buys at night; how many up-bets and down-bets by day
AIM, LOOK, OWN = .10, 60, 20                             # yearly swing each part aims at; days it looks back; own results it looks back
MIN_DAY, MIN_PRICE = 5e7, 5.0                            # a name counts from $50M a day (20-day average) and $5
NIGHT_COST, DAY_COST, SHARE = .0007, .0004, .01          # buy and sell together; by day also one cent a share
NO_SHORT = -.095                                         # no down-bet on something that already lost this much today (US rule against shorting a crash)
KILL, BAD_DAY = .25, .03                                 # down 25% from its best: stop until START. Down 3% in one day: nothing new until tomorrow
FEWEST = 300                                             # fewer names than this could be read: something is wrong, do not trade

# New York time, seconds of the day
OPEN, READ_1, MORNING, TOO_LATE = 9 * 3600 + 31 * 60, 9 * 3600 + 57 * 60 + 10, 10 * 3600 + 3, 10 * 3600 + 25 * 60
BOOKED = 9 * 3600 + 45 * 60                              # the night is booked at the official opening price. In the first minutes Yahoo does not have it for every name yet
READ_2, EVENING, LAST = 30 * 60 + 30, 600 - 3, 100       # seconds before the close: second reading, the evening trade, too late for it
TICK_S = 300
NY = ZoneInfo('America/New_York')
_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'night_state.json')
NAMES = json.load(open(os.path.join(_HERE, 'night_names.json')))
MODEL = dict(np.load(os.path.join(_HERE, 'night_model.npz')))
REAL = json.load(open(os.path.join(_HERE, 'night_cost.json')))['bp']                     # {name: what its market orders really paid, in and out together, in hundredths of a percent}

NIGHT_RANKS = ['n5', 'n20', 'n60', 'n120', 'd5', 'd20', 'd60', 'g5', 'g20', 'g60', 'g250', 'sw', 'sn', 'vr', 'hh', 'z', 'px', 'la', 'ln', 'tod', 'lh']
NIGHT_RAW = ['sw', 'sn', 'n60', 'tod', 'ln', 'wd']
DAY_RANKS = ['dn', 'n5', 'n20', 'n60', 'd5', 'd20', 'd60', 'y1', 'g5', 'g20', 'g60', 'g250', 'sw', 'sd', 'vr', 'hh', 'z', 'px', 'la', 'ln', 'm30']
DAY_RAW = ['sw', 'sd', 'd60', 'ln', 'm30', 'wd']

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'night': {}, 'day': {}, 'own': {'night': [], 'day': []}, 'run': {}, 'peak': 0.0,
     'killed': False, 'night_done': '', 'day_done': '', 'mark': None, 'last': {}, 'extra': [], 'extra_day': '', 'last_tick': 0, 'last_error': ''}
BOOK = {}                                                # the last full reading: {'day', 'part', 'took', 'names': {name: history}}
SHARED = {}                                              # this morning's reading, shared with V3.5's picks (picker.py), so Yahoo is asked once: {'day', 'names', 'took'}
_reading = asyncio.Lock()
_wake = None


def load():
    try:
        S.update({k: v for k, v in json.load(open(STATE_FILE)).items() if k in S})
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


# ── the rules: no network and no clock in here, so the tests and the replay run exactly this code ──
# one name = {'days': [...], 'o','h','l','c','v': arrays, oldest first, the last one is today so far; 'price': price at the full reading; 'fund': bool}

def _mean(a, n, least):
    a = a[-n:]
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) >= least else np.nan


def _swing(a, n, least):
    a = a[-n:]
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1)) if len(a) >= least else np.nan


def moves(x: dict) -> tuple:
    """Every night (close to open) and every day (open to close) of one name. Impossible moves are left out."""
    o, c = x['o'], x['c']
    night = np.full(len(c), np.nan)
    night[1:] = o[1:] / c[:-1] - 1
    day = c / o - 1
    night[np.abs(night) > 3] = np.nan
    day[np.abs(day) > .8] = np.nan
    return night, day


def facts(x: dict, price: float, weekday: int, morning: bool):
    """Everything the model looks at, for one name at this moment. None = too young, too small or too cheap."""
    o, h, c, v = x['o'], x['h'], x['c'].copy(), x['v']
    if len(c) < 62 or not price or price < MIN_PRICE:
        return None
    dollars = _mean((c * v)[:-1], 20, 15)
    if not dollars >= MIN_DAY:
        return None
    c[-1] = price
    night, day = moves({'o': o, 'c': c})
    before, back = (c[-2], 2) if morning else (price, 1)                         # past moves end yesterday in the morning, now in the evening
    r = c[1:] / c[:-1] - 1
    high = h[-251:-1]
    volume = _mean(v[:-1], 20, 15)
    f = {f'n{n}': _mean(night, n, int(n * .8)) for n in (5, 20, 60, 120)}
    if not np.isfinite(f['n60']):
        return None
    f.update({f'd{n}': _mean(day[:-1], n, int(n * .8)) for n in (5, 20, 60)})
    f.update({f'g{n}': before / c[-back - n] - 1 if len(c) >= n + back else np.nan for n in (5, 20, 60, 250)})
    f.update(sw=_swing(r[:-1], 20, 15), vr=v[-1] / volume if volume else np.nan, hh=price / high.max() if len(high) >= 60 else np.nan,
             px=np.log(price), la=np.log(dollars), ln=night[-1], wd=weekday)
    if morning:
        f.update(sd=_swing(day[:-1], 60, 48), dn=price / c[-2] - 1, y1=day[-2], m30=price / o[-1] - 1)
        f['z'] = f['d60'] / f['sd'] if f['sd'] else np.nan
    else:
        f.update(sn=_swing(night, 60, 48), tod=price / o[-1] - 1, lh=price / x['price'] - 1 if x.get('price') else 0.0)
        f['z'] = f['n60'] / f['sn'] if f['sn'] else np.nan
    return f


def ranks(a: np.ndarray) -> np.ndarray:
    """0..1 against all names of the moment; equal values share their place; unknown stays unknown."""
    out, ok = np.full(len(a), np.nan), np.isfinite(a)
    _, back, n = np.unique(a[ok], return_inverse=True, return_counts=True)
    last = np.cumsum(n)
    out[ok] = ((last - n + 1 + last) / 2)[back] / len(a)
    return out


def predict(part: str, X: np.ndarray) -> np.ndarray:
    """Walks every row through every tree (the same answer as LightGBM gives, without needing it on the server)."""
    fact, cut, kind, left, right, value = (MODEL[f'{part}_{k}'] for k in ('fact', 'cut', 'kind', 'left', 'right', 'value'))
    X, out, rows = np.asarray(X, float), np.zeros(len(X)), np.arange(len(X))
    for root in MODEL[f'{part}_root']:
        at = np.full(len(X), root)
        go = rows
        while len(go):
            q = at[go]
            x, k = X[go, fact[q]], kind[q]
            unknown = np.isnan(x)
            x = np.where(unknown, 0.0, x)
            to_left = np.where(unknown & ((k >> 2) & 3 == 2), (k & 2) > 0, x <= cut[q])
            at[go] = np.where(to_left, left[q], right[q])
            go = go[at[go] >= 0]
        out += value[-1 - at]
    return out


def together(names: list, sides: list, part: str, book: dict) -> float:
    """Yearly swing of these names held together, the same amount of each, over the last 60 nights (or days before today)."""
    days = sorted({d for a in names for d in book[a]['days'][-LOOK - 1:]})
    days = (days if part == 'night' else days[:-1])[-LOOK:]
    at, M = {d: i for i, d in enumerate(days)}, np.zeros((len(days), len(names)))
    for j, a in enumerate(names):
        m = moves(book[a])[0 if part == 'night' else 1]
        for d, x in zip(book[a]['days'][-LOOK - 1:], m[-LOOK - 1:]):
            if d in at and np.isfinite(x):
                M[at[d], j] = x * sides[j]
    return float(M.mean(axis=1).std(ddof=1) * 252 ** .5) if len(days) > 1 else np.nan


def likeness(names: list, book: dict) -> np.ndarray:
    """How these names moved by day over the last 60 days before today: 1 = always together, -1 = always against each other. nan = fewer than 40 days in common."""
    days = sorted({d for a in names for d in book[a]['days'][-LOOK - 1:]})[:-1][-LOOK:]
    at, M = {d: i for i, d in enumerate(days)}, np.full((len(days), len(names)), np.nan)
    for j, a in enumerate(names):
        for d, x in zip(book[a]['days'][-LOOK - 1:], moves(book[a])[1][-LOOK - 1:]):
            if d in at:
                M[at[d], j] = x
    out = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i):
            both = np.isfinite(M[:, i]) & np.isfinite(M[:, j])
            x, y = M[both, i], M[both, j]
            out[i, j] = out[j, i] = np.corrcoef(x, y)[0, 1] if both.sum() >= 40 and x.std() > 0 and y.std() > 0 else np.nan
    return out


def power(part: str, swing: float) -> float:
    """The part of the money it uses, 0..1."""
    own = S['own'][part][-OWN:]
    if len(own) >= 10:
        swing = max(swing, float(np.std(own, ddof=1)) * 252 ** .5)
    return min(1.0, AIM / swing) if swing and np.isfinite(swing) else .3


def line_up(book: dict, now: dict, weekday: int, morning: bool) -> tuple:
    """(all names that count, best first, with their score; their facts)."""
    F = {}
    for a, x in book.items():
        f = facts(x, now.get(a), weekday, morning)
        if f:
            F[a] = f
    if len(F) < FEWEST:
        raise RuntimeError(f'only {len(F)} names could be read')
    R, W = (DAY_RANKS, DAY_RAW) if morning else (NIGHT_RANKS, NIGHT_RAW)
    A = {k: np.array([f[k] for f in F.values()], float) for k in set(R + W)}
    score = predict('day' if morning else 'night', np.column_stack([ranks(A[k]) for k in R] + [A[k] for k in W]))
    return sorted(zip(F, score.tolist()), key=lambda p: -p[1]), F


def real_cost(a: str, price: float) -> float:
    """Only for choosing. What the account is charged is cost() below, a little more than this on average."""
    return REAL[a] / 1e4 if a in REAL else .0003 + SHARE / price


def pick_night(book: dict, now: dict, weekday: int) -> dict:
    line, _ = line_up(book, now, weekday, False)
    best = [a for a, _ in sorted(line, key=lambda p: real_cost(p[0], now[p[0]]) - p[1])[:NIGHT_N]]
    return {'names': len(line), 'up': best, 'down': [], 'swing': together(best, [1] * len(best), 'night', book)}


def pick_day(book: dict, now: dict, weekday: int) -> dict:
    line, F = line_up(book, now, weekday, True)
    funds = [a for a, _ in line if book[a]['fund']]
    up = funds[:DAY_N]
    down = [a for a in reversed(funds) if F[a]['dn'] > NO_SHORT and a not in up][:DAY_N]
    if len(up) < DAY_N or len(down) < DAY_N:
        raise RuntimeError(f'only {len(funds)} funds could be read')
    return {'names': len(line), 'up': up, 'down': down, 'swing': together(up + down, [1] * DAY_N + [-1] * DAY_N, 'day', book)}


# ── money ──

def cost(part: str, price: float) -> float:
    return NIGHT_COST if part == 'night' else DAY_COST + SHARE / price


def value(p: dict) -> float:
    return p['size'] * p['side'] * (p['now'] / p['entry'] - 1)


def worth() -> float:
    """The money if everything was closed at the last known prices, before fees."""
    return S['equity'] + sum(value(p) for part in ('night', 'day') for p in S[part].values())


def allowed(today: str) -> str:
    """Why nothing new may be bought now. '' = go ahead."""
    money = worth()
    S['peak'] = max(S['peak'], money)
    if money < S['peak'] * (1 - KILL):
        S['killed'] = True
    if S['killed']:
        return 'down 25% from its best'
    return f'lost over {BAD_DAY:.0%} today, nothing new until tomorrow' if money < S['mark'][1] * (1 - BAD_DAY) else ''


def open_all(part: str, pick: dict, prices: dict, today: str, now: float) -> list:
    """Buys the picks of one part, the same amount of each."""
    names = [(a, 1) for a in pick['up']] + [(a, -1) for a in pick['down']]
    use = power(part, pick['swing'])
    size = round(max(0.0, S['equity']) * use / len(names), 2)
    end_run(part)
    for a, side in names:
        price = prices.get(a)
        if price and a not in S[part]:                   # still there = halted since yesterday: it stays as it is
            S[part][a] = {'id': f'{part}_{today}_{a}', 't': int(now), 'day': today, 'side': side, 'entry': price, 'now': price, 'size': size, 'seen': int(now)}
    S['run'][part] = {'day': today, 'use': use, 'n': 0, 'sum': 0.0}
    S[f'{part}_done'] = today
    S['last'][part] = {'t': int(now), 'names': pick['names'], 'up': pick['up'], 'down': pick['down'], 'swing': round(pick['swing'] * 100, 1), 'use': round(use * 100), 'each': size}
    return [f'{part.upper()} {len(S[part])} open, {use:.0%} of the money']


def close_one(part: str, a: str, price: float, now: float, why: str) -> float:
    p = S[part].pop(a)
    net = p['side'] * (price / p['entry'] - 1) - cost(part, p['entry'])
    pnl = p['size'] * net
    S['equity'] += pnl
    run = S['run'].get(part)
    if run and run['day'] == p['day']:
        run['n'] += 1
        run['sum'] += net
        run['usd'] = run.get('usd', 0.0) + pnl
    trade_ledger.record({'id': p['id'], 'box': part, 'asset': a, 'side': 'BUY' if p['side'] > 0 else 'SELL', 'entry_time': p['t'], 'exit_time': int(now), 'entry_price': p['entry'],
                         'exit_price': price, 'size_usd': p['size'], 'pnl_usd': round(pnl, 2), 'pnl_pct_net': round(net * 100, 4), 'ai_mode': 'none', 'exit_reason': why})
    return pnl


def end_run(part: str):
    """Writes down the result of one night or one day, as if all the money had been used: the next sizes depend on it."""
    run = S['run'].pop(part, None)
    if run and run['n']:
        S['own'][part] = (S['own'][part] + [run['sum'] / run['n']])[-250:]
        S['last'].setdefault(part + '_result', {})
        S['last'][part + '_result'] = {'day': run['day'], 'usd': round(run.get('usd', 0.0), 2), 'pct': round(run['sum'] / run['n'] * 100, 3)}


def adjust(p: dict, x: dict):
    """Splits and dividends since the buy change its buy price."""
    for t, kind, y in x['events']:
        if t > p['seen']:
            p['entry'] = p['entry'] / y if kind == 'split' else p['entry'] - y
            p['seen'] = t


def old_open(x: dict, i: int = -1) -> bool:
    """Yahoo's bar of day i carries exactly the opening price of the day before. In the first minutes after the bell that is usually yesterday's price that has not been replaced yet
    (24 December 2026, 9:31: 13 of 40 names, up to 12% wrong). Two equal opens in a row are possible, but rare."""
    i = i % len(x['o'])
    return i > 0 and abs(x['o'][i] / x['o'][i - 1] - 1) < 1e-6


def settle(part: str, charts: dict, today: str, now: float, after_close: bool) -> list:
    """Closes from the daily bars. Night: the first official open after the buy. Day (only what is left over, for example after a restart):
    the close of its own day. Both prices stay the same whenever they are read."""
    notes, ny = [], datetime.fromtimestamp(now, NY)
    early = ny.hour * 3600 + ny.minute * 60 < OPEN + 3600                         # after an hour an equal open is believed
    for a, p in list(S[part].items()):
        x = charts.get(a)
        if x:
            adjust(p, x)
            later = [i for i, d in enumerate(x['days']) if (d > p['day'] if part == 'night' else d == p['day'] and (d < today or after_close))]
            if later and part == 'night' and early and x['days'][later[0]] == today and old_open(x, later[0]):
                continue                                 # asked again in a minute
            if later:
                notes.append(f"{a} {close_one(part, a, float(x['o' if part == 'night' else 'c'][later[0]]), now, 'open' if part == 'night' else 'close'):+.2f}")
                continue
        if now - p['t'] > 6 * 86400:                     # it never opened again: bought out, or worse. Closed at the last price it had.
            notes.append(f"{a} {close_one(part, a, p['now'], now, 'no_price'):+.2f}")
    if notes and not S[part]:
        end_run(part)
    return notes


# ── reading the market ──

def read(d: dict) -> dict:
    """One Yahoo answer: about 13 months of days, today so far as the last one."""
    q, meta, ev = d['indicators']['quote'][0], d['meta'], d.get('events') or {}
    rows, day = {}, lambda t: sys.intern(datetime.fromtimestamp(t, NY).strftime('%Y-%m-%d'))       # intern: 2,800 names share one copy of every date
    price, live = float(meta.get('regularMarketPrice') or 0) or None, day(meta.get('regularMarketTime') or 0)
    for t, o, h, l, c, v in zip(d.get('timestamp') or [], q['open'], q['high'], q['low'], q['close'], q['volume']):
        k = day(t)
        if k == live:
            c = c or price                               # Yahoo leaves today's close empty at times
        if o and h and l and c:
            if k in rows:                                # Yahoo can send today twice while the market is open
                b = rows[k]
                o, h, l, v = b[0], max(h, b[1]), min(l, b[2]), max(v or 0, b[4])
            rows[k] = (o, h, l, c, v or 0)
    days = sorted(rows)[-262:]
    A = np.array([rows[k] for k in days], float).reshape(-1, 5)
    return {'days': days, 'o': A[:, 0], 'h': A[:, 1], 'l': A[:, 2], 'c': A[:, 3], 'v': A[:, 4], 'fund': meta.get('instrumentType') == 'ETF',
            'price': price,
            'events': sorted([(int(x['date']), 'split', float(x['numerator']) / float(x['denominator'])) for x in (ev.get('splits') or {}).values()]
                             + [(int(x['date']), 'dividend', float(x['amount'])) for x in (ev.get('dividends') or {}).values()])}


async def fetch(client, path: str, params: dict):
    """One question to Yahoo, up to three tries. None = it does not know this name."""
    for n in range(3):
        try:
            r = await client.get(f'https://query{1 + n % 2}.finance.yahoo.com{path}', params=params)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception:
            if n == 2:
                raise
        await asyncio.sleep(1 + 2 * n)


async def _many(jobs: list, at_once: int = 8) -> tuple:
    """Runs all jobs, a few at a time: ({key: answer}, {key: problem})."""
    out, bad, gate = {}, {}, asyncio.Semaphore(at_once)

    async with httpx.AsyncClient(headers={'User-Agent': 'Mozilla/5.0'}, timeout=20) as client:
        async def one(key, path, params, use):
            async with gate:
                try:
                    d = await fetch(client, path, params)
                    x = use(d) if d is not None else None
                    if x is not None:
                        out[key] = x
                except Exception as e:
                    bad[key] = str(e)[:60] or type(e).__name__
        await asyncio.gather(*(one(*j) for j in jobs))
    return out, bad


async def charts(names: list, days: int = 400) -> dict:
    """The daily bars of every name (13 months), today so far included."""
    t = int(time.time())
    p = {'period1': t - days * 86400, 'period2': t + 86400, 'interval': '1d', 'events': 'split,div'}
    out, bad = await _many([(a, f'/v8/finance/chart/{a}', p, lambda d: read(d['chart']['result'][0])) for a in names])
    S['last_error'] = f'could not read {", ".join(list(bad)[:3])}' + (f' and {len(bad) - 3} more' if len(bad) > 3 else '') if len(bad) > len(names) * .02 else ''
    return {a: x for a, x in out.items() if x['days']}


async def quotes(names: list, today: str, since: float = 0) -> dict:
    """The price right now, 20 names in one question. Names that did not trade today (or not since that second) are left out."""
    def use(d):
        out = {}
        for x in d['spark']['result']:
            m = (x.get('response') or [{}])[0].get('meta') or {}
            t = m.get('regularMarketTime') or 0
            if m.get('regularMarketPrice') and t >= since and datetime.fromtimestamp(t, NY).strftime('%Y-%m-%d') == today:
                out[x['symbol']] = float(m['regularMarketPrice'])
        return out
    parts = [names[i:i + 20] for i in range(0, len(names), 20)]
    got, _ = await _many([(i, '/v7/finance/spark', {'symbols': ','.join(p), 'range': '1d', 'interval': '1d'}, use) for i, p in enumerate(parts)])
    return {a: x for g in got.values() for a, x in g.items()}


_nap = asyncio.sleep


async def next_trades(names: list, today: str, since: float) -> dict:
    """{name: (price, second)}: the first real trade of each name after that second, asked for up to a minute. A name nobody trades in that time is left out: its last price can be minutes old and nobody could buy at it any more."""
    out = {}
    for i in range(13):
        got = await quotes([a for a in names if a not in out], today, since)
        out.update({a: (p, int(time.time())) for a, p in got.items()})
        if len(out) == len(names) or i == 12:
            break
        await _nap(5)
    return out


async def newcomers(today: str):
    """Once a day: names that trade a lot but are not on the list yet."""
    def use(d):
        return [q['symbol'] for q in d['finance']['result'][0]['quotes'] if q.get('quoteType') in ('EQUITY', 'ETF') and (q.get('regularMarketPrice') or 0) >= MIN_PRICE
                and (q.get('averageDailyVolume3Month') or 0) * q['regularMarketPrice'] >= MIN_DAY / 2]
    got, _ = await _many([((k, n), '/v1/finance/screener/predefined/saved', {'scrIds': k, 'count': 250, 'start': n}, use) for k, n in
                          (('most_actives', 0), ('most_actives', 250), ('most_actives_etfs', 0), ('most_actives_etfs', 250), ('day_gainers', 0), ('day_losers', 0))])
    known = set(NAMES)
    S['extra'] = (S['extra'] + [a for a in dict.fromkeys(a for g in got.values() for a in g) if a not in known and a not in S['extra']])[-600:]
    S['extra_day'] = today


async def morning(today: str) -> dict:
    """Every name with its history and today so far, about a minute. The first one who asks reads it, the other gets the same copy."""
    async with _reading:
        if SHARED.get('day') != today:
            t, (day, n, last) = time.time(), SHARED.get('tries', ('', 0, 0))
            if day == today and n >= 3 and t - last < 600:
                raise RuntimeError('the big reading failed three times, next try in a few minutes')
            SHARED['tries'] = (today, n + 1 if day == today else 1, t)
            live = await _read_names(today)
            SHARED.clear()
            SHARED.update(day=today, names=live, took=round(time.time() - t))
        return SHARED


async def _read_names(today: str) -> dict:
    if S['extra_day'] != today:
        try:
            await newcomers(today)
        except Exception as e:
            print(f'NIGHT BOT: no newcomers today, {e}')
    names = list(dict.fromkeys(NAMES + SP500 + VOLATILE + S['extra']))
    got = await charts(names)
    live = {a: x for a, x in got.items() if x['days'][-1] == today}
    if len(live) < len(names) / 2:
        raise RuntimeError(f'only {len(live)} of {len(names)} names could be read')
    again = [a for a, x in live.items() if old_open(x)][:400]                      # an open that may still be yesterday's: ask once more, two facts of the model hang on it
    if again:
        live.update({a: x for a, x in (await charts(again)).items() if x['days'][-1] == today})
    return live


async def read_all(part: str, today: str):
    """The big reading, about a minute: every name with its history. Kept in memory until the trade a few minutes later."""
    t = time.time()
    if BOOK.get('tries', ('', '', 0))[:2] != (today, part):
        BOOK['tries'] = (today, part, 0)
    if BOOK['tries'][2] >= 3:
        raise RuntimeError('the big reading failed three times, no trade this time')
    tries = BOOK['tries'] = (today, part, BOOK['tries'][2] + 1)
    if part == 'day':
        live = (await morning(today))['names']
    else:
        SHARED.clear()
        live = await _read_names(today)
    BOOK.clear()
    BOOK.update(day=today, part=part, names=live, took=round(time.time() - t), tries=tries)


# ── the day ──

async def trade(part: str, today: str, weekday: int) -> list:
    """Picks and opens one part at the prices of this moment."""
    if BOOK.get('day') != today or BOOK.get('part') != part:
        await read_all(part, today)                      # after a restart, or when the first reading failed
        for x in BOOK['names'].values():                 # no price from half an hour ago: the last-half-hour fact stays neutral
            x['price'] = None
    book = BOOK['names']
    now = await quotes(list(book), today)
    if len(now) < len(book) * .8:
        raise RuntimeError(f'only {len(now)} of {len(book)} prices could be read')
    since = int(time.time())
    pick = await asyncio.to_thread(pick_night if part == 'night' else pick_day, book, now, weekday)
    got = await next_trades(pick['up'] + pick['down'], today, since)
    notes = open_all(part, pick, {a: p for a, (p, _) in got.items()}, today, time.time())
    for a, p in S[part].items():
        if a in got and p['day'] == today:
            p['t'] = p['seen'] = got[a][1]               # each name at its own second
    return notes


async def look() -> dict:
    """What it would buy with the last prices. Changes nothing. Used to check that the server can read everything in time."""
    t = time.time()
    got = await charts(list(dict.fromkeys(NAMES + SP500 + VOLATILE + S['extra'])))
    last = got['SPY']['days'][-1]
    book = {a: x for a, x in got.items() if x['days'][-1] == last}
    took, t = round(time.time() - t), time.time()
    now = await quotes(list(book), last)
    quick = round(time.time() - t, 1)
    wd = datetime.fromisoformat(last).isoweekday()
    out = {'day': last, 'names': len(book), 'read_s': took, 'prices': len(now), 'prices_s': quick}
    for part, f in (('night', pick_night), ('day', pick_day)):
        p = await asyncio.to_thread(f, book, now, wd)
        out[part] = {**p, 'swing': round(p['swing'] * 100, 1), 'use': round(power(part, p['swing']) * 100)}
    return out


def times(shut: int) -> list:
    """The moments of a market day (seconds of the day, New York). shut = the minute the market closes."""
    s = shut * 60
    return [OPEN, BOOKED, READ_1, MORNING, s - READ_2, s - EVENING, s + 1200]


async def step(now: float) -> int:
    """Does what is due at this moment. Returns after how many seconds to look again."""
    ny = datetime.fromtimestamp(now, NY)
    today, sec, shut, notes, wait = ny.strftime('%Y-%m-%d'), ny.hour * 3600 + ny.minute * 60 + ny.second, closes_at(ny.strftime('%Y-%m-%d')), [], TICK_S
    if shut:
        s = shut * 60
        if not S['mark'] or S['mark'][0] != today:
            S['mark'] = [today, S['equity']]             # finished trades up to yesterday: tonight's sale counts for today
        old = [a for a, p in S['night'].items() if p['day'] < today]
        if old and sec >= BOOKED:                        # sold at the open
            notes += settle('night', await charts(old, 12), today, now, False)
            wait = 60 if any(p['day'] < today for p in S['night'].values()) and sec < OPEN + 3600 else wait
        left = [a for a, p in S['day'].items() if p['day'] < today or sec >= s + 1200]
        if left:                                         # only after a restart at a bad moment
            notes += settle('day', await charts(left, 12), today, now, sec >= s + 1200)
        if S['day'] and not left and sec < s:
            px = await quotes(list(S['day']), today)
            for a, p in S['day'].items():
                p['now'] = px.get(a, p['now'])
            lost = S['mark'] and S['mark'][0] == today and worth() < S['mark'][1] * (1 - BAD_DAY)
            if sec >= s - EVENING or lost:
                for a in [a for a in S['day'] if a in px]:
                    close_one('day', a, px[a], now, 'close' if sec >= s - EVENING else 'bad_day')
                wait = 15 if S['day'] else wait
                if not S['day']:
                    end_run('day')
                notes.append('day bets closed')
        if S['enabled'] and OPEN <= sec < s - LAST:
            why = allowed(today)
            if why:
                S['last']['why'] = [today, why]
            for part, read_at, go, end in (('day', READ_1, MORNING, TOO_LATE), ('night', s - READ_2, s - EVENING, s - LAST)):
                if why or S[f'{part}_done'] == today or not read_at <= sec < end or part == 'night' and S['day'] and go <= sec < go + 120:
                    continue
                wait = 15                                # a try that failed is repeated quickly
                if sec < go:
                    if BOOK.get('day') != today or BOOK.get('part') != part:
                        await read_all(part, today)
                    wait = min(TICK_S, max(.5, go - sec - (time.time() - now) + .5))
                else:
                    notes += await trade(part, today, ny.isoweekday())
                    wait = TICK_S
                    BOOK.clear()
        own = list(S['night'])
        if own and sec >= s - EVENING and sec < s + 1200 and not notes:
            px = await quotes(own, today)
            for a, p in S['night'].items():
                p['now'] = px.get(a, p['now'])
        S['last_tick'] = int(now)
        if notes:
            print('NIGHT BOT:', '; '.join(notes)[:600])
        save()
        sec += time.time() - now
        for t in times(shut):                            # be on time for the next moment
            if 0 < t - sec < wait:
                wait = t - sec + .5
    return wait


async def loop():
    """Buys only while started. After STOP what it owns is still closed on time: the night at the next open, the day at 15:50."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(12)
    while True:
        wait = TICK_S
        try:
            wait = await step(time.time())
        except Exception as e:
            S['last_error'] = str(e)[:150] or type(e).__name__
            print(f'NIGHT BOT: {e}')
            wait = 20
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
    if _wake:
        _wake.set()


def next_moment(now: float):
    """The next time it buys something: (unix time, 'night' or 'day')."""
    d = datetime.fromtimestamp(now, NY)
    for k in range(12):
        x = (d + timedelta(days=k)).replace(hour=0, minute=0, second=0, microsecond=0)
        day = x.strftime('%Y-%m-%d')
        shut = closes_at(day)
        for part, sec in (('day', MORNING), ('night', (shut or 0) * 60 - EVENING)):
            t = int(x.replace(hour=sec // 3600, minute=sec % 3600 // 60).timestamp()) if shut else 0
            if shut and t > now - 60 and S[f'{part}_done'] != day:
                return t, part
    return None, None


def status() -> dict:
    now, both = time.time(), [(part, a, p) for part in ('night', 'day') for a, p in S[part].items()]
    fees = sum(p['size'] * cost(part, p['entry']) for part, _, p in both)
    t, what = next_moment(now)
    own = {k: {'n': len(v), 'up': sum(x > 0 for x in v)} for k, v in S['own'].items()}
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(worth() - fees, 2), 'start_equity': S['start_equity'],
            'open': sorted([{'asset': a, 'part': part, 'side': 'UP' if p['side'] > 0 else 'DOWN', 'pct': round(p['side'] * (p['now'] / p['entry'] - 1) * 100, 2), 'size': p['size'],
                             'usd': round(value(p), 2)} for part, a, p in both], key=lambda x: -x['usd']),
            'next': t, 'next_part': what, 'last': S['last'], 'own': own, 'names': len(NAMES) + len(S['extra']), 'killed': S['killed'],
            'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
