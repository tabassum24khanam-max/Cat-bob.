"""
DIP BOT, two moods. No AI, $0 to run. Paper money only.

Ten minutes before the US market closes it reads the whole S&P 500, the volatile list and 28 funds.
  stock dips  above the 200-day average (still trending up) but just sold off hard (RSI2 under 5), and only while the market is
              scared: the VIX fear index above its own 1-year middle. Wildest stocks first. 10% of the money each (5% for volatile
              stocks that are not in the index).
  fund dips   the same dip with RSI2 under 10, in any mood: SPY QQQ IWM DIA MDY with 20% of the money each, then 23 sector funds
              with 10% each, wildest first.
  sell        the morning after a close back above the 5-day average, or after 10 trading days.
  waiting     money no dip needs owns SPY, but only while the market is calm (VIX at or under its 1-year middle) and SPY is above
              its 200-day average. Otherwise it is cash. A dip always comes first: SPY is sold to pay for it.
  cash        what is left over earns bank interest, as at a real broker: the 3-month rate (^IRX) minus half a percent.
Never more than 100% of the money, nothing borrowed. No stop-loss: stops of 8 to 20% earned less in the tests (a sold-off stock is
sold just before it bounces). Worst single trades: -30% to -53%, at most a tenth of the money each.

Whole account after costs, with the real index members of each year (docs_edge_search.txt sections 11 and 15):
              a year   worst drop   wins     SPY held all the time
  1999-2004    +6.0%      14%       67%       +1.1%    48%      funds only; years never looked at before the rule was final
  2005-2012    +9.4%      19%       69%       +4.2%    55%
  2013-2020   +14.0%      19%       66%      +14.7%    34%
  2021-2026   +13%        18%       64%      +13.7%    25%      2026 alone: about -5%. The version before this one: +9%, drop 20%.
So: about what SPY makes, with a much smaller fall. Which dip gets the last free slot is luck, and that luck alone moves 2021-2026
between +11.6% and +15.3% a year. Paper money until its live record agrees.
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
SECTORS = 'XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH XBI IBB KRE ITB XHB XRT XOP OIH XME IYR IYT'.split()
FUNDS = INDEX + SECTORS
MEMBERS, FEAR, REST = set(SP500), '^VIX', 'SPY'           # REST: what the waiting money owns while the market is calm
RATE, RATE_CUT = '^IRX', .5                              # interest on cash nobody uses: 3-month rate minus this, % a year
STOCKS = SP500 + [a for a in VOLATILE if a not in MEMBERS]

RSI_STOCK, RSI_FUND, MAX_DAYS = 5.0, 10.0, 10
KILL = .25                                               # down this much from its best: something is wrong, stop buying until START is pressed again
OPEN, BUY_BEFORE = 9 * 60 + 31, 10                       # New York minutes: sells from 9:31, buys in the last 10 minutes
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'dip_state.json')
TICK_S = 300
NY = ZoneInfo('America/New_York')

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'park': None, 'peak': 0.0, 'killed': False, 'bank': 0.0, 'bank_t': 0,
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
    return .20 if a in INDEX else .10 if a in MEMBERS or a in SECTORS else .05


REST_COST = .0004                                        # buy and sell together, same as in the tests


def cost(a) -> float:
    return .0006 if a in FUNDS else .0010 if a in MEMBERS else .0020


def value(p) -> float:
    return p['size'] * (p['now'] / p['entry'] - 1) if p else 0.0


def mood(vix: dict, spy: dict) -> dict:
    """scared: VIX is above the middle of its last 252 days, today included.
    rest: may the waiting money own SPY? Only when calm and SPY is above its 200-day average. None = VIX could not be read."""
    if not vix or not vix['price'] or len(vix['c']) < 200:
        return {'vix': None, 'vix_middle': None, 'scared': False, 'rest': None}
    mid = statistics.median(vix['c'][-251:] + [vix['price']])
    scared, c = vix['price'] > mid, spy['c'][-199:] + [spy['price']]
    return {'vix': round(vix['price'], 2), 'vix_middle': round(mid, 2), 'scared': scared, 'rest': not scared and len(c) == 200 and c[-1] > sum(c) / 200}


def pick(mk: dict, scared: bool) -> tuple:
    """Every dip right now: (what to buy, in order; the stock dips left alone because the market is calm)."""
    stocks, funds = [], []
    for a, m in mk.items():
        if not m['price'] or len(m['c']) < 200 or a in (FEAR, RATE):
            continue
        c = m['c'][-251:] + [m['price']]
        if not m['price'] > sum(c[-200:]) / 200:
            continue
        r = rsi2(c)
        if r < (RSI_FUND if a in FUNDS else RSI_STOCK):
            h, l = m['h'][-251:] + [max(m['high'] or 0, m['price'])], m['l'][-251:] + [min(m['low'] or m['price'], m['price'])]
            if a in INDEX:
                funds.append((INDEX.index(a) - 9, a, r))                     # index funds before sector funds
            else:
                (funds if a in SECTORS else stocks).append((-wildness(h, l, c), a, r))
    stocks, funds = [(a, r) for _, a, r in sorted(stocks)], [(a, r) for _, a, r in sorted(funds)]
    return (stocks + funds, []) if scared else (funds, stocks)


def buy(order: list, mk: dict, now: float) -> list:
    notes, P = [], S['positions']
    money = S['equity'] + sum(value(p) for p in P.values()) + value(S['park'])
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


def rest(mk: dict, calm, now: float) -> list:
    """The money no dip needs: in SPY when calm is True, cash when False. None: only what the dips needed comes out."""
    p, price = S['park'], (mk.get(REST) or {}).get('price')
    if not price:
        return []
    if p:
        p['now'] = price
    have = p['size'] + value(p) if p else 0.0
    free = max(0.0, S['equity'] + value(p) - sum(x['size'] for x in S['positions'].values()))
    goal = 0.0 if S['killed'] or calm is False else free if calm else min(have, free)
    move = goal - have
    if abs(move) < 1:
        return []
    if move > 0:
        size = (p['size'] if p else 0) + move
        shares = (p['size'] / p['entry'] if p else 0) + move / price
        S['park'] = {'id': f'rest_{int(now)}', 't': int(now), 'day': datetime.fromtimestamp(now, NY).strftime('%Y-%m-%d'), **(p or {}),
                     'entry': size / shares, 'now': price, 'size': size, 'seen': int(now)}
    else:
        part = -move / have
        size, pnl = part * p['size'], part * (value(p) - p['size'] * REST_COST)
        S['equity'] += pnl
        p['size'] -= size
        if goal < 1:
            S['park'] = None
        trade_ledger.record({'id': f"{p['id']}_{int(now)}", 'box': 'dip_rest', 'asset': REST, 'side': 'BUY', 'entry_time': p['t'], 'exit_time': int(now),
                             'entry_price': p['entry'], 'exit_price': price, 'size_usd': round(size, 2), 'pnl_usd': round(pnl, 2),
                             'pnl_pct_net': round(pnl / size * 100, 4), 'ai_mode': 'none', 'exit_reason': 'needed' if goal else 'not_calm'})
    return [f'REST {REST} {move:+.0f}']


def bank(m, now: float) -> float:
    """Interest since the last check on the cash nobody used. A long break (bot off) pays for one day only."""
    days, rate = (now - S['bank_t']) / 86400, ((m or {}).get('price') or ((m or {}).get('c') or [0])[-1])
    idle = S['equity'] - sum(p['size'] for p in S['positions'].values()) - (S['park']['size'] if S['park'] else 0)
    x = max(0.0, idle) * max(0.0, rate - RATE_CUT) / 100 * (days if days <= 5 else 1) / 365 if S['bank_t'] and 0 < rate < 25 else 0.0
    S['bank_t'] = int(now)
    S['bank'] += x
    S['equity'] += x
    return x


def refresh(p: dict, m: dict):
    """Today's price of something it owns. Splits and dividends since the buy change its buy price."""
    for t, kind, x in m['events']:
        if t > p['seen']:
            p['entry'] = p['entry'] / x if kind == 'split' else p['entry'] - x
            p['seen'] = t
    p['now'] = m['price']


def update(mk: dict, now: float) -> list:
    """Fresh prices for what it owns, and sells whatever finished its rule at the last close."""
    notes = []
    if S['park'] and (mk.get(REST) or {}).get('price'):
        refresh(S['park'], mk[REST])
    for a, p in list(S['positions'].items()):
        m, why = mk.get(a), None
        if m and m['price']:
            refresh(p, m)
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
    everything = list(dict.fromkeys(STOCKS + FUNDS + [FEAR, RATE] + list(S['positions'])))
    mk = await market(everything, today)
    n = sum(bool(x['price']) for x in mk.values())
    if n < len(everything) / 2 or not (mk.get(REST) or {}).get('price'):
        raise RuntimeError(f'only {n} of {len(everything)} prices could be read')
    m = mood(mk.get(FEAR), mk[REST])
    order, calm = pick(mk, m['scared'])
    out = {'t': int(now), 'read': n, 'of': len(everything), **m,
           'dips': [a for a, _ in order], 'left_alone': [a for a, _ in calm], 'bought': []}
    if trade:
        bank(mk.get(RATE), now)                           # before today's buys: the cash that waited since the last check
        notes = update(mk, now)
        try:                                              # the prices it really buys at: read again now
            mk.update({a: x for a, x in (await market(list(dict.fromkeys([a for a, _ in order[:40]] + [REST])), today)).items() if x['price']})
        except Exception:
            pass                                          # the first reading is a minute old at most
        notes += buy(order, mk, time.time())
        notes += rest(mk, m['rest'], time.time())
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
    """Buys only while started. After STOP the waiting money leaves SPY at once and the open dips are still sold by the rules."""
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
                elif S['positions'] or S['park']:
                    own = list(dict.fromkeys(list(S['positions']) + ([REST] if S['park'] else [])))
                    mk = await market(own, today)
                    if not all((mk.get(a) or {}).get('price') for a in own):
                        wait = 60                                                                    # just after the open some prices are still yesterday's
                    notes = update(mk, now) + ([] if S['enabled'] else rest(mk, False, now))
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
    if not S['enabled']:
        S['bank_t'] = int(time.time())                    # no interest for the time it was off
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


def status() -> dict:
    P, k = S['positions'], S['park']
    now, live, fees = time.time(), sum(value(p) for p in P.values()) + value(k), sum(p['size'] * cost(a) for a, p in P.items()) + (k['size'] * REST_COST if k else 0)
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(S['equity'] + live - fees, 2), 'start_equity': S['start_equity'],
            'open': [{'asset': a, 'pct': round((p['now'] / p['entry'] - 1) * 100, 2), 'size': p['size'], 'since': p['day']} for a, p in P.items()],
            'resting': {'asset': REST, 'usd': round(k['size'] + value(k), 2), 'pct': round((k['now'] / k['entry'] - 1) * 100, 2), 'since': k['day']} if k else None,
            'watching': len(STOCKS), 'funds': len(FUNDS), 'next_check': next_check(now), 'scan': S['scan'],
            'killed': S['killed'], 'bank': round(S['bank'], 2), 'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
