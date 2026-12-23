"""
VOTING POWER: who has earned a say in how much V3.5 bets.

The old confidence system marked its own homework: when a trade closed, it graded each voter's NEWEST opinion, given after the
price had already moved. Here every opinion is written down with the price of that moment, and the market marks it one day later.

A voter starts with power 0. It gets power only when all of this is true, and loses it again when it stops being true:
  * 100 marked calls on 20 different days (a voter that repeats itself all day on one asset counts once a day);
  * it makes money after fees;
  * it is right so much more often than a coin that luck is very unlikely: t of 3.5, counted by day, because calls on one day move
    together. With ten voters and no skill at all, one of them gets there in about 1 year out of 12; a voter that is right 60% of
    the time gets there in about two months.
Power is 0.5 for a voter that is right 55% of the time and 1 at 60%. Proven voters who agree with a trade make the bet up to half
bigger, proven voters who disagree make it up to half smaller. Nobody proven = every bet has the same size.
Doing the opposite of a bad voter is not done: tested on 1,785 real calls, that was the luck of a few days in July.
"""
import asyncio
import json
import os
import time

import trade_ledger
from trading_engine import cost_bps, market_open

FILE = os.path.join(trade_ledger.STORAGE_DIR, 'votes.json')
DAY = 86400
MIN_CALLS, MIN_DAYS, MIN_T = 100, 20, 3.5

# voter: (name on the screen, then its old record, marked one day later: calls, % right). The AI voices: Bob's own saved runs, Apr-Dec 2026. Trend and quality
# score: old prices.
VOTERS = {
    'judge': ('AI judge', 1785, 50),
    'sure': ('AI judge when 60% sure or more', 249, 38),
    'united': ('All 3 AI judges agree', 117, 50),
    'analyst': ('AI chart analyst', 118, 47),
    'news': ('AI news desk (real, dated news since 23 Dec)', 103, 58),
    'claude': ('Claude, every half hour', 0, None),
    'picks_news': ('AI news check of the picks (marked the same evening)', 0, None),
    'money': ('Smart money score', 121, 58),
    'model': ('Price model (no AI)', 0, None),
    'trend': ('1 hour, 4 hour and daily trend', 32868, 46),
    'quality': ('Quality score 7 or more', 19563, 48),
}
# measured on old prices, after costs: docs_edge_search.txt sections 15 and 16
PROVEN = [('Stock dips while the market is scared', 3483, 65, 'Dip bot'), ('Index fund dips', 323, 72, 'Dip bot'), ('Sector fund dips', 1490, 67, 'Dip bot'),
          ('Coins with pushy buyers', 336, 59, 'Coin bot, weeks'), ('Coins with a low betting fee', 336, 56, 'Coin bot, weeks'),
          ('Its four facts together', 336, 62, 'Coin bot, weeks'), ('Best 40 stocks over night', 588, 61, 'Night & Day bot, weeks'),
          ('Best and worst 5 funds by day', 588, 60, 'Night & Day bot, weeks')]
USELESS = [('32 chart signals (RSI, MACD, trend and so on)', 105457, 'about 50')]

S = {'open': {}, 'days': {}}       # open: 'voter|asset' -> [side, price, time].  days: voter -> {day: [calls, right, sum of % after fees]}


def load():
    try:
        S.update(json.load(open(FILE)))
    except FileNotFoundError:
        pass
    except Exception as e:
        os.replace(FILE, FILE + f'.broken_{int(time.time())}')      # never overwrite a file we could not read
        print(f'votes: unreadable file kept aside: {e}')


def save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(S, f)
    os.replace(FILE + '.tmp', FILE)


def said(r: dict) -> dict:
    """What each voter said in one V3.5 analysis: {voter: 1 for up, -1 for down}. A voter with no opinion is left out."""
    side = lambda x: {'BUY': 1, 'BULLISH': 1, 'SELL': -1, 'BEARISH': -1}.get(str(x or '').upper(), 0)
    part = lambda k: r.get(k) or {}
    judge = 0 if r.get('original_decision') else side(r.get('decision'))      # original_decision: the judge had no view and the analyst's was used
    up = part('ml').get('score') or 50
    trend = sum(bool(part('mtf').get(k + '_bull')) - bool(part('mtf').get(k + '_bear')) for k in ('daily', 'h4', 'h1'))
    out = {'judge': judge, 'sure': judge if (r.get('confidence') or 0) >= 60 else 0, 'united': judge if r.get('genuine_unanimity') else 0,
           'analyst': side(part('quant').get('direction')), 'news': side(part('news').get('sentiment')),
           'money': side(part('smart_money_intel').get('direction')), 'model': 1 if up > 55 else -1 if up < 45 else 0,
           'trend': 1 if trend >= 2 else -1 if trend <= -2 else 0, 'quality': judge if (part('pqs').get('score') or 0) >= 7 else 0}
    return {k: v for k, v in out.items() if v}


def note(asset: str, price: float, calls: dict):
    """Write the calls down at this price. While a voter's call on this asset waits for its mark, its new ones are not counted."""
    if not price or price <= 0:
        return
    new = {f'{v}|{asset}': [s, float(price), int(time.time())] for v, s in calls.items() if f'{v}|{asset}' not in S['open']}
    if new:
        S['open'].update(new)
        save()


def mark(voter: str, day: str, move: float, fee: float):
    """A call that somebody else has marked already (picker.py, at the end of the same day). move: % in the direction of the call, fee: its cost in %."""
    d = S['days'].setdefault(voter, {}).setdefault(day, [0, 0, 0.0])
    d[0] += 1; d[1] += move > 0; d[2] = round(d[2] + move - fee, 4)
    save()


async def mark_due(fetch_price) -> int:
    """Mark every call that is a day old at the price of now. Stocks wait until their market is open."""
    now, px, n = time.time(), {}, 0
    for key, (side, was, t) in list(S['open'].items()):
        voter, asset = key.split('|', 1)
        if now - t < DAY or not market_open(asset):
            continue
        if asset not in px:
            try:
                px[asset] = float((await fetch_price(asset)).get('price') or 0)
            except Exception:
                px[asset] = 0
        if px[asset] <= 0:
            continue
        move = side * (px[asset] / was - 1) * 100
        d = S['days'].setdefault(voter, {}).setdefault(time.strftime('%Y-%m-%d', time.gmtime(t)), [0, 0, 0.0])
        d[0] += 1; d[1] += move > 0; d[2] = round(d[2] + move - cost_bps(asset) / 100, 4)
        del S['open'][key]
        n += 1
    if n:
        save()
    return n


async def loop(fetch_price):
    load()
    await asyncio.sleep(50)
    while True:
        try:
            await mark_due(fetch_price)
        except Exception as e:
            print(f'votes: {e}')
        await asyncio.sleep(300)


def record(voter: str) -> dict:
    D = list(S['days'].get(voter, {}).values())
    calls, k = sum(d[0] for d in D), len(D)
    if not calls:
        return {'calls': 0, 'days': 0, 'right_pct': None, 'avg_pct': None, 'power': 0.0}
    right, avg = 100 * sum(d[1] for d in D) / calls, sum(d[2] for d in D) / calls
    x = [d[1] / d[0] - .5 for d in D]
    m = sum(x) / k
    sd = max((sum((i - m) ** 2 for i in x) / max(k - 1, 1)) ** .5, .05)
    earned = calls >= MIN_CALLS and k >= MIN_DAYS and avg > 0 and m / sd * k ** .5 >= MIN_T
    return {'calls': calls, 'days': k, 'right_pct': round(right, 1), 'avg_pct': round(avg, 3), 'power': round(max(0.0, min(1.0, (right - 50) / 10)), 2) if earned else 0.0}


def push(calls: dict, direction: str) -> float:
    """-1 to 1: how much the voters with power like this trade. 0 while nobody has power."""
    s = 1 if direction == 'BUY' else -1
    return max(-1.0, min(1.0, sum(record(v)['power'] * c * s for v, c in calls.items())))


def report() -> dict:
    return {'voters': [{'id': v, 'name': n, 'before_calls': c, 'before_right': r, **record(v)} for v, (n, c, r) in VOTERS.items()],
            'proven': [{'name': n, 'checked': c, 'right': r, 'bot': b} for n, c, r, b in PROVEN], 'useless': [{'name': n, 'checked': c, 'right': r} for n, c, r in USELESS],
            'needs_calls': MIN_CALLS, 'waiting': len(S['open'])}
