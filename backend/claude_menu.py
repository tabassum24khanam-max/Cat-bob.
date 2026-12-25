"""
THE MENU FOR CLAUDE: everything V3.5 may pick from (about 400 funds and stocks), one short line for each thing they follow ("chip makers", "Bitcoin", "Tesla"), the most unusual first.

Free, no AI. It says what moved and how unusual that is, never what V3.5 thinks of it, so both keep thinking for themselves. Details (news, 15-minute prices, costs, stop) come only for the names Claude asks for.
Once a day the daily prices of all names are read (about 15 seconds), after that only the prices of the moment (about one second). Nothing here touches the big morning reading of V3.5.
"""
import asyncio
import json
import os
import time
from datetime import datetime

import night_bot as N
import pick_news
import picker as P

BASE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'claude_names.json')))      # every name that stood in V3.5's line between October and December 2026
QUIET, LINES = .018, 70                                  # things that move less than this in a usual day are not on the menu (they can still be asked for and traded); how many lines
SURE = 9 * 3600 + 50 * 60                                # before 9:50 New York an opening price may still be yesterday's (see night_bot.old_open): the daily prices are read again then

T = {'day': '', 'early': False, 'names': {}, 'last': {}, 'now': {}, 'at': 0, 'error': ''}      # names: {ticker: facts of today}; last: the prices of the brief before
_lock = asyncio.Lock()


def _day(t: float) -> tuple:
    ny = datetime.fromtimestamp(t, N.NY)
    return ny.strftime('%Y-%m-%d'), ny.hour * 3600 + ny.minute * 60 + ny.second


def _facts(x: dict, today: str, early: bool):
    """What we keep of one name's daily prices. None = did not trade today, too young, too small, or a share merge today."""
    c, o, v = x['c'], x['o'], x['v']
    if x['days'][-1] != today or len(c) < 30 or any(kind == 'split' and _day(t)[0] == today for t, kind, _ in x['events'][-3:]):
        return None
    dollars, usual = N._mean((c * v)[:-1], 20, 15), N._swing((c[1:] / c[:-1] - 1)[:-1], 20, 15)
    if not dollars >= P.LEAST or not usual > 0:
        return None
    return {'before': float(c[-2]), 'open': None if early and N.old_open(x) else float(o[-1]), 'c5': float(c[-6]), 'c20': float(c[-21]), 'usual': float(usual), 'dollars': float(dollars), 'fund': x['fund']}


async def ready() -> dict:
    """{ticker: facts} of today, read once a day (and once more after 9:50 when the first reading was earlier)."""
    async with _lock:
        t = time.time()
        today, sec = _day(t)
        if T['day'] != today or T['early'] and sec >= SURE:
            names = [a for a in dict.fromkeys([*BASE, *(N.S.get('extra') or [])[-150:]]) if a not in P.OUTSIDE]                      # extra: new names that trade a lot, found by the Night bot
            got = await N.charts(names, 60)
            facts = {a: f for a, x in got.items() if x['days'] and (x['fund'] or a in P.LISTED) and (f := _facts(x, today, sec < SURE))}
            if len(facts) < 50:
                T['error'] = f'only {len(facts)} of {len(names)} names could be read'
                return T['names'] if T['day'] == today else {}
            T.update(day=today, early=sec < SURE, names=facts, error='')
        return T['names']


async def prices() -> dict:
    """The prices of this moment for the whole menu. The ones of the brief before are kept, to show what moved since then."""
    names, t = await ready(), time.time()
    now = await P.live(list(names)) if names else {}
    if T['now'] and t - T['at'] > 600:
        T['last'] = {'t': T['at'], 'p': {a: q['price'] for a, q in T['now'].items()}}
    if T['last'] and _day(T['last']['t'])[0] != _day(t)[0]:
        T['last'] = {}
    if not T['now'] or t - T['at'] > 600:
        T.update(now=now, at=t)
    return {a: q for a, q in now.items() if q['age'] <= P.OLD_QUOTE and abs(q['price'] / names[a]['before'] - 1) <= P.STRANGE and pick_news.about(a, q['name'])['what'] not in P.NO_KIND}


def knows(a: str) -> bool:
    return T['day'] == _day(time.time())[0] and a in T['names']


def terms(a: str, price: float) -> tuple:
    """(cost of buying and selling in 0.01%, its usual move in a day)."""
    return (round((N.DAY_COST + N.SHARE / price) * 1e4, 3), T['names'][a]['usual']) if knows(a) else P.terms(a, price)


def lines(now: dict, always=()) -> list:
    """The menu: one line for each thing, the most unusual move first. always: tickers whose line is shown in any case."""
    things = {}
    for a, q in now.items():
        x = pick_news.about(a, q['name'])
        things.setdefault(x['what'], []).append((a, x['x']))
    out = []
    for what, group in things.items():
        a, x = min(group, key=lambda g: (abs(abs(g[1]) - 1) > .01, g[1] < 0, -T['names'][g[0]]['dollars']))          # the thing itself if we have it, else its most traded fund
        f, p = T['names'][a], now[a]['price']
        usual = f['usual'] / abs(x)
        if usual < QUIET and not any(g[0] in always for g in group):
            continue
        pct = lambda was: round((p / was - 1) / x * 100, 1) + 0.0 if was else None      # + 0.0: no "-0.0"
        old = T['last'].get('p', {}).get(a)
        today = pct(f['before'])
        name = lambda g: g[0] if g[1] == 1 else f'{g[0]} {g[1]:g}x'
        text = f"{what}: {today:+} today ({abs(today) / usual / 100:.1f} usual days)" + (f", {pct(f['open']):+} since the open" if f['open'] else '') + (f', {pct(old):+} since the last brief' if old else '')
        text += f", {pct(f['c5']):+} in 5 days, {pct(f['c20']):+} in 20 | " + ', '.join(name(g) for g in sorted(group, key=lambda g: -T['names'][g[0]]['dollars'])[:6])
        out.append((any(g[0] in always for g in group), abs(today) / usual, text))
    out.sort(key=lambda r: (-r[0], -r[1]))
    return [r[2] for r in out[:LINES]]


async def market() -> dict:
    """The whole market in a few numbers: move today in %, and the fear index itself."""
    got = await P.live(['SPY', 'QQQ', 'IWM', '^VIX', 'BTC-USD', 'CL=F', 'NG=F', '^TNX'])
    said = {'SPY': 'S&P 500', 'QQQ': 'Nasdaq 100', 'IWM': 'small companies', '^VIX': 'fear index VIX (level)', 'BTC-USD': 'Bitcoin (dollars)', 'CL=F': 'oil (dollars)', 'NG=F': 'natural gas (dollars)', '^TNX': '10-year yield (%)'}
    out = {}
    for a, q in got.items():
        f = T['names'].get(a)
        out[said[a]] = f"{(q['price'] / f['before'] - 1) * 100:+.2f}% today" + (f", {(q['price'] / f['open'] - 1) * 100:+.2f}% since the open" if f['open'] else '') if f else round(q['price'], 3)
    return out
