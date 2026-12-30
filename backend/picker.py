"""
HOW V3.5 CHOOSES WHAT GOES UP AND WHAT GOES DOWN. Paper money only.

  10:00 New York (6 PM Riyadh)   About 400 funds and stocks ($75M traded a day or more) are put in one line, from "will rise most until 15:50" to "will fall most". Funds of 2x and 3x on Nvidia, Tesla, chips
                                 and so on are in it, all stocks of the app too. Gold, silver, gold miners and government bonds are left out.
  what it buys                   Up to 5 from the top (up) and up to 5 from the bottom (down). A name only counts when the expected move is bigger than its own trading cost.
                                 Nothing good enough = the place stays empty. Never two bets that undo each other (a 2x fund and its opposite): the stronger one stays.
  every half hour until 13:30    The same line again with new prices. An empty place is filled only by something that promises 4 times its cost. A pick is swapped only when a new one
                                 promises that much more than the old one.
  15:50                          Everything is closed. Only a pick whose price ran our way by more than half of its usual daily swing since yesterday's close stays until 15:58:30: the 2x and 3x
                                 funds must buy (or sell) more of the same in the last minutes. Nothing stays over night.
The line comes from the day model of night_bot.py: 900 small decision trees that see 21 facts about price and volume. The AI does not choose: it reads the news of every pick
(pick_news.py), can stop one because of a buyout, a halt and the like, and has to prove its own opinion first (votes.py): every opinion is marked when the last pick is sold.

How much money: the picks together aim at a swing of 15% a year. Money used = 15% / the higher of (what today's picks did together in the last 60 days, the last 20 results), at most
100%, split into 10 equal parts, never more than 8.3% of the account in one pick. Each pick has a stop at 12%, so one pick can cost about 1% of the account.

Tested on old prices after costs (0.04% + 1 cent a share), the model always trained on earlier years only (docs_edge_search.txt, section 34):
     2009 - March 2026   +19% a year, worst drop 14%, 72% of months up, 17 of 18 years up (2019: -0.2%), worst day -5.4%
     single trades       won 51.4%, a win is 1.13 times a loss: it wins as a group, not one by one
On days nobody had seen (April to 24 December 2026, section 35): +5.2%, worst drop 9%, 50.4% won. Alive, but weaker than the test.
The minutes after 15:50 (section 37): +4.5bp for each pick that may stay, on 2019 - March 2026, which was not looked at when the rule was written. About +2% a year.
"""
import asyncio
import json
import os
import time
from datetime import datetime

import numpy as np

import llm_gate
import night_bot as N
import pick_news
import rounds
import trade_ledger
import votes
from config import BINANCE_SYMBOLS, TRADEABLE
from trading_engine import cost_bps
from us_calendar import closes_at

EACH, SWAP = 5, 4.0                                      # places for up and for down; how many times its cost a later pick must promise
MIRROR = .95                                             # two names that moved together (or against each other) this much over 60 days are the same thing
AIM, MAX_ONE, STOP, BAD_DAY = .15, .083, 12.0, .05       # swing a year; biggest part of the account in one pick; stop in %; down 5% in one day = all out, nothing new until tomorrow
FIRST, EVERY, BEFORE = 10 * 3600 + 3, 1800, 100          # New York, seconds of the day: first look, every half hour, and the rehearsal 100 seconds before each look
LAST_LOOK, OUT, SETTLE = 9000 - 3, 600 - 3, 1200         # seconds before the close: last look (13:30), everything out (15:50). Seconds after the close: leftovers get the official closing price
RAN, LATE = .5, 90                                       # a pick that ran our way by more than this many usual daily swings may stay until so many seconds before the close
TICK, OLD_QUOTE, STRANGE = 30, 600, .6                   # seconds between two price checks; a quote older than this = halted; a move of today bigger than this = probably a share merge, not a move
LEAST, PATIENCE = 7.5e7, 600                             # a name must trade $75M a day (thinner ones earned the least and are the hardest to buy); how many seconds a chosen name may take until its next real trade
SPARE, AGAIN = 2, 5400                                    # so many reserves on each side are news-checked before they are needed; news older than this many seconds is read again before a new buy

LISTED = {a for a in TRADEABLE if a not in BINANCE_SYMBOLS and not a.endswith('=F')} - {'NEM'}
# Bob does not want gold and government. (BTC and ETH: funds whose tickers are the names of coins in this app)
OUTSIDE = set(('GLD IAU GLDM SGOL AAAU BAR SLV SIVR GDX GDXJ RING SIL SILJ NUGT DUST JNUG JDST GDXU GDXD AGQ ZSL UGL GLL UGLD DGLD USLV DSLV SHNY DULL PPLT PALL COPX TLT TMF TMV TBT UBT TLH IEF IEI SHY '
               'VGLT VGIT VGSH EDV ZROZ GOVT TBF TYD TYO TTT PST BIL SHV SGOV TIP SCHO SCHR SCHP TLTW STIP VTIP SPTL SPTS SPTI USFR TFLO').split()) | set(BINANCE_SYMBOLS)
NO_KIND = {'gold', 'silver', 'gold miners', 'government bonds'}
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'picks.json')

S = {'day': '', 'look': -1, 'use': 0.0, 'swing': 0.0, 'over': '', 'low': 0, 'done': True, 'ai': {}, 'views': {}, 'barred': {}, 'what': {}, 'usual': {}, 'before': {}, 'runs': None, 'last': {}, 'wait': [], 'own': [], 'days': [], 'total': {}, 'stopped_by_ai': [], 'last_error': ''}
PX = {}                                                  # newest price of every open pick: {name: (price, time)}
_wake, _busy, _looking = None, asyncio.Lock(), False         # _looking: a look is running right now (one to three minutes)


def load():
    try:
        S.update({k: v for k, v in json.load(open(FILE)).items() if k in S})
    except FileNotFoundError:
        pass
    except Exception as e:
        os.replace(FILE, FILE + f'.broken_{int(time.time())}')
        S['last_error'] = f'could not read saved state: {e}'


def save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(S, f)
    os.replace(FILE + '.tmp', FILE)


# ── the rule: no network and no clock in here, the tests run exactly this code on the days of the research ──

def choose(line: dict, held, first: bool, barred=()) -> tuple:
    """line: {name: (expected move until 15:50, cost of buying and selling it, its move today)}. held and barred: {(side, name)}, side 1 = up, -1 = down.
    Gives back (what to sell, what to buy), both lists of (side, name)."""
    has, sell, buy = dict.fromkeys(held), [], []
    for side in (1, -1):
        worth = {a: side * f - c for a, (f, c, today) in sorted(line.items()) if (side == 1 or today > N.NO_SHORT) and (1, a) not in has and (-1, a) not in has and (side, a) not in barred}
        best, i, need = sorted(worth, key=lambda a: -worth[a]), 0, 1.0 if first else SWAP
        old = [a for s, a in has if s == side]
        while len(old) + len(buy) - sum(s != side for s, _ in buy) < EACH and i < len(best) and side * line[best[i]][0] > need * line[best[i]][1]:      # empty places
            has[(side, best[i])] = None; buy.append((side, best[i])); i += 1
        for a in sorted(old, key=lambda a: side * line[a][0] if a in line else -9.0):                                                                  # swaps, the weakest first
            if i >= len(best):
                break
            if a in line and side * (line[best[i]][0] - line[a][0]) > SWAP * line[best[i]][1]:
                sell.append((side, a)); has.pop((side, a)); has[(side, best[i])] = None; buy.append((side, best[i])); i += 1
    return sell, buy


def cancel(x: tuple, y: tuple, alike: float, now: dict) -> bool:
    """Do these two bets (side, name) undo each other? Down on SanDisk x2 and down on SanDisk x-2: two fees and nothing to win."""
    if np.isfinite(alike):
        return x[0] * y[0] * alike < -MIRROR
    p, q = (pick_news.about(a, (now.get(a) or {}).get('name') or S['what'].get(a, '')) for a in (x[1], y[1]))              # too young to compare: two names on the same company
    return bool(pick_news.company(p)) and pick_news.company(p) == pick_news.company(q) and x[0] * y[0] * p['x'] * q['x'] < 0


def choose_clear(line: dict, held, first: bool, out, book: dict, now: dict) -> tuple:
    """choose() without bets that undo each other: the stronger one stays (one that is held already always stays) and the next in line takes the other's place. Gives back (sell, buy, names left out for this)."""
    skip, worth = set(out), lambda k: k[0] * line[k[1]][0] - line[k[1]][1]
    for _ in range(6 * EACH):
        sell, buy = choose(line, held, first, skip)
        bets = [k for k in held if k not in sell and k[1] in book] + buy
        alike = N.likeness([a for _, a in bets], book)
        weaker = [min((k for k in (x, bets[j]) if k in buy), key=worth) for i, x in enumerate(bets) for j in range(i) if (x in buy or bets[j] in buy) and cancel(x, bets[j], alike[i, j], now)]
        if not weaker:
            break
        skip.add(max(weaker, key=worth))                 # from the strongest down, as in the research
    return sell, buy, sorted(a for _, a in skip - set(out))


def allowed(a: str, x: dict, q: dict, today: str) -> bool:
    """May this name stand in the line right now?"""
    if a in OUTSIDE or not (x['fund'] or a in LISTED) or q['age'] > OLD_QUOTE or abs(q['price'] / x['c'][-2] - 1) > STRANGE:
        return False
    if any(kind == 'split' and datetime.fromtimestamp(t, N.NY).strftime('%Y-%m-%d') == today for t, kind, _ in x['events'][-3:]):
        return False
    return not x['fund'] or pick_news.about(a, q['name'])['what'] not in NO_KIND


def line_now(book: dict, now: dict, weekday: int, today: str) -> dict:
    """The line at this moment: every name of the market is ranked, the ones that may be picked are given back."""
    fresh = {}
    for a, q in now.items():
        x = book.get(a)
        if x and len(x['v']) > 1:
            v = x['v'].copy()
            v[-1] = max(q['volume'], v[-1])              # volume of today so far
            fresh[a] = {**x, 'v': v}
    order, F = N.line_up(fresh, {a: now[a]['price'] for a in fresh}, weekday, True)
    return {a: (f, N.DAY_COST + N.SHARE / now[a]['price'], float(F[a]['dn'])) for a, f in order if F[a]['la'] >= np.log(LEAST) and allowed(a, book[a], now[a], today)}


def money_used(picks: list, book: dict) -> tuple:
    """(part of the account all ten places use together, swing a year of today's picks)."""
    swing = N.together([a for _, a in picks], [s for s, _ in picks], 'day', book) * len(picks) / (2 * EACH) if picks else float('nan')
    own = S['own'][-20:]
    worst = max(swing if np.isfinite(swing) else 0.0, float(np.std(own, ddof=1)) * 252 ** .5 if len(own) >= 10 else 0.0)
    return min(1.0, AIM / worst) if worst > 0 else .3, swing if np.isfinite(swing) else 0.0


# ── the open picks ──

def day_of(t: float) -> str:
    return datetime.fromtimestamp(t, N.NY).strftime('%Y-%m-%d')


def side_of(p) -> int:
    return 1 if p.direction == 'BUY' else -1


def picks(engine, only_open: bool = True) -> list:
    return [p for p in engine.positions.values() if p.kind == 'pick' and (p.status == 'open' or not only_open)]


def gain(p, price: float) -> float:
    """What this pick has made, as a part of the money in it, costs taken off."""
    return side_of(p) * (price / p.entry_price - 1) - p.fee_bps / 1e4


def ran(p) -> bool:
    """Did it run our way today, since yesterday's close, by more than half of its usual daily swing?"""
    was, usual = S['before'].get(p.asset), S['usual'].get(p.asset)
    return bool(was and usual) and side_of(p) * (price_of(p) / was - 1) > RAN * usual


def may_stay(now: float) -> set:
    """The picks nobody has to sell yet, although the day is nearly over (auto.py asks)."""
    d = datetime.fromtimestamp(now, N.NY)
    shut = closes_at(d.strftime('%Y-%m-%d'))
    return set(S['runs'] or ()) if shut and d.hour * 3600 + d.minute * 60 + d.second < shut * 60 - LATE else set()


def today_result(engine) -> float:
    """Closed and open picks of this day together, in dollars."""
    return sum(p.pnl if p.status != 'open' else p.size * gain(p, price_of(p)) for p in picks(engine, False) if day_of(p.entry_time) == S['day'])


def price_of(p) -> float:
    """The newest price of an open pick, at most half a minute old."""
    return PX.get(p.asset, (p.entry_price,))[0]


async def close(hands, p, price: float, why: str) -> dict:
    r = await hands.engine().close_position(p.id, price, why)
    if r.get('ok'):
        PX.pop(p.asset, None)
        hands.closed(p, why)
    return r


async def evening():
    """15:50: the AI gets its marks. Every opinion of today against what the price did since then, picked or not, and what the picks it stopped would have made."""
    views, stopped = S['views'], [x for x in S['stopped_by_ai'] if x['day'] == S['day'] and 'would' not in x]
    S['views'] = {}
    px = await live(list(dict.fromkeys([*views, *(x['asset'] for x in stopped)]))) if views or stopped else {}
    for a, (side, was) in views.items():
        if a in px:
            votes.mark('picks_news', S['day'], side * (px[a]['price'] / was - 1) * 100, (N.DAY_COST + N.SHARE / was) * 100)
    for x in stopped:
        if x['asset'] in px:
            x['would'] = round((x['side'] * (px[x['asset']]['price'] / x['price'] - 1) - N.DAY_COST - N.SHARE / x['price']) * 100, 2)


def finish(engine):
    """The day is over: its result is written down (as if all the money had been used), the next sizes depend on it. Old closed picks leave the memory, the ledger keeps them."""
    mine = [p for p in picks(engine, False) if day_of(p.entry_time) == S['day'] and p.size]
    S['own'] = (S['own'] + [sum(p.pnl / p.size for p in mine) / (2 * EACH)])[-250:]
    row = {'day': S['day'], 'usd': round(sum(p.pnl for p in mine), 2), 'trades': len(mine), 'won': sum(p.pnl > 0 for p in mine), 'used': round(S['use'] * 100)}
    S['days'] = (S['days'] + [row])[-60:]
    if mine:
        for k, v in (('days', 1), ('days_up', int(row['usd'] > 0)), ('trades', row['trades']), ('won', row['won']), ('usd', row['usd'])):
            S['total'][k] = round(S['total'].get(k, 0) + v, 2)
    S['done'] = True
    for p in picks(engine, False):
        if p.status != 'open' and day_of(p.entry_time) < S['day']:
            engine.positions.pop(p.id, None)


# ── reading the market ──

async def live(names: list) -> dict:
    """Price, volume so far and full name of every ticker at this second, 20 in one question (all 2,800 names in about 3 seconds)."""
    t = time.time()

    def use(d):
        out = {}
        for x in d['spark']['result']:
            m = (x.get('response') or [{}])[0].get('meta') or {}
            if m.get('regularMarketPrice') and day_of(m.get('regularMarketTime') or 0) == day_of(t):
                out[x['symbol']] = {'price': float(m['regularMarketPrice']), 'volume': float(m.get('regularMarketVolume') or 0), 'at': m['regularMarketTime'], 'age': t - m['regularMarketTime'], 'name': m.get('longName') or m.get('shortName') or ''}
        return out
    got, _ = await N._many([(i, '/v7/finance/spark', {'symbols': ','.join(names[i:i + 20]), 'range': '1d', 'interval': '1d'}, use) for i in range(0, len(names), 20)])
    return {a: x for g in got.values() for a, x in g.items()}


async def read_line(today: str, weekday: int) -> tuple:
    book = (await N.morning(today))['names']
    now = await live(list(book))
    if len(now) < len(book) * .8:
        raise RuntimeError(f'only {len(now)} of {len(book)} prices could be read')
    return book, now, await asyncio.to_thread(line_now, book, now, weekday, today)


# ── one look ──

async def news_check(hands, todo: list, now: dict, line: dict, limit: float) -> bool:
    """The AI reads the news of these picks, all in one question. True when one of them turned out to be dangerous. No answer = trade anyway."""
    (mode, key), t = hands.ai(), time.time()
    todo = [(s, a) for s, a in todo if t - S['ai'].get(a, {}).get('t', 0) > (AGAIN if S['ai'].get(a, {}).get('ok') else 0)]
    if not todo:
        return False
    llm_gate.MODE.set('off' if mode == 'off' else 'efficient'); llm_gate.BOOK.set('main'); llm_gate.ASSET.set('PICKS')
    got = await pick_news.check([{'a': a, 'side': s, 'info': pick_news.about(a, now[a]['name']), 'moved': line[a][2] * 100} for s, a in todo], '' if mode == 'off' else key, limit)
    for s, a in todo:
        r, x = got[a], pick_news.about(a, now[a]['name'])
        S['ai'][a], S['what'][a] = {**r, 'ok': r['asked'] or not r['news'] or mode == 'off'}, now[a]['name']
        if r['view'] and a not in S['views']:
            S['views'][a] = [r['view'] * (1 if x['x'] > 0 else -1), now[a]['price']]          # its first opinion of the day, as a bet on the ticker itself
        if r['danger']:
            S['barred'][a] = pick_news.DANGERS[r['danger']]
            S['stopped_by_ai'] = (S['stopped_by_ai'] + [{'day': S['day'], 'asset': a, 'side': s, 'price': now[a]['price'], 'why': f"{S['barred'][a]}. {r['why']}"}])[-60:]
    return any(r['danger'] for r in got.values())


def barred() -> set:
    return {(s, a) for a in S['barred'] for s in (1, -1)}


async def rehearse(hands, today: str, weekday: int, first: bool):
    """100 seconds before a look: the big reading is done and the news of the likely picks is read, so the look itself takes only seconds."""
    new_day(hands.engine(), today)
    book, now, line = await read_line(today, weekday)
    held = {(side_of(p), p.asset) for p in picks(hands.engine())}
    _, buy, _ = choose_clear(line, held, first, barred(), book, now)
    spare = barred() | set(buy)
    for s in (1, -1):                                    # and the next best on each side, in case the order changes
        best = sorted((a for a, (f, c, dn) in line.items() if (s, a) not in spare | held and (s == 1 or dn > N.NO_SHORT) and s * f > c), key=lambda a: -(s * line[a][0] - line[a][1]))
        buy += [(s, a) for a in best[:SPARE] if a not in S['ai']]
    await news_check(hands, buy, now, line, 25)


async def look(hands, today: str, weekday: int, k: int) -> list:
    """Puts everything in line at the prices of now and trades. k = number of the half hour since 10:00."""
    engine = hands.engine()
    new_day(engine, today)
    first = S['look'] < 0
    book, now, line = await read_line(today, weekday)
    mine = {(side_of(p), p.asset): p for p in picks(engine)}
    sell, buy, twins = choose_clear(line, mine, first, barred(), book, now)
    for _ in range(3):
        if not await news_check(hands, buy, now, line, 10):
            break
        sell, buy, twins = choose_clear(line, mine, first, barred(), book, now)              # one was stopped: the next best takes its place
    use = money_used(buy, book) if first else (S['use'], S['swing'])
    if not hands.on():
        return []                                        # switched off in the meantime
    since, old = int(time.time()), {s: [a for x, a in sell if x == s] for s in (1, -1)}
    S.update(look=k, done=False, use=use[0], swing=use[1], last_error='', wait=[], last={'t': since, 'line': len(line), 'market': len(now), 'sold': [], 'bought': [], 'left_out': [], 'twins': twins, 'top': [top(line, 1), top(line, -1)]})
    for s, a in reversed(buy):                           # the last new names of each side are its swaps
        S['wait'].insert(0, {'side': s, 'asset': a, 'since': since, 'seen': now[a]['price'], 'out': old[s].pop() if old[s] else '', 'expected_pct': round(s * line[a][0] * 100, 3), 'cost_pct': round(line[a][1] * 100, 3), 'today_pct': round(line[a][2] * 100, 2), 'look': k})
    for a in {*S['last']['top'][0], *S['last']['top'][1], *(a for _, a in buy)}:
        c = book[a]['c']
        S['what'][a], S['usual'][a], S['before'][a] = now[a]['name'], round(N._swing((c[1:] / c[:-1] - 1)[:-1], 20, 15), 4), float(c[-2])
    for key, p in mine.items():
        if key not in sell and p.status == 'open':
            if p.asset in now:
                PX[p.asset] = (now[p.asset]['price'], time.time())
            rounds.note(p.id, p.asset, p.direction, p.size, p.entry_price, price_of(p), p.entry_time, 'kept')
    save()
    opened = []
    for i in range(4):                                   # most names trade every few seconds. For the others step() goes on
        opened += await fill(hands)
        if not S['wait']:
            break
        await asyncio.sleep(3)
    save()
    hands.looked(k, S['last']['sold'], opened, len(line))
    return opened


async def fill(hands) -> list:
    """Buys what the last look chose, each name at its first real trade after the choice. The last price before it may be minutes old, and a price nobody can get any more would
    make the paper money look better than it is. A swap sells the old pick at that same moment. No trade in ten minutes: the place stays empty and nothing is sold for it."""
    got = await live(list(dict.fromkeys(a for x in S['wait'] for a in (x['asset'], x['out']) if a)))
    engine, opened = hands.engine(), []
    if not hands.on():
        S['wait'] = []                                   # switched off in the meantime
    for x in list(S['wait']):
        a, s, q = x['asset'], x['side'], got.get(x['asset'])
        traded = bool(q) and q['at'] >= x['since']
        if not traded and time.time() < x['since'] + PATIENCE:
            continue
        S['wait'].remove(x)
        old = next((p for p in picks(engine) if (side_of(p), p.asset) == (s, x['out'])), None)
        if not traded or abs(q['price'] / x['seen'] - 1) > .05 or old and got.get(x['out'], {'age': 9e9})['age'] > OLD_QUOTE:
            S['last']['left_out'].append(a)              # no trade, or it jumped 5% since the choice (a bad quote or a halt), or the old pick cannot be sold now
            continue
        if old:
            await close(hands, old, got[x['out']]['price'], 'swapped')
            S['last']['sold'].append(x['out'])
        price, info, ai = q['price'], pick_news.about(a, q['name']), S['ai'].get(a) or {}
        push = votes.record('picks_news')['power'] * ai.get('view', 0) * (1 if info['x'] > 0 else -1) * s        # 0 until the AI has proven itself
        size = round(engine._equity * min(S['use'] / (2 * EACH) * (1 + push / 2), MAX_ONE), 2)
        r = await engine.open_position(a, 'BUY' if s > 0 else 'SELL', price, size, stop_loss_pct=STOP, take_profit_pct=0, trailing=0, kind='pick', fee_bps=round((N.DAY_COST + N.SHARE / price) * 1e4, 3))
        if not r.get('ok'):
            S['last_error'] = f"{a}: {r.get('error')}"
            continue
        p = engine.positions[r['position']['id']]
        p.take_profit = 0.0
        p.ai_mode = hands.ai()[0] if ai.get('asked') else 'none'
        PX[a] = (price, time.time())
        S['last']['bought'].append(a)
        opened.append(p)
        hands.opened(p, {'bet': pick_news.bet(a, s, info), 'fund': pick_news.fund_text(a, info['x']), 'ai': S['ai'].get(a), 'waited_s': int(time.time()) - x['since'], **{k: x[k] for k in ('expected_pct', 'cost_pct', 'today_pct', 'look')}})
    return opened


def top(line: dict, side: int, n: int = 5) -> list:
    """The best names of one end of the line, after costs."""
    return sorted((a for a, (f, c, dn) in line.items() if side == 1 or dn > N.NO_SHORT), key=lambda a: -(side * line[a][0] - line[a][1]))[:n]


def new_day(engine, today: str):
    if S['day'] == today:
        return
    if S['day'] and not S['done']:
        finish(engine)                                   # yesterday ended while the server was off
    S.update(day=today, look=-1, use=0.0, swing=0.0, over='', low=0, done=True, wait=[], ai={}, views={}, barred={}, what={}, usual={}, before={}, runs=None)


# ── the clock ──

def marks(shut: int) -> list:
    """The looks of one market day, seconds of the day in New York. shut = the minute the market closes."""
    return [t for t in range(FIRST, shut * 60, EVERY) if t <= shut * 60 - LAST_LOOK]


async def settle(hands, left: list, today: str, after: bool):
    """Picks that could not be sold in time (server down, no quotes): they get the official closing price of their own day, whenever it is read."""
    got = await N.charts([p.asset for p in left], 12)
    for p in left:
        x = got.get(p.asset)
        i = [i for i, d in enumerate(x['days']) if d == day_of(p.entry_time) and (d < today or after)] if x else []
        if i:
            fake = {'entry': p.entry_price, 'seen': p.entry_time}
            N.adjust(fake, x)                            # a split since then
            p.entry_price = fake['entry']
            await close(hands, p, float(x['c'][i[0]]), 'close')
        elif time.time() - p.entry_time > 6 * 86400:
            await close(hands, p, p.entry_price, 'no_price')


async def step(now: float, hands) -> float:
    """Does what is due at this moment. Gives back after how many seconds to look again."""
    global _looking
    ny = datetime.fromtimestamp(now, N.NY)
    today, sec, shut, engine = ny.strftime('%Y-%m-%d'), ny.hour * 3600 + ny.minute * 60 + ny.second, closes_at(ny.strftime('%Y-%m-%d')), hands.engine()
    left = [p for p in picks(engine) if day_of(p.entry_time) < today or shut and sec >= shut * 60 + SETTLE]
    if left:
        await settle(hands, left, today, bool(shut) and sec >= shut * 60 + SETTLE)
        hands.save()
    if S['day'] and not S['done'] and not picks(engine) and (S['day'] < today or shut and sec >= shut * 60 - OUT):
        if S['day'] == today and sec < shut * 60 + 600:
            await evening()
        finish(engine)
        save(); hands.save(); hands.ended(S['days'][-1])
    if not shut or not 9 * 3600 + 1800 <= sec < shut * 60:
        return 300 if not shut or sec > shut * 60 + SETTLE else 60
    s, mine, wait = shut * 60, picks(engine), 60
    if mine:
        wait = TICK
        px = await live([p.asset for p in mine])
        for p in mine:
            if p.asset in px:
                PX[p.asset] = (px[p.asset]['price'], time.time())
                p.highest_price, p.lowest_price = max(p.highest_price, PX[p.asset][0]), min(p.lowest_price or PX[p.asset][0], PX[p.asset][0])
        out, late = sec >= s - OUT, sec >= s - LATE
        if out and S['runs'] is None:
            S['runs'] = [p.id for p in mine if ran(p)]   # decided once, at 15:50
        S['low'] = S['low'] + 1 if S['day'] == today and today_result(engine) < -BAD_DAY * engine._equity else 0
        lost = S['low'] >= 2                             # two checks in a row, so one wrong quote sells nothing
        for p in mine:
            if p.asset not in px or px[p.asset]['age'] > OLD_QUOTE:
                continue                                 # halted: nobody could sell it now. It gets the official closing price
            low = side_of(p) * (PX[p.asset][0] / p.entry_price - 1) <= -STOP / 100
            p.stop_breach_count = p.stop_breach_count + 1 if low else 0
            why = 'end_of_day' if late or out and p.id not in S['runs'] else 'bad_day' if lost else 'stop' if p.stop_breach_count >= 2 else ''
            if why:
                if why == 'stop':
                    S['barred'][p.asset] = 'its 12% stop was hit'
                await close(hands, p, PX[p.asset][0], why)
        if lost and not out:
            S['over'] = today
        if out or lost:
            S['wait'] = []
        still = len(picks(engine))
        if out or still < len(mine):
            save(); hands.save()
        if out:
            return .2 if not still else 15 if late else min(15, s - LATE - sec + .2)
    if S['wait']:
        if await fill(hands):
            save(); hands.save()
        wait = 10 if S['wait'] else wait
    M = marks(shut)
    due = max((k for k, t in enumerate(M) if t <= sec), default=-1)
    if hands.on() and S['over'] != today and sec < M[-1] + EVERY:
        done = S['look'] if S['day'] == today else -1
        if due > done:                                   # also when V3.5 was started late: the look that was missed is done right away
            _looking = True
            try:
                await look(hands, today, ny.isoweekday(), due)
            finally:
                _looking = False
            hands.save()
            return 1
        ahead = [k for k, t in enumerate(M) if t > sec]
        if ahead:
            t = M[ahead[0]] - (190 if N.SHARED.get('day') != today else BEFORE)
            if sec >= t and S['last'].get('ready') != [today, ahead[0]]:
                S['last']['ready'] = [today, ahead[0]]   # one try: when it fails, the look does the work itself
                await rehearse(hands, today, ny.isoweekday(), done < 0)
                save()
            for at in (t, M[ahead[0]]):
                late = at - sec - (time.time() - now)
                if late > 0:
                    wait = min(wait, late + .2)
            if M[ahead[0]] - sec - (time.time() - now) <= 0:
                wait = .2
    elif N.SHARED.get('day') and (sec >= M[-1] + EVERY or not hands.on()) and sec > FIRST + 600:
        N.SHARED.clear()                                 # the big reading is not needed any more today
    if sec < s - OUT:
        wait = min(wait, s - OUT - sec + .2)
    return max(.2, wait)


async def loop(hands):
    """Buys only while V3.5 is on. What it has open is always closed on time, also after OFF."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(20)
    while True:
        wait = 60
        try:
            async with _busy:
                wait = await step(time.time(), hands)
        except Exception as e:
            S['last_error'] = str(e)[:150] or type(e).__name__
            print(f'PICKER: {type(e).__name__}: {e}')
            wait = 15
        try:
            await asyncio.wait_for(_wake.wait(), wait)
        except asyncio.TimeoutError:
            pass
        _wake.clear()


def begin(engine):
    """START was pressed. After a cash-out all ten places are free again: the next look fills them like the first one of the day."""
    if not picks(engine):
        S['look'] = -1
    if _wake:
        _wake.set()


def reset():
    """Factory reset: V3.5 forgets everything, its picks too."""
    S.update(day='', look=-1, use=0.0, swing=0.0, over='', low=0, done=True, wait=[], ai={}, views={}, barred={}, what={}, usual={}, before={}, runs=None, last={}, own=[], days=[], total={}, stopped_by_ai=[], last_error='')
    PX.clear()
    save()


# ── for the screen ──

def next_look(now: float):
    d = datetime.fromtimestamp(now, N.NY)
    for k in range(12):
        day = datetime.fromordinal(d.toordinal() + k)
        shut = closes_at(day.strftime('%Y-%m-%d'))
        for i, t in enumerate(marks(shut) if shut else []):
            at = day.replace(hour=t // 3600, minute=t % 3600 // 60, tzinfo=N.NY).timestamp()
            if at > now - 60 and not (S['day'] == day.strftime('%Y-%m-%d') and S['look'] >= i):
                return int(at)
    return None


def about(ticker: str) -> dict:
    return pick_news.about(ticker, S['what'].get(ticker, ''))


def explain(ticker: str) -> str:
    x = about(ticker)
    return x['what'] if x['x'] == 1 else f"{pick_news.fund_text(ticker, x['x'])} on {x['what']}: it rises when {x['what']} {'rises' if x['x'] > 0 else 'falls'}"


def terms(ticker: str, price: float) -> tuple:
    """(cost of buying and selling in 0.01%, its usual move in a day), so Claude pays the same as V3.5 for the same name."""
    return (round((N.DAY_COST + N.SHARE / price) * 1e4, 3), S['usual'].get(ticker) or 0.0) if ticker in S['what'] else (cost_bps(ticker), 0.0)


def summary(engine) -> str:
    n = picks(engine)
    return f'Picks: {len(n)} open, today ${today_result(engine):+,.0f}' if S['day'] == day_of(time.time()) else 'Picks: waiting for 10:00 New York'


def names_for_claude() -> list:
    """What Claude trades next to V3.5: the best names of both ends of the last line, mixed, without telling which end they came from."""
    up, down = S['last'].get('top') or ([], [])
    return sorted(up + down) if S['day'] == day_of(time.time()) and S['look'] >= 0 else []


def status(engine) -> dict:
    rows = []
    for p in picks(engine):
        x, price, a = about(p.asset), price_of(p), S['ai'].get(p.asset) or {}
        rows.append({'asset': p.asset, 'side': 'UP' if side_of(p) > 0 else 'DOWN', 'bet': pick_news.bet(p.asset, side_of(p), x), 'times': abs(x['x']), 'fund': pick_news.fund_text(p.asset, x['x']), 'size': p.size, 'since': p.entry_time,
                     'pct': round(gain(p, price) * 100, 2), 'usd': round(p.size * gain(p, price), 2), 'news': a.get('why') or '', 'ai_view': a.get('view', 0) * (1 if x['x'] > 0 else -1) * side_of(p)})
    L = S['last']
    return {'open': sorted(rows, key=lambda r: -r['usd']), 'looking': _looking, 'next': next_look(time.time()), 'last_look': L.get('t'), 'line': L.get('line'), 'use': round(S['use'] * 100), 'waiting': [f"{pick_news.bet(x['asset'], x['side'], about(x['asset']))} ({x['asset']})" for x in S['wait']], 'left_out': L.get('left_out') or [], 'twins': L.get('twins') or [], 'today_usd': round(today_result(engine), 2) if S['day'] == day_of(time.time()) else 0,
            'stopped_by_ai': [x for x in S['stopped_by_ai'] if x['day'] == S['day']], 'days': S['days'][-10:], 'total': S['total'], 'over': S['over'] == day_of(time.time()), 'last_error': S['last_error'] or None}


async def dry() -> dict:
    """What it would pick with the prices of now. Trades nothing, asks no AI. Used to check that the server can read everything in time."""
    t, now = time.time(), datetime.now(N.NY)
    today = now.strftime('%Y-%m-%d')
    book, px, line = await read_line(today, now.isoweekday())
    took, (_, buy, twins) = round(time.time() - t, 1), choose_clear(line, {}, True, (), book, px)
    use, swing = money_used(buy, book)
    return {'day': today, 'took_s': took, 'reading_s': N.SHARED.get('took'), 'market': len(px), 'line': len(line), 'use': round(use * 100), 'swing': round(swing * 100, 1), 'twins': twins,
            'picks': [{'asset': a, 'side': 'UP' if s > 0 else 'DOWN', 'bet': pick_news.bet(a, s, pick_news.about(a, px[a]['name'])), 'expected_pct': round(s * line[a][0] * 100, 2), 'cost_pct': round(line[a][1] * 100, 2),
                       'today_pct': round(line[a][2] * 100, 2)} for s, a in buy]}
