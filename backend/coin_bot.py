"""
COIN BOT (coin against coin). No AI, $0 to run. Paper money only.

Once a day, just after midnight UTC, all big coin futures on OKX are put in a line, best to worst. Half of the money buys the best
fifth, the other half bets against the worst fifth. When the whole market falls or rises both halves cancel out: only the
difference between good and bad coins counts, plus the fees the crowd pays.

What puts a coin at the good end (all four count the same):
  fee        the crowd pays little or nothing to bet on it (7 days). A high fee means everybody already sits in it.
  buyers 20  over 20 days the buyers are the pushy side (they take the seller's price, not the other way round)
  buyers 3   the same over 3 days
  quiet      fewer dollars traded than the others (20 days): not the coin everybody is talking about

Rules:
  a coin counts from MIN_DAY dollars a day (20-day middle) and 30 days of age; stocks and metals that trade like coins are left out
  every day a seventh of the book is renewed, so a pick stays about a week or longer
  never more money at work than there is (50% up-bets, 50% down-bets), less when these coins swing more than 20% a year together
  a down-bet is closed when its coin jumps 40% over yesterday's close, and that coin is not bet against for 7 days
  STOP takes no new picks: the book runs off within 7 days

How it was tested: docs_edge_search.txt, sections 20-22. Expect what OKX alone gave: about +20% a year, worst drop about 10%, 2 of 3 months up. Single bets win only 46%:
it wins as a group.
"""
import asyncio
import json
import os
import statistics
import time

import httpx

import trade_ledger

OKX = 'https://www.okx.com'
HOLD, PART, SWING, SHORT_STOP = 7, .20, .20, .40
MIN_DAY, MIN_AGE, MIN_COINS = 3e6, 30, 15
COST, STOP_SLIP = .0008, .01            # each trade: exchange fee + spread; a stopped down-bet is bought back 1% worse
BAND = .0015                            # changes smaller than this share of the money are not worth the fee
KILL = .25                              # down this much from its best: something is wrong, no new picks until START is pressed again
CHECK_AT, TICK_S, FEES_S = 20 * 60, 300, 4 * 3600
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'coin_state.json')

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'day': 0, 'off_day': 0, 'fees_t': 0,
     'fees_total': 0.0, 'peak': 0.0, 'killed': False, 'days': {}, 'book': None, 'last_tick': 0, 'last_error': ''}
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


# ── the rules (pure: no network, so the tests replay exactly this code) ─────────────────────────────────────────────────────
# data = {coin: {day: {'c': close, 'h': high, 'q': dollars traded, 'b': dollars bought by pushy buyers, 's': by pushy sellers, 'f': fee}}}
# day = days since 1970, UTC

def ranks(v: dict) -> dict:
    """0..1, equal values share their place."""
    order, out, i, n = sorted(v, key=v.get), {}, 0, len(v)
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = ((i + j) / 2 + 1) / n
        i = j + 1
    return out


def big_enough(d: dict, day: int) -> bool:
    q = [d[x]['q'] for x in range(day - 19, day + 1) if x in d]
    return len(q) == 20 and statistics.median(q) >= MIN_DAY and q[-1] >= MIN_DAY / 4


def facts(d: dict, day: int):
    """The four facts of one coin at the end of `day`, or None when something is missing."""
    w = [d[x] for x in range(day - 19, day + 1) if x in d and d[x].get('b') is not None and d[x]['b'] + d[x]['s'] > 0]
    w3 = [d[x] for x in range(day - 2, day + 1) if x in d and d[x].get('b') is not None and d[x]['b'] + d[x]['s'] > 0]
    fee = [d[x]['f'] for x in range(day - 6, day + 1) if x in d and d[x].get('f') is not None]
    if len(w) < 15 or len(w3) < 3 or len(fee) < 7:
        return None
    push = lambda z: sum(x['b'] for x in z) / sum(x['b'] + x['s'] for x in z)
    return sum(fee) / 7, push(w), push(w3), sum(x['q'] for x in w) / len(w)


def line_up(data: dict, day: int) -> tuple:
    """(best fifth, worst fifth) with everything known at the end of `day`."""
    F = {}
    for a, d in data.items():
        if big_enough(d, day):
            f = facts(d, day)
            if f:
                F[a] = f
    if len(F) < MIN_COINS:
        return [], []
    fee, b20, b3, q = (ranks({a: f[i] for a, f in F.items()}) for i in range(4))
    r = ranks({a: round((1 - fee[a]) + b20[a] + b3[a] + (1 - q[a]), 9) for a in F})
    return sorted(a for a in r if r[a] > 1 - PART + 1e-9), sorted(a for a in r if r[a] <= PART + 1e-9)


def jumped(d: dict, day: int) -> bool:
    """Did it jump SHORT_STOP over the close before, on one of the 7 days up to `day`?"""
    return any(x in d and x - 1 in d and d[x]['h'] >= d[x - 1]['c'] * (1 + SHORT_STOP) for x in range(day - 6, day + 1))


def targets(data: dict, day: int, last_pick: int = 0, picks: dict = None) -> dict:
    """{coin: share of the money, minus = bet against it} for the day after `day`. Picks made after `last_pick` do not count (STOP)."""
    w = {}
    for x in range(day - HOLD + 1, day + 1):
        if last_pick and x > last_pick:
            continue
        if picks is None:
            up, down = line_up(data, x)
        else:
            if x not in picks:
                picks[x] = line_up(data, x)
            up, down = picks[x]
        for a in up:
            w[a] = w.get(a, 0) + .5 / HOLD / len(up)
        for a in down:
            w[a] = w.get(a, 0) - .5 / HOLD / len(down)
    w = {a: v for a, v in w.items() if day in data[a] and abs(v) > 1e-9 and not (v < 0 and jumped(data[a], day))}
    r = []                                                                                 # how much would exactly this book have swung in the last 30 days
    for x in range(day - 29, day + 1):
        r.append(sum(v * (data[a][x]['c'] / data[a][x - 1]['c'] - 1) for a, v in w.items() if x in data[a] and x - 1 in data[a]))
    swing = statistics.pstdev(r) * 365 ** .5 if w else 0
    k = min(1.0, SWING / swing) if swing > 0 else 1.0
    return {a: v * k for a, v in w.items()}


# ── the account ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def value(p) -> float:
    return p['q'] * (p['now'] - p['in'])


def equity() -> float:
    return S['equity'] + sum(value(p) for p in S['positions'].values())


def change(a: str, dq: float, price: float, now: float, why: str) -> None:
    """Buy (dq > 0) or sell (dq < 0) so many coins of `a` at `price`, fee included."""
    P, fee = S['positions'], abs(dq) * price * COST
    p = P.get(a)
    if p and p['q'] * dq < 0:                                                              # makes the bet smaller (or closes it)
        x = -p['q'] if abs(dq) >= abs(p['q']) * (1 - 1e-9) else dq
        won, part = -x * (price - p['in']), abs(x) * price * COST
        S['equity'] += won - part
        p['won'] += won - part
        p['q'] += x
        if abs(p['q']) < 1e-12:
            pnl, size = p['won'] + p['fees'], p['top']
            del P[a]
            trade_ledger.record({'id': p['id'], 'box': 'coins', 'asset': a, 'side': p['side'], 'entry_time': p['t'], 'exit_time': int(now),
                                 'entry_price': p['first'], 'exit_price': price, 'size_usd': round(size, 2), 'pnl_usd': round(pnl, 2),
                                 'pnl_pct_net': round(pnl / size * 100, 4), 'exit_reason': why, 'ai_mode': 'none', 'fees_usd': round(p['fees'], 2)})
            if abs(dq - x) * price > 1:
                change(a, dq - x, price, now, why)
        return
    if not p:
        p = P[a] = {'id': f'coin_{int(now)}_{a}', 't': int(now), 'side': 'LONG' if dq > 0 else 'SHORT', 'q': 0.0, 'in': price, 'first': price,
                    'won': 0.0, 'fees': 0.0, 'top': 0.0, 'paid_until': int(now * 1000), 'base': price, 'now': price}
    p['in'] = (p['q'] * p['in'] + dq * price) / (p['q'] + dq)
    p['q'] += dq
    p['now'] = price
    p['top'] = max(p['top'], abs(p['q']) * price)
    p['won'] -= fee
    S['equity'] -= fee


def rebalance(goal: dict, px: dict, now: float, keep=()) -> list:
    """Bring the book to `goal` (shares of the money) at the prices `px`. Coins in `keep` had no fresh data: left as they are."""
    P, notes = S['positions'], []
    for a, p in P.items():
        p['now'] = px.get(a, p['now'])
    E = equity()
    for a in sorted(set(P) | set(goal)):
        if a in keep:
            continue
        price, have = px.get(a) or (P[a]['now'] if a in P else 0), (P[a]['q'] if a in P else 0.0)
        if not price:
            continue
        want = goal.get(a, 0.0) * E / price
        gone = want == 0 or want * have < 0
        if (abs(want - have) * price < BAND * E and not (gone and have)) or want == have:
            continue
        if have == 0 or gone:
            notes.append(f"{'CLOSE' if want == 0 else 'UP' if want > 0 else 'DOWN'} {a}")
        change(a, want - have, price, now, 'left_the_list')
    return notes


def pay_fees(events: dict) -> float:
    """events = {coin: [(ts_ms, rate, price)]}. A positive rate: up-bets pay, down-bets are paid."""
    got = 0.0
    for a, ev in events.items():
        p = S['positions'].get(a)
        for t, rate, price in sorted(ev):
            if p and t > p['paid_until']:
                x = -p['q'] * price * rate
                p['fees'] += x
                got += x
                p['paid_until'] = t
    S['equity'] += got
    S['fees_total'] += got
    return got


def stops(px: dict, now: float) -> list:
    """Down-bets whose coin jumped too far are bought back at once."""
    notes = []
    for a, p in list(S['positions'].items()):
        p['now'] = px.get(a, p['now'])
        if p['q'] < 0 and p['now'] >= p['base'] * (1 + SHORT_STOP):
            change(a, -p['q'], p['now'] * (1 + STOP_SLIP), now, 'jump_stop')
            notes.append(f'STOPPED {a}')
    return notes


def after(now: float):
    """Best mark, kill switch, one equity number a day."""
    E = equity()
    S['peak'] = max(S['peak'], E)
    if E < S['peak'] * (1 - KILL) and not S['killed']:
        S['killed'], S['off_day'] = True, int(now // 86400) - 1
    S['days'][str(int(now // 86400))] = round(E, 2)
    if len(S['days']) > 800:
        S['days'].pop(min(S['days'], key=int))
    S['last_tick'] = int(now)


# ── OKX ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
_next = {}


async def _get(c, path: str, gap: float = .06, **q) -> list:
    """One public OKX request, never faster than `gap` seconds apart per address, three tries."""
    for n in range(3):
        t = max(time.time(), _next.get(path, 0))
        _next[path] = t + gap
        await asyncio.sleep(max(0, t - time.time()))
        try:
            r = await c.get(OKX + path, params=q, timeout=20)
            d = r.json()
            if d.get('code') == '0':
                return d['data']
            err = f"{d.get('code')} {d.get('msg')}"
        except Exception as e:
            err = str(e) or type(e).__name__
        await asyncio.sleep(1 + 2 * n)
    raise RuntimeError(f'OKX {path}: {err}'[:140])


async def prices(c) -> dict:
    return {x['instId'].split('-')[0]: (float(x['last'] or 0), float(x['volCcy24h'] or 0) * float(x['last'] or 0))
            for x in await _get(c, '/api/v5/market/tickers', instType='SWAP') if x['instId'].endswith('-USDT-SWAP')}


async def fees_of(c, a: str) -> list:
    return [(int(x['fundingTime']), float(x.get('realizedRate') or x['fundingRate']))
            for x in await _get(c, '/api/v5/public/funding-rate-history', .22, instId=f'{a}-USDT-SWAP', limit=400)]


async def read_market() -> tuple:
    """(data, prices, coins that could not be read)."""
    async with httpx.AsyncClient() as c:
        inst, px = await asyncio.gather(_get(c, '/api/v5/public/instruments', instType='SWAP'), prices(c))
        now, day = time.time(), int(time.time() // 86400) - 1
        old = {x['instId'].split('-')[0] for x in inst if x['settleCcy'] == 'USDT' and x['state'] == 'live' and x.get('instCategory', '1') == '1'
               and x['instId'].endswith('-USDT-SWAP') and int(x['listTime'] or 0) < (now - MIN_AGE * 86400) * 1000}
        look = [a for a in sorted(old) if a in px and (px[a][1] >= MIN_DAY / 10 or a in S['positions'])]
        data, failed = {}, []

        async def candles(a):
            try:
                rows = await _get(c, '/api/v5/market/candles', .06, instId=f'{a}-USDT-SWAP', bar='1Dutc', limit=70)
                data[a] = {int(r[0]) // 86400000: {'c': float(r[4]), 'h': float(r[2]), 'q': float(r[7]), 'b': None, 's': None, 'f': None} for r in rows if r[8] == '1'}
            except Exception as e:
                failed.append(a)
                S['last_error'] = f'{a}: {e}'[:150]

        async def flows(a):
            try:
                for t, s, b in await _get(c, '/api/v5/rubik/stat/taker-volume-contract', .45, instId=f'{a}-USDT-SWAP', period='1Dutc', unit='2', limit=40):
                    if int(t) // 86400000 in data[a]:
                        data[a][int(t) // 86400000].update(b=float(b), s=float(s))
                ev = await fees_of(c, a)
                for t, rate in ev:                                                         # a fee at 00:00 belongs to the day that just ended
                    x = data[a].get((t - 60000) // 86400000)
                    if x:
                        x['f'] = (x['f'] or 0) + rate
            except Exception as e:
                failed.append(a)
                S['last_error'] = f'{a}: {e}'[:150]

        await asyncio.gather(*(candles(a) for a in look))
        big = [a for a in data if a in S['positions'] or any(big_enough(data[a], x) for x in range(day - HOLD + 1, day + 1))]
        await asyncio.gather(*(flows(a) for a in big))
        if not big or len(failed) > .2 * len(look):
            raise RuntimeError(f"only {len(look) - len(failed)} of {len(look)} coins could be read. {S['last_error']}")
        return {a: data[a] for a in big if a not in failed}, {a: p for a, (p, _) in px.items()}, failed


async def check() -> dict:
    """The daily round: read the market, renew a seventh of the book."""
    S['last_error'] = ''
    data, px, failed = await read_market()
    now, day = time.time(), int(time.time() // 86400) - 1
    await collect(px, now)
    goal = targets(data, day, S['off_day'])
    notes = rebalance(goal, {a: p for a, p in px.items() if a in data or a not in failed}, now, keep=[a for a in failed if a in S['positions']])
    for a, p in S['positions'].items():
        p['base'] = data[a][day]['c'] if a in data and day in data[a] else p['now']
    up, down = [a for a in goal if goal[a] > 0], [a for a in goal if goal[a] < 0]
    S['book'] = {'t': int(now), 'coins': sum(1 for a in data if big_enough(data[a], day)), 'up': len(up), 'down': len(down),
                 'at_work': round(sum(abs(v) for v in goal.values()), 3), 'notes': notes[:40]}
    S['day'] = day + 1
    after(now)
    save()
    print('COIN BOT:', ', '.join(notes) or 'nothing to change')
    return S['book']


async def collect(px: dict, now: float):
    """Fees that were due since the last look."""
    own = list(S['positions'])
    async with httpx.AsyncClient() as c:
        for a in own:
            try:
                pay_fees({a: [(t, r, px.get(a) or S['positions'][a]['now']) for t, r in await fees_of(c, a)]})
            except Exception as e:
                S['last_error'] = f'{a} fee: {e}'[:150]
    S['fees_t'] = int(now)


async def look():
    """Every 5 minutes: prices, jump stops, and every 4 hours the fees."""
    async with httpx.AsyncClient() as c:
        px = {a: p for a, (p, _) in (await prices(c)).items() if p}
    now = time.time()
    if now - S['fees_t'] > FEES_S:
        await collect(px, now)
    notes = stops(px, now)
    after(now)
    save()
    if notes:
        print('COIN BOT:', ', '.join(notes))


async def loop():
    """Picks only while started. After STOP the book runs off within 7 days and is still watched."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(25)
    while True:
        try:
            now = time.time()
            if S['enabled'] or S['positions']:
                if S['day'] != int(now // 86400) and now % 86400 >= CHECK_AT:
                    await check()
                else:
                    await look()
        except Exception as e:
            S['last_error'] = str(e)[:150]
            print(f'COIN BOT: {e}')
        try:
            await asyncio.wait_for(_wake.wait(), TICK_S)
        except asyncio.TimeoutError:
            pass
        _wake.clear()


def start():
    if not S['enabled'] or S['killed']:
        S['day'] = 0                                                                       # look at the market now, not tomorrow
    if S['killed']:
        S['killed'], S['peak'] = False, 0.0
    S['enabled'], S['off_day'] = True, 0
    save()
    if _wake:
        _wake.set()


def stop():
    if S['enabled']:
        S['enabled'], S['off_day'] = False, int(time.time() // 86400) - 1
    save()


def status() -> dict:
    P, now = S['positions'], time.time()
    E, day = equity(), int(now // 86400)
    before = [S['days'][k] for k in sorted(S['days'], key=int) if int(k) < day]
    opens = sorted(({'coin': a, 'side': 'UP' if p['q'] > 0 else 'DOWN', 'size': round(abs(p['q']) * p['now'], 2), 'since': p['t'],
                     'result_usd': round(value(p) + p['won'] + p['fees'], 2)} for a, p in P.items()), key=lambda x: -x['result_usd'])
    months, last = {}, S['start_equity']
    for k in sorted(S['days'], key=int):
        months[time.strftime('%Y-%m', time.gmtime(int(k) * 86400))] = S['days'][k]
    ups = []
    for m in months:
        ups.append(months[m] > last)
        last = months[m]
    return {'enabled': S['enabled'], 'equity': round(E, 2), 'start_equity': S['start_equity'], 'today_usd': round(E - (before[-1] if before else S['start_equity']), 2),
            'fees_total': round(S['fees_total'], 2), 'open': opens, 'book': S['book'], 'months': len(ups), 'months_up': sum(ups),
            'killed': S['killed'], 'running_off': bool(P) and not S['enabled'], 'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
