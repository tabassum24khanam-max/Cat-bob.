"""
THE CONNECTOR: copies V3.5's picks into one Alpaca account (the owner's friend, asked for on 30 December 2026). Practice money, or a little real money.

V3.5 opens a pick -> the same part of the friend's account goes into the same name. V3.5 closes it -> the account sells it again, within seconds.
Practice is the normal state. Real money (the owner's plain words, 30 December 2026: "Let's do real money", a very small amount) needs three things done by hand: the variable
FRIEND_REAL_MONEY=yes, the keys of the real account, and START pressed again. With real money never more than REAL_CAP dollars are at work, however big the account is.
Raising REAL_CAP is a new decision of the owner, never of an AI.
The keys stand in the Railway variables FRIEND_ALPACA_KEY and FRIEND_ALPACA_SECRET, nowhere else. This file can buy and sell; it has no way to move money out.

Rules: it touches only what it bought itself, never what the friend holds. It never runs after a pick older than FRESH seconds. A bet on a fall needs whole shares and a name that is
easy to borrow, else it is left out. Down LOSS in one day (two looks in a row) = everything it holds is sold and nothing is bought until the next day.
It only starts while the app lock is shut. If the server is down, nothing is sold until it is back.
The friend's page is <app>/friend/<view key>: numbers, and one button that sells everything and stops. Only the fingerprint of that key is in this public repo.
"""
import asyncio
import hashlib
import hmac
import json
import math
import os
import time
from datetime import datetime

import httpx

import app_lock
import picker
import trade_ledger
from us_calendar import closes_at

PRACTICE, REAL, REAL_CAP = 'https://paper-api.alpaca.markets', 'https://api.alpaca.markets', 50.0
VIEW_HASH = '78651aaa6ce55a35c505e9a7718ca56c7eba67700b516e89b012d36a1c194123'
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'friend.json')
FRESH, LOSS, LOST_ORDER, TICK = 300, .03, 30, 5
OVER = {'filled', 'canceled', 'expired', 'rejected', 'done_for_day', 'replaced'}
S = {'on': False, 'real': False, 'sell_all': False, 'day': '', 'base': 0.0, 'low': 0, 'halt': '', 'equity': 0.0, 'trades': {}, 'done': [], 'last_error': '', 'last_look': 0}
_busy = asyncio.Lock()


class No(Exception):
    """Alpaca answered, and the answer is no."""
    def __init__(self, code, text):
        super().__init__(f'Alpaca {code}: {text}'); self.code = code


def right(key) -> bool:
    return bool(key) and hmac.compare_digest(hashlib.sha256(key.encode('utf8', 'ignore')).hexdigest(), VIEW_HASH)


def keys() -> tuple:
    return os.environ.get('FRIEND_ALPACA_KEY', '').strip(), os.environ.get('FRIEND_ALPACA_SECRET', '').strip()


def real() -> bool:
    return os.environ.get('FRIEND_REAL_MONEY', '').strip().lower() == 'yes'


def same_money():
    """Changed between practice and real: off, and nothing is carried over. START has to be pressed again."""
    if S['real'] != real():
        S.update(on=False, sell_all=False, real=real(), day='', base=0.0, low=0, halt='', equity=0.0, trades={}, done=[], last_error='', last_look=0)
        save()


def load():
    try:
        S.update({k: v for k, v in json.load(open(FILE)).items() if k in S})
    except FileNotFoundError:
        pass
    except Exception as e:
        S.update(on=False, last_error=f'The saved state could not be read, look at the Alpaca account: {e}'[:200])


def save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(S, f)
    os.replace(FILE + '.tmp', FILE)


async def ask(method: str, path: str, **more):
    k, s = keys()
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.request(method, (REAL if S['real'] else PRACTICE) + path, headers={'APCA-API-KEY-ID': k, 'APCA-API-SECRET-KEY': s}, **more)
    if r.status_code >= 400:
        try:
            text = r.json().get('message') or r.text
        except Exception:
            text = r.text
        raise No(r.status_code, str(text)[:140])
    return r.json() if r.content else {}


async def order(cid: str):
    """The order with our own number, None when Alpaca does not know it."""
    try:
        return await ask('GET', '/v2/orders:by_client_order_id', params={'client_order_id': cid})
    except No as e:
        if e.code == 404:
            return None
        raise


def end(pid: str, t: dict, why: str):
    S['trades'].pop(pid, None)
    S['done'] = (S['done'] + [{**t, 'pid': pid, 'state': why, 'end': int(time.time())}])[-200:]
    save()


async def follow(pid: str, t: dict, wanted: bool):
    """What became of the order that is under way."""
    o, coming = await order(t['cid']), t['state'] == 'opening'
    if o is None:
        if time.time() - t['sent'] < LOST_ORDER:
            return
        if coming:
            return end(pid, t, 'left out: the order never arrived')
        t['state'] = 'open'
        return save()
    got, px = float(o.get('filled_qty') or 0), float(o.get('filled_avg_price') or 0)
    if o['status'] not in OVER:
        if coming and not wanted:
            try:
                await ask('DELETE', f"/v2/orders/{o['id']}")      # V3.5 is out again already: what was filled is sold at the next look
            except No:
                pass
        return
    if coming:
        if not got:
            return end(pid, t, f"left out: the order was {o['status']}")
        t.update(state='open', qty=got, left=got, entry=px)
    else:
        t['left'] = round(t['left'] - got, 9)
        t['usd'] = round(t.get('usd', 0) + t['side'] * (px - t['entry']) * got, 4)
        if t['left'] <= 1e-9:
            return end(pid, {**t, 'exit': px}, 'closed')
        t['state'] = 'open'
    save()


async def send(t: dict, state: str, cid: str, body: dict):
    """Written down before it is sent, so an order is never lost and never sent twice."""
    t.update(state=state, cid=cid, sent=int(time.time()))
    save()
    try:
        await ask('POST', '/v2/orders', json={'symbol': t['symbol'], 'type': 'market', 'time_in_force': 'day', 'client_order_id': cid, **body})
    except httpx.HTTPError:
        pass                                                      # maybe it arrived, maybe not: follow() finds out


async def sell(pid: str, t: dict, held: dict):
    have = held.get(t['symbol'], 0.0) * t['side']
    qty = min(t['left'], have)                                    # the friend may have sold some by hand: never turn that into a new bet
    if qty <= 1e-9:
        return end(pid, t, 'closed by hand')
    t['left'], t['tries'] = qty, t.get('tries', 0) + 1
    try:
        await send(t, 'closing', f"{pid}-out{t['tries']}", {'side': 'sell' if t['side'] > 0 else 'buy', 'qty': f'{qty:.9f}'.rstrip('0').rstrip('.')})
    except No:
        t['state'] = 'open'                                       # tried again at the next look
        save()
        raise


async def buy(p, part: float, acct: dict, held: dict):
    t = {'asset': p.asset, 'symbol': p.asset.replace('-', '.'), 'side': picker.side_of(p), 't': int(time.time()), 'qty': 0.0, 'left': 0.0, 'entry': 0.0, 'usd': 0.0}
    S['trades'][p.id] = t
    if held.get(t['symbol']):
        return end(p.id, t, 'left out: the account already holds it')
    try:
        a = await ask('GET', f"/v2/assets/{t['symbol']}")
        money = round(part * (min(float(acct['equity']), REAL_CAP) if S['real'] else float(acct['equity'])), 2)
        whole = math.floor(money / p.entry_price)
        if not a.get('tradable') or t['side'] < 0 and not (a.get('shortable') and a.get('easy_to_borrow') and acct.get('shorting_enabled')):
            return end(p.id, t, 'left out: Alpaca does not offer it' if t['side'] > 0 else 'left out: no bet on a fall possible')
        if t['side'] > 0 and a.get('fractionable') and money >= 1:
            body = {'side': 'buy', 'notional': f'{money:.2f}'}
        elif whole >= 1:
            body = {'side': 'buy' if t['side'] > 0 else 'sell', 'qty': str(whole)}
        else:
            return end(p.id, t, 'left out: the account is too small for one share')
        await send(t, 'opening', p.id + '-in', body)
    except No as e:
        end(p.id, t, f'left out: {e}')
    except httpx.HTTPError:
        S['trades'].pop(p.id, None)                               # nothing was sent yet: tried again while the pick is fresh


async def step(engine):
    """One look: first what is under way, then selling, then buying."""
    now = time.time()
    ny = datetime.fromtimestamp(now, picker.N.NY)
    today, minute = ny.strftime('%Y-%m-%d'), ny.hour * 60 + ny.minute
    shut = closes_at(today)
    if not all(keys()) or not (S['on'] or S['trades']) or not shut or not 570 <= minute < shut:
        return
    acct = await ask('GET', '/v2/account')
    S['equity'], S['last_look'] = float(acct['equity']), int(now)
    if S['day'] != today:
        S.update(day=today, base=S['equity'], low=0)
    S['low'] = S['low'] + 1 if S['equity'] < S['base'] * (1 - LOSS) else 0
    if S['low'] >= 2 and S['halt'] != today:
        S['halt'] = today
        save()
    out, live = S['sell_all'] or S['halt'] == today, {p.id: p for p in picker.picks(engine)}
    trouble = ''
    for pid, t in list(S['trades'].items()):
        if t['state'] in ('opening', 'closing'):
            await follow(pid, t, pid in live and not out)
    held = {x['symbol']: float(x['qty']) for x in await ask('GET', '/v2/positions')}
    for pid, t in list(S['trades'].items()):
        if t['state'] == 'open' and (out or pid not in live):
            try:
                await sell(pid, t, held)
            except No as e:
                trouble = f"{t['asset']}: {e}"                    # the others are still sold
    if S['sell_all'] and not S['trades']:
        S['sell_all'] = False
    if S['on'] and not out and not acct.get('trading_blocked') and not acct.get('account_blocked'):
        seen = {x.get('pid') for x in S['done']} | set(S['trades'])
        for p in live.values():
            if p.id in seen or now - p.entry_time > FRESH or any(t['asset'] == p.asset for t in S['trades'].values()):
                continue
            await buy(p, min(p.size / engine._equity, picker.MAX_ONE), acct, held)
    S['last_error'] = trouble
    save()


async def loop(engine):
    load()
    same_money()
    await asyncio.sleep(25)
    while True:
        try:
            async with _busy:
                await step(engine())
        except Exception as e:
            S['last_error'] = (str(e) or type(e).__name__)[:200]
            print(f'FRIEND: {S["last_error"]}')
        await asyncio.sleep(TICK if S['on'] or S['trades'] else 30)


def start() -> dict:
    if not all(keys()):
        return {'ok': False, 'say': 'The Alpaca keys are missing in the Railway variables.'}
    if not app_lock.shut():
        return {'ok': False, 'say': 'Turn the app lock on first, else strangers could press the buttons.'}
    if S['sell_all']:
        return {'ok': False, 'say': 'It is still selling. Try again when that is done.'}
    same_money()
    S['on'] = True
    save()
    return {'ok': True}


def stop(sell_all: bool = False) -> dict:
    """Buys nothing new. What it holds is sold together with V3.5, or at once with sell_all."""
    S['on'], S['sell_all'] = False, S['sell_all'] or bool(sell_all and S['trades'])
    save()
    return {'ok': True, 'still_holds': len(S['trades'])}


def status() -> dict:
    day = S['day'] == datetime.fromtimestamp(time.time(), picker.N.NY).strftime('%Y-%m-%d')
    return {'on': S['on'], 'keys': all(keys()), 'practice': not S['real'], 'cap': REAL_CAP if S['real'] else None, 'selling': S['sell_all'], 'stopped_today': day and S['halt'] == S['day'], 'equity': S['equity'],
            'today_usd': round(S['equity'] - S['base'], 2) if day else 0, 'last_look': S['last_look'], 'last_error': S['last_error'],
            'open': [{k: t.get(k) for k in ('asset', 'side', 'qty', 'entry', 'state', 't')} for t in S['trades'].values()],
            'done': [{k: t.get(k) for k in ('asset', 'side', 'qty', 'entry', 'exit', 'usd', 'state', 'end')} for t in S['done'][-30:][::-1]]}
