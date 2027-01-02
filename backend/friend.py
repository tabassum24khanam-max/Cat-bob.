"""
THE CONNECTOR: copies V3.5's picks into one Alpaca account (the owner's friend, asked for on 30 December 2026). Practice money, or a little real money.

V3.5 opens a pick -> the same part of the friend's account goes into the same name. V3.5 closes it -> the account sells it again, within seconds.
Practice is the normal state. Real money (the owner's plain words, 30 December 2026: "Let's do real money", a very small amount) needs three things done by hand: the variable
FRIEND_REAL_MONEY=yes, the keys of the real account, and START pressed again. With real money never more than REAL_CAP dollars are at work, however big the account is.
Raising REAL_CAP is a new decision of the owner, never of an AI.
The keys stand in the Railway variables FRIEND_ALPACA_KEY and FRIEND_ALPACA_SECRET, nowhere else. This file can buy and sell; it has no way to move money out.

Rules: it touches only what it bought itself, never what the friend holds. It never runs after a pick older than FRESH seconds. A bet on a fall needs whole shares and a name that is
easy to borrow, else it is left out. Never more than all of its money is at work, nothing is borrowed. Down LOSS in one day, counted on its own trades and its own money (two looks in
a row) = everything it holds is sold and nothing is bought until the next day.
It only starts, and only buys, while the app lock is shut. If the server is down, nothing is sold until it is back.
No clear answer from Alpaca (Fog) never means "it did not happen": the order is looked up by our own number. Trouble with one trade never holds up the sale of the others.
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
FRESH, LOSS, TICK = 300, .03, 5
LOST = {'opening': 300, 'closing': 30}        # seconds until an order that Alpaca does not know counts as never arrived. A purchase can wait, a sale is sent again
MISSING = 3                                   # looks in a row that show less than we hold, until we believe it: the list can be a moment late
OVER = {'filled', 'canceled', 'expired', 'rejected', 'done_for_day', 'replaced'}
S = {'on': False, 'real': False, 'sell_all': False, 'day': '', 'base': 0.0, 'low': 0, 'halt': '', 'equity': 0.0, 'own': 0.0, 'trades': {}, 'done': [], 'last_error': '', 'last_look': 0}
_busy, _sure = asyncio.Lock(), [False]            # _sure: since the last start of the server Alpaca was asked once what is still under way


class No(Exception):
    """Alpaca answered, and the answer is no."""
    def __init__(self, code, text):
        super().__init__(f'Alpaca {code}: {text}'); self.code = code


class Fog(Exception):
    """No clear answer: the line broke, a server error, nonsense. What was sent may have arrived or not."""


def right(key) -> bool:
    return bool(key) and hmac.compare_digest(hashlib.sha256(key.encode('utf8', 'ignore')).hexdigest(), VIEW_HASH)


def keys() -> tuple:
    return os.environ.get('FRIEND_ALPACA_KEY', '').strip(), os.environ.get('FRIEND_ALPACA_SECRET', '').strip()


def real() -> bool:
    return os.environ.get('FRIEND_REAL_MONEY', '').strip().lower() == 'yes'


def same_money():
    """Changed between practice and real: off, and nothing is carried over. START has to be pressed again."""
    if S['real'] != real():
        left = ', '.join(t['asset'] for t in S['trades'].values()) if S['real'] else ''
        S.update(on=False, sell_all=False, real=real(), day='', base=0.0, low=0, halt='', equity=0.0, own=0.0, trades={}, done=[], last_look=0,
                 last_error=f'Changed to practice while the REAL account still held {left}. Please sell it there by hand.' if left else '')
        save()


def load():
    _sure[0] = False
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
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.request(method, (REAL if S['real'] else PRACTICE) + path, headers={'APCA-API-KEY-ID': k, 'APCA-API-SECRET-KEY': s}, **more)
        if r.status_code < 400:
            return r.json() if r.content else {}
    except (httpx.HTTPError, ValueError) as e:
        raise Fog(f'Alpaca gave no clear answer: {str(e) or type(e).__name__}'[:160])
    if r.status_code >= 500 or r.status_code == 408:
        raise Fog(f'Alpaca has trouble ({r.status_code})')
    try:
        text = r.json().get('message') or r.text
    except Exception:
        text = r.text
    raise No(r.status_code, str(text)[:140])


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
        if time.time() - t['sent'] < LOST[t['state']]:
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
            except (No, Fog):
                pass
        return
    if coming:
        if not got:
            return end(pid, t, f"left out: the order was {o['status']}")
        t.update(state='open', qty=got, left=got, entry=px)
    else:
        t['left'] = round(t['left'] - got, 9)
        t['exit'] = px or t.get('exit')
        t['usd'] = round(t.get('usd', 0) + t['side'] * (px - t['entry']) * got, 4)
        if t['left'] <= 1e-9:
            return end(pid, t, 'closed')
        t['state'] = 'open'
    save()


async def send(t: dict, state: str, cid: str, body: dict):
    """Written down before it is sent, so an order is never lost and never sent twice."""
    t.update(state=state, cid=cid, sent=int(time.time()))
    try:
        save()
    except OSError:
        if state == 'opening':
            raise                                                 # not written down = not bought. Selling goes on without a disk
    try:
        await ask('POST', '/v2/orders', json={'symbol': t['symbol'], 'type': 'market', 'time_in_force': 'day', 'client_order_id': cid, **body})
    except Fog:
        pass                                                      # maybe it arrived, maybe not: follow() finds out
    except No as e:
        if 'client_order_id' not in str(e):                       # "must be unique": it has this order already, follow() finds it
            raise


async def sell(pid: str, t: dict, have: float):
    qty = min(t['left'], have)                                    # the friend may have sold some by hand: never turn that into a new bet
    t['tries'] = t.get('tries', 0) + 1
    try:
        await send(t, 'closing', f"{pid}-out{t['tries']}", {'side': 'sell' if t['side'] > 0 else 'buy', 'qty': f'{qty:.9f}'.rstrip('0').rstrip('.')})
    except No:
        t['state'] = 'open'                                       # tried again at the next look
        save()
        raise


async def buy(p, part: float, acct: dict, held: dict):
    t = {'asset': p.asset, 'symbol': p.asset.replace('-', '.'), 'side': picker.side_of(p), 't': int(time.time()), 'qty': 0.0, 'left': 0.0, 'entry': 0.0, 'usd': 0.0}
    if held.get(t['symbol']):
        return end(p.id, t, 'left out: the account already holds it')
    all_of_it = min(float(acct['equity']), REAL_CAP) if S['real'] else float(acct['equity'])
    money = round(part * all_of_it, 2)
    if sum(x.get('money', 0) for x in S['trades'].values()) + money > all_of_it:
        return end(p.id, t, 'left out: all the money is at work')
    try:
        a = await ask('GET', f"/v2/assets/{t['symbol']}")
        whole = math.floor(money / p.entry_price)
        if not a.get('tradable') or t['side'] < 0 and not (a.get('shortable') and a.get('easy_to_borrow') and acct.get('shorting_enabled')):
            return end(p.id, t, 'left out: Alpaca does not offer it' if t['side'] > 0 else 'left out: no bet on a fall possible')
        if t['side'] > 0 and a.get('fractionable') and money >= 1:
            body = {'side': 'buy', 'notional': f'{money:.2f}'}
        elif whole >= 1:
            money, body = whole * p.entry_price, {'side': 'buy' if t['side'] > 0 else 'sell', 'qty': str(whole)}
        else:
            return end(p.id, t, 'left out: the account is too small for one share')
        if not S['on'] or p.status != 'open':
            return                                                # the stop button, or V3.5 is out again, while we were asking
        S['trades'][p.id] = {**t, 'money': money}
        await send(S['trades'][p.id], 'opening', p.id + '-in', body)
    except Fog:
        return                                                    # nothing was sent yet: tried again while the pick is fresh
    except No as e:
        if e.code == 429:                                         # too many questions: the same
            S['trades'].pop(p.id, None)
        else:
            end(p.id, t, f'left out: {e}')
    except OSError:
        S['trades'].pop(p.id, None)
        raise


def day_of(ts) -> str:
    return datetime.fromtimestamp(ts, picker.N.NY).strftime('%Y-%m-%d')


def own(price: dict) -> float:
    """What its own trades made today, in dollars. price: Alpaca's prices of now."""
    today = day_of(time.time())
    return sum(x.get('usd', 0) for x in S['done'] if day_of(x['end']) == today) + sum(
        t['usd'] + t['side'] * ((price.get(t['symbol']) or t['entry']) - t['entry']) * t['left'] for t in S['trades'].values())


async def step(engine):
    """One look: first what is under way, then selling, then buying."""
    now = time.time()
    ny = datetime.fromtimestamp(now, picker.N.NY)
    today, minute = ny.strftime('%Y-%m-%d'), ny.hour * 60 + ny.minute
    shut = closes_at(today)
    if S['sell_all'] and not S['trades']:
        S['sell_all'] = False
        save()
    if not all(keys()) or not (S['on'] or S['trades']) or not shut or not 570 <= minute < shut:
        return
    acct = await ask('GET', '/v2/account')
    S['equity'], S['last_look'] = float(acct['equity']), int(now)
    if S['day'] != today:
        S.update(day=today, base=S['equity'], low=0)
    out, live = S['sell_all'] or S['halt'] == today, {p.id: p for p in picker.picks(engine)}
    trouble = ''
    for pid, t in list(S['trades'].items()):
        if t['state'] != 'open':
            try:
                await follow(pid, t, pid in live and not out)
            except Exception as e:
                trouble = f"{t['asset']}: {e}"                    # the others are still looked after
    if not _sure[0]:                                              # a crash can lose the note of a sale that is still running: never sell that twice
        for o in await ask('GET', '/v2/orders', params={'status': 'open', 'limit': 500}):
            pid = str(o.get('client_order_id', '')).split('-out')[0]
            if S['trades'].get(pid, {}).get('state') == 'open':
                S['trades'][pid].update(state='closing', cid=o['client_order_id'], sent=int(now))
        _sure[0] = True
    rows = await ask('GET', '/v2/positions')
    held = {x['symbol']: -abs(float(x['qty'])) if x.get('side') == 'short' else float(x['qty']) for x in rows}
    S['own'] = round(own({x['symbol']: float(x.get('current_price') or 0) for x in rows}), 2)
    low = S['equity'] < S['base'] * (1 - LOSS) or S['own'] < -LOSS * (min(S['base'], REAL_CAP) if S['real'] else S['base'])
    S['low'] = S['low'] + 1 if low else 0
    if S['low'] >= 2:
        S['halt'] = today
    out = S['sell_all'] or S['halt'] == today
    for pid, t in list(S['trades'].items()):
        if t['state'] != 'open':
            continue
        have = max(0.0, held.get(t['symbol'], 0.0) * t['side'])
        t['less'] = t.get('less', 0) + 1 if have < t['left'] - 1e-9 else 0
        try:
            if t['less'] >= MISSING:                              # the friend sold it by hand. What he buys later in this name is his
                t.update(left=have, less=0)
                if have <= 1e-9:
                    end(pid, t, 'closed by hand')
                    continue
            if have > 1e-9 and (out or pid not in live):
                await sell(pid, t, have)
        except Exception as e:
            trouble = f"{t['asset']}: {e}"
    if S['on'] and not app_lock.shut():
        trouble = trouble or 'The app lock is off: nothing new is bought.'
    elif S['on'] and not out and not acct.get('trading_blocked') and not acct.get('account_blocked'):
        seen = {x.get('pid') for x in S['done']} | set(S['trades'])
        for p in live.values():
            if not S['on'] or p.id in seen or now - p.entry_time > FRESH or any(t['asset'] == p.asset for t in S['trades'].values()):
                continue
            await buy(p, min(p.size / engine._equity, picker.MAX_ONE), acct, held)
    S['sell_all'] = S['sell_all'] and bool(S['trades'])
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
    if S['sell_all'] and S['trades']:
        return {'ok': False, 'say': 'It is still selling. Try again when that is done.'}
    same_money()
    S.update(on=True, sell_all=False)
    save()
    return {'ok': True}


def stop(sell_all: bool = False) -> dict:
    """Buys nothing new. What it holds is sold together with V3.5, or at once with sell_all."""
    S['on'], S['sell_all'] = False, S['sell_all'] or bool(sell_all and S['trades'])
    save()
    return {'ok': True, 'still_holds': len(S['trades'])}


def status() -> dict:
    day = S['day'] == day_of(time.time())
    return {'on': S['on'], 'keys': all(keys()), 'practice': not S['real'], 'cap': REAL_CAP if S['real'] else None, 'selling': S['sell_all'], 'stopped_today': day and S['halt'] == S['day'], 'equity': S['equity'],
            'today_usd': S['own'] if day else 0, 'last_look': S['last_look'], 'last_error': S['last_error'],
            'open': [{k: t.get(k) for k in ('asset', 'side', 'qty', 'entry', 'state', 't')} for t in S['trades'].values()],
            'done': [{k: t.get(k) for k in ('asset', 'side', 'qty', 'entry', 'exit', 'usd', 'state', 'end')} for t in S['done'][-30:][::-1]]}
