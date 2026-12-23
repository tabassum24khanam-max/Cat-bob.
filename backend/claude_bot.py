"""
CLAUDE TRADES NEXT TO V3.5. Paper money only.

Every half hour while the US market is open Claude (a scheduled chat, not an API key) reads GET /claude/brief and sends POST /claude/trade.
Same names, same prices and same costs as V3.5, own account. The SERVER stamps the price when the order arrives, so nothing can be back-dated.
  LONG   owns it, wins when it goes up          SHORT  bets against it
  OUT    has nothing in it                      HOLD   leaves it as it is
Safety, checked here and not left to Claude: a stop on every trade (2%, wild names one usual day of theirs, 10% at most = 1% of the account), nothing new after losing 2% of the account in a day, one order per asset in 10 minutes,
only while that market is open, only while switched on. auto.py switches it on at the open and sells everything before the close.
What Claude holds is also its voice at V3.5's table (votes.py), where it has to earn its power like everybody else.
"""
import asyncio
import json
import os
import time

import trade_ledger
from trading_engine import cost_bps, market_open

SIZE, STOP, MAX_STOP, BAD_DAY, GAP_S, FRESH_S = 10000.0, .02, .10, .02, 600, 5400
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'claude_bot.json')
S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {}, 'last': {}, 'log': [], 'closed': [], 'mark': ['', 0.0], 'last_seen': 0, 'last_error': ''}
_lock = asyncio.Lock()


def load():
    try:
        S.update(json.load(open(FILE)))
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


def value(a: str, p: dict) -> float:
    """What this trade brings if it is closed now, fees taken off."""
    return p['size'] * (p['side'] * (p['now'] / p['entry'] - 1) - (p.get('fee') or cost_bps(a)) / 1e4)


def worth() -> float:
    return S['equity'] + sum(value(a, p) for a, p in S['positions'].items())


def view(a: str) -> int:
    """1 up, -1 down, 0 no opinion: what Claude decided on this asset in the last hour and a half."""
    x = S['last'].get(a)
    if not S['enabled'] or not x or time.time() - x['t'] > FRESH_S:
        return 0
    return S['positions'].get(a, {}).get('side', 0)


def _close(a: str, price: float, now: float, why: str) -> dict:
    p = S['positions'].pop(a)
    p['now'] = price
    won = value(a, p)
    S['equity'] += won
    r = {'id': p['id'], 'box': 'claude', 'asset': a, 'side': 'LONG' if p['side'] > 0 else 'SHORT', 'entry_time': p['t'], 'exit_time': int(now), 'entry_price': p['entry'],
         'exit_price': price, 'size_usd': p['size'], 'pnl_usd': round(won, 2), 'pnl_pct_net': round(won / p['size'] * 100, 4), 'exit_reason': why, 'ai_mode': 'none',
         'conf': p['conf'], 'why': p['why']}
    trade_ledger.record(dict(r))
    S['closed'] = (S['closed'] + [r])[-60:]
    return r


def _bad_day() -> bool:
    return bool(S['mark'][1]) and worth() < S['mark'][1] - S['start_equity'] * BAD_DAY


def _usual(asset: str, price: float) -> tuple:
    return cost_bps(asset), 0.0


async def trade(orders: list, assets: list, fetch_price, note: str = '', terms=_usual) -> dict:
    """Orders from Claude: [{asset, do: LONG|SHORT|OUT|HOLD, conf, why}]. terms(asset, price) -> (cost in 0.01%, how much it usually moves in a day)."""
    done, refused = [], []
    async with _lock:
        if not S['enabled']:
            return {'ok': False, 'why': 'switched off', 'done': [], 'refused': []}
        now = time.time()
        S['last_seen'] = int(now)
        for o in orders[:20]:
            a, do = str(o.get('asset', '')).upper(), str(o.get('do', '')).upper()
            no = lambda w: refused.append({'asset': a[:12], 'why': w})
            if do not in ('LONG', 'SHORT', 'OUT', 'HOLD') or (a not in assets and a not in S['positions']):
                no('unknown asset or order'); continue
            if not market_open(a):
                no('market closed'); continue
            p, want = S['positions'].get(a), {'LONG': 1, 'SHORT': -1, 'OUT': 0}.get(do)
            if want is None or want == (p['side'] if p else 0):              # nothing to trade, but it is still an opinion of now
                S['last'][a] = {**S['last'].get(a, {'traded': 0}), 't': int(now), 'do': do}
                done.append({'asset': a, 'did': 'kept' if p else 'stays out'}); continue
            if now - S['last'].get(a, {}).get('traded', 0) < GAP_S:
                no('traded less than 10 minutes ago'); continue
            try:
                price = float((await fetch_price(a))['price'])
                assert 0 < price < 1e9
                conf = max(50, min(100, int(o.get('conf') or 50)))
            except Exception as e:
                no(f'no price: {str(e)[:60]}'); continue
            why = str(o.get('why') or '')[:300]
            if p:
                r = _close(a, price, now, 'claude')
                done.append({'asset': a, 'did': 'closed', 'usd': r['pnl_usd'], 'price': price})
            S['last'][a] = {'t': int(now), 'traded': int(now), 'do': do}
            if want:
                if _bad_day():
                    no('lost 2% today: nothing new until tomorrow'); continue
                fee, usual = terms(a, price)
                S['positions'][a] = {'id': f'claude_{time.time_ns() // 1000}_{a}', 't': int(now), 'side': want, 'entry': price, 'now': price, 'size': SIZE, 'conf': conf, 'why': why,
                                     'fee': fee, 'stop': round(max(STOP, min(MAX_STOP, usual)), 4)}
                done.append({'asset': a, 'did': do, 'price': price, 'why': why})
        S['log'] = (S['log'] + [{'t': int(now), 'note': str(note or '')[:300], 'done': done, 'refused': refused}])[-40:]
        save()
    return {'ok': True, 'done': done, 'refused': refused, 'equity': round(S['equity'], 2), 'worth': round(worth(), 2)}


async def look(fetch_price):
    """Every minute: new prices and the stops."""
    async with _lock:
        for a in list(S['positions']):
            if not market_open(a):
                continue
            try:
                price = float((await fetch_price(a))['price'])
            except Exception as e:
                S['last_error'] = f'{a}: {str(e)[:80]}'; continue
            if price <= 0:
                continue
            p = S['positions'][a]
            p['now'], S['last_error'] = price, ''
            if p['side'] * (price / p['entry'] - 1) <= -p.get('stop', STOP):
                _close(a, price, time.time(), 'stop')
        save()


async def sell_all(fetch_price, why: str = 'end of the day') -> int:
    """Closes every trade whose market is open. Returns how many are still open."""
    async with _lock:
        for a in list(S['positions']):
            try:
                price = float((await fetch_price(a))['price']) if market_open(a) else 0
            except Exception as e:
                S['last_error'] = f'{a}: {str(e)[:80]}'; continue
            if price > 0:
                _close(a, price, time.time(), why)
        save()
    return len(S['positions'])


def start(day: str):
    if S['mark'][0] != day:
        S['mark'] = [day, worth()]
    S['enabled'] = True
    save()


def stop():
    S['enabled'] = False        # open trades keep their stops
    save()


def status() -> dict:
    n = len(S['closed'])
    return {'enabled': S['enabled'], 'equity': round(S['equity'], 2), 'cash_out_now': round(worth(), 2), 'start_equity': S['start_equity'], 'last_seen': S['last_seen'] or None,
            'open': [{'asset': a, 'side': 'UP' if p['side'] > 0 else 'DOWN', 'pct': round(p['side'] * (p['now'] / p['entry'] - 1) * 100, 2), 'usd': round(value(a, p), 2), 'entry': p['entry'],
                      'since': p['t'], 'conf': p['conf'], 'why': p['why']} for a, p in S['positions'].items()],
            'closed': S['closed'][-20:], 'wins': sum(r['pnl_usd'] > 0 for r in S['closed']), 'of': n, 'log': S['log'][-14:], 'last_error': S['last_error'] or None}


async def brief(assets: list, base: dict, fetch_candles, terms=_usual) -> dict:
    """What Claude sees: prices of the last days and hours, dated news, its open trades and how its last trades ended. V3.5's opinion is left out, so both think for themselves."""
    rows = base['assets']

    async def one(r):
        try:
            c = [x for x in await fetch_candles(r['asset'], '15m', 60) if x.get('close')][-28:]
            r['last_15m_closes'] = [round(float(x['close']), 6) for x in c]
            r['candle_hours_ago'] = round((time.time() - float(c[-1]['time']) / (1000 if float(c[-1]['time']) > 1e11 else 1)) / 3600, 1)
        except Exception as e:
            r['last_15m_closes'] = f'none: {str(e)[:60]}'
        r.pop('can_call', None)
        fee, usual = terms(r['asset'], r.get('price') or 100)
        r['cost_pct'], r['stop_pct'] = round(fee / 100, 3), round(max(STOP, min(MAX_STOP, usual)) * 100, 1)
    await asyncio.gather(*(one(r) for r in rows))
    st = status()
    return {'now': int(time.time()), 'enabled': S['enabled'], 'assets': rows, 'my_open_trades': st['open'], 'my_last_trades': st['closed'], 'my_money': st['cash_out_now'],
            'rules': f'${SIZE:.0f} a trade, a stop on every trade (stop_pct), everything is sold 5 minutes before the close',
            'how': 'POST /claude/trade {"note":"one line","orders":[{"asset":"NVDA","do":"LONG|SHORT|OUT|HOLD","conf":55,"why":"short"}]}'}


async def loop(fetch_price):
    load()
    await asyncio.sleep(30)
    while True:
        try:
            if S['positions']:
                await look(fetch_price)
        except Exception as e:
            S['last_error'] = str(e)[:120]
        await asyncio.sleep(60)
