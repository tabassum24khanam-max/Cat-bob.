"""
SAFE BOT (crypto carry). No AI, no prediction, $0 to run. Paper money only.

Idea: buy a coin and at the same moment bet the same amount AGAINST it with its perpetual
future. Price moves cancel out. When most traders are betting up, the exchange makes them pay
a fee to the other side every few hours; this book sits on the side that gets paid.

Tested before it was built (docs_edge_search.txt): rules fixed on 2020-2023, then run once on
2024-01..2026-11, which had not been looked at: 40 trades, 82.5% winners, +3.1% a year, worst
drop 0.16%. It is small, and in quiet markets it earns almost nothing (2026: +0.2%).
NOT in those numbers: the exchange itself failing, or being forced out during a crash.

Rules (do not tune on 2024-2026 again, that exam is used up):
  open  when the 7-day average fee is above 10% a year
  close when the 7-day average fee is below 0
  each coin gets 1/10 of the money, and 1.5x the position is set aside as backing
  cost 0.40% of the position for the full round trip (4 fills)
"""
import asyncio
import json
import os
import time

import httpx

import trade_ledger

COINS = ['BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE', 'ADA', 'LINK', 'AVAX', 'LTC']
OPEN_ABOVE, CLOSE_BELOW = 10.0, 0.0      # % a year, 7-day average
CAPITAL_X, ROUND_TRIP = 1.5, 0.0040
OKX = 'https://www.okx.com'
STATE_FILE = os.path.join(trade_ledger.STORAGE_DIR, 'carry_state.json')
TICK_S = 900

S = {'enabled': False, 'start_equity': 100000.0, 'equity': 100000.0, 'positions': {},
     'fees': {}, 'last_tick': 0, 'last_error': '', 'closed': 0}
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


async def _get(client, path, **params):
    r = await client.get(OKX + path, params=params, timeout=20)
    r.raise_for_status()
    d = r.json()
    if d.get('code') != '0':
        raise RuntimeError(f"OKX {path}: {d.get('msg')}")
    return d['data']


async def market() -> dict:
    """{coin: {'spot', 'perp', 'events': [(ts_ms, rate)] newest first}} for coins with complete data."""
    async with httpx.AsyncClient() as c:
        sw, sp = await asyncio.gather(_get(c, '/api/v5/market/tickers', instType='SWAP'),
                                      _get(c, '/api/v5/market/tickers', instType='SPOT'))
        perp = {x['instId']: float(x['last'] or 0) for x in sw}
        spot = {x['instId']: float(x['last'] or 0) for x in sp}
        out = {}
        for coin in COINS:
            try:
                ev = await _get(c, '/api/v5/public/funding-rate-history', instId=f'{coin}-USDT-SWAP', limit=100)
                events = [(int(x['fundingTime']), float(x.get('realizedRate') or x['fundingRate'])) for x in ev]
                a, b = spot.get(f'{coin}-USDT', 0), perp.get(f'{coin}-USDT-SWAP', 0)
                if a and b and events:
                    out[coin] = {'spot': a, 'perp': b, 'events': events}
            except Exception as e:
                S['last_error'] = f'{coin}: {str(e)[:100]}'
            await asyncio.sleep(0.15)
        return out


def yearly(events, now_ms) -> float:
    """7-day average fee, % a year."""
    return sum(r for t, r in events if t > now_ms - 7 * 86400_000) / 7 * 365 * 100


def value(p, m=None) -> float:
    """Open result in $, after the opening cost: fees collected plus the small gap between both legs."""
    spot, perp = (m['spot'], m['perp']) if m else (p['spot_now'], p['perp_now'])
    return p['size'] * ((spot / p['spot'] - 1) - (perp / p['perp'] - 1)) + p['fees'] - p['size'] * ROUND_TRIP / 2


def step(mk: dict, now: float) -> list:
    """One decision round on given market data (pure: no network, so it can be tested)."""
    notes = []
    for coin, m in mk.items():
        avg = yearly(m['events'], now * 1000)
        S['fees'][coin] = round(avg, 2)
        p = S['positions'].get(coin)
        if p:
            for t, r in m['events']:
                if t > p['paid_until']:
                    p['fees'] += r * p['size']
            p['paid_until'] = max(p['paid_until'], m['events'][0][0])
            p['spot_now'], p['perp_now'] = m['spot'], m['perp']
            if avg < CLOSE_BELOW:
                pnl = value(p, m) - p['size'] * ROUND_TRIP / 2
                S['equity'] += pnl
                S['closed'] += 1
                del S['positions'][coin]
                trade_ledger.record({
                    'id': p['id'], 'box': 'carry', 'asset': coin, 'side': 'CARRY',
                    'entry_time': p['t'], 'exit_time': int(now), 'entry_price': p['spot'], 'exit_price': m['spot'],
                    'size_usd': p['size'], 'pnl_usd': round(pnl, 2), 'pnl_pct_net': round(pnl / p['size'] * 100, 4),
                    'exit_reason': 'fee_below_zero', 'ai_mode': 'none', 'fees_usd': round(p['fees'], 2)})
                notes.append(f'CLOSE {coin} {pnl:+.2f}')
        elif S['enabled'] and avg > OPEN_ABOVE:
            size = round(S['equity'] / len(COINS) / CAPITAL_X, 2)
            S['positions'][coin] = {'id': f'carry_{int(now)}_{coin}', 't': int(now), 'size': size,
                                    'spot': m['spot'], 'perp': m['perp'], 'spot_now': m['spot'], 'perp_now': m['perp'],
                                    'fees': 0.0, 'paid_until': int(now * 1000)}
            notes.append(f'OPEN {coin} fee {avg:.1f}%/yr')
    S['last_tick'] = int(now)
    return notes


async def tick():
    S['last_error'] = ''
    mk = await market()
    if not mk:
        raise RuntimeError(S['last_error'] or 'no market data')
    notes = step(mk, time.time())
    save()
    if notes:
        print('SAFE BOT:', '; '.join(notes))
    return notes


async def loop():
    """Runs while started, and keeps looking after open positions after STOP."""
    global _wake
    _wake = asyncio.Event()
    load()
    await asyncio.sleep(20)
    while True:
        try:
            if S['enabled'] or S['positions']:
                await tick()
        except Exception as e:
            S['last_error'] = str(e)[:150]
            print(f'SAFE BOT: {e}')
        try:
            await asyncio.wait_for(_wake.wait(), TICK_S)
        except asyncio.TimeoutError:
            pass
        _wake.clear()


def start(equity: float = 0):
    if equity and not S['positions'] and not S['closed']:
        S['start_equity'] = S['equity'] = max(100.0, float(equity))
    S['enabled'] = True
    save()
    if _wake:
        _wake.set()


def stop():
    S['enabled'] = False
    save()


def status() -> dict:
    opens = [{'coin': c, 'size': p['size'], 'since': p['t'], 'fees_usd': round(p['fees'], 2),
              'result_usd': round(value(p), 2), 'fee_now': S['fees'].get(c)} for c, p in S['positions'].items()]
    return {'enabled': S['enabled'], 'equity': round(S['equity'] + sum(o['result_usd'] for o in opens), 2),
            'start_equity': S['start_equity'], 'open': opens, 'fees_per_year': S['fees'],
            'open_above': OPEN_ABOVE, 'close_below': CLOSE_BELOW,
            'last_tick': S['last_tick'] or None, 'last_error': S['last_error'] or None}
