"""
EVERY HALF HOUR IS ITS OWN TRADE (Bob's rule, July and December 2026).

Bob's rule: at every check close the trade and open it again, in the direction the AI sees NOW. Closing and reopening the same way changes nothing but costs
fees (about $5 on a stock, $12 on Bitcoin per $10,000), so V3.5 does it on paper only: same direction = the trade stays, and the half hour is
written down here as if it had been closed and reopened. Other direction = the trade is really closed and turned around (main.py).
"""
import json
import os
import time

import trade_ledger

FILE = os.path.join(trade_ledger.STORAGE_DIR, 'rounds.json')
S = {'last': {}, 'rows': []}      # last: trade id -> [asset, side, size, price at the last check, time]
_loaded = False


def _load():
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        S.update(json.load(open(FILE)))
    except FileNotFoundError:
        pass
    except Exception as e:
        os.replace(FILE, FILE + f'.broken_{int(time.time())}')
        print(f'rounds: unreadable file kept aside: {e}')


def _save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(S, f)
    os.replace(FILE + '.tmp', FILE)


def note(pid: str, asset: str, direction: str, size: float, entry: float, price: float, since: float, did: str) -> float:
    """Closes the running half hour of this trade at `price`. Returns its result in dollars, before fees."""
    _load()
    side, now = 1 if direction in ('BUY', 'LONG') else -1, int(time.time())
    a, _, _, start, t = S['last'].get(pid, [asset, side, size, entry, int(since)])
    usd = side * size * (price / start - 1)
    S['rows'] = (S['rows'] + [{'t': now, 'from': t, 'asset': asset, 'side': 'UP' if side > 0 else 'DOWN', 'pct': round(side * (price / start - 1) * 100, 3), 'usd': round(usd, 2), 'did': did}])[-600:]
    if did == 'kept':
        S['last'][pid] = [asset, side, size, price, now]
    else:
        S['last'].pop(pid, None)
    _save()
    return usd


def closed(entry: dict):
    """The ledger tells every closed trade: the last piece of a V3.5 trade is a round too."""
    if entry.get('box') == 'v35' and entry.get('exit_price') and entry.get('entry_price'):
        note(entry['id'], entry['asset'], entry.get('side') or entry.get('direction'), float(entry.get('size_usd') or 0), float(entry['entry_price']), float(entry['exit_price']),
             float(entry.get('entry_time') or time.time()), entry.get('exit_reason') or 'closed')


def report() -> dict:
    _load()
    today = [r for r in S['rows'] if time.time() - r['t'] < 16 * 3600]
    return {'today': {'n': len(today), 'won': sum(r['usd'] > 0 for r in today), 'usd': round(sum(r['usd'] for r in today), 2)}, 'rows': S['rows'][-40:]}
