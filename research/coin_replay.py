"""
Replays the LIVE code of backend/coin_bot.py day by day on saved exchange history (no network, no money).

  python research/coin_replay.py <market.pkl> [first day] [last day] [min dollars a day] [days late]

market.pkl = {'o','h','l','c','q','b','f': tables day x coin} (open, high, low, close, dollars traded, dollars bought by pushy
buyers, fee of the day). Built from the public archive data.binance.vision, all coins, dead ones included.
Every day at the open: the picks use nothing newer than yesterday's close, the trades happen at today's open.
"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend'))
sys.modules.setdefault('dotenv', types.SimpleNamespace(load_dotenv=lambda *a, **k: None))
import numpy as np
import pandas as pd

import trade_ledger

trade_ledger.STORAGE_DIR = tempfile.mkdtemp()                 # never the real folder
import coin_bot as B

ROWS = []
trade_ledger.record = lambda e: ROWS.append(e) or True


def replay(M: dict, first: str, last: str, min_day: float = 2e7, late: int = 0, cost: float = None):
    B.MIN_DAY = min_day
    if cost is not None:
        B.COST = cost
    ROWS.clear()
    B.S.update(enabled=True, start_equity=1e5, equity=1e5, positions={}, day=0, off_day=0, fees_total=0.0, peak=0.0, killed=False, days={}, book=None)
    o, h, c, q, b, f = (M[k] for k in 'ohcqbf')
    D = ((o.index - pd.Timestamp('1970-01-01')) // pd.Timedelta(days=1)).values
    data = {}
    for a in o.columns:
        ok = c[a].notna().values & (q[a] > 0).values & (h[a] != M['l'][a]).values
        qa, ba, fa, ca, ha = q[a].values, b[a].values, f[a].fillna(0).values, c[a].values, h[a].values
        d = {int(D[i]): {'c': ca[i], 'h': ha[i], 'q': qa[i], 'b': ba[i], 's': qa[i] - ba[i], 'f': fa[i]} for i in np.flatnonzero(ok)}
        old = sorted(d)
        if len(old) > B.MIN_AGE:
            data[a] = d
    birth = {a: sorted(d)[B.MIN_AGE] for a, d in data.items()}                              # a coin counts after 30 days of trading
    picks, E, W, fees = {}, {}, {}, {}
    i0, i1 = o.index.searchsorted(pd.Timestamp(first)), o.index.searchsorted(pd.Timestamp(last), side='right')
    O, H, C, F = o.values, h.values, c.values, f.fillna(0).values
    col = {a: j for j, a in enumerate(o.columns)}
    for i in range(i0, i1):
        day = int(D[i]) - 1 - late
        live = {a: d for a, d in data.items() if day in d and birth[a] <= day + 1}
        for x in range(day - B.HOLD + 1, day + 1):
            if x not in picks:
                picks[x] = B.line_up({a: d for a, d in data.items() if x in d and birth[a] <= x + 1}, x)
        px = {a: O[i, col[a]] for a in set(live) | set(B.S['positions']) if O[i, col[a]] == O[i, col[a]] and int(D[i]) in data[a]}
        now = (int(D[i]) * 86400) + 1200
        goal = {a: w for a, w in B.targets({a: d for a, d in data.items() if a in live}, day, 0, {x: ([a for a in picks[x][0] if a in live], [a for a in picks[x][1] if a in live]) for x in picks if x > day - 8}).items() if a in px}
        for a in [a for a in B.S['positions'] if a not in px]:                              # its future is gone: closed at the last price known
            p = B.S['positions'][a]
            B.change(a, -p['q'], p['now'], now, 'delisted')
        B.rebalance(goal, px, now)
        for a, p in B.S['positions'].items():
            p['base'] = data[a][int(D[i]) - 1]['c'] if int(D[i]) - 1 in data[a] else p['now']
        W[o.index[i]] = {a: p['q'] * p['now'] / B.equity() for a, p in B.S['positions'].items()}
        for a, p in list(B.S['positions'].items()):                                         # inside the day: jump stop, then the fees, then the close
            j = col[a]
            if p['q'] < 0 and H[i, j] >= p['base'] * (1 + B.SHORT_STOP):
                B.change(a, -p['q'], max(O[i, j], p['base'] * (1 + B.SHORT_STOP)) * (1 + B.STOP_SLIP), now, 'jump_stop')
        fees[o.index[i]] = B.pay_fees({a: [(int(D[i]) * 86400000 + 43200000, F[i, col[a]], O[i, col[a]])] for a in B.S['positions']})
        for a, p in B.S['positions'].items():
            p['now'] = C[i, col[a]]
            p['paid_until'] = 0
        E[o.index[i]] = B.equity()
    return pd.Series(E), W, pd.DataFrame(ROWS), pd.Series(fees)


def line(E: pd.Series, name: str):
    r = E.pct_change().fillna(E.iloc[0] / 1e5 - 1)
    m, y = E.groupby(E.index.to_period('M')).last().pct_change(), E.groupby(E.index.year).last()
    y = y / y.shift(1).fillna(1e5) - 1
    print(f"{name}: {100 * ((E.iloc[-1] / 1e5) ** (365 / len(E)) - 1):+.1f}% a year, swing {100 * r.std() * 365 ** .5:.1f}, sharpe {r.mean() / r.std() * 365 ** .5:.2f}, "
          f"worst drop {100 * (1 - E / E.cummax()).max():.1f}%, months up {100 * (m.dropna() > 0).mean():.0f}%, by year " + ' '.join(f'{k}:{100 * v:+.0f}' for k, v in y.items()))


if __name__ == '__main__':
    M = pd.read_pickle(sys.argv[1])
    a = sys.argv[2:] + ['2020-07-01', '2026-11-30', '2e7', '0'][len(sys.argv) - 2:]
    E, W, T, fees = replay(M, a[0], a[1], float(a[2]), int(a[3]))
    line(E, f'live code, {a[0]} to {a[1]}')
    print(f"positions {len(T)}, won {100 * (T.pnl_usd > 0).mean():.1f}%, profit factor {T.pnl_usd[T.pnl_usd > 0].sum() / -T.pnl_usd[T.pnl_usd < 0].sum():.2f}, "
          f"stopped {int((T.exit_reason == 'jump_stop').sum())}, fees received {fees.sum():+,.0f}$")
