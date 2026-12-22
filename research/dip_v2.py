"""
The Dip rule of docs_edge_search.txt sections 10 to 15 (stock dips, fund dips, waiting money in SPY), as a whole account. Written apart from backend/dip_bot.py on purpose:
research/test_dip.py replays the bot's own code next to this and compares every trade.

Usage: python research/dip_v2.py <data folder>
  <data folder>/d/<SYMBOL>.csv   daily t,o,h,l,c,v, dividends and splits taken out (research/get.py makes them)
  <data folder>/VIX.csv          VIX_History.csv from Cboe
  research/sp500_by_year.json    who was in the index on 2 January of each year since 2008 (old versions of the Wikipedia list)
"""
import concurrent.futures as cf, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + '/../backend')
from config import VOLATILE
from sp500 import SP500
IDX = ['SPY', 'QQQ', 'IWM', 'DIA', 'MDY']
SEC = 'XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH XBI IBB KRE ITB XHB XRT XOP OIH XME IYR IYT'.split()
FUND = IDX + SEC
YEARS = {int(k): set(v.split()) for k, v in json.load(open(HERE + '/sp500_by_year.json')).items()}
WILD = [a for a in VOLATILE if a not in SP500]


def load(path):
    d = pd.read_csv(path, parse_dates=['t']).set_index('t')
    c, pc = d.c, d.c.shift()
    d['atr'] = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean() / c
    d['s5'], d['s200'] = c.rolling(5).mean(), c.rolling(200).mean()
    x = c.diff(); u = x.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); w = (-x.clip(upper=0)).ewm(alpha=.5, adjust=False).mean()
    d['r2'] = 100 * u / (u + w + 1e-12)
    return d['2020':]


def _one(a): return a[0], load(a[1])


def world(folder, names=None):
    names = names or sorted(set().union(*[v for y, v in YEARS.items() if y > 2020]) | set(WILD) | set(FUND))
    L = [(s, f'{folder}/d/{s}.csv') for s in names if os.path.exists(f'{folder}/d/{s}.csv')]
    with cf.ProcessPoolExecutor(3) as x:
        D = dict(x.map(_one, L, chunksize=20))
    D = {s: d for s, d in D.items() if s in WILD + FUND or (len(d) and d.index[0] <= pd.Timestamp('2021-06-01')) or s in SP500}     # a name used again by another company is not the old member
    ix = D['SPY'].index
    v = pd.read_csv(f'{folder}/VIX.csv'); v.columns = [c.strip() for c in v.columns]; v = pd.Series(v.CLOSE.values, pd.to_datetime(v.DATE))
    return {k: pd.DataFrame({s: d[k] for s, d in D.items()}).reindex(ix) for k in ('o', 'h', 'l', 'c', 's5', 's200', 'r2', 'atr')}, v, ix


def member(s, year): return s in WILD or s in YEARS.get(max(year, 2008), ())


def account(P, v, ix, a='2021', b='2027', fund=.2, sector=.1, stock=.1, wild=.05, rest=.0004, costs=(.0006, .001, .002), fear=1.0, days=10, stop=0.0):
    """rest: what it costs to move $1 of the waiting money into SPY and out again, taken when it comes out. None = it stays cash."""
    st = [s for s in P['c'].columns if s not in FUND]; nm = st + [s for s in FUND if s in P['c'].columns]; ni = len(st); spy, last_index = nm.index('SPY'), ni + len(IDX)
    C, O, L, S5, S200, R, A = [P[k][nm].values for k in ('c', 'o', 'l', 's5', 's200', 'r2', 'atr')]; last = pd.DataFrame(C).ffill().values
    scared = (v / v.rolling(252).median()).reindex(ix).ffill().values > fear
    w = [sector if k >= last_index else fund if k >= ni else wild if s in WILD else stock for k, s in enumerate(nm)]; q = [costs[0] if k >= ni else costs[2] if s in WILD else costs[1] for k, s in enumerate(nm)]
    eq, pos, curve, trades, resting = 1.0, {}, [], [], 0.0
    i0, i1 = ix.searchsorted(pd.Timestamp(a)), ix.searchsorted(pd.Timestamp(b))
    can = {y: np.array([member(s, y) for s in st]) for y in range(ix[i0].year, ix[i1 - 1].year + 1)}

    def out(k, px, i, why):
        nonlocal eq
        p = pos.pop(k); g = px / p['e'] - 1 - q[k]; eq += p['n'] * g; trades.append((ix[p['i']], ix[i], nm[k], g, p['n'] * g, why))
    for i in range(i0, i1):
        g = resting * (last[i, spy] / last[i - 1, spy] - 1); eq += g; resting += g
        for k in [k for k in pos if pos[k]['x']]:
            out(k, O[i, k] if O[i, k] == O[i, k] else last[i - 1, k], i, 'rule')
        for k in list(pos):
            if stop and L[i, k] <= pos[k]['e'] * (1 - stop): out(k, min(O[i, k], pos[k]['e'] * (1 - stop)), i, 'stop')
        for k, p in pos.items():
            p['x'] = p['x'] or i > p['i'] and (C[i, k] > S5[i, k] or i - p['i'] >= days)
        up = (C[i] > S200[i]) & ~np.isnan(C[i])
        stocks = sorted(np.where(up[:ni] & (R[i, :ni] < 5) & can[ix[i].year])[0], key=lambda k: -A[i, k]) if scared[i] and stock else []
        funds = [k for k in range(ni, last_index) if up[k] and R[i, k] < 10] if fund else []
        funds += sorted([k for k in range(last_index, len(nm)) if up[k] and R[i, k] < 10], key=lambda k: -A[i, k]) if sector else []
        used = sum(p['n'] * last[i, k] / p['e'] for k, p in pos.items()); money = eq + sum(p['n'] * (last[i, k] / p['e'] - 1) for k, p in pos.items())
        for k in stocks + funds:
            if k not in pos and used + w[k] * money <= money * 1.0001:
                pos[k] = {'e': C[i, k], 'n': w[k] * money, 'i': i, 'x': False}; used += w[k] * money
        if rest is not None:
            goal = max(0.0, money - used) if not scared[i] and up[spy] else 0.0
            eq -= max(0.0, resting - goal) * rest; resting = goal
        curve.append(eq + sum(p['n'] * (last[i, k] / p['e'] - 1) for k, p in pos.items()))
    return pd.Series(curve, ix[i0:i1]), pd.DataFrame(trades, columns='bought sold s g usd why'.split())


def report(e, T, label):
    r, g = e.pct_change().fillna(0), T.g
    f = lambda x: f'{len(x)} trades, {100 * (x > 0).mean():.1f}% wins, profit factor {x[x > 0].sum() / -x[x <= 0].sum():.2f}, {100 * x.mean():+.2f}% each'
    print(f'{label}: {100 * (e.iloc[-1] ** (252 / len(e)) - 1):+.1f}% a year, worst drop {100 * (1 - e / e.cummax()).max():.1f}%, sharpe {r.mean() / r.std() * 252 ** .5:.2f}\n   all {f(g)} | index funds {f(g[T.s.isin(IDX)])} | sector funds {f(g[T.s.isin(SEC)])} | worst {100 * g.min():.0f}%')
    print('   by year', {int(y): f'{100 * ((1 + x).prod() - 1):+.1f}%' for y, x in r.groupby(e.index.year)})


if __name__ == '__main__':
    W = world(sys.argv[1])
    report(*account(*W), 'THE LIVE RULE'); report(*account(*W, costs=(.0012, .002, .004), rest=.0008), 'double costs')
    report(*account(*W, rest=None), 'waiting money stays cash'); report(*account(*W, rest=None, sector=0), 'the version before this one')
    for s in (.08, .12, .20): report(*account(*W, stop=s), f'with a stop {100 * s:.0f}% under the buy')
    c = W[0]['c'].SPY['2021':]; print(f'SPY held all the time: {100 * ((c.iloc[-1] / c.iloc[0]) ** (252 / len(c)) - 1):+.1f}% a year, worst drop {100 * (1 - c / c.cummax()).max():.1f}%')
