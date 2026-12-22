"""Dip bot: its own code replayed against the research backtest, day by day. Usage: python research/test_dip.py <folder with price csv>"""
import csv, os, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/backend', R + '/research']
import trade_ledger as L
t = tempfile.mkdtemp(); L.LEDGER_DIR = t + '/trades'; L.STORAGE_DIR = t
import dip_bot as B
B.STATE_FILE = t + '/s.json'; B.SLOTS = 99; B.S['enabled'] = True
rec = []; B.trade_ledger = type('X', (), {'record': staticmethod(rec.append), 'STORAGE_DIR': t})
D = {a: [(r['t'][:10], float(r['o']), float(r['c'])) for r in csv.DictReader(open(f'{sys.argv[1]}/{a}.csv'))] for a in ('TSLA', 'GME', 'MARA', 'PLTR', 'JPM', 'KO')}
ts = lambda d: B.datetime.strptime(d + ' 09:40', '%Y-%m-%d %H:%M').replace(tzinfo=B.NY).timestamp()
ix = {a: {d: i for i, (d, _, _) in enumerate(v)} for a, v in D.items()}
for d in sorted({x[0] for v in D.values() for x in v if '2021-01-05' <= x[0]}):
    mk = {}
    for a, v in D.items():
        i = ix[a].get(d)
        if i and i > 20: w = v[max(0, i - 500):i]; mk[a] = {'days': [x[0] for x in w], 'closes': [x[2] for x in w], 'price': v[i][1], 'splits': []}
    B.step(mk, ts(d))
import lib, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(sys.argv[1]))); want = set()
for a in D:
    lib.RT[a] = B.cost(a); d = lib.load(a, None); r = lib.trades(a, d, (d.c > d.s200) & (d.r2 < 5) & (d.index >= '2021-01-04'), d.c > d.s5, 99, 1, False, 10)
    want |= {(a, str(x.t0)[:10], str(x.t1)[:10], round(x.ret * 100, 2)) for x in r.itertuples() if x.why != 'end'}
day = lambda x: time.strftime('%Y-%m-%d', time.gmtime(x)); got = {(r['asset'], day(r['entry_time']), day(r['exit_time']), round(r['pnl_pct_net'], 2)) for r in rec}
hit = {x[:3] for x in got} & {x[:3] for x in want}; near = sum(any(g[:3] == w[:3] and abs(g[3] - w[3]) < .02 for w in want) for g in got)
print('PASS' if len(hit) == len(want) == len(got) == near else 'FAIL', f'bot {len(got)} trades, backtest {len(want)}, same {len(hit)}, same result {near}', sorted(got - want)[:4], sorted(want - got)[:4])
B.S.update(positions={'GME': {'id': 'x', 't': 1, 'day': '2026-01-02', 'entry': 100., 'now': 100., 'size': 1000., 'split_seen': 10}}, enabled=False)
B.step({'GME': {'days': ['2026-01-02'], 'closes': [30. - i / 9 for i in range(30)], 'price': 25., 'splits': [(20, 4.)]}}, ts('2026-01-05'))
print('PASS' if abs(B.S['positions']['GME']['entry'] - 25) < 1e-9 and len(B.S['positions']) == 1 else 'FAIL', 'split handled, OFF buys nothing')
B.save(); B.S['equity'] = 1; B.load(); print('PASS' if B.S['equity'] > 1 else 'FAIL', 'survives restart')
