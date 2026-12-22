"""Runs the Dip bot's own step() over history with its real limits. Usage: dip_account.py <csv folder> <from> <to>"""
import csv, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/backend')
import dip_bot as B
rec = []; B.trade_ledger = type('X', (), {'record': staticmethod(rec.append)}); B.S['enabled'] = True
D = {a: [(r['t'][:10], float(r['o']), float(r['c'])) for r in csv.DictReader(open(f'{sys.argv[1]}/{a}.csv'))] for a in B.STOCKS if os.path.exists(f'{sys.argv[1]}/{a}.csv')}
ix = {a: {x[0]: i for i, x in enumerate(v)} for a, v in D.items()}; peak = top = 0; dd = 0; yr = {}; busy = []
for d in sorted({x[0] for v in D.values() for x in v if sys.argv[2] <= x[0] < sys.argv[3]}):
    mk = {}
    for a, v in D.items():
        i = ix[a].get(d)
        if i and i > 20: w = v[max(0, i - 230):i]; mk[a] = {'days': [x[0] for x in w], 'closes': [x[2] for x in w], 'price': v[i][1], 'splits': []}
    B.step(mk, B.datetime.strptime(d + ' 09:40', '%Y-%m-%d %H:%M').replace(tzinfo=B.NY).timestamp())
    e = B.S['equity'] + sum(B.value(p) for p in B.S['positions'].values()); peak = max(peak, e); dd = min(dd, e / peak - 1); yr[d[:4]] = e; busy.append(len(B.S['positions']))
p = [r['pnl_usd'] for r in rec]; y = len(busy) / 252; prev = 1e5; out = {}
for k, e in yr.items(): out[k] = round((e / prev - 1) * 100, 1); prev = e
print(sys.argv[2][:4], sys.argv[3][:4], f"{len(p)} trades, win {100*sum(x>0 for x in p)/len(p):.1f}%, PF {sum(x for x in p if x>0)/-sum(x for x in p if x<0):.2f}, {((e/1e5)**(1/y)-1)*100:.1f}%/yr, worst drop {dd*100:.1f}%, open on average {sum(busy)/len(busy):.1f}, worst trade ${min(p):.0f}"); print(out)
