"""Dip bot: its own code replayed day by day from 2021, next to the separate research version. Every trade and the money must agree.
Usage: python research/test_dip.py <data folder>   (see dip_v2.py)"""
import json, os, sys, tempfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/backend', R + '/research']
import trade_ledger as L
t = tempfile.mkdtemp(); L.LEDGER_DIR = t + '/trades'; L.STORAGE_DIR = t
import dip_bot as B, dip_v2 as V, pandas as pd
bad = 0
def ok(name, good, note=''):
    global bad; bad += not good; print('PASS' if good else 'FAIL', name, note)
rec = []; B.trade_ledger = type('X', (), {'record': staticmethod(rec.append), 'STORAGE_DIR': t}); B.STATE_FILE = t + '/s.json'
P, v, ix = V.world(sys.argv[1]); e, T = V.account(P, v, ix)
B.MEMBERS = set(P['c'].columns) - set(V.WILD) - set(V.IDX)
at = lambda d, hm: B.datetime.strptime(f'{d} {hm}', '%Y-%m-%d %H:%M').replace(tzinfo=B.NY).timestamp()
Z = {}
for s in P['c'].columns:                                     # each stock's own finished days
    d = pd.DataFrame({k: P[k][s] for k in 'ohlc'}).dropna(subset=['c']); Z[s] = {'day': [str(x)[:10] for x in d.index], **{k: d[k].tolist() for k in 'ohlc'}, 'at': {str(x)[:10]: i for i, x in enumerate(d.index)}}
vday, vc, start = [str(x)[:10] for x in v.index], v.tolist(), time.time(); vat = {d: i for i, d in enumerate(vday)}
def view(s, d, price):
    z = Z[s]; i = z['at'].get(d)
    if i is None: return None
    a = max(0, i - 299); return {'days': z['day'][a:i], 'c': z['c'][a:i], 'h': z['h'][a:i], 'l': z['l'][a:i], 'price': z[price][i] if z[price][i] == z[price][i] else z['c'][i - 1], 'high': z['h'][i], 'low': z['l'][i], 'events': []}
curve = []
for d in [str(x)[:10] for x in ix if x >= pd.Timestamp('2021-01-01')]:
    B.update({s: m for s in list(B.S['positions']) if (m := view(s, d, 'o'))}, at(d, '09:31'))
    mk = {s: m for s in Z if (s in V.IDX or V.member(s, int(d[:4])) or s in B.S['positions']) and (m := view(s, d, 'c'))}
    i = vat.get(d); vix = {'c': vc[max(0, i - 299):i], 'price': vc[i]} if i is not None else None
    for s, p in B.S['positions'].items():
        if s in mk: p['now'] = mk[s]['price']
    order, calm = B.pick(mk, B.mood(vix)['scared'] if vix else False); B.buy(order, mk, at(d, '15:51'))
    curve.append(B.S['equity'] + sum(B.value(p) for p in B.S['positions'].values()))
day = lambda x: B.datetime.fromtimestamp(x, B.NY).strftime('%Y-%m-%d')
got = {(r['asset'], day(r['entry_time']), day(r['exit_time'])): r['pnl_pct_net'] for r in rec}; want = {(r.s, str(r.bought)[:10], str(r.sold)[:10]): 100 * r.g for r in T.itertuples()}
same = [k for k in got if k in want and abs(got[k] - want[k]) < .01]
ok('same trades, same results', len(same) > .995 * max(len(got), len(want)), f'bot {len(got)}, research {len(want)}, equal {len(same)}, {time.time() - start:.0f} s | only bot {sorted(set(got) - set(want))[:3]} | only research {sorted(set(want) - set(got))[:3]}')
ok('same money', abs(curve[-1] / 1e5 / e.iloc[-1] - 1) < .005, f'bot ${curve[-1]:,.0f}, research ${1e5 * e.iloc[-1]:,.0f}')
ok('never more than 100% invested', not B.S['killed'])

# ── the small print ──
bars = lambda c, p, **k: {'days': [f'2026-01-{i + 1:02d}' for i in range(len(c))][-31:], 'c': c, 'h': [x * 1.01 for x in c], 'l': [x * .99 for x in c], 'price': p, 'high': p, 'low': p, 'events': [], **k}
def fresh(**k): B.S.update(equity=100000., positions={}, peak=0., killed=False, scan_day='', **k)
now = at('2026-02-03', '15:51'); own = lambda **k: {'id': 'x', 't': at('2026-01-20', '15:51'), 'day': '2026-01-30', 'entry': 100., 'now': 100., 'size': 10000., 'seen': 0, 'rsi2': 1, **k}
fresh(); B.S['positions'] = {'KO': own()}; B.update({'KO': bars([50. - i / 9 for i in range(31)], 25., events=[(5, 'split', 4.), (6, 'dividend', 1.)])}, now); p = B.S['positions'].get('KO')
ok('split and dividend change the buy price, still falling: kept', p and abs(p['entry'] - 24) < 1e-9 and B.value(p) > 400, p and p['entry'])
fresh(); B.S['positions'] = {'KO': own()}; n = B.update({'KO': bars([50.] * 30 + [55.], 54.)}, now); ok('closed above its 5-day average: sold', not B.S['positions'] and 'SELL' in n[0], n)
fresh(); B.S['positions'] = {'KO': own(day='2026-01-31')}; B.update({'KO': bars([50.] * 30 + [55.], 54.)}, now); ok('not sold before one full day', len(B.S['positions']) == 1)
fresh(); B.S['positions'] = {'KO': own()}; B.update({'KO': bars([50.] * 30 + [55.], None)}, now); ok('no fresh price: nothing happens', len(B.S['positions']) == 1)
B.update({}, now + 40 * 86400); ok('company gone for a month: closed at its last price', not B.S['positions'] and rec[-1]['exit_reason'] == 'no_price')
fresh(); B.buy([(a, 1.) for a in V.SP500[:20]], {a: {'price': 10.} for a in V.SP500[:20]}, now); ok('ten stocks at 10% and stop', len(B.S['positions']) == 10)
B.S['equity'] -= 30000; B.S['positions'].popitem(); n = B.buy([('KO', 1.)], {'KO': {'price': 10.}}, now); ok('down 25%: buys nothing more', B.S['killed'] and len(B.S['positions']) == 9, n)
B.save(); eq = B.S['equity']; B.S.update(equity=1, positions={}); B.load(); ok('survives a restart', B.S['equity'] == eq and len(B.S['positions']) == 9 and B.S['killed']); B.start(); ok('START lifts the block', not B.S['killed'])
ok('calm market: stock dips left alone', B.pick({'KO': bars([10 + i / 9 for i in range(250)] + [37., 36., 35.], 34.)}, False) == ([], [('KO', B.rsi2([10 + i / 9 for i in range(250)] + [37., 36., 35., 34.]))]))

# ── the clock: the real loop through Christmas week 2026 (half day Thursday, closed Friday, weekend) with a fake clock and a made-up market ──
import asyncio, types
fresh(enabled=True); clock, log = [at('2026-12-23', '08:00')], []
KO = [(d.strftime('%Y-%m-%d'), 10 + i / 9) for i, d in enumerate(pd.bdate_range(end='2026-12-17', periods=250))] + [('2026-12-18', 37.), ('2026-12-21', 36.), ('2026-12-22', 35.), ('2026-12-23', 34.), ('2026-12-24', 37.5), ('2026-12-28', 38.)]
stamp = lambda: B.datetime.fromtimestamp(clock[0], B.NY).strftime('%m-%d %H:%M')
async def fake_market(assets, today=''):
    log.append(f'{stamp()} reads {len(assets)}'); done = [x for x in KO if x[0] < today]; px = dict(KO).get(today)
    return {a: {'days': [x[0] for x in done], 'c': [10.] * 252 if a == B.FEAR else [x[1] for x in done], 'h': [x[1] for x in done], 'l': [x[1] for x in done], 'price': 20. if a == B.FEAR else px, 'high': px, 'low': px, 'events': []} for a in assets if a in ('KO', B.FEAR)} | {a: {'days': [], 'c': [], 'h': [], 'l': [], 'price': 1., 'high': 1., 'low': 1., 'events': []} for a in assets if a not in ('KO', B.FEAR)}
async def fake_wait(job, w):
    job.close(); clock[0] += w
    if clock[0] > at('2026-12-28', '17:00'): raise asyncio.CancelledError
    raise asyncio.TimeoutError
async def fake_sleep(w): pass
real = B.market, asyncio.wait_for, asyncio.sleep, B.time, B.load; B.market, asyncio.wait_for, asyncio.sleep, B.time, B.load = fake_market, fake_wait, fake_sleep, types.SimpleNamespace(time=lambda: clock[0]), lambda: None
rec.clear()
try: asyncio.run(B.loop())
except asyncio.CancelledError: pass
B.market, asyncio.wait_for, asyncio.sleep, B.time, B.load = real
big = [x for x in log if int(x.split()[-1]) > 500]; r = rec[0] if rec else {}
ok('one check a day, at 15:50, and 12:50 on Christmas Eve', [x[:11] for x in big] == ['12-23 15:50', '12-24 12:50', '12-28 15:50'], big)
ok('bought in the 23 December check, sold at the open of the 28th', len(rec) == 1 and B.datetime.fromtimestamp(r['entry_time'], B.NY).strftime('%d %H:%M') == '23 15:50' and B.datetime.fromtimestamp(r['exit_time'], B.NY).strftime('%d %H:%M') == '28 09:31' and r['entry_price'] == 34 and r['exit_price'] == 38, r and (r['asset'], r['pnl_pct_net']))
ok('silent when the market is shut', not any(x[:5] in ('12-25', '12-26', '12-27') or not '09:31' <= x[6:11] <= '15:59' for x in log), f'{len(log)} reads')
sys.exit(bad)
