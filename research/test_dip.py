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
B.MEMBERS = set(P['c'].columns) - set(V.WILD) - set(V.FUND)
at = lambda d, hm: B.datetime.strptime(f'{d} {hm}', '%Y-%m-%d %H:%M').replace(tzinfo=B.NY).timestamp()
Z = {}
for s in P['c'].columns:                                     # each stock's own finished days
    d = pd.DataFrame({k: P[k][s] for k in 'ohlc'}).dropna(subset=['c']); Z[s] = {'day': [str(x)[:10] for x in d.index], **{k: d[k].tolist() for k in 'ohlc'}, 'at': {str(x)[:10]: i for i, x in enumerate(d.index)}}
ok('the same funds in both', B.FUNDS == V.FUND and B.INDEX == V.IDX)
vday, vc, start = [str(x)[:10] for x in v.index], v.tolist(), time.time(); vat = {d: i for i, d in enumerate(vday)}
def view(s, d, price):
    z = Z[s]; i = z['at'].get(d)
    if i is None: return None
    a = max(0, i - 299); return {'days': z['day'][a:i], 'c': z['c'][a:i], 'h': z['h'][a:i], 'l': z['l'][a:i], 'price': z[price][i] if z[price][i] == z[price][i] else z['c'][i - 1], 'high': z['h'][i], 'low': z['l'][i], 'events': []}
curve, most, parked = [], 0, 0
for d in [str(x)[:10] for x in ix if x >= pd.Timestamp('2021-01-01')]:
    B.update({s: m for s in list(B.S['positions']) if (m := view(s, d, 'o'))}, at(d, '09:31'))
    mk = {s: m for s in Z if (s in V.FUND or V.member(s, int(d[:4])) or s in B.S['positions']) and (m := view(s, d, 'c'))}
    i = vat.get(d); vix = {'c': vc[max(0, i - 299):i], 'price': vc[i]} if i is not None else None
    for s, p in B.S['positions'].items():
        if s in mk: p['now'] = mk[s]['price']
    if B.S['park']: B.S['park']['now'] = mk['SPY']['price']
    m = B.mood(vix, mk['SPY']); order, calm = B.pick(mk, m['scared']); B.buy(order, mk, at(d, '15:51')); B.rest(mk, m['rest'], at(d, '15:51'))
    curve.append(B.S['equity'] + sum(B.value(p) for p in B.S['positions'].values()) + B.value(B.S['park'])); own = sum(p['size'] + B.value(p) for p in B.S['positions'].values()) + (B.S['park']['size'] + B.value(B.S['park']) if B.S['park'] else 0)
    most = max(most, own / curve[-1]); parked += bool(B.S['park'])
rests = [r for r in rec if r['box'] == 'dip_rest']; rec[:] = [r for r in rec if r['box'] == 'dip']
day = lambda x: B.datetime.fromtimestamp(x, B.NY).strftime('%Y-%m-%d')
got = {(r['asset'], day(r['entry_time']), day(r['exit_time'])): r['pnl_pct_net'] for r in rec}; want = {(r.s, str(r.bought)[:10], str(r.sold)[:10]): 100 * r.g for r in T.itertuples()}
same = [k for k in got if k in want and abs(got[k] - want[k]) < .01]
ok('same trades, same results', len(same) > .995 * max(len(got), len(want)), f'bot {len(got)}, research {len(want)}, equal {len(same)}, {time.time() - start:.0f} s | only bot {sorted(set(got) - set(want))[:3]} | only research {sorted(set(want) - set(got))[:3]}')
ok('same money', abs(curve[-1] / 1e5 / e.iloc[-1] - 1) < .005, f'bot ${curve[-1]:,.0f}, research ${1e5 * e.iloc[-1]:,.0f}')
worst = max(abs(x / 1e5 / y - 1) for x, y in zip(curve, e)); ok('same money on every single day', worst < .01, f'biggest difference {100 * worst:.2f}%')
ok('never more than 100% invested', most < 1.001 and not B.S['killed'], f'at most {100 * most:.2f}%, waiting money in SPY on {100 * parked / len(curve):.0f}% of the days')
left = sum(B.value(p) for p in B.S['positions'].values()); booked = 1e5 + sum(r['pnl_usd'] for r in rec + rests); ok('the ledger explains the whole balance', abs(booked - B.S['equity']) < 5, f'ledger ${booked:,.0f}, bot ${B.S["equity"]:,.0f}, SPY part ${sum(r["pnl_usd"] for r in rests):+,.0f}')

# ── the small print ──
bars = lambda c, p, **k: {'days': [f'2026-01-{i + 1:02d}' for i in range(len(c))][-31:], 'c': c, 'h': [x * 1.01 for x in c], 'l': [x * .99 for x in c], 'price': p, 'high': p, 'low': p, 'events': [], **k}
def fresh(**k): B.S.update(equity=100000., positions={}, park=None, peak=0., killed=False, scan_day='', **k)
now = at('2026-02-03', '15:51'); own = lambda **k: {'id': 'x', 't': at('2026-01-20', '15:51'), 'day': '2026-01-30', 'entry': 100., 'now': 100., 'size': 10000., 'seen': 0, 'rsi2': 1, **k}
fresh(); B.S['positions'] = {'KO': own()}; B.update({'KO': bars([50. - i / 9 for i in range(31)], 25., events=[(5, 'split', 4.), (6, 'dividend', 1.)])}, now); p = B.S['positions'].get('KO')
ok('split and dividend change the buy price, still falling: kept', p and abs(p['entry'] - 24) < 1e-9 and B.value(p) > 400, p and p['entry'])
fresh(); B.S['positions'] = {'KO': own()}; n = B.update({'KO': bars([50.] * 30 + [55.], 54.)}, now); ok('closed above its 5-day average: sold', not B.S['positions'] and 'SELL' in n[0], n)
fresh(); B.S['positions'] = {'KO': own(day='2026-01-31')}; B.update({'KO': bars([50.] * 30 + [55.], 54.)}, now); ok('not sold before one full day', len(B.S['positions']) == 1)
fresh(); B.S['positions'] = {'KO': own()}; B.update({'KO': bars([50.] * 30 + [55.], None)}, now); ok('no fresh price: nothing happens', len(B.S['positions']) == 1)
B.update({}, now + 40 * 86400); ok('company gone for a month: closed at its last price', not B.S['positions'] and rec[-1]['exit_reason'] == 'no_price')
fresh(); B.buy([(a, 1.) for a in V.SP500[:20]], {a: {'price': 10.} for a in V.SP500[:20]}, now); ok('ten stocks at 10% and stop', len(B.S['positions']) == 10)
B.S['equity'] -= 30000; B.S['positions'].popitem(); n = B.buy([('KO', 1.)], {'KO': {'price': 10.}}, now); ok('down 25%: buys nothing more', B.S['killed'] and len(B.S['positions']) == 9, n)
fresh(); spy = lambda x, **k: {'SPY': bars([90.] * 250, x, **k)}; B.S['positions'] = {'KO': own()}; B.rest(spy(100.), True, now); k = B.S['park']; ok('calm: the waiting money owns SPY', k and abs(k['size'] - 90000) < 1 and k['entry'] == 100, k)
B.update(spy(110., events=[(now + 9, 'dividend', 1.)]), now + 60); ok('its dividend counts', abs(B.value(k) - 90000 * (110 / 99 - 1)) < .01, B.value(k)); m = B.S['equity'] + B.value(k)
B.S['positions']['PEP'] = own(size=20000.); rec.clear(); B.rest(spy(110.), None, now + 60); k = B.S['park']; ok('a dip needs money, fear index missing: only that much SPY is sold', abs(k['size'] + B.value(k) - (m - 30000)) < 20 and len(rec) == 1 and rec[0]['box'] == 'dip_rest', rec[0]['pnl_usd'])
ok('selling SPY changes nothing but the fee', 0 < m - B.S['equity'] - B.value(k) < 20, round(m - B.S['equity'] - B.value(k), 2)); before = B.S['park']['size']; B.rest(spy(None), False, now + 90); ok('SPY price missing: nothing moves', B.S['park']['size'] == before)
B.rest(spy(110.), False, now + 120); ok('scared or STOP: all SPY sold, dips stay', B.S['park'] is None and len(B.S['positions']) == 2 and abs(B.S['equity'] - m) < 60, B.S['equity'] - m)
B.S['killed'] = True; B.rest(spy(110.), True, now); ok('down 25%: no SPY either', B.S['park'] is None)
up, flat = {'c': [90.] * 199, 'price': 100.}, {'c': [90.] * 199, 'price': 80.}; vx = lambda x: {'c': [20.] * 251, 'price': x}
ok('moods', [B.mood(a, b)[k] for a, b, k in ((vx(19.), up, 'rest'), (vx(21.), up, 'rest'), (vx(19.), flat, 'rest'), (None, up, 'rest'), (vx(21.), up, 'scared'), (vx(19.), up, 'scared'))] == [True, False, False, None, True, False])
dip = lambda wild: {**bars([10 + i / 9 for i in range(250)] + [37., 36., 35.], 34.), 'h': [(10 + i / 9) * (1 + wild) for i in range(253)]}
ok('order: stocks, index funds, sector funds, wildest first', [a for a, _ in B.pick({'XLU': dip(.01), 'QQQ': dip(.01), 'SMH': dip(.05), 'SPY': dip(.01), 'KO': dip(.01), 'TSLA': dip(.05)}, True)[0]] == ['TSLA', 'KO', 'SPY', 'QQQ', 'SMH', 'XLU'])
fresh(); B.buy([('SPY', 1.), ('XLU', 1.), ('KO', 1.), ('GME', 1.)], {a: {'price': 10.} for a in ('SPY', 'XLU', 'KO', 'GME')}, now); ok('sizes 20 / 10 / 10 / 5%', [p['size'] for p in B.S['positions'].values()] == [20000, 10000, 10000, 5000])
json.dump({'enabled': True, 'equity': 5., 'positions': {}, 'old_key': 1}, open(B.STATE_FILE, 'w')); fresh(); B.load(); ok('a save file from before SPY still loads', B.S['equity'] == 5 and B.S['park'] is None and not B.S['last_error'])
fresh(); B.buy([(a, 1.) for a in V.SP500[:9]], {a: {'price': 10.} for a in V.SP500[:9]}, now); B.rest(spy(100.), True, now); B.S['killed'] = True
B.save(); eq = B.S['equity']; B.S.update(equity=1, positions={}, park=None); B.load(); ok('the waiting money survives a restart', abs(B.S['park']['size'] - 10000) < 1); ok('survives a restart', B.S['equity'] == eq and len(B.S['positions']) == 9 and B.S['killed']); B.start(); ok('START lifts the block', not B.S['killed'])
ok('calm market: stock dips left alone', B.pick({'KO': bars([10 + i / 9 for i in range(250)] + [37., 36., 35.], 34.)}, False) == ([], [('KO', B.rsi2([10 + i / 9 for i in range(250)] + [37., 36., 35., 34.]))]))

# ── bank interest on the cash nobody uses ──
fresh(enabled=True); B.S.update(bank=0.0, bank_t=0); t0 = at('2026-12-21', '15:50'); IRX = {'price': 4.15, 'c': [4.15]}
ok('interest: the first check only starts the clock', B.bank(IRX, t0) == 0 and B.S['equity'] == 1e5)
B.S['positions']['KO'] = {'size': 30000., 'entry': 10., 'now': 10., 't': t0, 'day': '2026-12-21'}; B.S['park'] = {'size': 20000., 'entry': 1., 'now': 1.}
x = B.bank(IRX, t0 + 86400); ok('interest: one day on the idle half only, rate minus half a percent', abs(x - 50000 * .0365 / 365) < 1e-9 and abs(B.S['equity'] - 1e5 - x) < 1e-9 and abs(B.S['bank'] - x) < 1e-9, x)
B.S['bank_t'] = int(t0); e = B.S['equity']; ok('interest: a weekend pays three days, a long break one, a broken rate nothing', abs(B.bank(IRX, t0 + 3 * 86400) / x - 3) < .01 and B.bank({'price': None, 'c': [4.15]}, t0 + 90 * 86400) / x < 1.01 and B.bank({'price': 400., 'c': []}, t0 + 91 * 86400) == 0 and B.bank(None, t0 + 92 * 86400) == 0)
B.S.update(positions={}, park=None, bank=0.0, bank_t=0)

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
# ── the same loop in a calm market: SPY is bought at the check, STOP at noon the next day sells it, START buys it back ──
fresh(enabled=True); clock[0], days2 = at('2026-12-21', '08:00'), [d.strftime('%Y-%m-%d') for d in pd.bdate_range(end='2026-12-24', periods=260)]; pressed, rec[:] = [], []
async def calm_market(assets, today=''):
    done = [d for d in days2 if d < today]; m = {'days': done, 'c': [100. + i for i in range(len(done))], 'h': [101. + i for i in range(len(done))], 'l': [99. + i for i in range(len(done))], 'price': 100. + len(done), 'high': None, 'low': None, 'events': []}
    return {a: {**m, 'c': [20.] * len(done), 'price': 15.} if a == B.FEAR else m for a in assets}
async def press(job, w):
    job.close(); clock[0] += w; d = stamp()
    if d >= '12-22 12:00' and not pressed: pressed.append((d, dict(B.S['park']))); B.stop(); pressed.append(d)
    if d >= '12-23 10:00' and len(pressed) == 2: pressed.append((d, B.S['park'], B.S['equity'])); B.start()
    if d >= '12-23 16:30': raise asyncio.CancelledError
    raise asyncio.TimeoutError
B.market, asyncio.wait_for, asyncio.sleep, B.time, B.load = calm_market, press, fake_sleep, types.SimpleNamespace(time=lambda: clock[0]), lambda: None
try: asyncio.run(B.loop())
except asyncio.CancelledError: pass
st = B.status(); B.market, asyncio.wait_for, asyncio.sleep, B.time, B.load = real
ok('calm: everything waits in SPY after the first check', abs(pressed[0][1]['size'] - 1e5) < 1 and pressed[0][1]['day'] == '2026-12-21', pressed[0])
ok('STOP sells SPY within minutes, no trade is invented', pressed[2][1] is None and pressed[2][2] > 1e5 and [r['box'] for r in rec] == ['dip_rest'] and B.datetime.fromtimestamp(rec[0]['exit_time'], B.NY).strftime('%m-%d %H') == '12-22 12', rec)
ok('START: back in SPY at the next check', st['resting'] and st['resting']['since'] == '2026-12-23' and abs(st['cash_out_now'] - st['equity']) < 50, st['resting'])
sys.exit(bad)
