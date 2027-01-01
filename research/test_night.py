"""Offline test of backend/night_bot.py: made-up market, no network, no AI.   python research/test_night.py"""
import asyncio, json, os, shutil, sys, tempfile
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'backend'))
import trade_ledger
TMP = tempfile.mkdtemp()
trade_ledger.STORAGE_DIR, trade_ledger.LEDGER_DIR = TMP, os.path.join(TMP, 'trades')
import numpy as np
import night_bot as B
from us_calendar import closes_at

OK = BAD = 0
def check(name, cond, more=''):
    global OK, BAD
    OK, BAD = OK + bool(cond), BAD + (not cond)
    print(('ok   ' if cond else 'FAIL ') + name + (f'   [{more}]' if not cond else ''))

# ── 1. the trees give the same answer as LightGBM, unknown facts included ──
G = np.load(os.path.join(HERE, 'night_golden.npz'))
for part in ('night', 'day'):
    d = np.abs(B.predict(part, G[part + '_x']) - G[part + '_y']).max()
    check(f'{part} model: {len(G[part + "_y"])} rows, same as LightGBM', d < 1e-12, d)
check('ranks share a place and leave unknowns out', np.allclose(B.ranks(np.array([3., 1., np.nan, 3., 2.])), [.7, .2, np.nan, .7, .4], equal_nan=True), B.ranks(np.array([3., 1., np.nan, 3., 2.])))

# ── 2. a made-up market: 420 names, 60 of them funds ──
rng = np.random.default_rng(5)
CAL, d = [], datetime(2025, 9, 1)
while len(CAL) < 360:
    if closes_at(d.strftime('%Y-%m-%d')) or d.year < 2026 and d.weekday() < 5:
        CAL.append(d.strftime('%Y-%m-%d'))
    d += timedelta(days=1)
N = [f'F{i}' for i in range(60)] + [f'S{i}' for i in range(360)]
K = len(CAL)
gap, body = rng.normal(0, .012, (K, len(N))), rng.normal(0, .02, (K, len(N)))
O, C = np.zeros((K, len(N))), np.zeros((K, len(N)))
last = rng.uniform(10, 200, len(N))
for i in range(K):
    O[i] = last * (1 + gap[i]); C[i] = O[i] * (1 + body[i]); last = C[i]
AT = {'10:00': .2, '15:30': .8, '15:50': .95}                              # how far of the day's move is done by then
VOL = rng.uniform(2e6, 5e6, (K, len(N)))
EV = {}
CLOCK = {'t': 0.0}
class FakeTime:
    time = staticmethod(lambda: CLOCK['t'])
B.time = FakeTime
GONE, MISSING, CALLS = set(), set(), []

def ny(day, hm, s=0):
    return datetime.fromisoformat(day).replace(hour=int(hm[:2]), minute=int(hm[3:]), second=s, tzinfo=B.NY).timestamp()
def price(a, t):
    """The made-up price at a moment: a straight line from the open to the close."""
    x = datetime.fromtimestamp(t, B.NY); i, j = CAL.index(x.strftime('%Y-%m-%d')), N.index(a); m = x.hour * 60 + x.minute + x.second / 60
    k = min(1, max(0, (m - 570) / ((closes_at(CAL[i]) or 960) - 570))); return O[i, j] * (1 + body[i, j] * k)
async def charts(names, days=400):
    CALLS.append(('charts', len(names))); t = CLOCK['t']; x = datetime.fromtimestamp(t, B.NY); today, m = x.strftime('%Y-%m-%d'), x.hour * 60 + x.minute; out = {}
    for a in names:
        if a not in N or a in GONE: continue
        j = N.index(a); i = max(k for k, d in enumerate(CAL) if d < today or d == today and m >= 570); w = slice(max(0, i - 261), i + 1); o, c, v = O[w, j].copy(), C[w, j].copy(), VOL[w, j].copy()
        if CAL[i] == today: c[-1] = price(a, t); v[-1] *= .8
        out[a] = {'days': CAL[w], 'o': o, 'h': np.maximum(o, c) * 1.002, 'l': np.minimum(o, c) * .998, 'c': c, 'v': v, 'fund': a[0] == 'F', 'price': float(c[-1]), 'events': EV.get(a, [])}
    return out
TRADES = {}                                                                # name: the second of its next trade (all others trade every second)
async def quotes(names, today, since=0):
    CALLS.append(('quotes', len(names))); t = CLOCK['t']; return {a: float(price(a, t)) for a in names if a in N and a not in GONE and a not in MISSING and (not since or TRADES.get(a, 0) <= t)}
async def nap(s): CLOCK['t'] += s
B._nap = nap
async def newcomers(today): B.S['extra_day'] = today
B.charts, B.quotes, B.newcomers = charts, quotes, newcomers
B.NAMES, B.SP500, B.VOLATILE = N, [], []

def at(day, hm, s=0):
    CLOCK['t'] = ny(day, hm, s); return asyncio.run(B.step(CLOCK['t']))
def fresh():
    B.S.update(enabled=False, equity=100000.0, night={}, day={}, own={'night': [], 'day': []}, run={}, peak=0.0, killed=False, night_done='', day_done='', mark=None, last={}, extra=[], extra_day='', last_error='')
    B.BOOK.clear(); CALLS.clear(); GONE.clear(); MISSING.clear(); EV.clear(); shutil.rmtree(trade_ledger.LEDGER_DIR, ignore_errors=True); trade_ledger._seen.clear()
def ledger(box): return [r for r in trade_ledger.read_all() if r['box'] == box]

D0 = CAL.index('2026-10-05'); d0, d1, d2 = CAL[D0:D0 + 3]
fresh(); at(d0, '15:50', 5); check('switched off: buys nothing, reads nothing', not B.S['night'] and not CALLS)
B.start(); check('START', B.S['enabled'])
w = at(d0, '09:40'); check('09:40 waits, at most until the first reading', 0 < w <= 300 and not CALLS, w)
w = at(d0, '09:57', 12); check('09:57 reads all names once and wakes up at 10:00', CALLS == [('charts', 420)] and 160 < w < 175, (CALLS, w))
at(d0, '10:00', 4); P = {a: dict(p) for a, p in B.S['day'].items()}
check('10:00 five up and five down, funds only', len(P) == 10 and all(a[0] == 'F' for a in P) and sum(p['side'] for p in P.values()) == 0, list(P))
use = B.S['run']['day']['use']; check('the same amount of each, never over 100%', len({p['size'] for p in P.values()}) == 1 and abs(P[next(iter(P))]['size'] - 1e5 * use / 10) < .01 and 0 < use <= 1, use)
check('bought at the price of that moment', all(abs(p['entry'] / price(a, ny(d0, '10:00', 4)) - 1) < 1e-9 for a, p in P.items()))
line, F = B.line_up(asyncio.run(charts(N)), asyncio.run(quotes(N, d0)), 1, True); check('the ten really are the ends of the line of funds', set(P) == set([a for a, _ in line if a[0] == 'F'][:5] + [a for a, _ in line if a[0] == 'F' and F[a]['dn'] > B.NO_SHORT][-5:]))
a, b = list(P)[:2]; fresh(); B.start(); at(d0, '09:57', 12); TRADES.update({a: ny(d0, '10:00', 21), b: 9e9}); at(d0, '10:00', 4); Q = B.S['day']; TRADES.clear()
check('a name that trades again only 17 seconds later is bought at that price, one that does not trade for a minute is left out', set(Q) == set(P) - {b} and all(abs(p['entry'] / price(x, p['t']) - 1) < 1e-4 for x, p in Q.items()) and 17 <= Q[a]['t'] - ny(d0, '10:00', 4) <= 25, (len(Q), Q.get(a), b))
fresh(); B.start(); at(d0, '09:57', 12); at(d0, '10:00', 4)
at(d0, '10:06'); at(d0, '12:00'); check('nothing is bought twice', len(B.S['day']) == 10 and not B.S['night'] and B.status()['open'][0]['part'] == 'day')
CALLS.clear(); w = at(d0, '15:29', 35); check('15:29 second big reading, wakes up at 15:50', ('charts', 420) in CALLS and w <= 300, (CALLS, w))
at(d0, '15:50', 4); L = ledger('day'); exp = {a: p['side'] * (price(a, ny(d0, '15:50', 4)) / p['entry'] - 1) - .0004 - .01 / p['entry'] for a, p in P.items()}
check('15:50 the ten are closed at the price of now, costs taken off', len(L) == 10 and all(abs(r['pnl_pct_net'] / 100 - exp[r['asset']]) < 1e-6 for r in L), L[:1])
check('the money moved by exactly that', abs(B.S['equity'] - 1e5 - sum(P[a]['size'] * x for a, x in exp.items())) < .01 and abs(B.S['own']['day'][-1] - np.mean(list(exp.values()))) < 1e-9)
Q = {a: dict(p) for a, p in B.S['night'].items()}; use = B.S['run']['night']['use']
check('and 40 are bought for the night', len(Q) == 40 and all(p['side'] == 1 for p in Q.values()) and abs(sum(p['size'] for p in Q.values()) - B.S['equity'] * use) < 1, (len(Q), use))
check('the page adds up', abs(B.status()['cash_out_now'] - (B.S['equity'] - sum(p['size'] for p in Q.values()) * .0007)) < .02 and len(B.status()['open']) == 40)
at(d0, '15:56'); at(d0, '16:10'); at(d0, '19:00'); check('nothing more that day', len(B.S['night']) == 40 and len(ledger('night')) == 0)
saved = json.load(open(B.STATE_FILE)); B.S.update(night={}, equity=1.0); B.load(); check('a restart keeps everything', B.S['night'] == saved['night'] and len(B.S['night']) == 40 and B.S['equity'] == saved['equity'])

# ── the next morning: one name had a 2:1 split, one a dividend, one does not open ──
a2, a3, a4 = list(Q)[:3]; j = N.index(a2); O0 = O.copy(); C0 = C.copy(); O[:, j] /= 2; C[:, j] /= 2; EV[a2] = [(ny(d1, '09:30'), 'split', 2.0)]; EV[a3] = [(ny(d1, '09:30'), 'dividend', 1.0)]; GONE.add(a4); e0 = B.S['equity']
w = at(d1, '09:31', 2); check('09:31 the opening prices are not final yet: it waits', len(B.S['night']) == 40 and 0 < w <= 300, w)
at(d1, '09:45', 2); L = {r['asset']: r for r in ledger('night')}; i = CAL.index(d1)
check('09:45 all are sold at the official open, except the one that does not trade', len(L) == 39 and set(B.S['night']) == {a4}, len(L))
check('at exactly that price, 0.07% costs', all(abs(L[a]['pnl_pct_net'] / 100 - (O0[i, N.index(a)] / Q[a]['entry'] - 1 - .0007)) < 1e-6 for a in L if a not in (a2, a3)))
check('a split is not a loss', abs(L[a2]['pnl_pct_net'] / 100 - (O0[i, j] / Q[a2]['entry'] - 1 - .0007)) < 1e-6, L[a2])
check('a dividend is paid', abs(L[a3]['pnl_pct_net'] / 100 - (O0[i, N.index(a3)] / (Q[a3]['entry'] - 1) - 1 - .0007)) < 1e-6, L[a3])
w = at(d1, '09:47'); check('the late one is asked for again every minute', w <= 60, w)
GONE.discard(a4); at(d1, '09:50'); check('and sold when it opens', not B.S['night'] and len(ledger('night')) == 40 and len(B.S['own']['night']) == 1)
O[:], C[:] = O0, C0; EV.clear()

# ── STOP ──
at(d1, '09:58'); at(d1, '10:00', 5); check('second morning: ten again', len(B.S['day']) == 10)
B.stop(); at(d1, '15:50', 4); check('after STOP the day bets are still closed at 15:50, nothing new', not B.S['day'] and not B.S['night'] and len(ledger('day')) == 20)
B.start(); at(d2, '15:50', 4); check('started late: buys the night without the 15:30 reading', len(B.S['night']) == 40 and not B.S['day']); B.stop(); at(CAL[D0 + 3], '09:46'); check('STOP over night: still sold at the open', not B.S['night'])

# ── trouble ──
fresh(); B.S['enabled'] = True; at(d0, '09:58'); at(d0, '10:00', 5); P = {a: dict(p) for a, p in B.S['day'].items()}; MISSING.update(P); at(d0, '15:51'); check('no prices at 15:50: day bets wait, the night does not start yet', len(B.S['day']) == 10 and not B.S['night'])
at(d0, '15:53'); check('two minutes later the night goes ahead without them', len(B.S['night']) == 40 and len(B.S['day']) == 10); n = len(ledger('day')); at(d0, '16:21'); L = ledger('day')[n:]
check('left over day bets get the official close of their day', len(L) == 10 and all(abs(r['exit_price'] / C[D0, N.index(r['asset'])] - 1) < 1e-9 for r in L), len(L))
fresh(); B.S['enabled'] = True; at(d0, '09:58'); at(d0, '10:00', 5); at(d1, '09:35'); check('a day bet forgotten over night: closed at the close of its own day', not B.S['day'] and all(abs(r['exit_price'] / C[D0, N.index(r['asset'])] - 1) < 1e-9 for r in ledger('day')[-10:]))
fresh(); B.S['enabled'] = True; at(d0, '15:51'); a = list(B.S['night'])[0]; GONE.add(a); [at(CAL[D0 + k], '09:46') for k in (1, 2, 3)]; check('a vanished stock is kept', list(B.S['night']) == [a]); e = B.S['night'][a]['entry']; B.open_all('night', {'names': 1, 'up': [a], 'down': [], 'swing': .1}, {a: 5.0}, CAL[D0 + 3], CLOCK['t']); check('and not bought a second time while it is still there', B.S['night'][a]['entry'] == e); at(CAL[D0 + 5], '09:46'); check('and closed at its last price after six days', not B.S['night'] and ledger('night')[-1]['exit_reason'] == 'no_price')
fresh(); B.S['enabled'] = True; GONE.update(N[100:]); 
for s in (0, 20, 40, 55):
    try: at(d0, '15:52', s)
    except RuntimeError as e: err = str(e)
check('most names missing: no trade, three readings at most', not B.S['night'] and sum(c[0] == 'charts' for c in CALLS) == 3 and 'three times' in err, (CALLS, err))
fresh(); B.S.update(enabled=True, peak=140000.0); at(d0, '15:51'); check('down 25% from the best: stops buying', not B.S['night'] and B.S['killed'] and B.status()['killed']); B.start(); at(d0, '15:52'); check('START allows it again', len(B.S['night']) == 40)
fresh(); B.S['enabled'] = True; at(d0, '09:58'); at(d0, '10:00', 5)
for p in B.S['day'].values(): p['size'] = 60000.0; p['entry'] *= 1 + .02 * p['side']
at(d0, '11:00'); check('3% lost in a day: the day bets are closed at once', not B.S['day'] and ledger('day')[-1]['exit_reason'] == 'bad_day', B.worth()); at(d0, '15:51'); check('and nothing new that day', not B.S['night'] and 'tomorrow' in B.S['last']['why'][1]); at(d1, '15:51'); check('the next day it goes on', len(B.S['night']) == 40)
fresh(); B.S.update(enabled=True, own={'night': [.05, -.05] * 10, 'day': []}); at(d0, '15:51'); check('wild results lately: small bets', abs(B.S['run']['night']['use'] - .10 / (np.std([.05, -.05] * 10, ddof=1) * 252 ** .5)) < 1e-9, B.S['run'])
h = '2026-11-27'; fresh(); B.S['enabled'] = True; at(h, '09:58'); at(h, '10:00', 5); at(h, '12:29', 35); check('half day: nothing at 12:29 yet', len(B.S['day']) == 10 and not B.S['night']); at(h, '12:50', 4); check('half day: all of it at 12:50', not B.S['day'] and len(B.S['night']) == 40); at('2026-11-30', '09:46'); check('sold on Monday', not B.S['night'])
fresh(); B.S['enabled'] = True; at('2026-11-26', '15:51') if '2026-11-26' in CAL else None; CLOCK['t'] = ny('2026-11-28', '15:51'); asyncio.run(B.step(CLOCK['t'])); check('closed market: nothing', not B.S['night'] and not CALLS)
CLOCK['t'] = ny('2026-12-23', '15:55'); B.S['night_done'] = '2026-12-23'; B.S['day_done'] = '2026-12-23'; check('knows the next moment, half day before Christmas', B.next_moment(CLOCK['t']) == (int(ny('2026-12-24', '10:00')), 'day'), B.next_moment(CLOCK['t']))
B.S['day_done'] = '2026-12-24'; check('and the night of that day at 12:50', B.next_moment(ny('2026-12-24', '10:30')) == (int(ny('2026-12-24', '12:50')), 'night'))

# ── Yahoo's bar of today still shows yesterday's open (24 December 2026, 9:31: 13 of 40 names) ──
fresh(); B.S['enabled'] = True; at(d0, '15:50', 4); Q = {a: dict(p) for a, p in B.S['night'].items()}; late, right = list(Q)[:13], charts
async def stale(names, days=400):
    out = await right(names, days)
    for a in set(late) & set(out):
        o = out[a]['o'].copy(); o[-1] = o[-2]; out[a]['o'] = o
    return out
B.charts = stale; w = at(d1, '09:45', 2); L = ledger('night'); check("yesterday's open is not taken for today's: these names wait, the others are sold", len(L) == 27 and set(B.S['night']) == set(late) and w <= 60, (len(L), w))
B.charts = right; at(d1, '09:46', 2); L = ledger('night'); i = CAL.index(d1)
check("a minute later they are sold at today's real open", len(L) == 40 and not B.S['night'] and all(abs(r['exit_price'] / O[i, N.index(r['asset'])] - 1) < 1e-9 for r in L), len(L))
check('and the night still counts as one night', len(B.S['own']['night']) == 1)
fresh(); B.S['enabled'] = True; at(d0, '15:50', 4); B.charts = stale; at(d1, '09:45', 2); at(d1, '10:31'); check('really the same open two days in a row: sold after an hour', not B.S['night'] and len(ledger('night')) == 40, len(B.S['night']))
fresh(); CLOCK['t'] = ny(d1, '09:57', 12); n = []
async def once(names, days=400):
    n.append(len(names)); return await (stale if len(n) == 1 else right)(names, days)
B.charts = once; x = asyncio.run(B._read_names(d1)); check('the morning reading asks once more for names with an old open', n == [420, 13] and all(x[a]['o'][-1] == O[CAL.index(d1), N.index(a)] for a in N), n); B.charts = right

# ── the 40 are chosen after what buying and selling each name really costs ──
J = json.load(open(os.path.join(HERE, '..', 'backend', 'night_cost.json'))); real, names = B.REAL, json.load(open(os.path.join(HERE, '..', 'backend', 'night_names.json')))
check('the cost list: nearly all our names, every number between 0.01% and 2%', real == J['bp'] and len(J['month']) == 7 and sum(a in real for a in names) > .95 * len(names) and all(1 <= x <= 200 for x in real.values()), (J['month'], sum(a in real for a in names)))
fresh(); CLOCK['t'] = ny(d0, '15:50', 4); book, now = asyncio.run(charts(N)), asyncio.run(quotes(N, d0)); line = [a for a, _ in B.line_up(book, now, 1, False)[0]]
B.REAL = {a: 3.0 for a in N}; up = B.pick_night(book, now, 1)['up']; check('everything costs the same: simply the best 40 by forecast', up == line[:40])
B.REAL = {**B.REAL, line[0]: 200.0, line[7]: 200.0}; up = B.pick_night(book, now, 1)['up']; check('two names that cost 2%: left out, the next two come in', up == [a for a in line if a not in (line[0], line[7])][:40])
B.REAL = {}; check('a name that is not in the list: 0.03% and one cent a share', abs(B.real_cost('NEW', 20.0) - .0008) < 1e-12)
B.REAL = real; check('what the account is charged stays as careful as it was', B.cost('night', 20.0) == .0007)

# ── one Yahoo answer ──
t0 = int(ny('2026-10-02', '09:30')); t1 = int(ny('2026-10-05', '09:30')); y = {'meta': {'instrumentType': 'ETF', 'regularMarketPrice': 11.5}, 'timestamp': [t0, t1, t1 + 3600], 'events': {'splits': {'1': {'date': t1, 'numerator': 1, 'denominator': 10}}},
     'indicators': {'quote': [{'open': [9, 10, 11], 'high': [10, 12, 11.6], 'low': [8, 9.5, 11], 'close': [9.5, 11, 11.5], 'volume': [100, None, 900]}]}}
x = B.read(y); check('Yahoo sending today twice makes one day', x['days'] == ['2026-10-02', '2026-10-05'] and x['o'][-1] == 10 and x['h'][-1] == 12 and x['c'][-1] == 11.5 and x['v'][-1] == 900 and x['fund'] and x['events'] == [(t1, 'split', .1)], x)
y['meta']['regularMarketTime'] = t1 + 3600; y['indicators']['quote'][0]['close'] = [9.5, None, None]; x = B.read(y); check('today with an empty close: the live price is used', x['days'][-1] == '2026-10-05' and x['c'][-1] == 11.5, x)
y['meta']['regularMarketTime'] = t0; x = B.read(y); check('but never an old price for a new day', x['days'] == ['2026-10-02'], x)
print(f'\n{OK} ok, {BAD} FAIL'); sys.exit(bool(BAD))
