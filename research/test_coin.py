"""Offline test of backend/coin_bot.py: made-up market, no network, no AI.   python research/test_coin.py"""
import asyncio
import os
import random
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend'))
sys.modules.setdefault('dotenv', types.SimpleNamespace(load_dotenv=lambda *a, **k: None))
import trade_ledger

trade_ledger.STORAGE_DIR = tempfile.mkdtemp()                 # never the real folder
trade_ledger.LEDGER_DIR = trade_ledger.STORAGE_DIR + '/trades'
import coin_bot as B

n_ok = n_bad = 0


def ok(what, good, extra=''):
    global n_ok, n_bad
    n_ok, n_bad = n_ok + bool(good), n_bad + (not good)
    print(('ok   ' if good else 'FAIL ') + what + (f'   {extra}' if extra and not good else ''))


def fresh():
    B.S.update(enabled=False, start_equity=1e5, equity=1e5, positions={}, day=0, off_day=0, fees_t=0, fees_total=0.0, peak=0.0, killed=False, days={}, book=None, last_error='')


def world(coins=40, days=70, seed=1, swing=.05, last=20000):
    r, W = random.Random(seed), {}
    for i in range(coins):
        p, push, fee, size = 10.0, .5 + r.uniform(-.03, .03), r.uniform(-.0005, .001), 10 ** r.uniform(6.8, 9)
        d = {}
        for x in range(last - days + 1, last + 1):
            p *= 1 + r.gauss(0, swing)
            q = size * r.uniform(.8, 1.2)
            b = q * min(.9, max(.1, push + r.gauss(0, .01)))
            d[x] = {'c': p, 'h': p * 1.02, 'q': q, 'b': b, 's': q - b, 'f': fee + r.gauss(0, .0001)}
        W[f'C{i}'] = d
    return W


# 1. the line
v = {'a': 3, 'b': 1, 'c': 3, 'd': 2}
ok('places: equal coins share their place', B.ranks(v) == {'b': .25, 'd': .5, 'a': .875, 'c': .875}, B.ranks(v))
W = world()
up, down = B.line_up(W, 20000)
ok('best and worst fifth, same size, nobody on both sides', len(up) == len(down) == 8 and not set(up) & set(down), (len(up), len(down)))
ok('under 15 coins: no picks', B.line_up({a: W[a] for a in list(W)[:14]}, 20000) == ([], []))
G = {f'G{i}': {x: dict(W['C0'][x], q=5e7, b=5e7 * (.4 + i * .01), s=5e7 * (.6 - i * .01), f=.001 * (20 - i)) for x in W['C0']} for i in range(20)}
up, down = B.line_up(G, 20000)
ok('pushy buyers and a low fee go up, the crowded coin goes down', up == ['G16', 'G17', 'G18', 'G19'] and down == ['G0', 'G1', 'G2', 'G3'], (up, down))
small = {a: {x: dict(y, q=1e6) for x, y in d.items()} for a, d in list(W.items())[:20]}
ok('coins under the dollar line do not count', B.line_up(small, 20000) == ([], []))

# 2. the book
w = B.targets(W, 20000)
ok('up-bets and down-bets cancel out, never more than the money', abs(sum(w.values())) < .01 and sum(abs(x) for x in w.values()) <= 1.0001, (sum(w.values()), sum(abs(x) for x in w.values())))
ok('one coin is at most about 6% in a list of 40', max(abs(x) for x in w.values()) < .0626)
changed = {a: {x: (dict(y, c=y['c'] * 3, h=y['h'] * 9, q=1, b=1, s=0, f=9) if x > 19990 else y) for x, y in d.items()} for a, d in W.items()}
ok('no peeking: tomorrow\'s numbers change nothing', B.targets(changed, 19990) == B.targets(W, 19990))
hot = world(swing=.25, seed=3)
h = B.targets(hot, 20000)
ok('wild coins: smaller book', sum(abs(x) for x in h.values()) < .6, sum(abs(x) for x in h.values()))
a = next(a for a in w if w[a] < 0)
J = {k: dict(d) for k, d in W.items()}
J[a][19996] = dict(J[a][19996], h=J[a][19995]['c'] * 1.5)
ok('a coin that jumped 40% is not bet against for 7 days', a not in B.targets(J, 20000))
ok('STOP: picks after the stop day do not count', B.targets(W, 20000, 19993) == {} and 0 < sum(abs(x) for x in B.targets(W, 20000, 19996).values()) < .75)

# 3. the money
fresh()
r, cash, own, px = random.Random(5), 1e5, {}, {f'C{i}': 10.0 for i in range(6)}
for t in range(400):
    for k in px:
        px[k] *= 1 + r.gauss(0, .03)
    goal = {k: r.choice([0, 0, r.uniform(-.2, .2)]) for k in px}
    before = {k: B.S['positions'].get(k, {}).get('q', 0) for k in px}
    B.rebalance(goal, px, 1.7e9 + t)
    for k in px:
        dq = B.S['positions'].get(k, {}).get('q', 0) - before[k]
        cash -= dq * px[k] + abs(dq) * px[k] * B.COST
        own[k] = own.get(k, 0) + dq
    if t % 5 == 0:
        ev = {k: [(int((1.7e9 + t) * 1000) + 1, r.uniform(-.001, .001), px[k])] for k in B.S['positions']}
        for k, e in ev.items():
            cash -= own[k] * e[0][1] * e[0][2]
        B.pay_fees(ev)
mine = cash + sum(own[k] * px[k] for k in px)
ok('400 days of random trades: money adds up to the cent', abs(mine - B.equity()) < .01, (mine, B.equity()))
B.rebalance({}, px, 1.7e9 + 999)
L = [x for x in trade_ledger.read_all() if x['box'] == 'coins']
ok('closed bets in the ledger add up to the account', not B.S['positions'] and abs(sum(x['pnl_usd'] for x in L) - (B.S['equity'] - 1e5)) < .02 * len(L), (sum(x['pnl_usd'] for x in L), B.S['equity'] - 1e5))
fresh()
B.change('X', -100, 10.0, 1.7e9, 't')
e0 = B.equity()
B.pay_fees({'X': [(int(1.7e12) + 5, .01, 10.0)]})
ok('the crowd pays: a down-bet earns a positive fee', abs(B.equity() - e0 - 10) < 1e-9)
B.pay_fees({'X': [(int(1.7e12) + 5, .01, 10.0)]})
ok('no fee is paid twice', abs(B.equity() - e0 - 10) < 1e-9)
fresh()
B.change('X', -250, 10.0, 1.7e9, 't')
B.S['positions']['X']['base'] = 10.0
ok('+39%: down-bet stays', B.stops({'X': 13.9}, 1.7e9) == [] and 'X' in B.S['positions'])
ok('+41%: down-bet is closed, costs about 1% of the money', B.stops({'X': 14.1}, 1.7e9) == ['STOPPED X'] and not B.S['positions'] and .009 < 1 - B.equity() / 1e5 < .012, B.equity())

# 4. the daily round, with a made-up exchange
fresh()
DAY, FAIL = [20000], []
FULL = world(days=110, last=20040)
clock = types.SimpleNamespace(time=lambda: (DAY[0] + 1) * 86400 + 1500.0, strftime=B.time.strftime, gmtime=B.time.gmtime)
B.time = clock


async def fake_market():
    d = {a: {x: y for x, y in c.items() if x <= DAY[0]} for a, c in FULL.items() if a not in FAIL}
    return d, {a: c[DAY[0]]['c'] for a, c in FULL.items()}, list(FAIL)


async def fake_fees(c, a):
    return [((DAY[0] + 1) * 86400000, FULL[a][DAY[0]]['f'])]
B.read_market, B.fees_of = fake_market, fake_fees
run = lambda: asyncio.run(B.check())
B.start()
b = run()
p0 = {a: p['q'] for a, p in B.S['positions'].items()}
ok('START: the first check fills the whole book', b['up'] >= 8 and b['down'] >= 8 and .5 < b['at_work'] <= 1.0001, b)
E0 = B.equity()
B.save()
s = B.status()
B.S.update(positions={}, equity=5)
B.load()
ok('a restart forgets nothing', B.status() == s)
DAY[0] += 1
run()
p1 = {a: p['q'] for a, p in B.S['positions'].items()}
moved = sum(abs(p1.get(a, 0) - p0.get(a, 0)) * FULL[a][DAY[0]]['c'] for a in set(p0) | set(p1)) / E0
ok('next day only a small part of the book changes', 0 < moved < .45, moved)
FAIL[:] = [next(iter(B.S['positions']))]
keep = B.S['positions'][FAIL[0]]['q']
DAY[0] += 1
run()
ok('a coin that could not be read is left as it is', B.S['positions'][FAIL[0]]['q'] == keep)
FAIL.clear()
B.stop()
sizes = []
for _ in range(8):
    DAY[0] += 1
    run()
    sizes.append(sum(abs(p['q']) * p['now'] for p in B.S['positions'].values()) / B.equity())
ok('STOP: smaller every day, empty within 7 days', sizes[2] < .75 * sizes[0] and sizes[6] == 0 and not B.status()['running_off'], [round(x, 2) for x in sizes])
B.start()
run()
ok('START again: full book again', len(B.S['positions']) > 12)
B.S['peak'] = B.equity() * 1.4
B.after(clock.time())
ok('down 25% from its best: no new picks', B.S['killed'] and B.S['off_day'] == DAY[0])
B.start()
ok('START allows it again', not B.S['killed'] and B.S['off_day'] == 0)
s = B.status()
ok('status has what the page needs', all(k in s for k in 'enabled equity open book months months_up fees_total last_error running_off'.split()) and s['open'][0]['result_usd'] >= s['open'][-1]['result_usd'])
print(f'\n{n_ok} ok, {n_bad} FAIL')
sys.exit(bool(n_bad))
