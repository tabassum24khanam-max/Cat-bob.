"""Voting power (backend/votes.py): when a call is marked, what it takes to earn power, and how often pure luck earns it. Offline.
Usage: python research/test_votes.py"""
import asyncio, glob, os, random, sys, tempfile, time
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend'); sys.path.insert(0, B); os.chdir(B)
import votes as V, trading_engine as T
D = tempfile.mkdtemp(); V.FILE = D + '/votes.json'; bad = 0
def ok(n, c, x=''):
    global bad; bad += not c; print('PASS' if c else 'FAIL', n, '' if c else x)

PX, OPEN = {'BTC': 100., 'NVDA': 100.}, {'NVDA': False}
T.MARKET_OPEN = lambda a: OPEN.get(a, True)
async def price(a): return {'price': PX[a]}
mark = lambda: asyncio.run(V.mark_due(price))

V.note('BTC', 100., {'judge': 1, 'news': -1}); V.note('NVDA', 100., {'judge': -1}); V.note('BTC', 0, {'trend': 1})
V.note('BTC', 150., {'judge': -1}); ok('a voter that repeats itself counts once, no price = no call', len(V.S['open']) == 3 and V.S['open']['judge|BTC'][:2] == [1, 100.])
ok('nothing is marked before a day is over', mark() == 0)
for c in V.S['open'].values(): c[2] -= 86401
day = time.strftime('%Y-%m-%d', time.gmtime(time.time() - 86401)); PX.update(BTC=102., NVDA=103.)
ok('coins are marked, a stock waits for its market', mark() == 2 and list(V.S['open']) == ['judge|NVDA'])
ok('right and wrong, after the fee', V.S['days'] == {'judge': {day: [1, 1, 1.88]}, 'news': {day: [1, 0, -2.12]}}, V.S['days'])
OPEN['NVDA'] = True; mark(); ok('the stock is marked when the market opens: 3% against the call, minus the fee', V.S['days']['judge'][day] == [2, 1, round(1.88 - 3.05, 4)] and not V.S['open'], V.S)
keep = str(V.S); V.S.update(open={}, days={}); V.load(); ok('marks survive a restart', str(V.S) == keep)
open(V.FILE, 'w').write('{broken'); V.load(); ok('a broken file is kept aside, never overwritten', len(glob.glob(D + '/*.broken_*')) == 1)

full = lambda right, days=30, n=10, avg=.3: {f'd{i:03d}': [n, right + (i % 2) * 2 - 1, n * avg] for i in range(days)}
power = lambda d: (V.S.update(days={'judge': d}), V.record('judge')['power'])[1]
ok('60% right on 300 calls = full power', power(full(6)) == 1); ok('50% right = none', power(full(5)) == 0)
ok('60% right on 90 calls = not yet', power(full(6, 9)) == 0); ok('60% right but losing after fees = none', power(full(6, avg=-.01)) == 0)
ok('power is lost when the voter turns bad', power({**full(6), **{f'e{i:03d}': [10, 3, -3.] for i in range(40)}}) == 0)
power(full(6)); ok('agree +, disagree -, never more than 1', (V.push({'judge': 1}, 'BUY'), V.push({'judge': 1}, 'SELL'), V.push({'judge': 1, 'news': -1}, 'BUY')) == (1, -1, 1))

def year(skill, r, voters):
    """250 days, 10 assets that move together. A voter leans one way on most assets of a day, like the AI does. Returns the first day it has power (looked at once a week)."""
    first, d = [None] * voters, [{} for _ in range(voters)]
    for i in range(250):
        m = r.gauss(0, .7); moves = [m + r.gauss(0, .7) for _ in range(10)]
        for v in range(voters):
            lean = r.gauss(0, .7); c = [(1 if x > 0 else -1) if r.random() < skill else (1 if lean + r.gauss(0, .7) > 0 else -1) for x in moves]
            d[v][f'{i:03d}'] = [10, sum(a * b > 0 for a, b in zip(c, moves)), sum(a * b * 1.5 - .08 for a, b in zip(c, moves))]
            if i % 5 == 4 and first[v] is None:
                V.S['days'] = {'judge': d[v]}; first[v] = i + 1 if V.record('judge')['power'] else None
    return first
r = random.Random(7); luck = sum(any(year(0, r, 9)) for _ in range(60)); ok(f'nine voters without any skill: one of them got power in {luck} of 60 years', luck <= 9)
got = [year(.2, r, 1)[0] for _ in range(60)]; have = sorted(g for g in got if g); ok(f'a voter that is right 60% of the time got it in {len(have)} of 60 years, usually after {have[len(have) // 2]} days', len(have) >= 57)
sys.exit(bad)
