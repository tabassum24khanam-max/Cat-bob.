"""The connector to the friend's Alpaca account (backend/friend.py), offline: a made-up Alpaca, a made-up clock, no network.
python research/test_friend.py"""
import asyncio, os, sys, tempfile, time
from datetime import datetime
from types import SimpleNamespace as NS
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/backend']; os.chdir(R + '/backend')
import trade_ledger
T = tempfile.mkdtemp(); trade_ledger.STORAGE_DIR = T
import httpx, app_lock, friend as F, picker
F.FILE = T + '/friend.json'; os.environ.update(FRIEND_ALPACA_KEY='k', FRIEND_ALPACA_SECRET='s')
CLOCK = [datetime(2026, 12, 30, 11, 0, tzinfo=picker.N.NY).timestamp()]; time.time = lambda: CLOCK[0]
n = [0, 0]
def ok(name, good, more=''):
    n[not good] += 1; print('PASS' if good else 'FAIL', name, more if not good else '')


class Alpaca:
    """Just enough of it: accounts, assets, orders and positions."""
    def __init__(s, equity=10000., **k):
        s.eq, s.px, s.pos, s.orders, s.fill, s.refuse, s.lose, s.assets = equity, {}, {}, {}, 1., {}, 0, {}; s.short, s.calls, s.hosts = True, [], set(); s.__dict__.update(k)
    def do(s, o):
        q = o['want'] * s.fill
        if q:
            o['filled_qty'], o['filled_avg_price'] = str(q), str(s.px[o['symbol']]); v = s.pos.get(o['symbol'], 0) + q * (1 if o['side'] == 'buy' else -1); s.pos[o['symbol']] = v
            if abs(v) < 1e-9: del s.pos[o['symbol']]
        o['status'] = 'filled' if s.fill == 1 else 'canceled' if q or s.fill == 0 else 'new'
    def __call__(s, r):
        p, m = r.url.path, r.method; s.calls.append((m, p)); s.hosts.add(r.url.host); J = lambda x, c=200: httpx.Response(c, json=x)
        if p == '/v2/account': return J({'equity': str(s.eq), 'shorting_enabled': s.short, 'trading_blocked': False, 'account_blocked': False})
        if p == '/v2/positions': return J([{'symbol': a, 'qty': str(q)} for a, q in s.pos.items()])
        if p.startswith('/v2/assets/'): return J({'tradable': True, 'shortable': True, 'easy_to_borrow': True, 'fractionable': True, **s.assets.get(p.split('/')[-1], {})})
        if p == '/v2/orders:by_client_order_id':
            o = s.orders.get(r.url.params['client_order_id']); return J(o) if o else J({'message': 'order not found'}, 404)
        if m == 'DELETE':
            o = next(o for o in s.orders.values() if o['id'] == p.split('/')[-1]); o['status'] = 'canceled'; return httpx.Response(204)
        b = __import__('json').loads(r.content); a = b['symbol']
        assert ('qty' in b) != ('notional' in b) and b['client_order_id'] not in s.orders and len(b['client_order_id']) <= 48, b
        if a in s.refuse: return J({'message': s.refuse[a]}, 403)
        o = {'id': f'o{len(s.orders)}', 'symbol': a, 'side': b['side'], 'want': float(b.get('qty') or float(b['notional']) / s.px[a]), 'filled_qty': '0', 'filled_avg_price': None, 'body': b}
        if s.lose == 1: s.lose = 0; raise httpx.ConnectError('gone before it arrived')
        s.orders[b['client_order_id']] = o; s.do(o)
        if s.lose == 2: s.lose = 0; raise httpx.ReadTimeout('arrived, but no answer')
        return J(o)


REAL = httpx.AsyncClient
class Book:
    """V3.5's side: picks that open and close."""
    def __init__(s): s._equity, s.positions = 1e6, {}
    def add(s, a, side, price, part=.08, t=None):
        i = f'pos_{int(time.time())}_{len(s.positions) + 1}_{a}'; s.positions[i] = NS(id=i, asset=a, direction='BUY' if side > 0 else 'SELL', entry_price=price, size=1e6 * part, entry_time=int(t or time.time()), kind='pick', status='open', fee_bps=5); return s.positions[i]
def world(**k):
    A = Alpaca(**k); httpx.AsyncClient = lambda **kw: REAL(transport=httpx.MockTransport(A), **kw)
    F.S.update(on=True, sell_all=False, day='', base=0., low=0, halt='', equity=0., trades={}, done=[], last_error='', last_look=0); CLOCK[0] = datetime(2026, 12, 30, 11, 0, tzinfo=picker.N.NY).timestamp(); return A, Book()
async def looks(b, k=1):
    for _ in range(k): await F.step(b); CLOCK[0] += 5
state = lambda: [x['state'] for x in F.S['done']]


async def go():
    A, b = world(); A.px = {'NVDA': 200., 'TSLA': 300., 'BRK.B': 500.}
    up, down, brk = b.add('NVDA', 1, 200.), b.add('TSLA', -1, 300.), b.add('BRK-B', 1, 500., .5); await looks(b, 2)
    ok('up: the same part of the account, in parts of a share', abs(A.pos['NVDA'] - 4) < 1e-6, A.pos); ok('down: whole shares only', A.pos['TSLA'] == -2, A.pos)
    ok('never more than 8.3% in one name, dots in names', abs(A.pos['BRK.B'] - 1.66) < 1e-6, A.pos); await looks(b, 5); ok('nothing is bought twice', len(A.orders) == 3)
    ok('only the practice address is used', A.hosts == {'paper-api.alpaca.markets'}); A.px['NVDA'], A.px['TSLA'] = 210., 290.; up.status = down.status = 'closed'; await looks(b, 2)
    ok('V3.5 sells, the account sells', set(A.pos) == {'BRK.B'}, A.pos); ok('the result is right on both sides', sorted(round(x['usd'], 2) for x in F.S['done']) == [20., 40.], F.S['done'])
    F.stop(sell_all=True); await looks(b, 2); ok('the stop button sells everything', not A.pos and not F.S['trades'] and not F.S['sell_all'] and not F.S['on']); b.add('NVDA', 1, 210.); await looks(b, 2); ok('stopped: nothing new', not A.pos)

    A, b = world(); A.px = {'AAA': 100., 'BBB': 100., 'CCC': 100., 'DDD': 5000., 'EEE': 100.}; A.pos = {'AAA': 7.}; A.assets = {'BBB': {'easy_to_borrow': False}, 'CCC': {'tradable': False}}; A.refuse = {'EEE': 'no'}
    for a, s in (('AAA', -1), ('BBB', -1), ('CCC', 1), ('DDD', -1), ('EEE', 1)): b.add(a, s, A.px[a])
    await looks(b, 4); ok('what the friend holds is never touched, the impossible is left out, once', A.pos == {'AAA': 7.} and len(state()) == 5 and all(x.startswith('left out') for x in state()), (A.pos, state()))
    b.add('ZZZ', 1, 10., t=CLOCK[0] - 400); await looks(b); ok('an old pick is not chased', not F.S['trades'] and len(state()) == 5)

    A, b = world(); A.px = {'AAA': 100.}; A.lose = 2; p = b.add('AAA', 1, 100.); await looks(b, 3); ok('no answer, but the order arrived: found again, not sent twice', len(A.orders) == 1 and abs(A.pos['AAA'] - 8) < 1e-6)
    p.status = 'closed'; A.lose = 1; await looks(b, 2); ok('a lost sale is not forgotten', 'AAA' in A.pos and F.S['trades']); await looks(b, 9); ok('it is sent again', not A.pos and state() == ['closed'], (A.pos, F.S['trades']))
    A, b = world(); A.px = {'AAA': 100.}; A.lose = 1; b.add('AAA', 1, 100.); await looks(b, 12); ok('a lost purchase is given up, not doubled', not A.pos and len(state()) == 1 and not A.orders)

    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p, q = b.add('AAA', 1, 100.), b.add('BBB', 1, 100.); await looks(b, 2); p.status = q.status = 'closed'; A.refuse = {'AAA': 'wash'}; await looks(b, 2)
    ok('one refused sale does not hold up the others', set(A.pos) == {'AAA'} and 'wash' in F.S['last_error']); A.refuse = {}; await looks(b, 2); ok('and it is tried until it works', not A.pos and not F.S['last_error'])
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.pos['AAA'] = 3.; p.status = 'closed'; await looks(b, 2); ok('partly sold by hand: only the rest is sold, no new bet', not A.pos, A.pos)
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.pos = {}; p.status = 'closed'; await looks(b, 2); ok('all sold by hand: nothing is sent', not A.pos and len(A.orders) == 1 and state() == ['closed by hand'])
    A, b = world(fill=.5); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.fill = .5; p.status = 'closed'; await looks(b, 3); A.fill = 1.; await looks(b, 2); ok('half filled: every piece is sold in the end', not A.pos and state() == ['closed'], (A.pos, F.S['trades']))
    A, b = world(fill=1e-300); A.px = {'AAA': 100.}; A.do = lambda o: o.update(status='new'); p = b.add('AAA', 1, 100.); await looks(b, 2); p.status = 'closed'; await looks(b, 2); ok('V3.5 is out before the order was filled: it is cancelled', not F.S['trades'] and not A.pos and 'canceled' in state()[0], state())

    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; b.add('AAA', 1, 100.); await looks(b, 2); A.eq = 9600.; await looks(b); A.eq = 10000.; await looks(b, 2); ok('one wrong number sells nothing', 'AAA' in A.pos)
    A.eq = 9600.; await looks(b, 4); ok('down 3%: everything is sold', not A.pos); A.eq = 9900.; b.add('BBB', 1, 100.); await looks(b, 3); ok('and nothing new that day', not A.pos and F.status()['stopped_today'])
    CLOCK[0] = datetime(2026, 12, 31, 11, 0, tzinfo=picker.N.NY).timestamp(); b.add('AAA', 1, 100.); await looks(b, 2); ok('the next day it goes on', 'AAA' in A.pos and not F.status()['stopped_today'])
    CLOCK[0] = datetime(2026, 12, 31, 17, 0, tzinfo=picker.N.NY).timestamp(); c = len(A.calls); await looks(b, 2); ok('market shut: nobody is asked', len(A.calls) == c)

    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); F.S.update(on=False, trades={}); F.load(); ok('a restart forgets nothing', F.S['on'] and len(F.S['trades']) == 1); p.status = 'closed'; await looks(b, 2); ok('and sells afterwards', not A.pos)
    open(F.FILE, 'w').write('{broken'); F.load(); ok('a broken file: off, and it says so', not F.S['on'] and 'saved state' in F.S['last_error'])
    A, b = world(); F.S['on'] = False; app_lock.S['shut'] = False; ok('does not start while the app is open to strangers', not F.start()['ok'] and not F.S['on']); app_lock.S['shut'] = True; ok('starts behind the lock', F.start()['ok'])
    A, b = world(equity=5000.); A.px = {'AAA': 100., 'BBB': 100., 'CCC': 100.}; app_lock.S['shut'] = True; b.add('AAA', 1, 100.); await looks(b, 2); os.environ['FRIEND_REAL_MONEY'] = 'yes'; F.same_money()
    ok('practice to real: off, nothing carried over', not F.S['on'] and not F.S['trades'] and F.S['real'] and not F.status()['practice']); c = len(A.calls); await looks(b); ok('and nothing happens before START', len(A.calls) == c)
    A.pos, A.hosts = {}, set(); [setattr(p, 'status', 'closed') for p in b.positions.values()]; F.start(); b.add('BBB', 1, 100., .083); b.add('CCC', -1, 100., .083); await looks(b, 2)
    ok('real money: at most 8.3% of $50 in one name, though the account is bigger', abs(A.pos['BBB'] * 100 - 4.15) < 1e-6 and A.hosts == {'api.alpaca.markets'}, (A.pos, A.hosts))
    ok('a bet on a fall is left out, one share is too big', 'CCC' not in A.pos and any('too small' in x for x in state()), state()); os.environ['FRIEND_REAL_MONEY'] = 'maybe'; F.same_money(); ok('anything but yes is practice', F.status()['practice'] and not F.S['on'])
    A, b = world(equity=1.1); A.px = {'AAA': 100.}; b.add('AAA', 1, 100., .083); await looks(b, 2); ok('100 rupees: no order is big enough', not A.orders and 'too small' in state()[0], state())
    k = os.environ.pop('FRIEND_ALPACA_KEY'); ok('no keys, no start', not F.start()['ok']); os.environ['FRIEND_ALPACA_KEY'] = k; ok('the page never shows the keys', 'FRIEND' not in str(F.status()) and set(F.status()) & {'key', 'secret', 'cid'} == set())
    print(f'{n[0]} ok, {n[1]} FAIL'); sys.exit(bool(n[1]))
asyncio.run(go())
