"""The connector to the friend's Alpaca account (backend/friend.py), offline: a made-up Alpaca, a made-up clock, no network.
python research/test_friend.py            the checks one by one, then 60 storms
python research/test_friend.py storm 1 500   only storms number 1 to 500: days full of lost answers, crashes, half filled orders, late lists and trades by hand"""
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
        s.eq, s.px, s.pos, s.orders, s.fill, s.refuse, s.lose, s.assets = equity, {}, {}, {}, 1., {}, 0, {}; s.short, s.calls, s.hosts = True, [], set(); s.bad, s.stale, s.now, s.during = {}, None, {}, {}; s.__dict__.update(k)
    def do(s, o):
        q = o['want'] * s.fill
        if q:
            o['filled_qty'], o['filled_avg_price'] = str(q), str(s.px[o['symbol']]); v = s.pos.get(o['symbol'], 0) + q * (1 if o['side'] == 'buy' else -1); s.pos[o['symbol']] = v
            if abs(v) < 1e-9: del s.pos[o['symbol']]
        o['status'] = 'filled' if s.fill == 1 else 'canceled' if q or s.fill == 0 else 'new'
    def __call__(s, r):
        p, m = r.url.path, r.method; s.calls.append((m, p)); s.hosts.add(r.url.host); J = lambda x, c=200: httpx.Response(c, json=x)
        for k in list(s.during):
            if p.startswith(k): s.during.pop(k)()
        for k, v in s.bad.items():                # k: start of the path, or the end of our own order number
            if p.startswith(k) or r.url.params.get('client_order_id', '-').endswith(k): return httpx.Response(200, text='<html>') if v == 'html' else J({'message': 'trouble'}, v)
        if p == '/v2/account': return J({'equity': str(s.eq), 'shorting_enabled': s.short, 'trading_blocked': False, 'account_blocked': False})
        if p == '/v2/positions': return J([{'symbol': a, 'qty': str(q), 'current_price': str(s.now.get(a, s.px.get(a, 1)))} for a, q in (s.pos if s.stale is None else s.stale).items()])
        if p.startswith('/v2/assets/'): return J({'tradable': True, 'shortable': True, 'easy_to_borrow': True, 'fractionable': True, **s.assets.get(p.split('/')[-1], {})})
        if p == '/v2/orders' and m == 'GET': return J([{'client_order_id': k, 'status': o['status']} for k, o in s.orders.items() if o['status'] not in F.OVER])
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
        if s.lose == 3: s.lose = 0; return J({'message': 'gateway timeout'}, 504)
        return J(o)


REAL = httpx.AsyncClient
class Book:
    """V3.5's side: picks that open and close."""
    def __init__(s): s._equity, s.positions = 1e6, {}
    def add(s, a, side, price, part=.08, t=None):
        i = f'pos_{int(time.time())}_{len(s.positions) + 1}_{a}'; s.positions[i] = NS(id=i, asset=a, direction='BUY' if side > 0 else 'SELL', entry_price=price, size=1e6 * part, entry_time=int(t or time.time()), kind='pick', status='open', fee_bps=5); return s.positions[i]
def world(**k):
    A = Alpaca(**k); httpx.AsyncClient = lambda **kw: REAL(transport=httpx.MockTransport(A), **kw)
    F.S.update(on=True, sell_all=False, day='', base=0., low=0, halt='', equity=0., trades={}, done=[], last_error='', last_look=0); CLOCK[0] = datetime(2026, 12, 30, 11, 0, tzinfo=picker.N.NY).timestamp(); app_lock.S['shut'] = True; return A, Book()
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
    A, b = world(); A.px = {'AAA': 100.}; A.lose = 1; b.add('AAA', 1, 100.); await looks(b, 70); ok('a lost purchase is given up, not doubled', not A.pos and len(state()) == 1 and not A.orders)

    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p, q = b.add('AAA', 1, 100.), b.add('BBB', 1, 100.); await looks(b, 2); p.status = q.status = 'closed'; A.refuse = {'AAA': 'wash'}; await looks(b, 2)
    ok('one refused sale does not hold up the others', set(A.pos) == {'AAA'} and 'wash' in F.S['last_error']); A.refuse = {}; await looks(b, 2); ok('and it is tried until it works', not A.pos and not F.S['last_error'])
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.pos['AAA'] = 3.; p.status = 'closed'; await looks(b, 2); ok('partly sold by hand: only the rest is sold, no new bet', not A.pos, A.pos)
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.pos = {}; p.status = 'closed'; await looks(b, 4); ok('all sold by hand: nothing is sent', not A.pos and len(A.orders) == 1 and state() == ['closed by hand'])
    A, b = world(fill=.5); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.fill = .5; p.status = 'closed'; await looks(b, 3); A.fill = 1.; await looks(b, 2); ok('half filled: every piece is sold in the end', not A.pos and state() == ['closed'], (A.pos, F.S['trades']))
    A, b = world(fill=1e-300); A.px = {'AAA': 100.}; A.do = lambda o: o.update(status='new'); p = b.add('AAA', 1, 100.); await looks(b, 2); p.status = 'closed'; await looks(b, 2); ok('V3.5 is out before the order was filled: it is cancelled', not F.S['trades'] and not A.pos and 'canceled' in state()[0], state())

    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; b.add('AAA', 1, 100.); await looks(b, 2); A.eq = 9600.; await looks(b); A.eq = 10000.; await looks(b, 2); ok('one wrong number sells nothing', 'AAA' in A.pos)
    ok('the page shows what the bot made, not what the friend\'s own stocks did', F.status()['today_usd'] == 0 and F.status()['equity'] == 10000., F.status()['today_usd'])
    A.eq = 9600.; await looks(b, 4); ok('down 3%: everything is sold', not A.pos); A.eq = 9900.; b.add('BBB', 1, 100.); await looks(b, 3); ok('and nothing new that day', not A.pos and F.status()['stopped_today'])
    CLOCK[0] = datetime(2026, 12, 31, 11, 0, tzinfo=picker.N.NY).timestamp(); b.add('AAA', 1, 100.); await looks(b, 2); ok('the next day it goes on', 'AAA' in A.pos and not F.status()['stopped_today'])
    CLOCK[0] = datetime(2026, 12, 31, 17, 0, tzinfo=picker.N.NY).timestamp(); c = len(A.calls); await looks(b, 2); ok('market shut: nobody is asked', len(A.calls) == c)

    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); F.S.update(on=False, trades={}); F.load(); ok('a restart forgets nothing', F.S['on'] and len(F.S['trades']) == 1); p.status = 'closed'; await looks(b, 2); ok('and sells afterwards', not A.pos)
    open(F.FILE, 'w').write('{broken'); F.load(); ok('a broken file: off, and it says so', not F.S['on'] and 'saved state' in F.S['last_error'])
    # 1 January 2027: read as an enemy. Every line below failed before the repair.
    A, b = world(); A.px = {'AAA': 100.}; A.lose = 3; p = b.add('AAA', 1, 100.); await looks(b, 3); p.status = 'closed'; await looks(b, 3); ok('"gateway timeout", but the purchase arrived: it is sold in the end', not A.pos and state() == ['closed'], (A.pos, state()))
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', -1, 100.); await looks(b, 2); A.lose = 3; p.status = 'closed'; await looks(b, 4); ok('"gateway timeout" while a short is bought back: bought back once, result known', not A.pos and len(A.orders) == 2 and state() == ['closed'], (A.pos, state()))
    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.bad = {'/v2/assets/BBB': 'html'}; b.add('BBB', 1, 100.)
    for _ in range(3):
        try: await looks(b)
        except Exception: CLOCK[0] += 5
    A.bad = {}; p.status = 'closed'
    for _ in range(3):
        try: await looks(b)
        except Exception: CLOCK[0] += 5
    ok('nonsense instead of an answer does not stop the selling of the rest', 'AAA' not in A.pos, A.pos)
    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); q = b.add('BBB', 1, 100.); await looks(b); A.bad = {'_BBB-in': 500}; p.status = 'closed'
    for _ in range(3):
        try: await looks(b)
        except Exception: CLOCK[0] += 5
    ok('one order that cannot be looked up does not hold up the others', 'AAA' not in A.pos, A.pos)
    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.stale = {}; p.status = 'closed'; await looks(b); A.stale = None; await looks(b, 3); ok('the list of positions comes late once: still sold', not A.pos, A.pos)
    A, b = world(); A.px = {'AAA': 100.}; b.add('AAA', 1, 100.); await looks(b, 2); app_lock.S['shut'] = True; F.stop(sell_all=True); await looks(b); A.bad = {'/v2/positions': 500}
    try: await looks(b)
    except Exception: CLOCK[0] += 5
    A.bad = {}; await looks(b, 2); ok('a hiccup at the last sale does not block START for ever', F.start()['ok'], F.start())
    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; A.during = {'/v2/assets/AAA': lambda: F.stop(sell_all=True)}; b.add('AAA', 1, 100.); b.add('BBB', 1, 100.); await looks(b, 4); ok('the stop button in the middle of buying: nothing more is bought', not A.orders and not A.pos, A.orders)

    A, b = world(); A.px = {'AAA': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); A.pos = {}; await looks(b, 5); A.pos = {'AAA': 5.}; await looks(b, 3); p.status = 'closed'; await looks(b, 5); ok('he sells ours by hand and buys the name for himself: his shares are left alone', A.pos == {'AAA': 5.} and len(A.orders) == 1, A.pos)
    A, b = world(); A.px = {f'A{i}': 100. for i in range(16)}; old = [b.add(f'A{i}', 1, 100., .083) for i in range(8)]; await looks(b, 2); A.refuse = {a: 'not now' for a in A.px}; [setattr(p, 'status', 'closed') for p in old]; await looks(b); A.refuse = {f'A{i}': 'not now' for i in range(8)}
    for i in range(8, 16): b.add(f'A{i}', 1, 100., .083)
    await looks(b, 3); ok('never more than all the money is at work', sum(A.pos.values()) * 100 <= 10000 and 'left out: all the money is at work' in state(), sum(A.pos.values()))
    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); app_lock.S['shut'] = False; b.add('BBB', 1, 100.); await looks(b, 2); q = 'BBB' not in A.pos and 'lock' in F.S['last_error']; p.status = 'closed'; await looks(b, 2); ok('the lock is turned off on the way: nothing new, but it still sells', q and not A.pos, A.pos)
    def full(): raise OSError('disk full')
    A, b = world(); A.px = {'AAA': 100., 'BBB': 100.}; p = b.add('AAA', 1, 100.); await looks(b, 2); keep, F.save = F.save, full; p.status = 'closed'; b.add('BBB', 1, 100.)
    for _ in range(3):
        try: await looks(b)
        except OSError: CLOCK[0] += 5
    F.save = keep; ok('no room on the disk: nothing is bought, but it still sells', not A.pos and len(A.orders) == 2, (A.pos, list(A.orders)))
    A, b = world(); A.px = {'AAA': 100.}; A.bad = {'/v2/assets/AAA': 429}; b.add('AAA', 1, 100.); await looks(b, 2); A.bad = {}; await looks(b, 2); ok('too many questions: tried again a moment later', 'AAA' in A.pos and not state(), (A.pos, state()))

    A, b = world(); F.S['on'] = False; app_lock.S['shut'] = False; ok('does not start while the app is open to strangers', not F.start()['ok'] and not F.S['on']); app_lock.S['shut'] = True; ok('starts behind the lock', F.start()['ok'])
    A, b = world(equity=5000.); A.px = {'AAA': 100., 'BBB': 100., 'CCC': 100.}; app_lock.S['shut'] = True; b.add('AAA', 1, 100.); await looks(b, 2); os.environ['FRIEND_REAL_MONEY'] = 'yes'; F.same_money()
    ok('practice to real: off, nothing carried over', not F.S['on'] and not F.S['trades'] and F.S['real'] and not F.status()['practice']); c = len(A.calls); await looks(b); ok('and nothing happens before START', len(A.calls) == c)
    A.pos, A.hosts = {}, set(); [setattr(p, 'status', 'closed') for p in b.positions.values()]; F.start(); b.add('BBB', 1, 100., .083); b.add('CCC', -1, 100., .083); await looks(b, 2)
    ok('real money: at most 8.3% of $50 in one name, though the account is bigger', abs(A.pos['BBB'] * 100 - 4.15) < 1e-6 and A.hosts == {'api.alpaca.markets'}, (A.pos, A.hosts))
    ok('a bet on a fall is left out, one share is too big', 'CCC' not in A.pos and any('too small' in x for x in state()), state()); os.environ['FRIEND_REAL_MONEY'] = 'maybe'; F.same_money(); ok('anything but yes is practice', F.status()['practice'] and not F.S['on'])
    A, b = world(equity=1.1); A.px = {'AAA': 100.}; b.add('AAA', 1, 100., .083); await looks(b, 2); ok('100 rupees: no order is big enough', not A.orders and 'too small' in state()[0], state())
    A, b = world(equity=5000.); A.px = {'AAA': 100.}; b.add('AAA', 1, 100., .083); await looks(b, 2); os.environ['FRIEND_REAL_MONEY'] = 'yes'; F.same_money(); F.start(); A, b = world(equity=5000.); A.px = {f'A{i}': 100. for i in range(10)}
    for a in A.px: b.add(a, 1, 100., .083)
    await looks(b, 2); A.now = {a: 95. for a in A.px}; A.eq = 4997.9; await looks(b, 4); ok('real money: the daily limit counts the $50, not the whole account', not A.pos and F.status()['stopped_today'], A.pos)
    A, b = world(equity=5000.); A.px = {'AAA': 100.}; b.add('AAA', 1, 100., .083); await looks(b, 2); os.environ['FRIEND_REAL_MONEY'] = ''; F.same_money(); ok('real to practice with something still held: it says so', 'AAA' in F.S['last_error'], F.S['last_error'])
    k = os.environ.pop('FRIEND_ALPACA_KEY'); ok('no keys, no start', not F.start()['ok']); os.environ['FRIEND_ALPACA_KEY'] = k; ok('the page never shows the keys', 'FRIEND' not in str(F.status()) and set(F.status()) & {'key', 'secret', 'cid'} == set())
    await storms(1, 60); print(f'{n[0]} ok, {n[1]} FAIL'); sys.exit(bool(n[1]))
# ── storms ──
import random
class Kill(BaseException):
    """The server dies at this very moment."""
class Rough(Alpaca):
    """An Alpaca that answers late, wrongly or not at all, fills in pieces and forgets to update its list for a moment. HIS: what the friend owns himself."""
    def __init__(s, rng, rough, **k): super().__init__(**k); s.r, s.rough, s.slow, s.his, s.cash, s.most, s.calm = rng, rough, [], {}, 0., 0., 0
    def fill_some(s, o, all_=False):
        if o['status'] in F.OVER: return
        rest = o['want'] - float(o['filled_qty'])
        q = rest if all_ or s.r.random() < .6 else rest * s.r.random()
        if q == int(q) or o['want'] != int(o['want']): pass
        else: q = float(int(q))
        if not q: return
        a, d = o['symbol'], 1 if o['side'] == 'buy' else -1; was = float(o['filled_qty']); px = s.px[a]
        o['filled_avg_price'] = str((float(o['filled_avg_price'] or 0) * was + px * q) / (was + q)); o['filled_qty'] = str(was + q)
        v = s.pos.get(a, 0) + d * q; s.pos[a] = v; s.cash -= d * q * px
        if abs(v) < 1e-9: del s.pos[a]
        o['status'] = 'filled' if was + q >= o['want'] - 1e-9 else 'partially_filled'
        s.most = max(s.most, sum(abs(v - s.his.get(a, 0)) * s.start[a] for a, v in s.pos.items()))
    def do(s, o):
        o['status'] = 'new'; s.slow.append(o)
        if s.r.random() > .3 * s.rough: s.fill_some(o, s.r.random() > .3 * s.rough)
    def tick(s):
        s.stale = dict(s.pos) if s.r.random() < .15 * s.rough and s.stale is None and not s.calm else None; s.calm = max(0, s.calm - 1)
        for o in s.slow:
            if s.r.random() < .5: s.fill_some(o)
            elif s.r.random() < .05 * s.rough and o['status'] not in F.OVER: o['status'] = 'canceled'
        s.slow = [o for o in s.slow if o['status'] not in F.OVER]
    def __call__(s, r):
        x, hit = s.r.random(), .12 * s.rough
        if x < hit:
            k = s.r.randrange(7)
            if k == 0: raise httpx.ConnectError('gone before it arrived')
            if k == 1: return httpx.Response(503, json={'message': 'busy'})
            if k == 2: return httpx.Response(429, json={'message': 'slow down'})
            if k == 3: raise Kill()
            out = super().__call__(s_(r))
            if k == 4: raise httpx.ReadTimeout('arrived, but no answer')
            if k == 5: raise Kill()
            return httpx.Response(s.r.choice([500, 502, 504]), text='<html>') if s.r.random() < .5 else httpx.Response(200, text='<html>')
        if r.method == 'POST':                                        # Alpaca holds shares that are being sold already
            b = __import__('json').loads(r.content); a = b['symbol']; d = 1 if b['side'] == 'buy' else -1; v = s.pos.get(a, 0)
            busy = sum(o['want'] - float(o['filled_qty']) for o in s.slow if o['symbol'] == a and o['side'] == b['side'] and o['status'] not in F.OVER)
            if b['client_order_id'] in s.orders: return httpx.Response(422, json={'message': 'client_order_id must be unique'})
            if v * d <= 0 and '.' in b.get('qty', '') and (d > 0 or not v): return httpx.Response(403, json={'message': 'fractional orders cannot be sold short'})
            if v * d < 0 and float(b.get('qty') or 0) > abs(v) - busy + 1e-6: return httpx.Response(403, json={'message': 'insufficient qty available'})
        if r.method == 'DELETE':
            o = next(o for o in s.orders.values() if o['id'] == r.url.path.split('/')[-1])
            if o['status'] in F.OVER: return httpx.Response(422, json={'message': 'order is already done'})
        return super().__call__(r)
s_ = lambda r: r


async def storm(seed, rough=1., money=False):
    """One day. Afterwards: the account holds exactly what the friend owns himself, and never more than all the money was at work."""
    g = random.Random(seed); names = [f'N{i}' for i in range(14)]; fresh_state = {**F.S, 'on': False, 'sell_all': False, 'day': '', 'base': 0., 'low': 0, 'halt': '', 'equity': 0., 'own': 0., 'trades': {}, 'done': [], 'last_error': '', 'last_look': 0, 'real': money}
    A = Rough(g, rough, equity=g.choice([60., 900.]) if money else 10000.); httpx.AsyncClient = lambda **kw: REAL(transport=httpx.MockTransport(A), **kw); app_lock.S['shut'] = True
    os.environ['FRIEND_REAL_MONEY'] = 'yes' if money else ''; F.S.clear(); F.S.update(json.loads(json.dumps(fresh_state))); F.save(); CLOCK[0] = datetime(2026, 12, 30, 10, 0, tzinfo=picker.N.NY).timestamp()
    b = Book(); A.px = {a: g.choice([4., 30., 100., 700.]) for a in names}; A.start = dict(A.px); own = [f'H{i}' for i in range(3)]; A.px.update({a: 50. for a in own}); A.start.update({a: 50. for a in own})
    for a in own: A.his[a] = A.pos[a] = float(g.randint(1, 9))
    F.start(); keep, hands, seats, dead = F.save, 0, [], 0; full = lambda: (_ for _ in ()).throw(OSError('disk full'))
    async def look():
        nonlocal dead
        F.save = full if g.random() < .03 * rough else keep
        try: await F.step(b)
        except Kill:                                                  # dead: what was only in memory is gone, 10 to 200 seconds later it is back
            dead += 1; F.save = keep; F.S.clear(); F.S.update(json.loads(json.dumps(fresh_state))); F.load(); CLOCK[0] += g.randint(10, 200)
        except Exception: pass
        F.save = keep; A.tick(); CLOCK[0] += 5
        for a in A.px: A.px[a] = round(A.px[a] * (1 + g.gauss(0, .002)), 4)
    crash = -9
    for i in range(70):
        live = [p for p in b.positions.values() if p.status == 'open']
        if g.random() < .25 and len(live) < 10:
            a = g.choice([a for a in names if a not in {p.asset for p in live}]); b.add(a, g.choice([1, 1, -1]), A.px[a], g.choice([.083, .05]))
        if live and not A.calm and g.random() < .12: g.choice(live).status = 'closed'
        if not A.calm and g.random() < .01: F.stop(sell_all=True)
        if not A.calm and g.random() < .01: crash = i; A.px.update({a: x * .95 for a, x in A.px.items()})      # a bad minute: the loss limit has to work
        if not F.S['on'] and g.random() < .1: F.start()
        if g.random() < .02: app_lock.S['shut'] = not app_lock.S['shut']
        quiet = lambda a: not any(o['symbol'] == a for o in A.slow) and not any(t['symbol'] == a and t['state'] != 'open' for t in F.S['trades'].values())
        if hands_on and g.random() < .05:                             # the friend trades his own names, or sells one of ours by hand
            a = g.choice(own); q = float(g.randint(-int(A.his.get(a, 0)), 4)); A.his[a] = A.his.get(a, 0) + q; A.pos[a] = A.pos.get(a, 0) + q
            if not A.pos[a]: del A.pos[a]
            mine = [t for t in F.S['trades'].values() if t['state'] == 'open' and quiet(t['symbol']) and not A.his.get(t['symbol'])]
            if mine and i - crash > 5 and A.stale is None and g.random() < .5 and not F.S['sell_all'] and all(p.status == 'open' for p in b.positions.values() if p.asset in {t['asset'] for t in mine}):
                a = g.choice(mine)['symbol']; A.pos.pop(a, None); hands += 1; A.calm = 6      # not in the same second as the bot itself: that race nobody can win
        await look()
    while A.calm: await look()
    if g.random() < .5: F.stop(sell_all=g.random() < .5)
    for p in b.positions.values(): p.status = 'closed'
    for _ in range(25): await look()
    A.rough = rough = 0
    for _ in range(90): await look()
    ours = {a: round(v - A.his.get(a, 0), 6) for a, v in A.pos.items() if abs(v - A.his.get(a, 0)) > 1e-6}; lost = [a for a, v in A.his.items() if abs(A.pos.get(a, 0) - v) > 1e-6]
    limit = min(50., A.eq) if money else A.eq; won = sum(x['usd'] for x in F.S['done']); exact = not hands and all(x['state'] == 'closed' or x['state'].startswith('left out') for x in F.S['done'])
    bad = [n for n, x in (('left over', ours), ('his shares gone', lost), ('still open', F.S['trades']), ('too much at work', A.most > limit * 1.03), ('money does not add up', exact and not hands_on and abs(won - A.cash) > .02)) if x]
    return bad, (seed, money, ours, lost, round(A.most, 2), round(won, 2), round(A.cash, 2)), (len(A.orders), dead, exact)
import json
hands_on = True


async def storms(a, z):
    global hands_on
    bad, n_o, n_d, n_e = [], 0, 0, 0
    for seed in range(a, z + 1):
        hands_on = seed % 2 == 0; x, info, (o, d, e) = await storm(seed, money=seed % 3 == 0); n_o += o; n_d += d; n_e += e; bad += [(x, info)] if x else []
    ok(f'{z - a + 1} storms, {n_o} orders, {n_d} crashes, {n_e} days where every cent can be checked: nothing left over, nothing of his touched, never too much at work', not bad, (len(bad), bad[:4]))
    return bad


if sys.argv[1:2] == ['storm']: asyncio.run(storms(*map(int, sys.argv[2:4]))); sys.exit(bool(n[1]))
asyncio.run(go())
