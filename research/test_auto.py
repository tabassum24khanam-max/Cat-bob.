"""AUTO and Claude's own account, on a made-up day: no network, no AI.   python research/test_auto.py"""
import asyncio, os, sys, tempfile, time
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend')); os.environ['FROZEN_BOX'] = '0'
import trade_ledger
trade_ledger.STORAGE_DIR = T = tempfile.mkdtemp(); trade_ledger.LEDGER_DIR = T + '/trades'
import trading_engine, claude_bot as C, auto as A
BAD = 0
def ok(n, c, x=''):
    global BAD; BAD += not c; print('PASS' if c else 'FAIL', n, '' if c else x)
OPEN = {'NVDA': True, 'BTC': True, 'SPY': True}; PX = {'NVDA': 100.0, 'BTC': 50000.0, 'SPY': 700.0}; AS = list(PX)
trading_engine.MARKET_OPEN = lambda a: OPEN[a]
async def price(a): return {'price': PX[a]}
at = lambda s: datetime.strptime(s, '%Y-%m-%d %H:%M').replace(tzinfo=A.NY).timestamp()
class H:
    did, left, cash = [], 0, 100.0
    async def open_day(d): H.did.append('open')
    async def close_day(): H.did.append('close'); return H.left
    async def switch_off(): H.did.append('off')
    async def money(): return {'v35': H.cash}
async def go():
    o = lambda a, d, **k: C.trade([dict(asset=a, do=d, conf=60, why='test', **k)], AS, price)
    ok('switched off: no trade', not (await o('NVDA', 'LONG'))['ok'] and not C.S['positions'])
    C.start('d1'); await o('NVDA', 'LONG'); ok('buys at the server price', C.S['positions']['NVDA']['entry'] == 100 and C.view('NVDA') == 1, C.S)
    PX['NVDA'] = 101; r = await o('NVDA', 'SHORT'); ok('no second order within 10 minutes', r['refused'] and C.S['positions']['NVDA']['side'] == 1, r)
    await o('NVDA', 'HOLD'); ok('hold keeps it and does not reset the clock', C.S['positions']['NVDA']['side'] == 1 and C.S['last']['NVDA']['traded'] > 0)
    C.S['last']['NVDA']['traded'] = 0; r = await o('NVDA', 'SHORT'); ok('turning around: +1% on $10,000 less 0.05% fees = $95', abs(C.S['equity'] - 100095) < .01 and C.view('NVDA') == -1, (C.S['equity'], r))
    PX['NVDA'] = 103.1; await C.look(price); ok('stop at 2% against it, also for a down-bet', 'NVDA' not in C.S['positions'] and C.S['closed'][-1]['exit_reason'] == 'stop', C.S['positions'])
    ok('every closed trade is in the ledger', len([x for x in trade_ledger.read_all() if x['box'] == 'claude']) == 2)
    OPEN['SPY'] = False; r = await o('SPY', 'LONG'); ok('market closed: refused', r['refused'][0]['why'] == 'market closed'); OPEN['SPY'] = True
    r = await C.trade([dict(asset='DOGE', do='LONG'), dict(asset='BTC', do='ALL IN')], AS, price); ok('unknown orders refused', len(r['refused']) == 2)
    await o('BTC', 'LONG'); C.S['last']['BTC']['t'] -= 6000; ok('an old opinion is no vote', C.view('BTC') == 0)
    r = await o('SPY', 'LONG', size_pct=500); ok('a size of 500% becomes 20% of the account', abs(C.S['positions']['SPY']['size'] - C.worth() * .2) < 30, (r, C.S['positions']['SPY'])); await C.trade([dict(asset='SPY', do='OUT')], AS, price); C.S['last']['SPY']['traded'] = 0; await o('SPY', 'OUT')
    ok('a size that is no number is refused and changes nothing', (await o('SPY', 'LONG', size_pct='all'))['refused'] and 'SPY' not in C.S['positions']); C.S['positions'].pop('SPY', None); C.S['last'].pop('SPY', None)
    C.S['mark'] = ['d1', C.worth() + 2100]; r = await o('SPY', 'LONG'); ok('lost 2% today: nothing new', 'SPY' not in C.S['positions'] and 'lost 2%' in r['refused'][0]['why'], r)
    async def broken(a): raise RuntimeError('feed down')
    ok('a price that fails sells nothing at a wrong price', await C.sell_all(broken) == 1); ok('sells all at the end', await C.sell_all(price) == 0 and not C.S['positions'])
    e = C.S['equity']; C.S['equity'] = 0; C.load(); ok('memory survives a restart', C.S['equity'] == e and C.S['enabled'])
    s = lambda t: A.step(at(t), H)
    ok('AUTO off: nothing happens', await s('2026-12-23 10:00') == '' and not H.did); A.S['on'] = True
    ok('before the open nothing', await s('2026-12-23 09:29') == ''); ok('starts at the open, once', await s('2026-12-23 09:30') == 'open' and await s('2026-12-23 09:31') == '' and H.did == ['open'], H.did)
    H.cash = 130.0; ok('nothing at 15:54', await s('2026-12-23 15:54') == ''); H.left = 1; ok('sells at 15:55, tries again while something is left', await s('2026-12-23 15:55') == 'close' and await s('2026-12-23 15:56') == 'close')
    H.left = 0; await s('2026-12-23 15:57'); ok('then it is done, result saved once', await s('2026-12-23 15:58') == ''); ok('day result', A.S['days'] == [{'day': '2026-12-23', 'v35': 30.0, 'left_open': 0}] and A.S['closed'] == '2026-12-23', A.S)
    n = len(H.did); ok('night: nothing', await s('2026-12-23 20:00') == '' and len(H.did) == n)
    ok('Christmas Eve closes at 13:00', await s('2026-12-24 09:35') == 'open' and await s('2026-12-24 12:54') == '' and await s('2026-12-24 12:55') == 'close')
    ok('Christmas and the weekend: closed', await s('2026-12-25 11:00') == '' and await s('2026-12-26 11:00') == ''); ok('Monday it starts again', await s('2026-12-28 09:30') == 'open')
    ok('server slept through the close: off, no selling in a shut market', await s('2026-12-28 18:00') == 'late' and H.did[-1] == 'off' and await s('2026-12-28 18:01') == ''); ok('and the next day goes on', await s('2026-12-29 09:30') == 'open')
    A.S['on'] = False; A.load(); ok('AUTO survives a restart', A.S['on'] and A.S['opened'] == '2026-12-29')
from data_fetcher import fill_days
c = lambda t, p: dict(time=int(at(t)), open=p, high=p + 1, low=p - 1, close=p, volume=5)
D = [c('2026-12-18 09:30', 100), c('2026-12-21 09:30', 101)]; HR = [c('2026-12-18 15:30', 9), c('2026-12-21 10:30', 9), c('2026-12-22 09:30', 99), c('2026-12-22 15:30', 95)]; F = fill_days(D, HR)
ok('a missing last day is built from the hours, known days stay as they are', [x['close'] for x in F] == [100, 101, 95] and F[-1]['high'] == 100 and F[-1]['volume'] == 10 and fill_days(D, []) == D, F)
asyncio.run(go()); print('done,', BAD, 'FAIL'); sys.exit(BAD)
