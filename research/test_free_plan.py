"""Railway's free plan (half a GB of memory, asleep after 5 silent minutes), offline: a working bot keeps the server awake, V2 can not knock the app over.
Usage: python research/test_free_plan.py"""
import asyncio, inspect, os, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/backend']; os.chdir(R + '/backend')
os.environ.update(DEEPSEEK_API_KEY='not-a-real-key-000', OPENAI_API_KEY=''); os.environ.pop('FROZEN_BOX', None)
import trade_ledger
T = tempfile.mkdtemp(); trade_ledger.STORAGE_DIR = T; trade_ledger.LEDGER_DIR = T + '/trades'
import httpx, main
from types import SimpleNamespace as NS
F = main.frozen_box; F._WANT_FILE = T + '/.frozen_wanted'
n = {'ok': 0, 'FAIL': 0}
def ok(name, good, note=''):
    n['ok' if good else 'FAIL'] += 1; print('PASS' if good else 'FAIL', name, note if not good else '')


def server(*files):
    """A server whose memory limit reads like this (one text for every place a limit can stand, None = no such file)."""
    F.LIMITS = []
    for i, text in enumerate(files):
        F.LIMITS.append(f'{T}/limit{i}')
        if text is None:
            if os.path.exists(F.LIMITS[i]): os.unlink(F.LIMITS[i])
        else: open(F.LIMITS[i], 'w').write(text)


async def go():
    # ── who keeps the server awake ──
    E, V = main.get_trading_engine(), main.get_v2_engine(); E.positions.clear(); V.positions.clear()
    bots = {'Night & Day': main.night_bot, 'Dip': main.dip_bot, 'Coin': main.coin_bot, 'Safe': main.carry_bot, 'Claude': main.claude_bot}
    ok('everything off, nothing open: the server may sleep', main._at_work() is False)
    for name, b in bots.items():
        b.S['enabled'] = True; a = main._at_work(); b.S['enabled'] = False; ok(f'{name} on: awake', a is True and main._at_work() is False)
    for name, s, k, v in (('AUTO waits for the market', main.auto.S, 'on', True), ('V3.5 on', main._autotrader, 'enabled', True), ('the BOT page on', main._autotrader_v2, 'enabled', True), ("the friend's connector on", main.friend.S, 'on', True),
                          ("a trade open at the friend's", main.friend.S, 'trades', {'x': 1}), ('a night trade open, bot off', main.night_bot.S, 'night', {'AAPL': {}}), ('a day trade open, bot off', main.night_bot.S, 'day', {'SPY': {}}),
                          ('the Dip bot holds something, bot off', main.dip_bot.S, 'positions', {'XLE': {}}), ('the Dip bot parked its cash, bot off', main.dip_bot.S, 'park', {'n': 1}), ('a coin is held, bot off', main.coin_bot.S, 'positions', {'SOL': {}}),
                          ('the Safe bot holds something, bot off', main.carry_bot.S, 'positions', {'ETH': {}}), ('Claude holds something, off', main.claude_bot.S, 'positions', {'NVDA': {}})):
        old = s[k]; s[k] = v; a = main._at_work(); s[k] = old; ok(name + ': awake', a is True and main._at_work() is False)
    for name, e in (("V3.5's", E), ("the BOT page's", V)):
        e.positions['x'] = NS(status='open'); a = main._at_work(); e.positions['x'] = NS(status='closed'); b = main._at_work(); e.positions.clear()
        ok(f'{name} last trade is still open: awake, closed: may sleep', a is True and b is False)

    # ── the sign of life ──
    asked, real = [], httpx.AsyncClient
    class Net:
        broken = False
        def __init__(self, **k): asked.append('timeout' if k.get('timeout') else 'NO TIMEOUT')
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, **k):
            asked.append(url)
            if Net.broken: raise httpx.ConnectError('no network')
    httpx.AsyncClient = Net
    async def run(s):
        asked.clear(); t = asyncio.create_task(main._stay_awake(.01)); await asyncio.sleep(s); alive = not t.done(); t.cancel(); return alive
    try:
        a = await run(.15); ok('all off: not one question leaves', a and not asked, asked[:3])
        main.auto.S['on'] = True
        a = await run(.15); ok('AUTO on: questions leave again and again, each with a time limit', a and sum(x.startswith('http') for x in asked) >= 4 and 'NO TIMEOUT' not in asked, asked[:3])
        Net.broken = True; a = await run(.15); ok('no network: it keeps trying', a and len(asked) >= 4)
        main.auto.S['on'] = False
    finally: httpx.AsyncClient = real
    pause = inspect.signature(main._stay_awake).parameters['pause'].default
    ok('at least every four minutes (Railway: asleep after five silent ones)', 60 <= pause <= 240, pause)
    ok('it starts with the app', '_stay_awake()' in inspect.getsource(main.startup))

    # ── V2 on a small server ──
    made = []; F._spawn = lambda: made.append(1)
    for name, files in (('the free plan', ('500000000\n',)), ('512 million bytes', ('512000000',)), ('an older kind of server', (None, '499998720\n'))):
        server(*files); made.clear(); F._set_wanted(False); said = F.why_not()
        good = await F.ensure_running(timeout=1)
        ok(f'{name}: V2 does not start, and it says why in plain words', good is False and not made and not F.wanted() and '1 GB' in said and ('500' in said or '512' in said), (good, made, said))
    server('500000000'); F._set_wanted(True); made.clear(); await F.start()
    ok('it was on when the app moved to the small server: it is not brought back, so nothing falls over again and again', not made and F.wanted())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='https://app.test', timeout=20) as c:
        a, b, s = (await c.post('/frozen/start')).json(), (await c.get('/frozen/status')).json(), (await c.get('/storage/status')).json()
        ok('the screen gets the reason', a['ok'] is False and '1 GB' in a.get('why', '') and '1 GB' in b.get('why', ''), (a, b))
        ok('and the size of the server can be read', s.get('server_mb') == 500, s.get('server_mb'))
        for name, files in (('1 GB, the old trial', ('1000000000',)), ('8 GB, the $5 plan', ('8000000000\n',)), ('no limit', ('max\n',)), ('a limit as large as the universe', (None, '9223372036854771712\n')), ('nothing to read', (None, None)), ('nonsense', ('abc',))):
            server(*files); made.clear(); said = F.why_not(); await F.start()
            ok(f'{name}: V2 works as before', said == '' and made == [1] and (await c.get('/frozen/status')).json().get('why') == '', (said, made))
    F._set_wanted(False)

    # ── memory runs out: the training goes, not the trading app ──
    p = subprocess.run([sys.executable, '-c', "import ml_trainer, os; ml_trainer.go_last(); print('AT', open('/proc/self/oom_score_adj').read().strip(), os.nice(0))"], cwd=R + '/backend', capture_output=True, text=True, timeout=60)
    ok('the training has the lowest priority and is the first to go when memory runs out', 'AT 1000 19' in p.stdout, (p.stdout + p.stderr)[-200:])

asyncio.run(go())
print(n['ok'], 'ok,', n['FAIL'], 'FAIL'); sys.exit(bool(n['FAIL']))
