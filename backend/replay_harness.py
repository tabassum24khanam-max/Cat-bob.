"""Replay harness: runs the REAL _autotrader_loop + _trading_position_monitor on a
virtual clock with scripted AI results and scripted prices. No AI calls, no network.
usage: python ghost_replay.py <backend_dir> <out.json> [--control] [--days N] [--seed S]
"""
import sys, os, json, heapq, asyncio, random, time as _rt, math, types, tempfile

backend = os.path.abspath(sys.argv[1]); out_path = os.path.abspath(sys.argv[2])
CONTROL = '--control' in sys.argv
DAYS = float(sys.argv[sys.argv.index('--days') + 1]) if '--days' in sys.argv else 3
SEED = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1
FORCE = '--noforce' not in sys.argv
TRADE_SIZE = float(sys.argv[sys.argv.index('--size') + 1]) if '--size' in sys.argv else 0

os.environ['DEEPSEEK_API_KEY'] = 'dummy-not-a-key'
os.environ['DEEPSEEK_CHAT_URL'] = 'http://127.0.0.1:9/chat/completions'
os.environ['FROZEN_BOX'] = '0'
os.environ.pop('TELEGRAM_BOT_TOKEN', None)
scratch = tempfile.mkdtemp(prefix='ghostrun_')
os.chdir(backend); sys.path.insert(0, backend)

# hard guard: any real chat/completions call is a test failure
import httpx
_orig_post = httpx.AsyncClient.post
async def _guard(self, url, *a, **k):
    if 'chat/completions' in str(url):
        raise RuntimeError('REAL AI CALL ATTEMPTED')
    raise RuntimeError(f'network call blocked in test: {url}')
httpx.AsyncClient.post = _guard

T0 = 1796900000.0
class V: now = T0
class FakeTime:
    def time(self): return V.now
    def gmtime(self, t=None): return _rt.gmtime(V.now if t is None else t)
    def localtime(self, t=None): return _rt.localtime(V.now if t is None else t)
    def strftime(self, fmt, t=None): return _rt.strftime(fmt, t if t is not None else _rt.gmtime(V.now))
    def __getattr__(self, n): return getattr(_rt, n)
FT = FakeTime()

import main, trading_engine, trade_ledger, forensic_log
try:
    import ghost_lab
except ImportError:
    ghost_lab = None
trade_ledger.LEDGER_DIR = os.path.join(scratch, 'trades'); trade_ledger.USAGE_DIR = os.path.join(scratch, 'usage')
forensic_log._JSONL = os.path.join(scratch, 'forensic.jsonl')
main._STATE_DIR = scratch; main._STATE_FILE = os.path.join(scratch, 'bot_state.json')
for m in (main, trading_engine) + ((ghost_lab,) if ghost_lab else ()):
    m.time = FT

real_sleep = asyncio.sleep
waiters = []; seq = [0]
async def vsleep(s, *a, **k):
    fut = asyncio.get_running_loop().create_future(); seq[0] += 1
    heapq.heappush(waiters, (V.now + max(0.0, float(s)), seq[0], fut)); await fut
class AsyncioProxy:
    sleep = staticmethod(vsleep)
    def __getattr__(self, n): return getattr(asyncio, n)
main.asyncio = AsyncioProxy()

# ── scripted prices: per-asset random walk on a 30 s grid with drifting regimes ──
ASSETS = ['BTC', 'ETH', 'SOL']
BASE = {'BTC': 90000.0, 'ETH': 3000.0, 'SOL': 150.0}
STEPS = int(DAYS * 86400 / 30) + 4000
PX = {}
for i, a in enumerate(ASSETS):
    r = random.Random(SEED * 100 + i); p = BASE[a]; arr = []; drift = 0.0
    for k in range(STEPS):
        if k % 240 == 0: drift = r.gauss(0, 0.00025)
        p *= math.exp(drift + r.gauss(0, 0.0009)); arr.append(p)
    PX[a] = arr
def price_at(a):
    k = int((V.now - T0) // 30); return PX[a][min(k, STEPS - 1)]
async def fake_price(asset):
    return {'price': price_at(asset)} if asset in PX else {'price': 0}
main.fetch_current_price = fake_price

# ── scripted AI result per (asset, call#) ──
calls = {}
async def fake_run_prediction(req, worker, start_time, logs, slog):
    a = req.asset; n = calls.get(a, 0); calls[a] = n + 1
    r = random.Random(f'{SEED}-{a}-{n}')
    px = price_at(a); d = r.choice(['BUY', 'SELL']); kind = r.random()
    orig = None; unanimous = False
    if kind < 0.35:
        unanimous = True; conf = r.randint(58, 88)
    elif kind < 0.80:
        conf = r.randint(30, 66)
    elif kind < 0.95:
        orig = 'NO_TRADE'; conf = r.randint(45, 60)        # analyst fallback (judge abstained)
    else:
        return {'decision': 'NO_TRADE', 'confidence': 40, 'quant': {'direction': ''},
                'ind': {'cur': px, 'atr': px * 0.01, 'adx': 20}, 'pqs': {'score': 4},
                'ml': {'score': 50}, 'agent_model': 'deepseek'}
    return {'decision': d, 'confidence': conf, 'original_decision': orig,
            'genuine_unanimity': unanimous,
            'quant': {'direction': d, 'confidence': conf, 'stop_loss_pct': 2.0},
            'ind': {'cur': px, 'atr': px * r.uniform(0.004, 0.02), 'adx': r.uniform(10, 40),
                    'hurst_exp': r.uniform(0.35, 0.65), 'entropy_ratio': r.uniform(0.5, 0.95),
                    'bb_width': r.uniform(0.01, 0.06)},
            'pqs': {'score': r.randint(2, 9)}, 'ml': {'score': r.uniform(35, 65)},
            'regime': r.choice(['trend', 'chop']), 'agent_model': 'deepseek'}
main._run_prediction = fake_run_prediction
async def _noop(*a, **k): return None
async def _empty(*a, **k): return []
main.save_prediction = _noop
main.get_predictions = _empty
main.fetch_candles = _empty   # chop pre-check: no real network in the virtual clock

if CONTROL and ghost_lab:
    ghost_lab.GHOSTS['control'] = {'label': 'control', 'rule': 'same as main'}

async def run():
    req = main.AutotraderStartRequest(assets=ASSETS, interval_minutes=60, starting_equity=10000,
                                      trade_size=TRADE_SIZE, force_trade=FORCE, pipeline_version=3,
                                      ai_mode='full', compare_mode=False)
    res = await main.autotrader_start(req)
    assert res['ok'], res
    mon = asyncio.get_running_loop().create_task(main._trading_position_monitor())
    gmon = asyncio.get_running_loop().create_task(main._ghost_monitor()) if hasattr(main, '_ghost_monitor') else None
    until = T0 + DAYS * 86400
    while V.now < until:
        for _ in range(300): await real_sleep(0)
        if not waiters: break
        t, _, fut = heapq.heappop(waiters); V.now = max(V.now, t)
        if not fut.done(): fut.set_result(None)
    main._autotrader['enabled'] = False
    eng = main.get_trading_engine()
    def tl(e): return [{k: t[k] for k in ('asset', 'direction', 'entry', 'exit', 'pnl', 'reason', 'ts')} for t in e._trade_log]
    def op(e): return [{k: getattr(p, k) for k in ('asset', 'direction', 'entry_price', 'size', 'entry_time', 'stop_loss', 'take_profit')}
                       for p in e.positions.values() if p.status == 'open']
    out = {'main': {'trades': tl(eng), 'open': op(eng), 'equity': round(eng._equity, 6)},
           'calls': calls, 'cycles': main._autotrader['total_cycles']}
    if ghost_lab:
        out['ghosts'] = {n: {'trades': tl(ghost_lab.book(n)), 'open': op(ghost_lab.book(n)),
                             'equity': ghost_lab.book(n)._equity,
                             'positions_all': [{k: getattr(p, k) for k in ('asset', 'direction', 'entry_price', 'entry_time', 'entry_confidence', 'fast_lock_pct', 'fee_aware_be')}
                                               for p in ghost_lab.book(n).positions.values()]}
                         for n in ghost_lab.GHOSTS}
        out['report'] = await ghost_lab.report_all(eng, fake_price)
        # persistence round trip
        main.save_bot_state()
        before = ghost_lab.dump(main._pos_asdict)
        ghost_lab.reset_all(1)
        main.load_bot_state()
        after = ghost_lab.dump(main._pos_asdict)
        out['persist_ok'] = json.dumps(before, sort_keys=True, default=str) == json.dumps(after, sort_keys=True, default=str)
    errs = [e for e in forensic_log.get_events(100000) if e.get('type') == 'error']
    out['errors'] = [str(e)[:200] for e in errs][:20]
    out['events'] = {}
    for e in forensic_log.get_events(100000):
        out['events'][e.get('type')] = out['events'].get(e.get('type'), 0) + 1
    json.dump(out, open(out_path, 'w'), indent=1, default=str)
    print('done', out_path, 'cycles', out['cycles'], 'main trades', len(out['main']['trades']),
          'ghosts', {n: len(g['trades']) for n, g in out.get('ghosts', {}).items()})
    mon.cancel()

asyncio.run(run())
