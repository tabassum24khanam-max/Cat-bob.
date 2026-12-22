"""A trade closed while the bot is OFF must stay closed after a restart. Usage: python research/test_close_survives_restart.py"""
import os, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = '''
import sys, os, asyncio, json; sys.path.insert(0, os.getcwd())
import main, trade_ledger, ghost_lab
e = main.get_trading_engine()
'''
A = PRE + '''
async def go():
    e._equity = 1000.0
    for a in ("BTC", "SPY"): await e.open_position(a, "SELL", 100.0, 100.0)
    g = ghost_lab.book("fastlock"); await g.open_position("ETH", "BUY", 100.0, 100.0)
    main.save_bot_state()                       # last save: everything open
    saver = asyncio.create_task(main._state_saver()) if SAVER else None
    if SAVER: await asyncio.sleep(0.1)
    for b, a, px in ((e, "BTC", 90.0), (g, "ETH", 110.0)):
        p = [p for p in b.positions.values() if p.asset == a][0]; await b.close_position(p.id, px, "take_profit")
    if SAVER: await asyncio.sleep(11)
    print("EQ", round(e._equity, 2), round(g._equity, 2), "SAVED_OPEN", sum(p["status"] == "open" for p in json.load(open(main._STATE_FILE))["engine"]["positions"]))
asyncio.run(go())
'''
B = PRE + '''
main.load_bot_state(); e = main.get_trading_engine(); g = ghost_lab.book("fastlock")
o = lambda b: sorted(p.asset for p in b.positions.values() if p.status == "open")
print("EQ", round(e._equity, 2), round(g._equity, 2), o(e), o(g), e.counters["n"], round(e.daily_pnl, 2), len(trade_ledger.read_all()))
'''
bad = 0
for name, saver in (('crash before the save', False), ('saved within seconds', True)):
    d = tempfile.mkdtemp(); shutil.copytree(os.path.join(R, 'backend'), d + '/backend', ignore=shutil.ignore_patterns('data', '__pycache__'))
    env = {**os.environ, 'DEEPSEEK_API_KEY': 'x'}; out = []
    for code in (f'SAVER = {saver}\n' + A, B, B):
        r = subprocess.run([sys.executable, '-c', code], cwd=d + '/backend', env=env, capture_output=True, text=True)
        out.append(next((l for l in r.stdout.splitlines() if l.startswith('EQ')), r.stdout[-300:] + r.stderr[-600:]))
    eq = ' '.join(out[0].split()[:3]); ok = out[1].startswith(eq + " ['SPY'] [] 1 ") and out[1] == out[2] and out[1].endswith(' 2') and (not saver or out[0].endswith('SAVED_OPEN 1'))
    bad += not ok; print('PASS' if ok else 'FAIL', name, '|', ' || '.join(out)); shutil.rmtree(d)
sys.exit(bad)
