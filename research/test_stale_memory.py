"""Out-of-date memory must never restart a bot; fresh memory must. Usage: python research/test_stale_memory.py"""
import json, os, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = '''
import sys, json, time, os
sys.path.insert(0, os.getcwd())
import main, trade_ledger
now = int(time.time()); gap = int(sys.argv[1])
main._autotrader["enabled"] = True
main.save_bot_state()
s = json.load(open(main._STATE_FILE)); s["saved_at"] = now - 20 * 3600; json.dump(s, open(main._STATE_FILE, "w"))
trade_ledger.read_all = lambda *a, **k: [{"box": "v35", "exit_time": now - 20 * 3600 + gap}]
main._autotrader["enabled"] = False
print("RESUME", main.load_bot_state()[0])
'''
bad = 0
for name, gap, want in [('trade closed 2h59m after the save (Dec 22 case)', 10740, False), ('closed 11 min after', 660, False),
                        ('closed 5 s after', 5, True), ('closed before the save', -3600, True)]:
    d = tempfile.mkdtemp(); shutil.copytree(os.path.join(R, 'backend'), d + '/backend', ignore=shutil.ignore_patterns('data', '__pycache__'))
    e = {**os.environ, 'DEEPSEEK_API_KEY': 'x', 'STORAGE_DIR': d + '/data'}
    o = subprocess.run([sys.executable, '-c', CODE, str(gap)], cwd=d + '/backend', env=e, capture_output=True, text=True)
    ok = f'RESUME {want}' in o.stdout; bad += not ok
    print('PASS' if ok else 'FAIL', name, '-> resume', want, '' if ok else o.stdout[-300:] + o.stderr[-500:])
    shutil.rmtree(d)
sys.exit(bad)
