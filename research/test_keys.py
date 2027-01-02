"""The keys of the app (.env.example, backend/config.py), offline: the names are on GitHub, the values never, and the app says which one is missing.
Usage: python research/test_keys.py"""
import asyncio, json, os, re, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n = {'ok': 0, 'FAIL': 0}
def ok(name, good, note=''):
    n['ok' if good else 'FAIL'] += 1; print('PASS' if good else 'FAIL', name, note if not good else '')
git = lambda *a: subprocess.run(['git', '-C', R, *a], capture_output=True, text=True)
FOUR = ['DEEPSEEK_API_KEY', 'FINNHUB_API_KEY', 'FRED_API_KEY', 'OPENAI_API_KEY']

# one app in a process of its own, with exactly the variables given: what does it say at the start and on the home page?
APP = r'''
import asyncio, json, os, sys, tempfile
sys.path[:0] = [os.getcwd()]
import trade_ledger
T = tempfile.mkdtemp(); trade_ledger.STORAGE_DIR = T; trade_ledger.LEDGER_DIR = T + '/trades'
import config, httpx, main
async def go():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='https://app.test', timeout=20) as c:
        a = await c.get('/storage/status'); h = await c.get('/home')
    print('ANSWER' + json.dumps({'status': a.json(), 'home': h.status_code, 'seen': {k: getattr(config, k) for k in config.KEYS}, 'log': main.say_missing_keys(), 'v2': {k: main.frozen_box._frozen_env().get(k) for k in config.KEYS}}))
asyncio.run(go())
'''


def app(**keys):
    env = {k: v for k, v in os.environ.items() if k not in FOUR} | keys | {'FROZEN_BOX': '0', 'PYTHONDONTWRITEBYTECODE': '1'}
    p = subprocess.run([sys.executable, '-c', APP], cwd=R + '/backend', env=env, capture_output=True, text=True, timeout=90)
    got = [x for x in p.stdout.splitlines() if x.startswith('ANSWER')]
    return json.loads(got[0][6:]) if got else {'broken': (p.stdout + p.stderr)[-600:]}


text = open(R + '/.env.example').read() if os.path.exists(R + '/.env.example') else ''
names = re.findall(r'^([A-Z][A-Z0-9_]*)=(.*)$', text, re.M)
ok('.env.example stands where Railway looks for it, with the four names', sorted(k for k, _ in names) == FOUR, names)
ok('and no value behind any of them', names and all(v.strip() == '' for _, v in names))
ok('it goes to GitHub', git('ls-files', '--error-unmatch', '.env.example').returncode == 0 or git('check-ignore', '.env.example').returncode == 1)
ok('a real .env never does, whatever it is called', all(git('check-ignore', f).returncode == 0 for f in ('.env', 'backend/.env', '.env.local', '.env.production', 'backend/.env.railway')))
ok('no .env was ever saved in git', not git('log', '--all', '--format=%h', '--', '.env', 'backend/.env', '.env.local', '.env.production').stdout.strip())
SHAPE = r'sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[ps]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|xox[bp]-[\w-]{20,}|AIza[\w-]{30,}|[0-9]{8,10}:AA[\w-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY'
NEXT_TO = r'(DEEPSEEK|FINNHUB|FRED|OPENAI|ALPACA|TELEGRAM|EXAM|REDDIT|ETHERSCAN)[A-Z_]*(KEY|SECRET|TOKEN)["\']?\s*[:=]\s*["\']?[A-Za-z0-9_-]{16,}'
bad = []
for f in git('ls-files').stdout.splitlines():
    try: t = open(os.path.join(R, f), encoding='utf-8').read()
    except Exception: continue
    bad += [f'{f}: {m.group(0)[:12]}…' for m in re.finditer(SHAPE + '|' + NEXT_TO, t) if not re.search(r'not-a-real|dummy|example', m.group(0))]
ok('no real key in any file of the repo', not bad, bad[:5])

none = app(); s = none.get('status', {}); told = ' '.join(s.get('problems', []))
ok('without any key the app starts all the same', none.get('home') == 200, none.get('broken'))
ok('and names each missing one on the home page, with the place where it goes', all(k in told for k in FOUR[:3]) and 'Variables' in told and s.get('missing_keys') == FOUR, told)
ok('the spare AI is only a note, no alarm', 'OPENAI_API_KEY' not in told and 'OPENAI_API_KEY' in ' '.join(s.get('notes', [])), s.get('notes'))
ok('the log of Railway names them too', all(k in (none.get('log') or '') for k in FOUR), none.get('log'))
secret = {k: f'real-{i}-value-nobody-may-see' for i, k in enumerate(FOUR)}
full = app(**secret); s = full.get('status', {})
ok('with all four it says nothing about keys', s.get('missing_keys') == [] and 'KEY' not in ' '.join([*s.get('problems', []), *s.get('notes', [])]) and not full.get('log'), full.get('broken') or s)
ok('and never shows a value', s and not any(v in json.dumps(full['status']) for v in secret.values()))
one = app(**{**secret, 'FINNHUB_API_KEY': '   '}); s = one.get('status', {})
ok('one forgotten, or filled with blanks: exactly that one is named', s.get('missing_keys') == ['FINNHUB_API_KEY'] and 'FINNHUB_API_KEY' in ' '.join(s.get('problems', [])) and 'DEEPSEEK' not in ' '.join(s.get('problems', [])), one.get('broken') or s.get('problems'))
messy = app(**{**secret, 'DEEPSEEK_API_KEY': ' "abc-def-123"\n', 'FRED_API_KEY': "'xyz789' "})
for who, k in (('the app', messy.get('seen', {})), ('V2', messy.get('v2', {}))):
    ok(f'pasted with quotes, blanks or a line break: {who} gets it clean', k.get('DEEPSEEK_API_KEY') == 'abc-def-123' and k.get('FRED_API_KEY') == 'xyz789', k)
print(n['ok'], 'ok,', n['FAIL'], 'FAIL'); sys.exit(bool(n['FAIL']))
