"""The lock of the app (backend/app_lock.py), offline: who gets in and who does not, on every address the real app has.
Usage: python research/test_lock.py"""
import asyncio, hashlib, json, os, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/backend']; os.chdir(R + '/backend')
os.environ.update(DEEPSEEK_API_KEY='dummy', DEEPSEEK_CHAT_URL='http://127.0.0.1:9/x', OPENAI_API_KEY='')
import trade_ledger
T = tempfile.mkdtemp(); trade_ledger.STORAGE_DIR = T; trade_ledger.LEDGER_DIR = T + '/trades'
import app_lock as L, httpx, main
KEY = 'abcdefghijklmnopqrstuvwxyz234567'; REAL = L.KEY_HASH; L.KEY_HASH = hashlib.sha256(KEY.encode()).hexdigest(); L.FILE = T + '/lock.json'
L.S.update(shut=False, since=0, seen={})
n = {'ok': 0, 'FAIL': 0}
def ok(name, good, note=''):
    n['ok' if good else 'FAIL'] += 1; print('PASS' if good else 'FAIL', name, note if not good else '')
PHONE = {'user-agent': 'Mozilla/5.0 (Linux; Android 14) Chrome/140 Mobile', 'accept': 'text/html'}; LAPTOP = {'user-agent': 'Mozilla/5.0 (Windows NT 10.0) Chrome/140', 'accept': 'text/html'}
new = lambda **h: httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='https://app.test', headers=h, timeout=20)
code = lambda r: r.status_code


async def everything(c):
    """Every address and button of the app, asked without executing anything: the lock has to answer before the app does."""
    bad, count = [], 0
    for r in main.app.routes:
        path = __import__('re').sub(r'\{[^}]*\}', 'x', getattr(r, 'path', '')) or '/'
        for m in sorted(getattr(r, 'methods', None) or ['GET']):
            if path in ('/ws', '/in'): continue
            a = await c.request(m, '/static/home.html' if path == '/static' else path, json={} if m == 'POST' else None); count += 1
            if code(a) != 401 or b'equity' in a.content or (m != 'HEAD' and a.headers.get('content-type', '').startswith('application/json') and not a.json().get('locked')): bad.append((m, path, code(a)))
    return count, bad


async def ws(headers=()):
    out = []
    async def receive(): return {'type': 'websocket.connect'} if not out else {'type': 'websocket.disconnect', 'code': 1000}
    async def send(m): out.append(m['type'])
    try: await asyncio.wait_for(main.app({'type': 'websocket', 'path': '/ws', 'raw_path': b'/ws', 'query_string': b'', 'headers': list(headers), 'subprotocols': [], 'scheme': 'wss', 'client': ('1.1.1.1', 1), 'server': ('app.test', 443), 'root_path': '', 'asgi': {'version': '3.0'}}, receive, send), 5)
    except Exception: pass
    return out[:1]


async def go():
    ok('the real fingerprint is one', len(REAL) == 64 and int(REAL, 16) > 0)
    async with new(**LAPTOP) as stranger, new(**PHONE) as phone, new(**LAPTOP) as laptop, new(**{'x-app-key': KEY}) as chat, new(authorization='Bearer ' + KEY) as chat2, new(**{'x-app-key': 'x' * 32}) as wrong:
        # 1. open: nothing changes for anybody
        ok('open: a stranger sees the app as before', code(await stranger.get('/home')) == 200 and code(await stranger.get('/auto/status')) == 200)
        d = (await stranger.get('/lock')).json(); ok('open: a stranger learns nothing about the key', d == {'shut': False, 'in_by': None}, d)
        ok('a stranger cannot shut it', code(await stranger.post('/lock', json={'shut': True})) == 401 and not L.S['shut'])
        ok('a wrong key cannot shut it', code(await wrong.post('/lock', json={'shut': True})) == 401 and not L.S['shut'])
        a = await chat.post('/lock', json={'shut': True}); ok('not shut before a browser of the owner is in', code(a) == 409 and not L.S['shut'], a.text)
        # 2. everybody comes in while it is still open
        a = await stranger.post('/in', json={'key': 'guess'}); ok('a wrong link does not open', code(a) == 403 and 'set-cookie' not in a.headers)
        for bad in ({}, [], 'x', {'key': None}, {'key': ''}): ok(f'nonsense {bad} does not open', code(await stranger.post('/in', json=bad)) == 403)
        a = await phone.post('/in', json={'key': f'https://app.test/in#{KEY}'}); c = a.headers.get('set-cookie', '')
        ok('the phone opens the whole link', code(a) == 200 and KEY in c, a.text); ok('the cookie is kept long and hidden from scripts', all(x in c for x in ('Max-Age=34560000', 'HttpOnly', 'Secure', 'SameSite=Lax', 'Path=/')), c)
        a = await laptop.post('/in', json={'key': f'  {KEY}\n'}); ok('the laptop pastes the bare key', code(a) == 200)
        ok('phone and laptop are known as browsers', (await phone.get('/lock')).json()['in_by'] == (await laptop.get('/lock')).json()['in_by'] == 'browser')
        ok('a chat is known by its header, both kinds', (await chat.get('/lock')).json()['in_by'] == (await chat2.get('/lock')).json()['in_by'] == 'key')
        d = (await phone.get('/lock')).json(); ok('the phone can show its link again', d['link'] == f'https://app.test/in#{KEY}', d); ok('who came in is written down', set(d['seen']) == {'Android phone', 'Windows computer', 'Claude chat'}, d)
        ok('still open for a stranger', code(await stranger.get('/home')) == 200)
        # 3. shut
        ok('nonsense does not shut it', [code(await phone.post('/lock', json=x)) for x in ({}, {'shut': 'yes'}, [])] == [400] * 3 and not L.S['shut'])
        a = await chat.post('/lock', json={'shut': True}); ok('shut by a chat with the key', a.json() == {'ok': True, 'shut': True}, a.text)
        a = await stranger.get('/home'); ok('a stranger gets only the lock page', code(a) == 401 and 'Locked' in a.text and not any(w in a.text for w in ('ULTRAMAX', 'V3.5', 'Night', 'equity', KEY, L.KEY_HASH)))
        ok('no search engine, no copy kept', a.headers['x-robots-tag'] == 'noindex' and a.headers['cache-control'] == 'no-store')
        for name, c in (('a stranger', stranger), ('a wrong key', wrong)):
            count, bad = await everything(c); ok(f'{name} is stopped at every address', count > 100 and not bad, (count, bad[:5]))
        print(f'     ({count} addresses and buttons asked)')
        ok('a stranger without a browser is told why', (await new().get('/auto/status')).json()['locked'] is True)
        ok('a stranger gets no websocket, a chat does', (await ws())[0] == 'websocket.close' and (await ws([(b'x-app-key', KEY.encode())]))[0] == 'websocket.accept')
        for name, c in (('phone', phone), ('laptop', laptop), ('chat', chat), ('chat with Bearer', chat2)):
            ok(f'{name} is in: page, numbers, details', [code(await c.get(p)) for p in ('/home', '/bot', '/bot2', '/', '/app.js', '/auto/status', '/claude/status', '/claude/brief', '/picks/status', '/ai/cost', '/static/home.html')] == [200] * 11)
        ok('every page starts the 400 days again', KEY in (await phone.get('/home')).headers.get('set-cookie', '') and 'set-cookie' not in (await phone.get('/auto/status')).headers and 'set-cookie' not in (await chat.get('/home')).headers)
        ok('a button works for the phone', code(await phone.post('/ai/mode', json={'mode': 'efficient'})) == 200)
        ok('an old cookie does not open', code(await new(cookie=f'{L.COOKIE}={"y" * 32}').get('/auto/status')) == 401); ok('the cookie is found between others', code(await new(cookie=f'a=1; b="x;y"; {L.COOKIE}={KEY}; c').get('/auto/status')) == 200)
        ok('the lock page itself opens for a new device', code(await stranger.get('/in')) == 200 and code(await stranger.get('/in/')) == 200)
        import friend; friend.VIEW_HASH = hashlib.sha256(b'v' * 32).hexdigest(); V = '/friend/' + 'v' * 32
        ok('the friend sees the own page and numbers, also while shut', [code(await stranger.get(V + x)) for x in ('', '/data')] == [200, 200] and code(await stranger.post(V + '/stop')) == 200)
        ok('the friend key opens nothing else', [code(await stranger.get(x)) for x in (V + '/x', V + '/data/x', '/friend/' + 'w' * 32, '/friend/' + 'w' * 32 + '/data', '/broker/status', '/home')] == [401] * 6 and code(await new(**{'x-app-key': 'v' * 32}).post('/broker/start')) == 401)
        # 4. restart, emergency exit, broken file, off, new key
        L.S.update(shut=False, since=0, seen={}); L.load(); ok('still shut after a restart', L.shut() and code(await stranger.get('/home')) == 401 and code(await phone.get('/home')) == 200)
        os.environ['APP_LOCK'] = 'off'; ok('emergency exit: APP_LOCK=off', code(await stranger.get('/home')) == 200); del os.environ['APP_LOCK']; ok('shut again without it', code(await stranger.get('/home')) == 401)
        save, L.FILE = L.FILE, '/proc/nowhere/lock.json'; L.S['seen'].clear(); ok('a full disk does not stop the app', code(await phone.get('/home')) == 200); L.FILE = save
        for text in ('{"shut": tr', '[]', '{"shut": true, "since": 1, "seen": null}'):
            open(L.FILE, 'w').write(text); L.S.update(shut=False, since=0, seen={}); L.load(); ok(f'broken file {text[:14]}: open, the app works', not L.shut() and code(await phone.get('/home')) == 200)
        await phone.get('/home'); await phone.post('/lock', json={'shut': True}); ok('the phone can shut it', code(await stranger.get('/home')) == 401)
        a = await phone.post('/lock', json={'shut': False}); ok('and take it off', a.json() == {'ok': True, 'shut': False} and code(await stranger.get('/home')) == 200 and json.load(open(L.FILE))['shut'] is False)
        await phone.post('/lock', json={'shut': True}); L.KEY_HASH = hashlib.sha256(b'new key').hexdigest(); ok('a new key: all old devices are out', [code(await c.get('/home')) for c in (phone, laptop, chat, chat2)] == [401] * 4)

asyncio.run(go())
print(f"\n{n['ok']} ok, {n['FAIL']} FAIL"); os._exit(1 if n['FAIL'] else 0)
