"""
One lock for the whole app (asked for by the owner, 26 December 2026): strangers stay out, and nobody has to type a password.

The owner has one secret link:  <app>/in#<key>
  phone, laptop             open the link once and the browser is in for 400 days, counted again from every visit
  Claude in Chrome          works inside the owner's own Chrome, so it is in as soon as that Chrome is
  Claude with a cloud browser   opens the same link
  Claude chats and scripts  send the key as a header:  X-App-Key: <key>   (or Authorization: Bearer <key>)

Shut means: every page, number and button is closed for everybody without the key. Only somebody who has the key can shut or open the lock (home page, or POST /lock),
and it can only be shut after a browser has come in with the link, so the owner is never locked out.
This repo is public, so only the fingerprint of the key stands here. The key is 160 random bits: the fingerprint helps nobody to find it.
A browser never sends the part of a link after # to a server, so the key is in no log.
New key: put its fingerprint here, all old links and devices are out. Emergency exit: Railway variable APP_LOCK=off.
"""
import asyncio
import hashlib
import hmac
import json
import os
import time

import trade_ledger

KEY_HASH = 'c293a7804688c1513ae7ae613ce84127dbe289c34f40165216fbcbf17997d6e9'
COOKIE, LONG = 'um_key', 400 * 86400          # 400 days is the longest a browser allows
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'lock.json')
S = {'shut': False, 'since': 0, 'seen': {}}   # seen: which kinds of visitors have come in with the key, and when last
HOW = 'This app is locked. Send the key as a header, X-App-Key: <key>. The key is the part after # in the secret link of the owner.'


def load():
    try:
        d = json.load(open(FILE))
        S.update(shut=bool(d['shut']), since=int(d['since']), seen={str(k): int(v) for k, v in d['seen'].items()})
    except FileNotFoundError:
        pass
    except Exception as e:                    # open, not shut: the owner must never be locked out by a broken file
        print(f'LOCK: could not read the saved state, the lock is open: {e}')


def save():
    try:
        os.makedirs(os.path.dirname(FILE), exist_ok=True)
        with open(FILE + '.tmp', 'w') as f:
            json.dump(S, f)
        os.replace(FILE + '.tmp', FILE)
    except OSError as e:                      # a full disk must not stop the app
        print(f'LOCK: could not save: {e}')


def shut() -> bool:
    return bool(S['shut']) and os.environ.get('APP_LOCK', '').strip().lower() != 'off'


def right(key) -> bool:
    return bool(key) and hmac.compare_digest(hashlib.sha256(key.strip().encode('utf8', 'ignore')).hexdigest(), KEY_HASH)


def who(agent: str) -> str:
    return next((name for word, name in (('Android', 'Android phone'), ('iPhone', 'iPhone'), ('iPad', 'iPad'), ('Windows', 'Windows computer'), ('Macintosh', 'Mac'),
                                         ('CrOS', 'Chromebook'), ('Linux', 'Linux computer')) if word in agent), 'other browser')


def _seen(name):
    now = int(time.time())
    if now - S['seen'].get(name, 0) > 600:    # a page asks every few seconds: write it down every ten minutes
        S['seen'][name] = now
        save()


class Lock:
    """Stands in front of every page, number, button and websocket of the app, also of the V2 box behind /v2o."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] not in ('http', 'websocket'):
            return await self.app(scope, receive, send)
        h = {k.decode('latin1').lower(): v.decode('latin1') for k, v in scope['headers']}
        cookies = ';'.join(v.decode('latin1') for k, v in scope['headers'] if k.lower() == b'cookie')
        cookie = next((v.strip() for k, _, v in (c.partition('=') for c in cookies.split(';')) if k.strip() == COOKIE), '')
        bearer = h.get('authorization', '')
        header = h.get('x-app-key') or (bearer[7:] if bearer[:7].lower() == 'bearer ' else '')
        by = 'browser' if right(cookie) else 'key' if right(header) else None
        https = h.get('x-forwarded-proto', scope.get('scheme', '')).split(',')[0].strip() in ('https', 'wss')
        if by:
            _seen(who(h.get('user-agent', '')) if by == 'browser' else 'Claude chat')
        path, http = scope['path'].rstrip('/'), scope['type'] == 'http'
        if http and path == '/in':
            return await self._in(scope, receive, send, https)
        if not by and shut() and not (http and self._friend(scope['path'])):
            return await self._no(scope, receive, send, h)
        if http and path == '/lock':
            return await self._lock(scope, receive, send, by, f"{'https' if https else 'http'}://{h.get('host', '')}/in#{cookie if by == 'browser' else header}")
        if by != 'browser' or not http:
            return await self.app(scope, receive, send)

        async def longer(m):                  # every page that is opened starts the 400 days again
            if m['type'] == 'http.response.start' and any(k.lower() == b'content-type' and v.startswith(b'text/html') for k, v in m.get('headers', [])):
                m = {**m, 'headers': [*m['headers'], _cookie(cookie, https)]}
            await send(m)
        await self.app(scope, receive, longer)

    @staticmethod
    def _friend(path) -> bool:                # the friend's own page, with its own key: numbers and one stop button, nothing else
        import friend
        x = path.split('/')
        return len(x) in (3, 4) and x[:2] == ['', 'friend'] and x[3:] in ([], ['data'], ['stop']) and friend.right(x[2])

    async def _in(self, scope, receive, send, https):
        if scope['method'] != 'POST':
            return await _answer(send, 200, PAGE)
        try:
            key = str(json.loads(await _body(receive))['key']).split('#')[-1].strip()      # the bare key or the whole link
        except Exception:
            key = ''
        if right(key):
            return await _answer(send, 200, {'ok': True}, [_cookie(key, https)])
        await asyncio.sleep(.5)
        await _answer(send, 403, {'ok': False, 'say': 'That link is wrong or old.'})

    async def _lock(self, scope, receive, send, by, link):
        if scope['method'] != 'POST':
            return await _answer(send, 200, {'shut': shut(), 'in_by': by, **({'since': S['since'], 'seen': S['seen'], 'link': link} if by else {})})
        if not by:
            return await _answer(send, 401, {'ok': False, 'say': HOW})
        try:
            want = json.loads(await _body(receive))['shut']
            assert isinstance(want, bool)
        except Exception:
            return await _answer(send, 400, {'ok': False, 'say': 'expected {"shut": true} or {"shut": false}'})
        if want and not set(S['seen']) - {'Claude chat'}:
            return await _answer(send, 409, {'ok': False, 'say': 'Not shut: no browser has come in with the secret link yet, the owner would be locked out.'})
        S.update(shut=want, since=int(time.time()))
        save()
        print(f"LOCK: {'shut' if want else 'open'}")
        await _answer(send, 200, {'ok': True, 'shut': shut()})

    async def _no(self, scope, receive, send, h):
        if scope['type'] == 'websocket':
            await receive()
            return await send({'type': 'websocket.close', 'code': 4401})
        await _answer(send, 401, PAGE if scope['method'] in ('GET', 'HEAD') and 'text/html' in h.get('accept', '') else {'locked': True, 'say': HOW})


def _cookie(key, https):
    return b'set-cookie', f"{COOKIE}={key}; Max-Age={LONG}; Path=/; HttpOnly; SameSite=Lax{'; Secure' if https else ''}".encode()


async def _body(receive, most=2000) -> bytes:
    out, more = b'', True
    while more and len(out) <= most:
        m = await receive()
        if m['type'] != 'http.request':
            break
        out, more = out + m.get('body', b''), m.get('more_body', False)
    return out[:most]


async def _answer(send, status, what, more=()):
    page = isinstance(what, str)
    body = (what if page else json.dumps(what)).encode()
    await send({'type': 'http.response.start', 'status': status, 'headers': [
        (b'content-type', b'text/html; charset=utf-8' if page else b'application/json'), (b'content-length', str(len(body)).encode()),
        (b'cache-control', b'no-store'), (b'referrer-policy', b'no-referrer'), (b'x-robots-tag', b'noindex'), *more]})
    await send({'type': 'http.response.body', 'body': body})


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Locked</title>
<style>
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:#f5f6f8; color:#1b2330; font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; min-height:100vh; display:grid; place-items:center; padding:16px; }
  main { background:#fff; border:1px solid #e3e6eb; border-radius:14px; padding:24px; width:100%; max-width:420px; display:flex; flex-direction:column; gap:14px; }
  h1 { font-size:20px; } p { color:#5f6b7c; }
  form { display:flex; flex-direction:column; gap:10px; }
  input, button { font:inherit; min-height:48px; border-radius:11px; padding:10px 14px; }
  input { border:1px solid #c9ced6; } button { border:0; background:#1559c1; color:#fff; font-weight:700; cursor:pointer; }
</style></head>
<body><main><h1>Locked</h1><p id="say" role="status">Open your secret link once on this device, or paste it here.</p>
<form id="f"><input id="k" aria-label="Secret link" placeholder="Secret link" autocomplete="off" autocapitalize="off" spellcheck="false"><button>Open</button></form></main>
<script>
  const say = t => { document.getElementById('say').textContent = t; }, to = location.pathname.replace(/\\/$/, '') === '/in' ? '/home' : location.pathname + location.search;
  async function go(key) {
    say('Opening…');
    try {
      const r = await fetch('/in', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({key})});
      if (!r.ok) return say('That link is wrong or old.');
      if ((await (await fetch('/lock')).json()).in_by !== 'browser') return say('This browser does not keep cookies. Allow them for this page, then open the link again.');
      location.replace(to);
    } catch (e) { say('No connection. Open the link again.'); }
  }
  document.getElementById('f').onsubmit = e => { e.preventDefault(); go(document.getElementById('k').value); };
  if (location.hash.length > 1) go(location.hash.slice(1));
</script></body></html>
"""
