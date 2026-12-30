"""V3.5's picks: the rule on 20 real days of the research, then whole trading days on a made-up market through the real main.py. No network, no AI money, fake clock.
python research/test_picker.py [day] [switches] [trouble] [broken] [waiting] [twins] [claude]"""
import asyncio, json, os, re, shutil, sys, tempfile, time
from datetime import datetime, timedelta
from email.utils import formatdate
from urllib.parse import unquote_plus

HERE = os.path.dirname(os.path.abspath(__file__)); T = tempfile.mkdtemp()
shutil.copytree(HERE + '/../backend', T + '/backend', ignore=shutil.ignore_patterns('data', '__pycache__'))
os.chdir(T + '/backend'); sys.path.insert(0, T + '/backend')
os.environ.update(DEEPSEEK_API_KEY='not-a-real-key-000', OPENAI_API_KEY='', AI_DAILY_CAP_USD='0', FROZEN_BOX='0'); os.environ.pop('TELEGRAM_BOT_TOKEN', None)
import httpx, numpy as np

OK = BAD = 0
def check(name, cond, more=''):
    global OK, BAD
    OK, BAD = OK + bool(cond), BAD + (not cond); print(('ok   ' if cond else 'FAIL ') + name + (f'   [{str(more)[:600]}]' if not cond else ''))

CLOCK = {'t': 1.79e9}; REAL = time.time; time.time = lambda: CLOCK['t']
import main, night_bot as N, picker as P, pick_news, votes, trade_ledger, claude_bot, claude_menu, rounds
from us_calendar import closes_at
main._STATE_DIR = trade_ledger.STORAGE_DIR; main._STATE_FILE = os.path.join(main._STATE_DIR, 'bot_state.json')
assert trade_ledger.STORAGE_DIR.startswith(T) or not os.path.isdir('/data'), 'never test on the real memory'

# ── 1. the rule: the same picks as the research on 20 real days, every half hour ──
G = np.load(HERE + '/picks_golden.npz'); same = 0
for d in range(int(G['d'].max()) + 1):
    held, got = {}, []
    for k in range(8):
        m = (G['d'] == d) & (G['k'] == k); line = {str(t): (float(p), .0004 + .01 / float(b), float(dn)) for t, p, b, dn in zip(G['t'][m], G['p'][m], G['b'][m], G['dn'][m])}
        sell, buy = P.choose(line, held, k == 0)
        got += [(a, s, held.pop((s, a)), k) for s, a in sell]; held.update(dict.fromkeys(buy, k))
    got += [(a, s, k, 99) for (s, a), k in held.items()]
    w = G['want'][:, 0] == d; same += sorted(got) == sorted((str(t), int(r[3]), int(r[1]), int(r[2])) for t, r in zip(G['want_t'][w], G['want'][w]))
check('20 days of the research: same picks, same half hours', same == 20, same)
L = {'A': (.02, .001, 0.), 'B': (.01, .001, 0.), 'C': (.0005, .001, 0.), 'D': (-.02, .001, -.12), 'E': (-.01, .001, 0.)}
check('too small = left out. No down-bet on something that already fell 10%', P.choose(L, {}, True) == ([], [(1, 'A'), (1, 'B'), (-1, 'E')]), P.choose(L, {}, True))
check('a blocked name is left out, a held one is not bought twice', P.choose(L, {(1, 'B'): 1}, True, {(1, 'A'), (-1, 'A')}) == ([], [(-1, 'E')]))
check('later looks need 4 times the cost', P.choose({'A': (.0039, .001, 0.), 'B': (.0041, .001, 0.)}, {}, False) == ([], [(1, 'B')]))

# never two bets that undo each other: by the last 60 days, for young funds by the company behind them
_r = np.random.default_rng(3); _m = _r.normal(0, .04, 71); bars = lambda m, n=71: {'days': [f'd{i:03}' for i in range(71)][-n:], 'o': np.full(n, 100.), 'c': 100. * (1 + m[-n:])}
B = {'X2': bars(_m), 'XM2': bars(-_m + _r.normal(0, .001, 71)), 'Z': bars(_r.normal(0, .04, 71)), 'Y2': bars(_m, 20), 'YM2': bars(-_m, 20), 'V': bars(_r.normal(0, .04, 71))}; nm = {a: {'name': n} for a, n in (('Y2', 'Tradr 2X Long SNDK Daily ETF'), ('YM2', 'Tradr 2X Short SNDK Daily ETF'), ('X2', 'Some Fund'), ('XM2', 'Other Fund'), ('Z', 'Z Fund'), ('V', 'V Fund'))}
clear = lambda l, held=(), first=True, out=(): P.choose_clear({a: (f, .001, 0.) for a, f in l.items()}, held, first, out, B, nm)
check('up on x2 and up on x-2 of the same thing: only the stronger one', clear({'X2': .02, 'XM2': .015, 'Z': .01}) == ([], [(1, 'X2'), (1, 'Z')], ['XM2']), clear({'X2': .02, 'XM2': .015, 'Z': .01}))
check('down on both (24 December, SNXX and SNDQ): the same', clear({'X2': -.02, 'XM2': -.025}) == ([], [(-1, 'XM2')], ['X2']), clear({'X2': -.02, 'XM2': -.025}))
check('up on x2 and down on x-2 is one bet twice, that is allowed', clear({'X2': .02, 'XM2': -.015}) == ([], [(1, 'X2'), (-1, 'XM2')], []))
check('young funds: known by the company behind them', clear({'Y2': -.02, 'YM2': -.015, 'V': -.01}) == ([], [(-1, 'Y2'), (-1, 'V')], ['YM2']) and clear({'Y2': -.02, 'YM2': .015})[2] == [], clear({'Y2': -.02, 'YM2': -.015, 'V': -.01}))
check('what is held stays, the new one has to wait', clear({'X2': .02, 'XM2': .006, 'Z': .01}, {(1, 'XM2'): 1}, False) == ([], [(1, 'Z')], ['X2']), clear({'X2': .02, 'XM2': .006, 'Z': .01}, {(1, 'XM2'): 1}, False))
many = {f'M{i}': .03 - i / 1000 for i in range(8)}; B.update({a: bars(_r.normal(0, .04, 71)) for a in many}); B['M1'] = bars(-_m); B['M0'] = bars(_m); B['M5'] = bars(-_m); nm.update({a: {'name': a} for a in many})
check('the next in line takes the free place, five stay five', clear(many) == ([], [(1, f'M{i}') for i in (0, 2, 3, 4, 6)], ['M1', 'M5']), clear(many))

# ── 2. a made-up market ──
rng = np.random.default_rng(11); CAL, d = [], datetime(2025, 9, 1)
while len(CAL) < 335:
    if closes_at(d.strftime('%Y-%m-%d')) or d.year < 2026 and d.weekday() < 5: CAL.append(d.strftime('%Y-%m-%d'))
    d += timedelta(days=1)
KIND = ['Direxion Daily Semiconductor Bull 3X Shares', 'ProShares UltraPro Short QQQ', 'GraniteShares 2x Long NVDA Daily ETF', 'Direxion Daily TSLA Bull 2X Shares', 'VanEck Junior Gold Miners ETF', 'iShares Silver Trust Something',
        'Direxion Daily Biotech Bear 3X Shares', 'ProShares Ultra Bitcoin ETF', 'State Street SPDR S&P Regional Banking ETF', 'iShares 20+ Year Treasury Bond Something']
STOCKS = [a for a in sorted(P.LISTED)][:60]; NAMES = [f'F{i}' for i in range(80)] + ['GLD', 'TLT'] + STOCKS + [f'S{i}' for i in range(220)]; LONG = {a: KIND[int(a[1:]) % 10] if a[0] == 'F' and a[1:].isdigit() else a + ' Company' for a in NAMES}
FUND = {a for a in NAMES if a[0] == 'F' and a[1:].isdigit()} | {'GLD', 'TLT'}; J = {a: j for j, a in enumerate(NAMES)}; K = len(CAL)
wild = np.where([a in FUND or a in STOCKS for a in NAMES], .035, .015); gap, body = rng.normal(0, .5, (K, len(NAMES))) * wild, rng.normal(0, 1, (K, len(NAMES))) * wild
Op, Cl = np.zeros((K, len(NAMES))), np.zeros((K, len(NAMES))); last = rng.uniform(20, 300, len(NAMES))
for i in range(K):
    Op[i] = last * (1 + gap[i]); Cl[i] = Op[i] * (1 + body[i]); last = np.clip(Cl[i], 15, 900)
VOL = rng.uniform(3e6, 9e6, (K, len(NAMES))); PUSH, AGE, LAST, DOWN, AI, NET, ASKED = {}, {}, {}, set(), {'say': {}, 'dead': False}, {'n': 0, 'down': False, 'slow': 0.}, []; BUSY = []

def ny(day, hm, s=0): return datetime.fromisoformat(day).replace(hour=int(hm[:2]), minute=int(hm[3:5]), second=s, tzinfo=N.NY).timestamp()
def price(a, t):
    x = datetime.fromtimestamp(t, N.NY); i = CAL.index(x.strftime('%Y-%m-%d')); m = x.hour * 60 + x.minute + x.second / 60
    k = min(1, max(0, (m - 570) / ((closes_at(CAL[i]) or 960) - 570))); return float(Op[i, J[a]] * (1 + body[i, J[a]] * k) * PUSH.get(a, 1.))
def yahoo(req):
    if P._looking: BUSY.append(CLOCK['t'])
    NET['n'] += 1; CLOCK['t'] += NET['slow']; p, q, t = req.url.path, req.url.params, CLOCK['t']; x = datetime.fromtimestamp(t, N.NY); today, m = x.strftime('%Y-%m-%d'), x.hour * 60 + x.minute
    if NET['down']: return httpx.Response(404 if 'chart' in p else 503)
    if 'spark' in p:
        return httpx.Response(200, json={'spark': {'result': [{'symbol': a, 'response': [{'meta': {'regularMarketPrice': price(a, t), 'regularMarketTime': int(LAST.get(a) or t - AGE.get(a, 1)), 'regularMarketVolume': int(VOL[CAL.index(today), J[a]] * .3), 'longName': LONG[a]}}]}
                                                              for a in q['symbols'].split(',') if a in J and a not in DOWN and today in CAL and m >= 570]}})
    a = p.split('/')[-1]
    if a not in J: return httpx.Response(404)
    i = max(k for k, d in enumerate(CAL) if d < today or d == today and m >= 570); w = range(max(0, i - 270), i + 1); j = J[a]; c = [float(Cl[k, j]) for k in w]
    if CAL[i] == today and m < (closes_at(today) or 960): c[-1] = price(a, t)
    o = [float(Op[k, j]) for k in w]
    return httpx.Response(200, json={'chart': {'result': [{'meta': {'instrumentType': 'ETF' if a in FUND else 'EQUITY', 'regularMarketPrice': c[-1], 'regularMarketTime': int(min(t, ny(CAL[i], '16:00')))}, 'timestamp': [int(ny(CAL[k], '09:30')) for k in w],
        'indicators': {'quote': [{'open': o, 'high': [max(u, v) * 1.002 for u, v in zip(o, c)], 'low': [min(u, v) * .998 for u, v in zip(o, c)], 'close': c, 'volume': [int(VOL[k, j]) for k in w]}]}}]}})
def answer(req):
    u = str(req.url)
    if 'finance.yahoo.com' in u and 'rss' not in u: return yahoo(req)
    if 'news.google' in u:
        what = re.sub(r'"| when:\w+| OR .*', '', unquote_plus(req.url.params['q'])).strip(); return httpx.Response(200, text=f'<rss><channel><item><title>{what} in focus while traders wait - Reuters</title><pubDate>{formatdate(CLOCK["t"] - 3600)}</pubDate></item></channel></rss>')
    if 'deepseek' in u:
        text = json.loads(req.content)['messages'][-1]['content']; names = re.findall(r'^(\S+) .*\| the bet wins when', text, re.M); ASKED.append((CLOCK['t'], names, text))
        if AI['dead']: return httpx.Response(503)
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({a: {'danger': 'none', 'view': 'none', 'why': 'nothing special', **AI['say'].get(a, {})} for a in names})}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 900, 'completion_tokens': 200}})
    return httpx.Response(503)
_init = httpx.AsyncClient.__init__
def init(self, *a, **k): k.update(transport=httpx.MockTransport(answer), verify=False); _init(self, *a, **k)      # verify: nothing to verify here, and loading the certificates costs time
httpx.AsyncClient.__init__ = init
_sleep = asyncio.sleep
async def no_wait(s, *a):
    CLOCK['t'] += s if s < 60 else 0; await _sleep(0)
N.NAMES, N.SP500, N.VOLATILE = NAMES, [], []
async def newcomers(today): N.S['extra_day'] = today
N.newcomers = newcomers
main._tengine.MARKET_OPEN = lambda a: True
LOOP = asyncio.new_event_loop(); do = LOOP.run_until_complete; H = main._PickHands; E = main.get_trading_engine; TOLD = []
import telegram_bot
async def tell(text, *a, **k): TOLD.append(text)
telegram_bot.send_message = tell

async def _run(day, a, b):
    """The clock of the server from a to b: does what is due, sleeps as long as it says."""
    asyncio.sleep = no_wait; CLOCK['t'] = CLOCK['t'] if 0 <= CLOCK['t'] - ny(day, a) < 120 else ny(day, a); end, n = ny(day, b), 0
    try:
        while CLOCK['t'] < end:
            n += 1
            try: w = await P.step(CLOCK['t'], H)
            except Exception as x: P.S['last_error'] = str(x); w = 15
            CLOCK['t'] += min(w, max(.01, end - CLOCK['t'])); await _sleep(0)
    finally: asyncio.sleep = _sleep
    return n
run = lambda day, a, b: do(_run(day, a, b))
def fresh(on=True):
    e = E(); e.positions.clear(); e._equity = 1e6; e.daily_pnl = 0.; e._trade_log.clear(); P.reset(); N.SHARED.clear(); pick_news._stories.clear(); PUSH.clear(); AGE.clear(); LAST.clear(); DOWN.clear(); ASKED.clear(); TOLD.clear(); AI.update(say={}, dead=False); NET.update(down=False, slow=0.)
    shutil.rmtree(trade_ledger.LEDGER_DIR, ignore_errors=True); trade_ledger._seen.clear(); main._autotrader.update(enabled=on, picks=True, assets=[], pipeline_version=3, ai_mode='efficient', _mtm_pause_until=0, status='sleeping' if on else 'stopped')
ledger = lambda: [r for r in trade_ledger.read_all() if r['box'] == 'v35' and r.get('kind') == 'pick']
opened = lambda: P.picks(E())
D = CAL.index('2026-10-05'); d0, d1, d2, d3 = CAL[D:D + 4]

def day():
    fresh(False); run(d0, '09:20', '16:30'); check('switched off: reads nothing, buys nothing, asks nobody', not opened() and not NET['n'] and not ASKED and not ledger())
    fresh(); NET['slow'] = .15; n = run(d0, '09:20', '10:00'); X = NET['n']; NET['slow'] = .02; check('before 10:00 everything is read once, nothing is bought', not opened() and N.SHARED['day'] == d0 and X < 460, X)
    A0 = [(x, len(y)) for x, y, _ in ASKED]; check('the news of the likely picks is read before the look, in one question', len(ASKED) == 1 and 10 <= A0[0][1] <= 14 and A0[0][0] < ny(d0, '10:00'), A0)
    NET['slow'] = 0.; run(d0, '10:00', '10:01'); O = opened(); t0 = O[0].entry_time if O else 0
    check('10:00:03 five up and five down', len(O) == 10 and sum(P.side_of(p) for p in O) == 0 and ny(d0, '10:00', 3) <= t0 <= ny(d0, '10:00', 6), [(p.asset, p.direction, p.entry_time - ny(d0, '10:00')) for p in O])
    check('while it looks, the page says so', BUSY and min(BUSY) >= ny(d0, '10:00') and P.status(E())['looking'] is False, BUSY[:3])
    check('only funds and stocks of the app, no gold, silver or government bonds', all((p.asset in FUND or p.asset in STOCKS) and p.asset not in ('GLD', 'TLT') and int(p.asset[1:] if p.asset[1:].isdigit() else 0) % 10 not in (4, 5, 9) for p in O), [p.asset for p in O])
    book, now, line = do(P.read_line(d0, 1)); order = sorted(line, key=lambda a: -(line[a][0] - line[a][1])); low = [a for a in sorted(line, key=lambda a: -(-line[a][0] - line[a][1])) if line[a][2] > N.NO_SHORT]
    check('they really are the two ends of the line', {p.asset for p in O if p.direction == 'BUY'} == set(order[:5]) and {p.asset for p in O if p.direction == 'SELL'} == set(low[:5]), (order[:6], low[:6], [(p.asset, p.direction) for p in O]))
    check('bought at the price of that second, own cost: 0.04% and a cent a share', all(abs(p.entry_price / price(p.asset, t0) - 1) < 1e-4 and abs(p.fee_bps - (4 + 100 / p.entry_price)) < .01 for p in O), [(p.asset, p.entry_price, price(p.asset, t0)) for p in O])
    sw = N.together([p.asset for p in O], [P.side_of(p) for p in O], 'day', book); check('same money in each, sized by how wild they are together, at most 8.3% of the account', len({p.size for p in O}) == 1 and abs(O[0].size - min(1e6 * min(1, .15 / sw) / 10, 83000)) < 1, (O[0].size, sw))
    check('the stop stands 12% away and nothing takes a win early', all(abs(p.stop_loss / p.entry_price - (.88 if p.direction == 'BUY' else 1.12)) < 1e-4 and not p.take_profit for p in O))
    s = do(main.autotrader_status()); json.dumps(s, default=str); q = s['picks']; check('the page gets everything in plain words', s['picks_on'] and len(q['open']) == 10 and all(r['bet'] and bool(r['fund']) == (r['asset'] in FUND) for r in q['open']) and q['next'] == ny(d0, '10:30') and 'V3.5 PICKS' in TOLD[0], (q['open'][:2], q['next'], TOLD))
    check('the old AI path does not touch the picks', main._ai_trades(E()) == [] and do(E().check_all_positions(main.fetch_current_price)) == [])
    run(d0, '10:01', '15:49'); F = {}; twice = [(a, x - F[a]) for x, b, _ in ASKED for a in b if a in F or F.update({a: x})]
    check('later the AI is asked only about new names, and again only when its answer is over 90 minutes old', len(ASKED) <= 9 and all(s > 5400 for _, s in twice) and sum(len(b) for _, b, _ in ASKED[1:]) <= 12, [(x - t0, b) for x, b, _ in ASKED])
    check('the last look is at 13:30', P.S['look'] == 7 and P.S['last']['t'] < ny(d0, '13:31') and P.status(E())['next'] == ny(d1, '10:00'), (P.S['look'], P.S['last']))
    O = [p for p in P.picks(E(), False)]; still = {p.asset: p for p in O if p.status == 'open'}; usual = lambda a: float(np.std(Cl[D - 20:D, J[a]] / Cl[D - 21:D - 1, J[a]] - 1, ddof=1)); far = {a for a, p in still.items() if P.side_of(p) * (price(a, ny(d0, '15:50', 3)) / Cl[D - 1, J[a]] - 1) > .5 * usual(a)}
    run(d0, '15:49', '15:51'); R = lambda: {r['asset']: r for r in ledger() if r['exit_reason'] == 'end_of_day'}; right = lambda a, hm, sec: abs(R()[a]['pnl_pct_net'] / 100 - (P.side_of(still[a]) * (price(a, ny(d0, hm, sec)) / still[a].entry_price - 1) - still[a].fee_bps / 1e4)) < 3e-5
    check('15:50 everything is out, at the price of now, costs taken off, except what ran our way by more than half of its usual day', 0 < len(far) < len(still) and {p.asset for p in opened()} == far and set(R()) == set(still) - far and all(right(a, '15:50', 3) for a in set(still) - far), (far, {p.asset for p in opened()}))
    P.save(); P.load(); run(d0, '15:51', '15:58'); check('these stay, also after a restart', {p.asset for p in opened()} == far and not any('day over' in x for x in TOLD)); run(d0, '15:58', '15:59'); check('90 seconds before the close they are out too', not opened() and set(R()) == set(still) and all(right(a, '15:58', 30) for a in far), [(a, R().get(a)) for a in far])
    check('the money moved by exactly that', abs(E()._equity - 1e6 - sum(p.pnl for p in O)) < .1 and len(ledger()) == len(O) and P.S['total']['trades'] == len(O) and abs(P.S['own'][-1] - sum(p.pnl / p.size for p in O) / 10) < 1e-9, (E()._equity, P.S['total']))
    check('the evening message', 'day over' in TOLD[-1], TOLD[-1:]); n = NET['n']; run(d0, '15:59', '23:59'); check('and then it sleeps', NET['n'] == n and not opened(), NET['n'] - n)
    run(d1, '00:00', '10:01'); check('next morning again', len(opened()) == 10 and all(P.day_of(p.entry_time) == d1 for p in opened()) and all(P.day_of(p.entry_time) >= d0 for p in P.picks(E(), False)))

def switches():      # STOP, START, cash out, half day, the AI
    fresh(); run(d1, '09:20', '10:20'); do(main.autotrader_stop()); n = len(P.picks(E(), False)); run(d1, '10:20', '15:49'); check('after STOP: nothing new, the open ones stay', len(P.picks(E(), False)) == n and len(opened()) == 10); run(d1, '15:49', '15:59'); check('and are sold before the close all the same', not opened())
    fresh(False); run(d2, '09:20', '11:17'); check('still off', not opened()); r = do(main.autotrader_start(main.AutotraderStartRequest(assets=['NVDA', 'TSLA'], starting_equity=1e6))); main._autotrader['_run_generation'] += 1
    check('START with stocks only: they are all in the line already, no AI analysis of their own', r['ok'] and r['assets'] == [] and r['picks'], r); run(d2, '11:17', '11:19'); check('started late: picks right away', len(opened()) == 10 and P.S['look'] == 2, (len(opened()), P.S['look']))
    ids = {p.id for p in opened()}; r = do(main.autotrader_start(main.AutotraderStartRequest(assets=[], starting_equity=1e6))); main._autotrader['_run_generation'] += 1; check('START again keeps the picks', {p.id for p in opened()} == ids); check('the old way still works', do(main.autotrader_start(main.AutotraderStartRequest(assets=['NVDA'], picks=False)))['assets'] == ['NVDA'] and not main._picks_on() and not do(main.autotrader_start(main.AutotraderStartRequest(assets=[], picks=False)))['ok']); main._autotrader['_run_generation'] += 1; main._autotrader['picks'] = True
    E()._equity = 1e6; w = [p for p in opened() if P.gain(p, P.price_of(p)) + p.fee_bps / 1e4 > 0]; r = do(main.autotrader_cashout_winners()); check('take only the winners', r['winners_closed'] == len(w) and len(opened()) == 10 - len(w), r); r = do(main.autotrader_cashout()); check('cash out: everything sold at the newest price', not opened() and len(r['closed']) == 10 - len(w) and not main._autotrader['enabled'], r)
    run(d2, '11:19', '11:25'); check('and nothing comes back while it is off', not opened()); do(main.autotrader_start(main.AutotraderStartRequest(assets=[], starting_equity=1e6))); main._autotrader['_run_generation'] += 1; run(d2, '11:25', '11:27'); check('START after a cash out: ten new picks right away', len(opened()) == 10, len(opened()))
    fresh(); h = CAL[CAL.index('2026-11-27')]; run(h, '09:20', '12:49'); n = P.S['look']; run(h, '12:49', '12:51'); left = {p.id for p in opened()}; run(h, '12:51', '12:59'); check('half day: last look 10:30, out at 12:50 and 12:58:30', n == 1 and left == set(P.S['runs']) and len(left) < 10 and not opened() and len(ledger()) >= 10, (n, len(left), len(opened())))
    fresh(); AI['dead'] = True; run(d0, '09:20', '10:01'); check('the AI does not answer: the picks go on without it', len(opened()) == 10 and all(p.ai_mode == 'none' for p in opened()))
    fresh(); main._autotrader['ai_mode'] = 'off'; run(d0, '09:20', '10:01'); check('AI switched off: not asked, picks go on', len(opened()) == 10 and not ASKED); base = {(p.asset, p.direction) for p in opened()}
    bad = next(p.asset for p in opened() if p.direction == 'BUY'); good = next(p.asset for p in opened() if p.direction == 'SELL'); fresh(); AI['say'] = {bad: {'danger': 'buyout', 'why': 'offer on the table'}, good: {'view': 'up', 'why': 'strong orders'}}; run(d0, '09:20', '10:01')
    check('a buyout: that pick is stopped, the next best takes its place, nothing else changes', len(opened()) == 10 and bad not in {p.asset for p in opened()} and base - {(p.asset, p.direction) for p in opened()} == {(bad, 'BUY')} and P.S['stopped_by_ai'][-1]['asset'] == bad, [(p.asset, p.direction) for p in opened()])
    check('its opinion alone changes no size yet', len({p.size for p in opened()}) == 1); votes.S['days'].pop('picks_news', None); run(d0, '10:01', '15:59'); x = P.S['stopped_by_ai'][-1]; v = votes.S['days'].get('picks_news')
    up = 1 if pick_news.about(good, LONG[good])['x'] > 0 else -1; check('in the evening the opinion gets its mark and the stopped pick shows what it would have made', v and v[d0][0] == 1 and v[d0][1] == int(up * body[D, J[good]] > 0) and 'would' in x and (x['would'] > -.2) == (body[D, J[bad]] > 0), (v, x, body[D, J[good]], up))

def trouble():
    fresh(); run(d0, '09:20', '10:02'); a = opened()[0]; k = P.side_of(a); PUSH[a.asset] = 1 - k * .14; do(P.step(CLOCK['t'], H)); PUSH.clear(); CLOCK['t'] += 30; do(P.step(CLOCK['t'], H)); check('one wrong quote does not sell', a.status == 'open'); PUSH[a.asset] = 1 - k * .14; run(d0, '10:03', '10:05')
    check('14% against it, twice: the 12% stop sells', a.status == 'closed' and ledger()[-1]['exit_reason'] == 'stop' and len(opened()) == 9, ledger()[-1:]); PUSH[a.asset] = 1.; run(d0, '10:05', '14:00'); check('and it does not come back today', a.asset not in {p.asset for p in opened()})
    fresh(); run(d0, '09:20', '10:02'); [PUSH.update({p.asset: 1 - P.side_of(p) * .11}) for p in opened()]; run(d0, '10:02', '10:04'); check('everything 11% against it: over 5% of the account gone, all out', not opened() and all(r['exit_reason'] == 'bad_day' for r in ledger()), (P.today_result(E()), len(opened()))); PUSH.clear(); n = len(P.picks(E(), False)); run(d0, '10:04', '15:59'); check('nothing new that day', len(P.picks(E(), False)) == n); run(d1, '09:20', '10:01'); check('tomorrow again', len(opened()) == 10)
    fresh(); run(d0, '09:20', '15:49'); O = {p.asset: p for p in opened()}; a = list(O)[0]; AGE[a] = 3000; run(d0, '15:49', '16:10'); check('halted at 15:50: nobody could sell it, the other nine are out', [p.asset for p in opened()] == [a]); run(d0, '16:10', '16:25'); check('it gets the official closing price', not opened() and abs(ledger()[-1]['exit_price'] / Cl[D, J[a]] - 1) < 1e-9 and ledger()[-1]['exit_reason'] == 'close', ledger()[-1:])
    fresh(); run(d0, '09:20', '15:00'); O = [p.asset for p in opened()]; CLOCK['t'] = ny(d1, '09:00'); run(d1, '09:00', '09:05'); check('server down over the close: sold at the close of their own day', not opened() and all(abs(r['exit_price'] / Cl[D, J[r['asset']]] - 1) < 1e-9 for r in ledger()[-len(O):]) and P.S['days'][-1]['day'] == d0, ledger()[-1:]); run(d1, '09:05', '10:01'); check('and the new day is normal', len(opened()) == 10 and all(P.day_of(p.entry_time) == d1 for p in opened()))

    fresh(); run(d0, '09:20', '15:51'); far = opened(); H_ = main._Hands; left = do(H_.close_day()); check('AUTO at 15:55 leaves alone what may still run, and counts it as open', far and left == len(far) and {p.id for p in opened()} == {p.id for p in far} and not main._autotrader['enabled'], (left, len(far)))
    a = far[0]; PUSH[a.asset] = 1 - P.side_of(a) * .2; run(d0, '15:51', '15:54'); check('its 12% stop works in these minutes too', a.status == 'closed' and ledger()[-1]['exit_reason'] == 'stop' and len(opened()) == len(far) - 1, ledger()[-1:]); PUSH.clear(); CLOCK['t'] = ny(d0, '15:58', 40); do(H_.close_day()); check('and at the very end AUTO sells what is left', not opened())
    fresh(); run(d0, '09:20', '15:49'); P.S['before'] = {}; run(d0, '15:49', '15:51'); check('yesterday\'s price not known: sold at 15:50 as before', not opened())

def broken():      # restart, Yahoo down, prices missing
    fresh(); run(d0, '09:20', '11:40'); H.save(); P.save(); want = {(p.id, p.size) for p in opened()}; look = P.S['look']; eq = E()._equity; E().positions.clear(); E()._equity = 5; P.PX.clear(); P.S.update(day='', look=-1, use=0., last={}); N.SHARED.clear(); main.load_bot_state(); P.load()
    check('restart in the middle of the day: everything is back', {(p.id, p.size) for p in opened()} == want and P.S['look'] == look and E()._equity == eq and all(p.kind == 'pick' and p.fee_bps for p in opened())); run(d0, '11:40', '11:59'); check('nothing is bought twice', {(p.id, p.size) for p in opened()} == want and P.S['look'] == look); run(d0, '11:59', '15:59'); check('and the day ends normally', not opened())
    fresh(); NET['down'] = True; run(d0, '09:20', '10:19'); check('Yahoo is down: no picks, the problem is shown', not opened() and P.S['last_error'], P.S['last_error']); NET['down'] = False; run(d0, '10:19', '10:29'); check('it comes back: picks are made then', len(opened()) == 10 and not P.S['last_error'], (len(opened()), P.S['last_error']))
    fresh(); DOWN.update(NAMES[::3]); run(d0, '09:20', '10:05'); check('a third of the prices is missing: better no picks than wrong ones', not opened() and 'prices could be read' in P.S['last_error'], P.S['last_error'])
    fresh(); run(d0, '09:20', '10:02'); main._autotrader['_mtm_pause_until'] = CLOCK['t'] + 1e5; n = len(P.picks(E(), False)); run(d0, '10:02', '13:59'); check('account brake on: no new picks', len(P.picks(E(), False)) == n and not H.on())

def waiting():      # names that trade only now and then
    slow = lambda: (fresh(), run(d0, '09:20', '10:00'), LAST.update({'x': next(iter(P.S['ai']))}), LAST.update({LAST['x']: ny(d0, '09:59', 50)}), run(d0, '10:00', '10:04'), LAST.pop('x'))[-1]
    a = slow(); q = P.status(E()); check('nobody trades it: the other nine are bought within seconds, the page says what is still missing', len(opened()) == 9 and max(p.entry_time for p in opened()) <= ny(d0, '10:00', 15) and a not in {p.asset for p in opened()} and len(q['waiting']) == 1 and a in q['waiting'][0] and not q['left_out'], (a, q['waiting'], q['last_error']))
    LAST.pop(a); PUSH[a] = 1.01; run(d0, '10:04', '10:05'); w = next((p for p in opened() if p.asset == a), None); check('then somebody does: bought at that price, not at the old one', w and len(opened()) == 10 and w.entry_time >= ny(d0, '10:04') and abs(w.entry_price / price(a, w.entry_time) - 1) < 1e-4 and not P.S['wait'] and w.size == opened()[0].size, w)
    a = slow(); run(d0, '10:04', '10:12'); check('nobody for ten minutes: the place stays empty and the page says so', len(opened()) == 9 and not P.S['wait'] and P.status(E())['left_out'] == [a] and not P.S['last_error'], (P.S['wait'], P.status(E())['left_out'])); run(d0, '10:12', '15:59'); check('and the day ends normally', not opened() and P.S['done'])
    a = slow(); PUSH[a] = 1.07; LAST.pop(a); run(d0, '10:04', '10:05'); check('it jumped 7% since the choice: left out', len(opened()) == 9 and P.S['last']['left_out'] == [a])
    a = slow(); do(main.autotrader_stop()); LAST.pop(a); run(d0, '10:04', '10:06'); check('STOP while it waits: not bought any more', len(opened()) == 9 and not P.S['wait'])
    a = slow(); do(main.autotrader_cashout()); do(main.autotrader_start(main.AutotraderStartRequest(assets=[], starting_equity=1e6))); main._autotrader['_run_generation'] += 1; LAST.pop(a); run(d0, '10:04', '10:06'); check('cash out and START while it waits: ten new picks, none twice', len(opened()) == 10 and len({p.asset for p in opened()}) == 10 and not P.S['wait'])
    a = slow(); H.save(); P.save(); n = {p.id for p in opened()}; E().positions.clear(); P.PX.clear(); P.S.update(day='', look=-1, wait=[], last={}); main.load_bot_state(); P.load(); LAST.pop(a); run(d0, '10:04', '10:06'); check('restart while it waits: bought afterwards, nothing twice', len(opened()) == 10 and n < {p.id for p in opened()} and a in {p.asset for p in opened()})
    fresh(); run(d0, '09:20', '10:02'); o = opened()[0]; k = P.side_of(o); b = next(x for x in P.S['last']['top'][0 if k > 0 else 1] + sorted(FUND) if x not in {p.asset for p in opened()}); t = CLOCK['t']; LAST[b] = t - 60
    P.S['wait'] = [{'side': k, 'asset': b, 'since': int(t), 'seen': price(b, t), 'out': o.asset, 'expected_pct': 1, 'cost_pct': .1, 'today_pct': 0, 'look': 0}]; run(d0, '10:02', '10:03'); check('a swap waits for the new one, the old one stays until then', o.status == 'open' and len(opened()) == 10 and P.S['wait'])
    AGE[o.asset] = 3000; LAST.pop(b); W = [dict(x) for x in P.S['wait']]; run(d0, '10:03', '10:04'); check('the old one is halted: no swap', o.status == 'open' and b not in {p.asset for p in opened()} and not P.S['wait'])
    AGE.pop(o.asset); P.S['wait'] = [{**W[0], 'since': int(CLOCK['t'])}]; run(d0, '10:04', '10:05'); check('both trade: the old one is sold and the new one bought at the same moment', o.status == 'closed' and ledger()[-1]['exit_reason'] == 'swapped' and b in {p.asset for p in opened()} and len(opened()) == 10 and abs(o.exit_time - next(p for p in opened() if p.asset == b).entry_time) <= 1, (ledger()[-1:], b))

def twins():       # the same through a whole look: the two strongest ups are made opposites
    fresh(); run(d0, '09:20', '09:59'); book, now, line = do(P.read_line(d0, 1)); a, b = [n for n in sorted(line, key=lambda n: -(line[n][0] - line[n][1]))][:2]; real = N.likeness
    def like(names, book):
        C = real(names, book)
        if a in names and b in names: C[names.index(a), names.index(b)] = C[names.index(b), names.index(a)] = -.99
        return C
    N.likeness = like; run(d0, '10:00', '10:01'); up = [p.asset for p in opened() if p.direction == 'BUY']; st = P.status(E()); check('two opposites at the top: the stronger is bought, the other left out, still five up and five down', len(opened()) == 10 and len(up) == 5 and a in up and b not in up and st['twins'] == [b], (a, b, up, st['twins']))
    n = len(ledger()); run(d0, '10:01', '12:01'); check('later looks do not let it in either', all(p.asset != b or p.direction != 'BUY' for p in opened() + [type('x', (), {'asset': r['asset'], 'direction': 'BUY' if r['side'] == 'LONG' else 'SELL'}) for r in ledger()]), [r['asset'] for r in ledger()]); N.likeness = real

def claude():      # thinks for itself about the same names
    C, M = claude_bot, claude_menu; M.BASE, M.QUIET = NAMES, 0.; M.T.update(day='', early=False, names={}, last={}, now={}, at=0, error=''); C.S.update(enabled=True, equity=1e5, positions={}, closed=[], last={}, mark=['x', 1e5]); fresh()
    main.fetch_candles = lambda a, iv, n: _sleep(0, [{'time': int(CLOCK['t']) - 60 * i, 'close': 100. + i} for i in range(n, 0, -1)]); brief = lambda ask='': do(main.claude_brief(ask)); W = sorted({a for a in FUND if int(a[1:] if a[1:].isdigit() else 4) % 10 not in (4, 5, 9)} | set(STOCKS))
    CLOCK['t'] = ny(d0, '09:20'); b = brief(); check('before the open there is nothing for Claude', b['assets'] == [] and 'Do nothing' in b['say'], b)
    CLOCK['t'] = ny(d0, '09:35'); n = NET['n']; b = brief(); L = b['menu']; check('at 9:35 the whole menu is there, long before the first look of V3.5', len(L) >= 40 and b['assets'] == [] and set(M.T['names']) >= set(W) - set(list(P.S['what'])) and P.S['look'] == -1 and M.T['early'], (len(L), b.get('problem'), len(M.T['names'])))
    check('one short line for each thing, wildest first, its own moves, no opinion of V3.5', all(re.fullmatch(r'.+: [+-][\d.]+ today \([\d.]+ usual days\)(, [+-][\d.]+ since the open)?(, [+-][\d.]+ since the last brief)?, [+-][\d.]+ in 5 days, [+-][\d.]+ in 20 \| .+', x) for x in L) and [float(re.search(r'\((.+?) usual', x).group(1)) for x in L] == sorted((float(re.search(r'\((.+?) usual', x).group(1)) for x in L), reverse=True) and len(json.dumps(L)) < 12000 and not re.search('pick|expected|forecast', json.dumps(L)), L[:3])
    x = next(x for x in L if x.startswith('chip makers')); m = float(re.search(r': ([+-][\d.]+) today', x).group(1)); f = x.split('| ')[1].split(',')[0].split(' ')[0]; i = CAL.index(d0); check('a 3x fund is shown as the move of the thing itself', '3x' in x and abs(m - 100 * (price(f, CLOCK['t']) / Cl[i - 1, J[f]] - 1) / 3) < .06, (x, f))
    CLOCK['t'] = ny(d0, '10:05'); k = NET['n']; b = brief(); check('read again once after 9:50, and what moved since the last brief', not M.T['early'] and 'since the last brief' in b['menu'][0] and NET['n'] - k > 200, (NET['n'] - k, b['menu'][:1])); k = NET['n']; brief(); check('after that only the prices of now', NET['n'] - k < 40, NET['n'] - k)
    a, s2, y = f, STOCKS[0], next(z for z in W if z[0] == 'F' and z[1:].isdigit() and int(z[1:]) % 10 == 1); b = brief(f'{a.lower()}, {s2} {y},S5,NOPE'); r = {q['asset']: q for q in b['assets']}
    check('asked for details: the thing behind it, news, prices, cost, stop and biggest size', list(r) == [a, s2, y] and b['not_on_the_menu'] == ['S5', 'NOPE'] and 'menu' not in b and all(q['news'] and len(q['last_15m_closes']) == 28 and 2 <= q['stop_pct'] <= 10 and q['cost_pct'] < .1 and 10 <= q['biggest_size_pct'] <= 20 for q in b['assets']) and 'rises when chip makers rises' in r[a]['what'] and 'falls when' in r[y]['what'], (b['assets'][:1], b.get('not_on_the_menu')))
    order = lambda *o: do(C.trade(list(o), main._claude_assets(), main._claude_price, 'test', M.terms)); usual = M.T['names'][a]['usual']; AGE[y] = 900; z = order(dict(asset=a, do='SHORT', size_pct=20, conf=60, why='test'), dict(asset='S5', do='LONG'), dict(asset=y, do='LONG'), dict(asset=s2, do='LONG', conf=55)); p, q = C.S['positions'].get(a), C.S['positions'].get(s2); AGE.clear()
    check('it may trade any name of the menu, at the price of now and the cost of V3.5', p and abs(p['entry'] / price(a, CLOCK['t']) - 1) < 1e-6 and abs(p['fee'] - (4 + 100 / p['entry'])) < .01 and p['stop'] == round(min(.1, max(.02, usual)), 4) and {x['asset']: x['why'] for x in z['refused']} == {'S5': 'unknown asset or order', y: 'nobody traded it for ten minutes'}, (z, p))
    check('its own size, but 1% of the account at the stop at most; 10% when it names none', abs(p['size'] - min(20000, 1000 / p['stop'])) < 40 and abs(q['size'] - min(10000, 1000 / q['stop'])) < 40, (p, q))
    many = [w for w in W if w not in (a, s2, y)][:12]; order(*[dict(asset=w, do='LONG', size_pct=20) for w in many]); used = sum(x['size'] for x in C.S['positions'].values()); check('all together never more than the account', 97000 < used <= 1e5, used)
    b = brief(); check('its own open trades come with their details, and their lines first', {x['asset'] for x in b['assets']} == set(C.S['positions']) and b['money_in_trades_pct'] > 95 and any(a in x for x in b['menu'][:len(C.S['positions'])]), b['money_in_trades_pct'])
    n = votes.record('claude')['calls']; CLOCK['t'] = ny(d0, '15:55'); do(C.sell_all(main._claude_price)); rec = C.record(); check('sold before the close: every trade is a marked call and in its own record', not C.S['positions'] and votes.record('claude')['calls'] - n == len(C.S['closed']) == rec['trades'] and rec['won'] == sum(x['pnl_usd'] > 0 for x in C.S['closed']) and abs(rec['usd'] - (C.S['equity'] - 1e5)) < .2, (rec, votes.record('claude')))
    NET['down'] = True; M.T['day'] = ''; run(d1, '09:20', '09:36') if False else None; CLOCK['t'] = ny(d1, '10:05'); b = brief(); check('Yahoo down: it says so and trades nothing', not b.get('menu') and b.get('problem') and not b['assets'], b); NET['down'] = False
    g = do(main.ghost_lab.report_all(E(), main.fetch_current_price)); check('the picks are not counted as AI trades', g['main']['open'] == 0 and g['main']['closed'] == 0, g['main'])
    do(main.autotrader_reset()); check('factory reset forgets the picks too', not P.S['total'] and not P.S['day'] and not opened())

T0 = REAL()
for part in (day, switches, trouble, broken, waiting, twins, claude):
    if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]: part()
print(f'\n{OK} ok, {BAD} FAIL, {REAL() - T0:.0f} s'); shutil.rmtree(T, ignore_errors=True); sys.exit(BAD)
