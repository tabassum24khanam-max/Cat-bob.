"""V3.5's real loop from prices to an open trade, with a fake AI and fake prices: no network, no AI money.
Usage: python research/test_v35_offline.py"""
import asyncio, json, os, random, re, shutil, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = tempfile.mkdtemp()
shutil.copytree((sys.argv[1] if len(sys.argv) > 1 else ROOT) + '/backend', T + '/backend', ignore=shutil.ignore_patterns('data', '__pycache__'))
os.chdir(T + '/backend'); sys.path.insert(0, T + '/backend')
os.environ.update(DEEPSEEK_API_KEY='not-a-real-key-000', OPENAI_API_KEY='', AI_DAILY_CAP_USD='0', FROZEN_BOX='0'); os.environ.pop('TELEGRAM_BOT_TOKEN', None)
import httpx
PRICE, PROMPTS, SAYS = {'BTC': 60000., 'ETH': 3000.}, [], {'BTC': ('BUY', 'BUY'), 'ETH': ('SELL', 'BUY')}      # asset: what the analyst says, what the judge says
SEC = {'15m': 900, '1h': 3600, '4h': 14400, '1d': 86400}


def candles(asset, iv, n):
    """Prices that rise faster and faster, with some noise. The last candle is still open."""
    r, end, d = random.Random(asset + iv), PRICE[asset], {'15m': .1, '1h': .2, '4h': .3, '1d': .5}[iv]
    c = [end * (1 - d * (1 - (i / (n - 1)) ** 2)) * (1 + r.gauss(0, .0008)) for i in range(n - 1)] + [end]
    t = int(time.time()) // SEC[iv] * SEC[iv]
    return [[(t - (n - 1 - i) * SEC[iv]) * 1000, *map(str, (c[i - 1] if i else c[0], max(c[i], c[i - 1] if i else 0) * 1.0005, min(c[i], c[i - 1] if i else 1e9) * .9995, c[i], 900 + r.random() * 200))] for i in range(n)]


def answer(req):
    u = str(req.url)
    if 'klines' in u:
        p = req.url.params; return httpx.Response(200, json=candles(p['symbol'][:3], p['interval'], int(p['limit'])))
    if 'ticker' in u and 'symbol' in req.url.params and req.url.params['symbol'][:3] in PRICE:
        return httpx.Response(200, json={'price': str(PRICE[req.url.params['symbol'][:3]]), 'lastPrice': str(PRICE[req.url.params['symbol'][:3]])})
    if 'deepseek' in u:
        text = '\n'.join(m['content'] for m in json.loads(req.content)['messages']); a = 'ETH' if re.search(r'ASSET: ETH|Ethereum', text) else 'BTC'
        who = 'judge' if 'You are the Head' in text or 'final decision agent' in text else 'analyst' if 'Chief Market Analyst' in text or 'trader running an autonomous bot' in text else 'news'; PROMPTS.append((a, who, text))
        said = SAYS[a][0] if who == 'analyst' else SAYS[a][1]
        out = {'judge': dict(decision=said, prob_up=60, prob_down=40, confidence=62, agent_agreement='agree', price_target=PRICE[a] * 1.01, insight='x', primary_reason='x'),
               'analyst': dict(direction=said, prob_up=58, prob_down=42, confidence=57, reasoning='x', counter_argument='y', stop_loss_pct=1.5),
               'news': dict(sentiment='bullish', sentiment_score=20, confidence=55, market_regime='risk_on', reasoning='z', key_catalysts=[], dominant_catalyst='none')}[who]
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(out)}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 10}})
    return httpx.Response(503)


_init = httpx.AsyncClient.__init__
def init(self, *a, **k): k['transport'] = httpx.MockTransport(answer); _init(self, *a, **k)
httpx.AsyncClient.__init__ = init
import main
FEEDS = ('fetch_macro', 'fetch_fear_greed', 'fetch_onchain', 'get_sentiment_snapshot', 'get_macro_context', 'get_correlation_summary', 'get_orderbook_imbalance', 'get_whale_activity', 'get_options_sentiment',
         'get_funding_oi_combined', 'get_liquidation_intel', 'get_order_flow', 'get_smart_money_score', 'get_micro_structure_async', '_safe_assign_cluster')
async def nothing(*a, **k): return {'available': False}
for f in FEEDS: setattr(main, f, nothing)
async def now_price(a, *_): return {'price': PRICE[a]}
main.fetch_current_price = now_price
_sleep = asyncio.sleep
async def fast(s, *a):
    if main._autotrader['status'] == 'sleeping': main._autotrader['enabled'] = False       # one cycle is enough
    await _sleep(0)


async def cycle(version=3, size=10000, force=True):
    e = main._trading_engine_inst = None
    e = main.get_trading_engine(); e.positions.clear(); e._equity = 1_000_000.; PROMPTS.clear(); main._session_predictions.clear()
    main._autotrader.update(enabled=True, assets=['BTC', 'ETH'], interval_minutes=30, trade_size=size, force_trade=force, pipeline_version=version, ai_mode='efficient', compare_mode=False, status='starting', _mtm_pause_until=0, last_cycle=0)
    main._autotrader['_run_generation'] += 1
    asyncio.sleep = fast
    try: await asyncio.wait_for(main._autotrader_loop(), 100)
    finally: asyncio.sleep = _sleep
    return {p.asset: (p.direction, round(p.size, 2)) for p in e.positions.values() if p.status == 'open'}


async def go():
    await main.init_db()
    bad = 0
    def ok(n, c, x=''):
        nonlocal bad; bad += not c; print('PASS' if c else 'FAIL', n, '' if c else x)
    if len(sys.argv) > 1:      # compare another copy of the backend: print what it does and stop
        for v, s in ((2, 10000), (2, 0)): print(v, s, await cycle(v, s), [(a, w, t) for a, w, t in PROMPTS if w == 'judge'] if s else '')
        return
    import votes
    got = await cycle()
    ok('both trades open, exactly the size Bob typed', got == {'BTC': ('BUY', 10000.0), 'ETH': ('BUY', 10000.0)}, got)
    J = [t for a, w, t in PROMPTS if w == 'judge']
    ok('the judge finally sees the three trends', len(J) == 6 and all(re.search(r'TIMEFRAMES: Daily BULL \| 4H BULL \| 1H BULL', t) for t in J), J[0][-1500:] if J else 'no judge')
    ok('no false or broken notes in any prompt', not any(re.search('historically failed|OBV slope (rising|falling) strongly', t) for _, _, t in PROMPTS))
    O = votes.S['open']; ok('every opinion is written down with its price', {k: v[:2] for k, v in O.items() if k.split('|')[0] in ('judge', 'sure', 'united', 'analyst', 'news', 'trend')} ==
       {**{f'{v}|{a}': [1, PRICE[a]] for v in ('judge', 'sure', 'united', 'news', 'trend') for a in PRICE}, 'analyst|BTC': [1, 60000.], 'analyst|ETH': [-1, 3000.]}, O)
    votes.S['days'] = {'analyst': {f'2026-01-{d:02d}': [10, 6 + d % 2, 3.0] for d in range(1, 31)}}; ok('a voter right 65% of 300 calls has full power', votes.record('analyst')['power'] == 1, votes.record('analyst'))
    got = await cycle(); ok('proven voter agrees: 1.5 times the bet. Disagrees: half', got == {'BTC': ('BUY', 15000.0), 'ETH': ('BUY', 5000.0)}, got)
    got = await cycle(force=False); ok('force trade off: only the trade the proven voter likes', got == {'BTC': ('BUY', 15000.0)}, got)
    s = await main.autotrader_status(); ok('status shows the voting power', [v['power'] for v in s['votes']['voters'] if v['id'] == 'analyst'] == [1.0] and json.dumps(s, default=str))
    n = main.build_risk_evidence('NVDA', {}, {}, {}, {'value': 10}, {}, {}, False); ok('the crypto fear index is not told for stocks', not any('Fear&Greed' in x for x in n), n)
    c = main.build_risk_evidence('BTC', {}, {}, {}, {'value': 10}, {}, {}, True); ok('but it is for coins', any('Fear&Greed 10' in x for x in c), c)
    r = await main.predict(main.PredictRequest(asset='BTC', horizon=4, api_key='x' * 20, ds_key='x' * 20, pipeline_version=3))
    ok('the answer of a single prediction can be sent', json.loads(json.dumps(r['mtf'])) == {f'{k}_{s}': s == 'bull' for k in ('daily', 'h4', 'h1') for s in ('bull', 'bear')}, r['mtf'])
    sys.exit(bad)
asyncio.run(go())
