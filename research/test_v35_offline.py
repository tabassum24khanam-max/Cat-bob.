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


async def cycle(version=3, size=10000, force=True, have=()):
    e = main._trading_engine_inst = None
    e = main.get_trading_engine(); e.positions.clear(); e._equity = 1_000_000.; PROMPTS.clear()
    for a, d, entry in have: await e.open_position(a, d, entry, 10000, stop_loss_pct=3, take_profit_pct=9, trailing=2)
    main._session_predictions.clear()
    main._autotrader.update(enabled=True, assets=['BTC', 'ETH'], interval_minutes=30, trade_size=size, force_trade=force, pipeline_version=version, ai_mode='efficient', compare_mode=False, status='starting', _mtm_pause_until=0, last_cycle=0)
    main._autotrader['_run_generation'] += 1
    asyncio.sleep = fast
    try: await asyncio.wait_for(main._autotrader_loop(), 100)
    finally: asyncio.sleep = _sleep
    return {p.asset: (p.direction, round(p.size, 2)) for p in e.positions.values() if p.status == 'open'}


async def v2_cycle(mode):
    async def quick(*_):
        if main._autotrader_v2['status'] == 'sleeping': main._autotrader_v2['enabled'] = False
        await _sleep(0)
    main._autotrader_v2.update(enabled=True, assets=['BTC'], engine_mode=mode, status='stopped', trade_size=1000); main._autotrader_v2['_run_generation'] += 1; asyncio.sleep = quick
    try: await asyncio.wait_for(main._autotrader_v2_loop(), 60)
    finally: asyncio.sleep = _sleep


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
    proven, votes.S['days'] = votes.S['days'], {}; import rounds; rounds.S.update(last={}, rows=[])
    got = await cycle(have=(('BTC', 'BUY', 59400.), ('ETH', 'SELL', 3030.))); R = rounds.S['rows']; ok('winner: the AI is asked again. Same way = kept, other way = profit taken and turned around', got == {'BTC': ('BUY', 10000.0), 'ETH': ('BUY', 10000.0)}
       and {(r['asset'], r['did'], r['usd']) for r in R} == {('BTC', 'kept', 101.01), ('ETH', 'took_profit_flip', 99.01)} and sum(w == 'judge' for _, w, _ in PROMPTS) == 6, (got, R))
    got = await cycle(have=(('ETH', 'SELL', 3001.),)); ok('a win smaller than the fees is not cashed in', got['ETH'][0] == 'SELL', got)
    rounds.S.update(last={}, rows=[]); q = lambda px, did: rounds.note('x', 'NVDA', 'BUY', 10000., 100., px, 0, did); q(101., 'kept'); q(100., 'kept'); q(102., 'cashout')
    ok('the half hours are +1%, -1%, +2%, and a closed trade is forgotten', [r['pct'] for r in rounds.S['rows']] == [1., -.99, 2.] and not rounds.S['last'] and rounds.report()['today']['won'] == 2, rounds.S)
    from agents import decision_agent as DA; I = {k: 1. for k in ('cur', 'atr', 'macd_hist', 'rsi14', 'hurst_exp', 'ich_bull', 'ich_bear', 'cmf', 'price_zscore', 'entropy_ratio', 'dist_vwap', 'autocorr')}; I['cur'] = 60000.; PROMPTS.clear(); err = ''
    try: r = await DA.run_decision_agent(**{k: v for k, v in dict(asset='BTC', horizon=1, ind=I, quant=dict(direction='BUY', confidence=55, prob_up=55, prob_down=45), news=dict(sentiment='bearish', sentiment_score='-12.5'), mc=dict(median=1., bull=1., bear=1., prob_up=.5), sim_stats={}, api_key='x' * 20, ds_key='x' * 20,
                                             ml_result=dict(available=True, score=51, cv_accuracy=None, n_train=9), version=3, bot_mode=True, mtf_data={}, similarity_results=[]).items() if k in DA.run_decision_agent.__code__.co_varnames})
    except Exception as x: err = f'{type(x).__name__} {x}'
    ok('unmeasured model accuracy or a missing news field does not kill the decision', not err and any('not measured' in t and '-12/100' in t for _, _, t in PROMPTS), err or PROMPTS)
    votes.S['days'] = proven; s = await main.autotrader_status(); ok('status shows the voting power', [v['power'] for v in s['votes']['voters'] if v['id'] == 'analyst'] == [1.0] and json.dumps(s, default=str))
    n = main.build_risk_evidence('NVDA', {}, {}, {}, {'value': 10}, {}, {}, False); ok('the crypto fear index is not told for stocks', not any('Fear&Greed' in x for x in n), n)
    E = {'upcoming_events': [dict(event_ts=9, description='Core PCE Price Index m/m', impact_level=i, hours_until=h) for i, h in (('high', 1.5), ('high', 1.5), ('high', 60), ('medium', 1))] + [dict(event_ts=9, description=f'{a} earnings', impact_level='high', hours_until=3, event_type=f'EARNINGS_{a}') for a in ('NVDA', 'SPY')]}
    ok('big US news of today is told once, with the time', [x for x in main.build_risk_evidence('SPY', {}, {}, {}, {}, {}, E, False) if 'NEWS AHEAD' in x] == ['BIG NEWS AHEAD: Core PCE Price Index m/m in 1.5h, SPY earnings in 3.0h — prices can jump either way'])
    f = lambda x: any('crowded' in q for q in main.build_risk_evidence('BTC', {}, {}, {}, {}, {'funding_rate': x}, {}, True)); ok('the normal funding fee is no warning, a high one is', not f(.01) and f(.1) and f(-.1))
    ok('the judge sees how far the price and the whole market moved', all('PRICE SO FAR' in t for t in J) and any('THE WHOLE MARKET (BTC) PRICE SO FAR' in t for t in J), J[-1][-900:])
    c = main.build_risk_evidence('BTC', {}, {}, {}, {'value': 10}, {}, {}, True); ok('but it is for coins', any('Fear&Greed 10' in x for x in c), c)
    r = await main.predict(main.PredictRequest(asset='BTC', horizon=4, api_key='x' * 20, ds_key='x' * 20, pipeline_version=3))
    ok('the answer of a single prediction can be sent', json.loads(json.dumps(r['mtf'])) == {f'{k}_{s}': s == 'bull' for k in ('daily', 'h4', 'h1') for s in ('bull', 'bear')}, r['mtf'])
    import smart_money_intel, threading, types; seen, beside, model = {}, lambda: threading.current_thread() is not threading.main_thread(), main.predict_ensemble
    class Ticker:
        options = ()
        def __init__(self, *_): seen['options'] = beside()
    sys.modules['yfinance'] = types.SimpleNamespace(Ticker=Ticker); await smart_money_intel._fetch_options_flow('NVDA')
    for who in ('predict', 'bot', 'hybrid'):
        def watched(*a, **k): seen[who] = beside(); return model(*a, **k)
        main.predict_ensemble = watched
        await (main.predict(main.PredictRequest(asset='BTC', horizon=4, api_key='x' * 20, ds_key='x' * 20, pipeline_version=3)) if who == 'predict' else v2_cycle(who))
    ok('old models (7 seconds the first time) and the options of Yahoo load beside the app, the bots do not wait', seen == dict.fromkeys(('options', 'predict', 'bot', 'hybrid'), True), seen)
    sys.exit(bad)
asyncio.run(go())
