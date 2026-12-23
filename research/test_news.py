"""The news desk on made-up feeds: no network, no AI.   python research/test_news.py"""
import asyncio, os, sys, tempfile, time
from email.utils import formatdate
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend'))
import trade_ledger
trade_ledger.STORAGE_DIR = T = tempfile.mkdtemp(); trade_ledger.LEDGER_DIR = T + '/trades'
import httpx
import agents.news_agent as N
import exam, votes
BAD = 0
def ok(n, c, x=''):
    global BAD; BAD += not c; print('PASS' if c else 'FAIL', n, '' if c else x)
NOW = time.time()
def rss(items): return '<rss version="2.0"><channel>' + ''.join(f'<item><title>{t}</title>' + (f'<pubDate>{formatdate(NOW - h * 3600, usegmt=True)}</pubDate>' if h is not None else '') + '</item>' for t, h in items) + '</channel></rss>'
YAHOO = [('Nvidia plunges after Congress passes chip export bill', 3), ('Nvidia hits record high on strong guidance', 900), ('Nvidia story without any date at all', None), ('Is Nvidia stock a buy right now?', 2)]
GOOGLE = [('Nvidia shares plunge as Congress passes chip export bill - Reuters', 2.5), ('Nvidia plunges on chip export bill passed by Congress - CNBC', 2), ('Apple launches a new phone in the spring - Wired', 5)]
FED = [('Fed raises rates in surprise inflation move - Bloomberg', 1), ('Federal funds rate history since 1990 - Forbes', 300)]
def answer(req):
    u = str(req.url); return httpx.Response(200, text=rss(YAHOO if 'yahoo' in u else FED if 'Federal' in u else GOOGLE if 'Nvidia' in u else []))
_init = httpx.AsyncClient.__init__
def init(self, *a, **k): k['transport'] = httpx.MockTransport(answer); _init(self, *a, **k)
httpx.AsyncClient.__init__ = init
async def go():
    A = await N.fetch_asset_news('NVDA', 'Nvidia', 'stock'); H = [a['headline'] for a in A]
    ok('nothing older than two days, nothing without a date', not any('record high' in h or 'without any date' in h or 'history' in h for h in H), H)
    ok('one story in three papers is one story', sum('export bill' in h for h in H) == 1 and A[0]['papers'] == 3 and 'export bill' in H[0], [(a['headline'], a['papers']) for a in A])
    ok('news about the asset first, then the market', [a['own'] for a in A] == [True, True, False] and 'Fed raises' in H[-1], [(a['own'], a['headline']) for a in A])
    ok('advice articles count little', A[1]['impact'] == .2, A[1])
    N.add_moves(A, [{'time': NOW - h * 3600, 'close': p} for h, p in ((5, 100), (4, 100), (1, 96), (0, 95))]); ok('how far the price went since the news', A[0]['since'] == -5.0 and '3h ago | 3 papers | price -5.0% since' in N.line(A[0]), N.line(A[0]))
    B = [dict(headline='x' * 20, source='s', ts=NOW - 3600)]; l = N.add_moves(B, [{'time': NOW - h * 3600, 'close': p} for h, p in ((40, 100), (16, 95))]); ok('market closed since the news: no false 0%, but the last fall is told', 'since' not in B[0] and 'market closed since' in N.line(B[0]) and '-5.0% against the day before' in l, (B, l))
    ok('whole words only', N.score_impact('Bank awards second software contract') == .5 and N.rule_based_sentiment('The bank said the award was a second one') == 0 and N.rule_based_sentiment('Shares falling, stock tumbles') == -1 and N.rule_based_sentiment('Stock surges, rises and beats') == 1)
    ok('short tickers do not match every word', not N.about('T is for turkey', 'T', 'AT&amp;T') and N.about('Verizon and AT&T (NYSE: T) agree', 'T', 'AT&T') and not N.about('Metal prices rise', 'META', 'Meta Facebook'))
    async def cnd(a, iv, n): return [{'close': 100 + i % 7} for i in range(n)]
    b = await exam.brief(cnd, N.fetch_asset_news); n = next(x for x in b['assets'] if x['asset'] == 'NVDA'); ok('Claude gets the same dated news', n['news'][0]['papers'] == 3 and n['news'][0]['hours_ago'] == 3.0 and n['price'], n)
    exam.ROWS = [dict(who='claude', asset='BTC', side='DOWN', t=NOW - 90000), dict(who='claude', asset='ETH', side='DOWN', t=NOW - 3600)]; ok("Claude's call of today counts as a voter, an old one does not", exam.claude_says('ETH') == -1 and exam.claude_says('BTC') == 0 and 'claude' in votes.VOTERS)
asyncio.run(go()); sys.exit(BAD)
