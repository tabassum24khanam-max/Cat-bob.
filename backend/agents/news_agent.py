"""
ULTRAMAX News Agent
Persistent sentiment memory, multi-source news, FinBERT scoring
"""
import asyncio
import httpx
import json
import re
import calendar
import time
from datetime import datetime, timezone
from urllib.parse import quote_plus
from typing import Optional, Dict, List, Any
import feedparser

from config import DEEPSEEK_MODEL_FAST, DEEPSEEK_CHAT_URL
from prompt_layout import CACHE_FIRST


def _google(q: str, days: int) -> str:
    return f'https://news.google.com/rss/search?q={quote_plus(q)}+when:{days}d&hl=en-US&gl=US&ceid=US:en'


# Every feed here was checked on 23 Dec 2026. Thrown out: WSJ (stuck in January 2025), Reuters (dead), Blockworks (a year old), and every
# Google search without a date limit (half of its headlines were more than a month old).
FEEDS = {
    'crypto': [
        {'url': 'https://cointelegraph.com/rss', 'tier': 0.6, 'name': 'CoinTelegraph'},
        {'url': 'https://coindesk.com/arc/outboundfeeds/rss/', 'tier': 0.6, 'name': 'CoinDesk'},
        {'url': 'https://decrypt.co/feed', 'tier': 0.6, 'name': 'Decrypt'},
    ],
    'universal': [
        {'url': _google('Federal Reserve interest rates', 2), 'tier': 0.8, 'name': 'Fed'},
        {'url': _google('inflation OR jobs report OR tariffs stock market', 2), 'tier': 0.7, 'name': 'Economy'},
    ]
}
MAX_AGE_H = 48                    # older than this is not news
OWN, MARKET = 14, 6               # at most this many headlines about the asset itself, and about the whole market
SEARCH = {'SPY': '"S&P 500" OR "Wall Street" stocks', 'GC=F': 'gold price', 'SI=F': 'silver price', 'CL=F': 'oil price OPEC', 'V': 'Visa Inc stock', 'T': 'AT&T stock'}
# other words that mean this asset (small letters)
ALSO = {'SPY': ['s&p 500', 's&p', 'wall street', 'stock market', 'stocks'], 'GC=F': ['gold'], 'SI=F': ['silver'], 'CL=F': ['oil', 'crude', 'opec', 'wti', 'brent'],
        'GOOGL': ['google', 'alphabet'], 'META': ['meta', 'facebook', 'instagram'], 'MSTR': ['microstrategy', 'strategy inc', 'saylor'], 'RTX': ['raytheon', 'rtx'],
        'XOM': ['exxon', 'exxonmobil'], 'SMCI': ['super micro', 'supermicro'], 'ETH': ['ethereum', 'ether'], 'BTC': ['bitcoin'], 'JPM': ['jpmorgan', 'jp morgan'], 'LMT': ['lockheed']}
# titles that explain, advise or guess: they are written after the move and do not make one
CHATTER = re.compile(r"\?|\b(should you|is it time|here'?s (why|how|what)|how to|what to (know|expect|watch)|price prediction|forecast|could|might|may|if you'?d|motley|best .* stocks|"
                     r"top \d+|reasons|explained|history|vs\.?|millionaire|retire(ment)?|dividend stocks?)\b", re.I)


# Simple rule-based sentiment scorer (fallback when FinBERT not available)
BULLISH_WORDS = ('bullish', 'surge', 'rally', 'rallies', 'gain', 'soar', 'jump', 'rise', 'climb', 'upgrade', 'beat', 'exceed', 'strong', 'positive', 'growth',
                 'boost', 'recover', 'breakout', 'approval', 'approve', 'rebound', 'outperform')
BEARISH_WORDS = ('bearish', 'drop', 'fall', 'crash', 'decline', 'downgrade', 'miss', 'weak', 'negative', 'loss', 'ban', 'sanction', 'warn', 'plunge', 'tumble',
                 'fear', 'slump', 'slide', 'sink', 'selloff', 'sell-off', 'lawsuit', 'hack', 'bankruptcy', 'recall')


def _words(words) -> re.Pattern:
    """Whole words with their endings: 'rise' also finds rises, risen, rising; 'sec' no longer finds second, 'ban' no longer finds bank."""
    return re.compile(r'\b(?:' + '|'.join(re.escape(w[:-1]) + '(?:e|es|ed|en|ing)' if w.endswith('e') else re.escape(w) + '(?:s|es|ed|ing|ning|ped|ping)?' for w in words) + r')\b', re.I)


_BULL, _BEAR = _words(BULLISH_WORDS), _words(BEARISH_WORDS)


def rule_based_sentiment(text: str) -> float:
    bull, bear = len(set(x.lower() for x in _BULL.findall(text))), len(set(x.lower() for x in _BEAR.findall(text)))
    return (bull - bear) / (bull + bear) if bull + bear else 0.0


# Try to use FinBERT for proper financial NLP
_finbert = None
def get_finbert():
    global _finbert
    if _finbert is None:
        try:
            from transformers import pipeline
            _finbert = pipeline("sentiment-analysis",
                                 model="ProsusAI/finbert",
                                 max_length=512, truncation=True)
            print("✓ FinBERT loaded")
        except Exception as e:
            print(f"⚠ FinBERT unavailable ({e}), using rule-based sentiment")
            _finbert = False
    return _finbert if _finbert else None


def score_sentiment(text: str) -> float:
    """Returns -1.0 to +1.0"""
    model = get_finbert()
    if model:
        try:
            result = model(text[:512])[0]
            if result['label'] == 'positive': return result['score']
            if result['label'] == 'negative': return -result['score']
            return 0.0
        except:
            pass
    return rule_based_sentiment(text)


def finbert_active() -> bool:
    """True only if real financial-NLP sentiment is available. The keyword
    fallback (rule_based_sentiment) scores ANY headline containing generic
    words like "up"/"record"/"boost" as bullish regardless of subject -- it
    mistook an Avengers movie headline for bullish SPY news. Protective,
    no-AI-review mechanisms (like the news trailing-stop) must refuse to act
    on the fallback scorer rather than trust it."""
    return get_finbert() is not None


# Impact scoring heuristics
IMPACT_KEYWORDS = {
    'high': ['fed', 'fomc', 'sec', 'cftc', 'ban', 'regulation', 'earnings', 'cpi', 'inflation',
             'sanction', 'opec', 'iran', 'war', 'bankruptcy', 'hack', 'exploit', 'tariff', 'export', 'guidance', 'recall', 'lawsuit', 'merger', 'acquire', 'plunge', 'soar', 'surge', 'crash'],
    'medium': ['analyst', 'upgrade', 'downgrade', 'partnership', 'launch', 'acquisition', 'contract', 'deal', 'order', 'approval', 'price target'],
    'low': ['price', 'market', 'trading', 'investor', 'crypto']
}

_IMPACT = {k: _words(v) for k, v in IMPACT_KEYWORDS.items()}


def score_impact(headline: str) -> float:
    if CHATTER.search(headline):
        return 0.2
    return 0.8 if _IMPACT['high'].search(headline) else 0.5 if _IMPACT['medium'].search(headline) else 0.3


CATEGORY_KEYWORDS = {
    'macro': ['fed', 'fomc', 'inflation', 'cpi', 'gdp', 'jobs', 'yields', 'treasury', 'powell'],
    'regulatory': ['sec', 'cftc', 'ban', 'regulation', 'compliance', 'lawsuit', 'settlement'],
    'earnings': ['earnings', 'revenue', 'profit', 'eps', 'guidance', 'quarter', 'results'],
    'geopolitical': ['iran', 'russia', 'china', 'war', 'sanctions', 'opec', 'nato', 'conflict'],
    'sentiment': ['fear', 'greed', 'bullish', 'bearish', 'retail', 'whale', 'institutional'],
}

_CATEGORY = {k: _words(v) for k, v in CATEGORY_KEYWORDS.items()}


def classify_category(headline: str) -> str:
    for cat, words in _CATEGORY.items():
        if words.search(headline):
            return cat
    return 'general'


async def fetch_feed(session: httpx.AsyncClient, feed_info: dict) -> list:
    """One feed: only headlines with a date that are really new."""
    try:
        resp = await session.get(feed_info['url'], timeout=8.0, follow_redirects=True)
        if resp.status_code != 200:
            return []
        now, articles = time.time(), []
        for entry in feedparser.parse(resp.text).entries:
            headline, when = entry.get('title', '').strip(), entry.get('published_parsed')
            if len(headline) < 15 or not when:
                continue
            ts = min(calendar.timegm(when), now)
            if now - ts > MAX_AGE_H * 3600:
                continue
            source = feed_info['name']
            if 'news.google' in feed_info['url'] and ' - ' in headline:      # Google puts the paper behind the title
                headline, source = headline.rsplit(' - ', 1)
            articles.append({'headline': headline, 'source': source[:30], 'tier': feed_info['tier'], 'ts': int(ts), 'sentiment': score_sentiment(headline),
                             'impact': score_impact(headline), 'category': classify_category(headline)})
        return articles
    except Exception:
        return []


def about(headline: str, asset: str, asset_name: str) -> bool:
    """Is this headline about the asset itself?"""
    name = re.sub(r'\b(inc|corp|technologies|futures|etf)\b\.?', '', asset_name, flags=re.I).strip().lower()
    if any(re.search(r'(?<!\w)' + re.escape(w) + r'(?!\w)', headline.lower()) for w in ALSO.get(asset, [name])):
        return True
    return bool(re.search(r'\b' + re.escape(asset) + r'\b' if len(asset) > 2 else r'[(:]\s?' + re.escape(asset) + r'\)', headline))


# news that moves everything, not just some other company
BROAD = re.compile(r'\b(markets?|wall street|s&p|nasdaq|dow|futures|fed|fomc|rates?|inflation|cpi|pce|jobs|payrolls?|unemployment|gdp|recession|treasur\w+|yields?|dollar|tariffs?|oil|opec|war|economy)\b', re.I)
BROAD_COIN = re.compile(BROAD.pattern + r'|\b(crypto\w*|coins?|tokens?|stablecoins?|etfs?|sec|binance|coinbase|tether)\b', re.I)
_SMALL = set('the a an of to in on for and or as at by is are its it with after from over new says say amid stock stocks shares price inc'.split())


def merge_same(articles: list) -> list:
    """The same story told by ten papers is one story. The first one counts, `papers` says how many told it."""
    out = []
    for a in sorted(articles, key=lambda a: a['ts']):
        w = set(re.findall(r'[a-z0-9$%.]+', a['headline'].lower())) - _SMALL
        for b in out:
            if len(w & b['_w']) >= .55 * min(len(w), len(b['_w'])) and len(w & b['_w']) >= 3:
                b['papers'] += 1
                b['tier'] = max(b['tier'], a['tier'])
                break
        else:
            out.append({**a, 'papers': 1, '_w': w})
    for a in out:
        del a['_w']
    return out


async def fetch_asset_news(asset: str, asset_name: str, asset_type: str, market: bool = True) -> list:
    """The news of the last 48 hours: first the stories about this asset itself, then a few about the whole market (market=False: without them). No AI, free."""
    yahoo = asset if asset_type != 'crypto' else f'{asset}-USD'
    own = [{'url': f'https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(yahoo)}&region=US&lang=en-US', 'tier': 0.7, 'name': 'Yahoo Finance'},
           {'url': _google(SEARCH.get(asset, f'"{asset_name}"' + (' stock' if asset_type == 'stock' else '')), 1 if asset_type == 'crypto' else 2), 'tier': 0.6, 'name': 'Google News'}]
    async with httpx.AsyncClient(headers={'User-Agent': 'Mozilla/5.0'}) as client:
        got = await asyncio.gather(*[fetch_feed(client, f) for f in own + (FEEDS.get(asset_type, []) + FEEDS['universal'] if market else [])], return_exceptions=True)
    now, stories = time.time(), merge_same([a for g in got if isinstance(g, list) for a in g])
    for a in stories:
        a['own'] = about(a['headline'], asset, asset_name)
        # new, told by many, about something that moves prices
        a['weight'] = round(a['impact'] * a['tier'] * .5 ** ((now - a['ts']) / 86400) * (1 + min(a['papers'] - 1, 5) * .2), 4)
    stories.sort(key=lambda a: -a['weight'])
    broad = BROAD_COIN if asset_type == 'crypto' else BROAD
    return [a for a in stories if a['own']][:OWN] + [a for a in stories if not a['own'] and a['impact'] >= .5 and broad.search(a['headline'])][:MARKET]


def add_moves(articles: list, candles: list) -> str:
    """How far the price already went since each headline came out: the AI has to know what is still new to the market.
    Gives back one line about the last day and the last five days."""
    bars = sorted((float(c['time']) / (1000 if float(c['time']) > 1e11 else 1), float(c['close'])) for c in candles or [] if c.get('time') and c.get('close'))
    if not bars:
        return ''
    end, now = bars[-1]
    for a in articles:
        before = [p for t, p in bars if t <= a.get('ts', 0)]
        if a.get('ts', 0) > end + 3600:                  # no trade since then: a price that stands still says nothing
            a['closed'] = True
        elif before:
            a['since'] = round((now / before[-1] - 1) * 100, 2)
    days = {}
    for t, p in bars:
        days[time.strftime('%Y-%m-%d', time.gmtime(t))] = p
    d = list(days.values())
    return f'PRICE SO FAR: {now:g}' + (f', {(now / d[-2] - 1) * 100:+.1f}% against the day before' if len(d) > 1 else '') + (f', {(now / d[-6] - 1) * 100:+.1f}% in 5 days' if len(d) > 5 else '')


def line(a: dict) -> str:
    """One headline as the AI sees it."""
    h = (time.time() - a['ts']) / 3600 if a.get('ts') else None
    bits = [a['source']] + ([f'{h:.0f}h ago' if h >= 1 else f'{h * 60:.0f} min ago'] if h is not None else []) + ([f"{a['papers']} papers"] if a.get('papers', 1) > 1 else []) \
        + (['market closed since'] if a.get('closed') else [f"price {a['since']:+.1f}% since"] if a.get('since') is not None else [])
    return f"- [{' | '.join(bits)}] {a['headline']}"


async def filter_headlines_ai(articles: list, asset: str, asset_name: str,
                               api_key: str, ds_key: str = None, keep: int = 8) -> list:
    """Use AI to filter to the `keep` most impactful headlines."""
    if len(articles) <= keep:
        return articles

    headlines_text = "\n".join(
        f"{i}. [{a['source']}|tier{a['tier']}] {a['headline']}"
        for i, a in enumerate(articles)
    )

    prompt = f"""Asset: {asset} ({asset_name}).
Filter to {keep} most market-moving headlines for price prediction.
Tiers: 1.0=Fed/SEC official, 0.8=Reuters/WSJ, 0.7=specialist, 0.6=media, 0.3=social.
Keep: earnings surprises, regulatory action, insider buying, Fed statements, supply shocks, analyst calls.
Drop: minor commentary, duplicates, unrelated.
Return ONLY JSON array of indices (0-based): [0,3,5,...]
Headlines:
{headlines_text}"""
    if CACHE_FIRST:
        prompt = f"""You filter headlines for price prediction. The asset and how many headlines to keep are given in the DATA section below.
Tiers: 1.0=Fed/SEC official, 0.8=Reuters/WSJ, 0.7=specialist, 0.6=media, 0.3=social.
Keep: earnings surprises, regulatory action, insider buying, Fed statements, supply shocks, analyst calls.
Drop: minor commentary, duplicates, unrelated.
Return ONLY JSON array of indices (0-based): [0,3,5,...]

=== DATA ===
Asset: {asset} ({asset_name}).
Filter to {keep} most market-moving headlines for price prediction.
Headlines:
{headlines_text}"""

    try:
        if ds_key:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    DEEPSEEK_CHAT_URL,
                    headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                    json={
                        "model": DEEPSEEK_MODEL_FAST,
                        "max_tokens": 100,
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": "Return ONLY a JSON array of integers."},
                            {"role": "user", "content": prompt}
                        ]
                    }
                )
                text = resp.json()['choices'][0]['message']['content']
                m = re.search(r'\[[\d,\s]+\]', text)
                if m:
                    indices = json.loads(m.group())
                    return [articles[i] for i in dict.fromkeys(indices) if i < len(articles)][:keep]
    except:
        pass

    # Fallback: top N by tier * impact
    return articles[:keep]


async def run_news_agent(asset: str, asset_name: str, asset_type: str,
                          articles: list, macro_data: dict, onchain_data: dict,
                          fg_data: dict, fr_data: dict, horizon: int,
                          api_key: str, ds_key: str = None,
                          db_sentiment: dict = None,
                          quant_brief: str = '', version: int = 2,
                          smart_money_ctx: str = '',
                          breaking_context: str = '', price_line: str = '') -> dict:
    """Call DeepSeek V3 News Agent with full context."""

    # Aggregate article metrics
    avg_sentiment = sum(a['sentiment'] for a in articles) / len(articles) if articles else 0
    avg_impact = sum(a['impact'] for a in articles) / len(articles) if articles else 0
    max_headlines = 20 if version >= 3 else 8
    own, rest = [line(a) for a in articles[:max_headlines] if a.get('own', True)], [line(a) for a in articles[:max_headlines] if not a.get('own', True)]
    headlines_str = '\n'.join(([price_line] if price_line else []) + [f'ABOUT {asset}:'] + (own or ['- nothing new in the last 48 hours']) + (['THE WHOLE MARKET:'] + rest if rest else []))

    # Build sentiment history context from database
    db_ctx = ""
    if db_sentiment and db_sentiment.get('hours'):
        avg_24h = db_sentiment.get('avg_24h', 0)
        trend = db_sentiment.get('trend', 0)
        historical_analog = db_sentiment.get('analog', {})
        db_ctx = f"""
SENTIMENT MEMORY (from database):
24h average sentiment: {avg_24h:.2f} ({'improving' if trend > 0 else 'worsening' if trend < 0 else 'stable'})
Sentiment momentum: {trend:+.3f}/hour
Historical analog: {historical_analog.get('description', 'insufficient data')}
"""

    macro_ctx = ""
    if macro_data:
        vix = macro_data.get('vix', 0)
        dxy = macro_data.get('dxy', 0)
        fear = '' if version >= 3 and asset_type != 'crypto' else f"Fear & Greed: {fg_data.get('value', 50)}/100 ({fg_data.get('label', 'neutral')})\n"     # it is the crypto index
        macro_ctx = f"""
MACRO ENVIRONMENT:
VIX: {vix:.1f} {'⚠ HIGH FEAR' if vix > 25 else '(normal)'}
DXY: {dxy:.2f} {'(strong dollar)' if dxy > 105 else '(weak dollar)' if dxy < 100 else ''}
{fear}"""

    onchain_ctx = ""
    if onchain_data and asset_type == 'crypto':
        onchain_ctx = f"""
ON-CHAIN ({asset}):
Funding Rate: {onchain_data.get('funding_rate', 0):.4f}% {'⚠ CROWDED LONGS' if (onchain_data.get('funding_rate', 0) or 0) > 0.05 else ''}
Long/Short Ratio: {onchain_data.get('long_short_ratio', 1):.2f}
"""

    if version >= 3:
        breaking_block = ""
        if breaking_context:
            breaking_block = f"""
⚡ YOU WERE WOKEN EARLY FOR THIS SPECIFIC REASON: {breaking_context}
You MUST explicitly rule on it: is this the dominant catalyst, a fakeout, or already
priced in? Do not let it get lost among the other headlines below — answer it directly
in "reasoning", and set catalyst_override based on YOUR judgment of it, not a reflex.
"""
        prompt = f"""You are the Intelligence Chief of a trading desk. You are drowning in headlines and MOST OF THEM ARE NOISE. Your entire value is separating the 1-2 things that will actually move {asset} ({asset_name}) price in the next {horizon}h from the 95% that is filler, recycled, or already priced in. A clerk can summarize headlines. You decide what MATTERS.
{breaking_block}
YOUR RAW INTELLIGENCE:
HEADLINES ({min(len(articles), max_headlines)}, tier-weighted, most impactful first):
{headlines_str}

Average headline sentiment: {avg_sentiment:+.2f} | Average impact: {avg_impact:.2f}
{db_ctx}{macro_ctx}{onchain_ctx}
INSIDERS & SMART MONEY (politicians, insider filings, options flow, dark pool, top traders): {smart_money_ctx or 'no smart-money data this cycle'}
WHAT THE MATH DESK SEES: {quant_brief or 'no quant brief available'}

YOUR METHOD — do this in order:
1. TRIAGE. Sort every headline into MARKET-MOVING vs NOISE. Noise = old news, opinion pieces, "could/may/might" speculation, anything already priced in, anything not specific to {asset} or its direct drivers. Be ruthless — most headlines are noise.
2. FIND THE DOMINANT CATALYST. Of what survives, name the ONE event most likely to drive price in the next {horizon}h. If there is genuinely nothing market-moving, say so — "no catalyst" is a valid, honest answer and better than inventing one.
3. THINK IN CHAINS, NOT LABELS. Trace the consequence: tariff → container volumes fall → shipping down, domestic steel up. Insider sold big with no coverage yet? The news is COMING — that is the signal. Second-order effects are where the money is.
4. IS IT PRICED IN? A known, expected event that already moved the price is NOT tradeable. Only SURPRISE moves markets. Judge surprise vs expectation. Each headline shows how old it is and how far the price already went since then ("price +2.1% since"): good news with the price already far up is mostly used up; fresh news with the price still flat is not. "market closed since" means nobody could trade on it yet; look at PRICE SO FAR for what already happened before.
5. SIZE IT. Estimate how far this catalyst moves price and in which direction over the horizon. Be specific, be honest — a weak catalyst is a small number.

RULES:
- Tier 1.0 sources (Fed/SEC) dominate. Social only matters at extreme velocity.
- A genuine SURPRISE market-mover (regulation, Fed surprise, contract award, hack, earnings shock) OUTRANKS all technical analysis: set "catalyst_override" true and say why.
- NEVER force sentiment from noise. If it is all noise, sentiment is neutral, score near 0, and "noise_discarded" explains what you threw out.
- Your honesty lives in the numbers: strong surprise = strong score, weak/priced-in = near zero.

Respond ONLY with this JSON:
{{"sentiment":"<bullish|neutral|bearish>","sentiment_score":<-100 to 100>,"confidence":<0-100>,"market_regime":"<risk_on|risk_off|neutral>","dominant_catalyst":"<the single most price-relevant event, or 'none'>","catalyst_direction":"<up|down|none>","expected_move_pct":<your honest estimate of the move this catalyst drives over the horizon, signed>","time_to_impact":"<now|hours|days|none>","noise_discarded":"<1 phrase: what you ignored and why>","key_catalysts":["<event1>","<event2>"],"time_bias":"<positive|negative|neutral>","reasoning":"<2 sentences: the causal chain that matters most>","macro_warning":"<high-impact upcoming event or null>","event_impact_score":<0-1>,"catalyst_override":<true|false>,"priced_in":"<yes|no|partially>","flip_trigger":"<1 sentence: what news would flip your view>"}}"""

        if CACHE_FIRST:
            # Fixed text first, changing data last (see prompt_layout.py). Same facts, same rules.
            prompt = f"""You are the Intelligence Chief of a trading desk. You are drowning in headlines and MOST OF THEM ARE NOISE. Your entire value is separating the 1-2 things that will actually move the asset's price (named in the INTELLIGENCE section at the end of this message) over the horizon given there from the 95% that is filler, recycled, or already priced in. A clerk can summarize headlines. You decide what MATTERS.

YOUR METHOD — do this in order:
1. TRIAGE. Sort every headline into MARKET-MOVING vs NOISE. Noise = old news, opinion pieces, "could/may/might" speculation, anything already priced in, anything not specific to the asset or its direct drivers. Be ruthless — most headlines are noise.
2. FIND THE DOMINANT CATALYST. Of what survives, name the ONE event most likely to drive price over the horizon. If there is genuinely nothing market-moving, say so — "no catalyst" is a valid, honest answer and better than inventing one.
3. THINK IN CHAINS, NOT LABELS. Trace the consequence: tariff → container volumes fall → shipping down, domestic steel up. Insider sold big with no coverage yet? The news is COMING — that is the signal. Second-order effects are where the money is.
4. IS IT PRICED IN? A known, expected event that already moved the price is NOT tradeable. Only SURPRISE moves markets. Judge surprise vs expectation. Each headline shows how old it is and how far the price already went since then ("price +2.1% since"): good news with the price already far up is mostly used up; fresh news with the price still flat is not. "market closed since" means nobody could trade on it yet; look at PRICE SO FAR for what already happened before.
5. SIZE IT. Estimate how far this catalyst moves price and in which direction over the horizon. Be specific, be honest — a weak catalyst is a small number.

RULES:
- Tier 1.0 sources (Fed/SEC) dominate. Social only matters at extreme velocity.
- A genuine SURPRISE market-mover (regulation, Fed surprise, contract award, hack, earnings shock) OUTRANKS all technical analysis: set "catalyst_override" true and say why.
- NEVER force sentiment from noise. If it is all noise, sentiment is neutral, score near 0, and "noise_discarded" explains what you threw out.
- Your honesty lives in the numbers: strong surprise = strong score, weak/priced-in = near zero.

Respond ONLY with this JSON:
{{"sentiment":"<bullish|neutral|bearish>","sentiment_score":<-100 to 100>,"confidence":<0-100>,"market_regime":"<risk_on|risk_off|neutral>","dominant_catalyst":"<the single most price-relevant event, or 'none'>","catalyst_direction":"<up|down|none>","expected_move_pct":<your honest estimate of the move this catalyst drives over the horizon, signed>","time_to_impact":"<now|hours|days|none>","noise_discarded":"<1 phrase: what you ignored and why>","key_catalysts":["<event1>","<event2>"],"time_bias":"<positive|negative|neutral>","reasoning":"<2 sentences: the causal chain that matters most>","macro_warning":"<high-impact upcoming event or null>","event_impact_score":<0-1>,"catalyst_override":<true|false>,"priced_in":"<yes|no|partially>","flip_trigger":"<1 sentence: what news would flip your view>"}}

=== INTELLIGENCE ===
ASSET: {asset} ({asset_name}) | HORIZON: {horizon}h
{breaking_block}
YOUR RAW INTELLIGENCE:
HEADLINES ({min(len(articles), max_headlines)}, tier-weighted, most impactful first):
{headlines_str}

Average headline sentiment: {avg_sentiment:+.2f} | Average impact: {avg_impact:.2f}
{db_ctx}{macro_ctx}{onchain_ctx}
INSIDERS & SMART MONEY (politicians, insider filings, options flow, dark pool, top traders): {smart_money_ctx or 'no smart-money data this cycle'}
WHAT THE MATH DESK SEES: {quant_brief or 'no quant brief available'}

Now give your answer: the JSON only, following YOUR METHOD and RULES above."""
    else:
        prompt = f"""You are a professional financial news analyst with expertise in geopolitics, macro economics, and market microstructure. Respond ONLY with valid JSON.

ASSET: {asset} ({asset_name}) | HORIZON: {horizon}h
{db_ctx}
HEADLINES (tier-weighted, most impactful first):
{headlines_str}

Average headline sentiment: {avg_sentiment:+.2f} | Average impact: {avg_impact:.2f}
{macro_ctx}{onchain_ctx}

RULES:
- Tier 1.0 sources (Fed/SEC) dominate if present.
- Social/Reddit (tier 0.3) only matters if velocity is extreme.
- Breaking regulatory news overrides all technical analysis.
- Neutral news = no adjustment. Do NOT force sentiment from noise.
- Max confidence adjustment from news: ±15 points.

Respond ONLY with this JSON:
{{"sentiment":"<bullish|neutral|bearish>","sentiment_score":<-100 to 100>,"confidence":<0-100>,"market_regime":"<risk_on|risk_off|neutral>","key_catalysts":["<event1>","<event2>"],"time_bias":"<positive|negative|neutral>","reasoning":"<1 sentence: what news says and why>","macro_warning":"<high-impact upcoming event or null>","event_impact_score":<0-1>}}"""

    try:
        # Try DeepSeek V3 first
        if ds_key:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    DEEPSEEK_CHAT_URL,
                    headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                    json={
                        "model": DEEPSEEK_MODEL_FAST,
                        # V3 asks for 17 JSON fields incl. several free-text ones
                        # (dominant_catalyst, noise_discarded, reasoning, flip_trigger).
                        # 500 truncated the response mid-JSON -> parse failure ->
                        # silent fallback -> "News analysis unavailable".
                        "max_tokens": 1500,
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": "You are a professional financial news analyst. Respond ONLY with valid JSON."},
                            {"role": "user", "content": prompt}
                        ]
                    }
                )
                resp.raise_for_status()
                text = resp.json()['choices'][0]['message']['content']
                m = re.search(r'\{[\s\S]*\}', text)
                if m:
                    return json.loads(m.group())

    except Exception as e:
        # Was a bare `pass` — the DeepSeek failure was invisible, so a truncated
        # response looked identical to "no news". Log it so the next failure is
        # diagnosable from the Railway logs instead of guessed at.
        print(f"⚠ News agent (DeepSeek) failed, falling back to OpenAI: {str(e)[:200]}")

    # Fallback to GPT-4o-mini
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "max_tokens": 1500,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content']
            m = re.search(r'\{[\s\S]*\}', text)
            if m:
                return json.loads(m.group())
    except Exception as e:
        print(f"⚠ News agent error: {e}")

    return {
        "sentiment": "neutral", "sentiment_score": 0, "confidence": 50,
        "market_regime": "neutral", "key_catalysts": [], "time_bias": "neutral",
        "reasoning": f"News analysis unavailable", "macro_warning": None, "event_impact_score": 0.3
    }
