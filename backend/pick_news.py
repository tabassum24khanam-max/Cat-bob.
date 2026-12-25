"""
THE NEWS CHECK OF V3.5'S PICKS (picker.py): what a fund really is, what the news says about it, and one question to DeepSeek for all picks together.

What the AI may do: stop a pick because of a hard fact the prices cannot show (buyout, trading halt, the fund is closed down, share merge).
What it may not do: choose. Its own "up" or "down" is written down and marked at the end of the day (votes.py). Tested on 378,624 old headlines, news about big stocks
said nothing about the next hours, so its opinion moves the size of a bet only after it has proven itself.
Cost: one call for up to 16 names instead of about 5 calls for every single name.
"""
import asyncio
import functools
import json
import re
import time

import httpx

from agents import news_agent
from config import ASSET_NAMES, DEEPSEEK_CHAT_URL, DEEPSEEK_MODEL_FAST

# ── what is this fund? ──
COMPANIES = {'AAOI': 'Applied Optoelectronics', 'ANTHROPIC': 'Anthropic', 'APP': 'AppLovin', 'ASTS': 'AST SpaceMobile', 'AVGO': 'Broadcom', 'BE': 'Bloom Energy', 'BMNR': 'BitMine', 'CRCL': 'Circle',
             'CRWV': 'CoreWeave', 'HIMS': 'Hims & Hers', 'IONQ': 'IonQ', 'IREN': 'IREN', 'LITE': 'Lumentum', 'SPACEX': 'SpaceX', 'SPCX': 'SpaceX', 'MRNA': 'Moderna', 'MSTR': 'MicroStrategy', 'MRVL': 'Marvell',
             'NBIS': 'Nebius', 'NVIDIA': 'Nvidia', 'TESLA': 'Tesla', 'OKLO': 'Oklo', 'ONDS': 'Ondas', 'RGTI': 'Rigetti', 'RKLB': 'Rocket Lab', 'HYNIX': 'SK Hynix', 'SNDK': 'Sandisk', 'TSM': 'Taiwan Semiconductor',
             'GOOGL': 'Google', 'META': 'Meta', 'AAPL': 'Apple', 'BABA': 'Alibaba', 'ARM': 'Arm', 'QBTS': 'D-Wave', 'QUBT': 'Quantum Computing', 'SMR': 'NuScale', 'VST': 'Vistra', 'RDDT': 'Reddit', 'UNH': 'UnitedHealth',
             'LLY': 'Eli Lilly', 'CEG': 'Constellation Energy', 'TEM': 'Tempus AI', 'SOUN': 'SoundHound', 'ACHR': 'Archer Aviation', 'JOBY': 'Joby', 'GME': 'GameStop'}
SYMBOL = {'NVIDIA': 'NVDA', 'TESLA': 'TSLA', 'ANTHROPIC': '', 'SPACEX': '', 'SPCX': '', 'HYNIX': ''}             # no US ticker of its own: search by name only
# the kind of thing a fund follows: (words in its long name, what we call it, what to search, words that make a headline its own)
KINDS = [
    (r'\bDRAM\b|Memory', 'memory chips', 'memory chip stocks DRAM', ['memory', 'dram', 'micron', 'hynix']),
    (r'Semicon', 'chip makers', 'semiconductor stocks', ['chip', 'chips', 'semiconductor', 'semiconductors', 'chipmaker', 'chipmakers', 'nvidia']),
    (r'\bVIX\b', 'the fear index (VIX)', 'VIX volatility index', ['vix', 'volatility', 'fear gauge']),
    (r'Bitcoin', 'Bitcoin', 'Bitcoin price', ['bitcoin', 'btc']), (r'\bEther|Ethereum', 'Ethereum', 'Ethereum price', ['ethereum', 'ether', 'eth']),
    (r'Solana', 'Solana', 'Solana price', ['solana', 'sol']), (r'Zcash', 'Zcash', 'Zcash price', ['zcash', 'zec']),
    (r'Natural Gas(?! ETF)', 'natural gas', 'natural gas price', ['natural gas', 'natgas', 'lng']),
    (r'Clean Energy|Green Energy', 'clean energy', 'clean energy stocks', ['clean energy', 'solar', 'wind']),
    (r'Oil (?:&|and) Gas|Oil Services|Oil Refiners|Energy Select|\bEnergy (?:Bull|Bear|Index|ETF)|U\.S\. Energy|Natural Gas ETF|\bMLP', 'oil and gas companies', 'oil stocks energy sector', ['oil', 'crude', 'opec', 'energy stocks', 'energy sector']),
    (r'Crude Oil|Oil Fund|Brent', 'oil', 'oil price OPEC', ['oil', 'crude', 'opec', 'brent', 'wti']),
    (r'Junior Gold|Gold Miners', 'gold miners', 'gold miners stocks', ['gold']), (r'\bGold\b', 'gold', 'gold price', ['gold']), (r'\bSilver\b', 'silver', 'silver price', ['silver']),
    (r'Biotech|Genomic', 'biotech', 'biotech stocks FDA', ['biotech', 'fda', 'biotechs']), (r'Regional Bank', 'regional banks', 'regional bank stocks', ['regional bank', 'regional banks', 'bank', 'banks']),
    (r'\bBanks?\b|Financial', 'banks', 'bank stocks', ['bank', 'banks', 'financials']), (r'Homebuilders|Home Construction', 'home builders', 'homebuilder stocks housing', ['homebuilder', 'homebuilders', 'housing', 'home sales', 'mortgage']),
    (r'Solar', 'solar companies', 'solar stocks', ['solar']), (r'Uranium|Nuclear', 'uranium and nuclear', 'uranium nuclear stocks', ['uranium', 'nuclear']),
    (r'Rare Earth', 'rare metals', 'rare earth stocks', ['rare earth', 'rare earths', 'lithium']), (r'Software|Cloud', 'software', 'software stocks', ['software', 'cloud']), (r'Cyber', 'cyber security', 'cybersecurity stocks', ['cyber', 'cybersecurity']),
    (r'FANG|Magnificent|Internet Index', 'big tech', 'big tech stocks', ['big tech', 'magnificent seven', 'tech stocks', 'nasdaq']), (r'QQQ|NASDAQ.{0,3}100|NASDAQ Composite|NASDAQ Next', 'Nasdaq 100', 'Nasdaq tech stocks', ['nasdaq', 'tech stocks', 'big tech']),
    (r'High Beta', 'the wildest S&P 500 stocks', '"S&P 500" OR "Wall Street" stocks', ['s&p 500', 'wall street', 'stock market', 'stocks']),
    (r'Russell ?2000|^(?!.*(?:International|EAFE|ex.US|Emerging)).*Small.Cap', 'small US companies', 'Russell 2000 small cap stocks', ['russell 2000', 'small cap', 'small caps', 'small-cap']),
    (r'Real Estate|REIT', 'real estate', 'REIT real estate stocks', ['reit', 'reits', 'real estate']), (r'\bDow', 'Dow 30', 'Dow Jones stocks', ['dow', 'wall street', 'stock market']),
    (r'South Korea', 'South Korea', 'South Korea stocks KOSPI', ['kospi', 'korea', 'korean']), (r'(?<!ex )China|\bCSI', 'China', 'China stocks', ['china', 'chinese', 'hong kong', 'beijing']), (r'Taiwan', 'Taiwan', 'Taiwan stocks', ['taiwan', 'tsmc']),
    (r'Brazil', 'Brazil', 'Brazil stocks', ['brazil', 'brazilian', 'bovespa']), (r'India', 'India', 'India stocks', ['india', 'indian', 'nifty', 'sensex']), (r'(?<!ex )Japan', 'Japan', 'Japan stocks Nikkei', ['japan', 'japanese', 'nikkei', 'yen']),
    (r'Emerging', 'emerging countries', 'emerging markets stocks', ['emerging market', 'emerging markets']),
    (r'Aerospace|Defense', 'defense companies', 'defense stocks', ['defense', 'pentagon']), (r'Jets', 'airlines', 'airline stocks', ['airline', 'airlines']), (r'Retail\b', 'shops', 'retail stocks', ['retail', 'retailers', 'consumer']),
    (r'Health|Pharma|Medical', 'health companies', 'health care stocks', ['health care', 'healthcare', 'pharma', 'drugmakers']), (r'Utilities', 'utilities', 'utility stocks', ['utilities', 'utility']),
    (r'Technology|Tech\b|Innovation|Artificial', 'tech companies', 'tech stocks', ['tech', 'tech stocks', 'nasdaq', 'ai stocks']), (r'Treasury|TIPS|T-Bill|Government|Municipal|Tax-Exempt', 'government bonds', 'treasury yields', ['treasury', 'treasuries', 'yields', 'bonds']),
    (r'S&P ?500', 'S&P 500', '"S&P 500" OR "Wall Street" stocks', ['s&p 500', 's&p', 'wall street', 'stock market', 'stocks'])]
_ISSUER = re.compile(r'\b(State Street|SPDR|iShares|Vanguard|Invesco|ProShares|Direxion Daily|Direxion|VanEck|Global X|First Trust|Franklin|Fidelity|Schwab|WisdomTree|Dimensional|DFA|JPMorgan|Goldman Sachs|Xtrackers|Avantis|Pacer|Roundhill|'
                     r'Defiance|GraniteShares|Tradr|T-Rex|Leverage Shares|MicroSectors|Amplify|Morningstar|Select Sector|Index Fund|ETF Shares|ETF Class Shares|Shares|ETFs?|ETNs?|Trust|Fund|LP|Core|Daily Target|Daily|Portfolio)\b[,.]?', re.I)


@functools.lru_cache(maxsize=8192)
def about(ticker: str, long_name: str = '') -> dict:
    """{'what': what it follows in plain words, 'x': 1, 2, -3 ... times (minus = it goes up when that goes down), 'stock': ticker of the company behind it or '', 'find': search words, 'words': own words}"""
    n = long_name or ''
    if ticker in ASSET_NAMES and ticker != 'SPY':                                             # a normal company
        name = {'GOOGL': 'Google', 'META': 'Meta', 'MSTR': 'MicroStrategy', 'AAPL': 'Apple', 'RTX': 'RTX'}.get(ticker, ASSET_NAMES[ticker])
        return {'what': name, 'x': 1, 'stock': ticker, 'find': '', 'words': []}
    x, pro = 1.0, re.match(r'proshares', n, re.I)
    m = re.search(r'(-?\d+(?:\.\d+)?)\s?x\b', n, re.I)
    if m:
        x = abs(float(m.group(1)))
        if re.search(r'\b(bear|inverse)\b|x short\b', n, re.I) or m.group(1)[0] == '-':
            x = -x
    elif pro and re.search(r'ultra\s?pro', n, re.I):
        x = -3 if re.search(r'pro short', n, re.I) else 3
    elif pro and re.search(r'ultra\s?short\b', n, re.I):
        x = -2
    elif pro and re.search(r'\bultra\b', n, re.I):
        x = 1.5 if 'VIX' in n else 2
    elif pro and re.search(r'proshares short\b', n, re.I):
        x = -.5 if 'VIX' in n else -1
    elif ticker == 'FNGU':
        n, x = 'FANG', 3
    out = {'x': int(x) if x == int(x) else x, 'stock': '', 'find': '', 'words': []}
    if x != 1 or 'YieldMax' in n:                                                             # is it a fund on one single company?
        for w in re.findall(r"[A-Za-z&]+", n):
            k = w.upper()
            if k in COMPANIES or (k in ASSET_NAMES and k != 'SPY' and (w.isupper() or w.istitle()) and len(w) > 1):
                sym = SYMBOL.get(k, k)
                name = COMPANIES.get(k) or about(k)['what']
                return {**out, 'what': name, 'stock': sym, 'find': '' if sym else f'"{name}"', 'words': [name.lower()]}
    for pattern, what, find, words in KINDS:
        if re.search(pattern, n, re.I):
            return {**out, 'what': what, 'find': find, 'words': words}
    m = re.search(r'\bx (?:long|short|inverse) (\w+)|daily (\w+) (?:bull|bear)\b', n, re.I)                    # a new single-company fund we do not know yet
    if m and x != 1:
        k = (m.group(1) or m.group(2)).upper()
        return {**out, 'what': k, 'stock': k, 'words': [k.lower()]}
    plain = re.sub(r'\s+', ' ', _ISSUER.sub(' ', n)).strip(' -–,.&') or ticker
    return {**out, 'what': plain, 'find': f'"{plain}"', 'words': [plain.lower()]}


def company(info: dict) -> str:
    """The one company this name follows (itself, or the company of a 2x fund). Nothing for funds on many companies."""
    return info['what'] if info['stock'] or info['what'] in COMPANIES.values() else ''


def fund_text(ticker: str, x) -> str:
    """'2x up-fund', '3x down-fund', or nothing for a normal stock or fund."""
    return '' if x == 1 else f'{abs(x):g}x {"up" if x > 0 else "down"}-fund' if abs(x) != 1 else 'down-fund'


def bet(ticker: str, side: int, info: dict) -> str:
    """What this pick wins on, in plain words: 'Nvidia up', 'chip makers down'."""
    return f"{info['what']} {'up' if side * info['x'] > 0 else 'down'}"


# ── the news about it ──
_stories, _few = {}, asyncio.Semaphore(6)               # {what is searched: (time, stories)}: three funds on Nvidia read the same news once


async def headlines(ticker: str, info: dict, n: int = 5) -> list:
    """The newest dated stories about the thing itself, best first. Free, no AI."""
    asset, key = info['stock'] or ticker, info['stock'] or info['find'] or ticker
    if info['find'] and not info['stock']:
        news_agent.SEARCH[asset], news_agent.ALSO[asset] = info['find'], info['words']
    elif info['words'] and asset not in news_agent.ALSO:
        news_agent.ALSO[asset] = info['words']
    async with _few:
        if time.time() - _stories.get(key, (0,))[0] > 1200:
            got = await news_agent.fetch_asset_news(asset, info['what'], 'stock', market=False)
            if not got:
                return []
            _stories[key] = (time.time(), got)
    return [a for a in _stories[key][1] if a.get('own')][:n]


# ── the one question ──
SYSTEM = 'You are the news check of a trading desk. Respond ONLY with valid JSON.'
DANGERS = {'buyout': 'a buyout is on the table', 'halt': 'trading is stopped', 'closing': 'the fund is being closed', 'share_merge': 'shares are merged or split today'}
RULES = """A price model has chosen the bets at the end of this message. Every bet is opened now and closed today, before the market closes. The model sees prices and volume only. You read the news. Answer two separate questions for every bet.

1. "danger": is there a hard fact in the headlines that a price model cannot know and that makes this bet unsafe TODAY? Only these count:
   "buyout" = the company is being bought or merged and its price is tied to an offer
   "halt" = trading in it is stopped or about to be stopped, or it is being removed from the exchange
   "closing" = the fund itself is being closed down
   "share_merge" = a split or reverse split of exactly this ticker takes effect today
   Good news, bad news, fear, lawsuits, analyst opinions and big moves are NOT a danger. When you are not sure: "none".
2. "view": what does the news say about the price of the thing itself (not the fund) until the close today: "up", "down" or "none"? Old news that already moved the price is "none". Do not look at which way the bet goes. Most of the time the honest answer is "none".

Respond ONLY with this JSON, one entry for every ticker:
{"TICKER":{"danger":"none","view":"none","why":"<at most 12 words, plain English>"}}"""


def question(picks: list) -> str:
    """picks: [{'a': ticker, 'side': 1 or -1, 'info': about(), 'moved': % today, 'news': [...]}]. Fixed text first, so DeepSeek's cheap memory (cache) can be used."""
    rows = []
    for p in picks:
        i = p['info']
        kind = f"{fund_text(p['a'], i['x'])} on {i['what']}" if i['x'] != 1 else i['what']
        rows.append(f"\n{p['a']} ({kind}) | the bet wins when {i['what']} goes {'UP' if p['side'] * i['x'] > 0 else 'DOWN'} | {p['a']} today so far {p['moved']:+.1f}%\n"
                    + ('\n'.join(news_agent.line(h)[:230] for h in p['news']) or '- no news in the last 48 hours'))
    return RULES + '\n\n=== BETS AND NEWS ===' + '\n'.join(rows)


def answers(text: str, names: list) -> dict:
    """The AI's answer, checked: {ticker: {'danger': '' or a known word, 'view': 1, -1 or 0, 'why': text}}. Anything unclear counts as no danger and no opinion."""
    m = re.search(r'\{[\s\S]*\}', text or '')
    try:
        d = json.loads(m.group()) if m else {}
    except ValueError:
        d = {}
    out = {}
    for a in names:
        r = d.get(a) if isinstance(d, dict) else None
        if isinstance(r, dict):
            out[a] = {'danger': r['danger'] if r.get('danger') in DANGERS else '', 'view': {'up': 1, 'down': -1}.get(str(r.get('view')).lower(), 0), 'why': str(r.get('why') or '')[:160]}
    return out


async def ask(picks: list, key: str, limit: float = 25) -> dict:
    """One DeepSeek call for all picks. {} when it fails: the AI is an extra pair of eyes, trading does not wait for it."""
    if not picks or not key:
        return {}
    try:
        async with httpx.AsyncClient(timeout=limit) as client:
            r = await client.post(DEEPSEEK_CHAT_URL, headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
                                  json={'model': DEEPSEEK_MODEL_FAST, 'max_tokens': 80 + 60 * len(picks), 'temperature': 0.1,
                                        'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question(picks)}]})
            r.raise_for_status()
            return answers(r.json()['choices'][0]['message']['content'], [p['a'] for p in picks])
    except Exception as e:
        print(f'pick news: no answer from the AI: {str(e)[:120] or type(e).__name__}')
        return {}


async def check(picks: list, key: str, limit: float = 25) -> dict:
    """Reads the news of every pick and asks the AI once. picks: [{'a', 'side', 'info', 'moved'}]. Gives back {ticker: {'danger','view','why','news': number of stories, 't'}}."""
    async def read(p):
        try:
            p['news'] = await asyncio.wait_for(headlines(p['a'], p['info']), 12)
        except Exception:
            p['news'] = []
    await asyncio.gather(*(read(p) for p in picks))
    with_news = [p for p in picks if p['news']]                                              # nothing written about it: nothing to ask
    got = await ask(with_news, key, limit)
    t = int(time.time())
    return {p['a']: {**(got.get(p['a']) or {'danger': '', 'view': 0, 'why': '' if p['news'] else 'no news'}), 'asked': p['a'] in got, 'news': len(p['news']), 'top': (p['news'] or [{}])[0].get('headline', '')[:160], 't': t} for p in picks}
