"""
THE EXAM: Claude against the bot, same coin or stock, same moment, marked by the real market.

Once a day Claude reads GET /exam/brief and sends POST /exam/calls: UP or DOWN for ten assets.
The SERVER stamps the price at the moment a call arrives, so a call can never be back-dated.
At that same moment the server writes down what these would have said:
  bot    the V3.5 AI, if it made a decision on that asset in the last 3 hours
  trend  UP when the price is above its 20-day average, else DOWN
  up     always UP
  coin   a coin flip
One day later every call is marked on the real price, after trading costs. Ten calls a day fill
the scoreboard about 20x faster than waiting for the bot to close trades, and nobody is better
than luck until they clearly beat `trend`, `up` and `coin`.
"""
import asyncio
import json
import os
import random
import time

import trade_ledger
from trading_engine import ROUND_TRIP_COST_BPS, market_open
from config import ASSET_NAMES, get_asset_type

ASSETS = ['BTC', 'ETH', 'SOL', 'XRP', 'SPY', 'NVDA', 'AAPL', 'TSLA', 'MSFT', 'XOM']
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'exam.json')
HORIZON_S = 86400
GAP_S = 20 * 3600            # one Claude call per asset per day
NAMES = {'claude': 'Claude', 'bot': 'V3.5 AI', 'trend': 'Simple trend rule', 'up': 'Always up', 'coin': 'Coin flip'}
ROWS: list = []
bot_calls: dict = {}         # asset -> (ts, 'UP'|'DOWN', confidence), filled by the V3.5 loop


def load():
    global ROWS
    try:
        ROWS = json.load(open(FILE))
    except FileNotFoundError:
        ROWS = []
    except Exception as e:
        os.replace(FILE, FILE + f'.broken_{int(time.time())}')   # never overwrite a file we could not read
        print(f'exam: unreadable file kept aside: {e}')
        ROWS = []


def save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(ROWS, f)
    os.replace(FILE + '.tmp', FILE)


def note_bot(asset, direction, confidence):
    if direction in ('BUY', 'SELL'):
        bot_calls[asset] = (time.time(), 'UP' if direction == 'BUY' else 'DOWN', confidence)


def open_now(asset) -> bool:
    return market_open(asset)


def can_call(asset, now) -> bool:
    return not any(r['who'] == 'claude' and r['asset'] == asset and now - r['t'] < GAP_S for r in ROWS[-400:])


def claude_says(asset) -> int:
    """1 up, -1 down, 0 no call of Claude in the last 24 hours."""
    for r in reversed(ROWS[-400:]):
        if r['who'] == 'claude' and r['asset'] == asset:
            return (1 if r['side'] == 'UP' else -1) if time.time() - r['t'] < HORIZON_S else 0
    return 0


async def brief(fetch_candles, fetch_news=None) -> dict:
    """What Claude (or anyone) may look at before answering. Free: prices and dated headlines, no AI."""
    out, news = [], {}
    if fetch_news:
        async def one(a):
            try:
                kind = get_asset_type(a)
                news[a] = [{'hours_ago': round((time.time() - x['ts']) / 3600, 1), 'title': x['headline'][:160], 'papers': x['papers'], 'about_asset': x['own']}
                           for x in (await asyncio.wait_for(fetch_news(a, ASSET_NAMES.get(a, a), kind), 25))[:8]]
            except Exception as e:
                news[a] = f'no news: {str(e)[:60] or type(e).__name__}'
        await asyncio.gather(*(one(a) for a in ASSETS))
    for a in ASSETS:
        row = {'asset': a, 'open_now': open_now(a), 'can_call': can_call(a, time.time()), 'news': news.get(a, [])}
        try:
            c = [float(x['close']) for x in (await fetch_candles(a, '1d', 220)) if x.get('close')]
            p = c[-1]
            ch = [c[i] / c[i - 1] - 1 for i in range(1, len(c))]
            g = sum(max(x, 0) for x in ch[-14:]); l = sum(max(-x, 0) for x in ch[-14:])
            avg = lambda n: round((p / (sum(c[-n:]) / n) - 1) * 100, 2) if len(c) >= n else None
            row.update(price=p, change_1d=round(ch[-1] * 100, 2), change_5d=round((p / c[-6] - 1) * 100, 2),
                       change_20d=round((p / c[-21] - 1) * 100, 2), vs_avg20=avg(20), vs_avg50=avg(50), vs_avg200=avg(200),
                       rsi14=round(100 * g / (g + l), 1) if g + l else 50,
                       usual_day_move=round((sum(x * x for x in ch[-20:]) / 20) ** .5 * 100, 2))
        except Exception as e:
            row['error'] = str(e)[:80]
        out.append(row)
    return {'now': int(time.time()), 'horizon_hours': 24, 'assets': out, 'scoreboard': report(),
            'claude_last_marked': [r for r in ROWS if r['who'] == 'claude' and r.get('ret') is not None][-20:],
            'how': 'POST /exam/calls {"who":"claude","calls":[{"asset":"BTC","side":"UP","conf":55,"why":"..."}]}'}


async def submit(calls: list, fetch_price, fetch_candles) -> dict:
    now = time.time()
    saved, refused = [], []
    for c in (calls or [])[:len(ASSETS)]:
        a, side = str(c.get('asset', '')).upper(), str(c.get('side', '')).upper()
        if a not in ASSETS or side not in ('UP', 'DOWN'):
            refused.append({'asset': a[:12], 'why': 'unknown asset or side'}); continue
        if not open_now(a):
            refused.append({'asset': a, 'why': 'market closed'}); continue
        if not can_call(a, now) or a in saved:
            refused.append({'asset': a, 'why': 'already called today'}); continue
        try:
            price = float((await fetch_price(a))['price'])
            hist = [float(x['close']) for x in (await fetch_candles(a, '1d', 40)) if x.get('close')][-20:]
            conf = max(50, min(100, int(c.get('conf') or 50)))
        except Exception as e:
            refused.append({'asset': a, 'why': f'no price: {str(e)[:60]}'}); continue
        if price <= 0 or len(hist) < 20:
            refused.append({'asset': a, 'why': 'no price'}); continue
        said = {'claude': (side, conf), 'trend': ('UP' if price > sum(hist) / 20 else 'DOWN', 50),
                'up': ('UP', 50), 'coin': (random.choice(('UP', 'DOWN')), 50)}
        b = bot_calls.get(a)
        if b and now - b[0] < 3 * 3600:
            said['bot'] = (b[1], b[2])
        for who, (s, k) in said.items():
            ROWS.append({'who': who, 'asset': a, 'side': s, 'conf': k, 't': int(now), 'due': int(now + HORIZON_S),
                         'entry': price, 'why': str(c.get('why') or '')[:300] if who == 'claude' else '', 'ret': None})
        saved.append(a)
    if saved:
        save()
    return {'ok': bool(saved), 'saved': saved, 'refused': refused}


async def mark_due(fetch_price) -> int:
    """Mark every call whose day is over (stocks wait for the market to be open)."""
    now, px, n = time.time(), {}, 0
    for r in ROWS:
        if r['ret'] is not None or r['due'] > now or not open_now(r['asset']):
            continue
        a = r['asset']
        if a not in px:
            try:
                px[a] = float((await fetch_price(a))['price'])
            except Exception:
                px[a] = 0
        if px[a] <= 0:
            continue
        move = (px[a] / r['entry'] - 1) * 100 * (1 if r['side'] == 'UP' else -1)
        r.update(exit=px[a], marked=int(now), right=move > 0,
                 ret=round(move - ROUND_TRIP_COST_BPS.get(get_asset_type(a), 6) / 100, 4))
        n += 1
    if n:
        save()
    return n


async def loop(fetch_price):
    load()
    await asyncio.sleep(40)
    while True:
        try:
            await mark_due(fetch_price)
        except Exception as e:
            print(f'exam: {e}')
        await asyncio.sleep(300)


def report() -> dict:
    out = {}
    for who, label in NAMES.items():
        mine = [r for r in ROWS if r['who'] == who]
        done = [r for r in mine if r['ret'] is not None]
        w = [r['ret'] for r in done if r['ret'] > 0]; l = [r['ret'] for r in done if r['ret'] <= 0]
        out[who] = {'label': label, 'calls': len(mine), 'marked': len(done), 'days': len({r['t'] // 86400 for r in done}),
                    'right_pct': round(100 * sum(r['right'] for r in done) / len(done), 1) if done else None,
                    'avg_pct': round(sum(w + l) / len(done), 3) if done else None,
                    'avg_win': round(sum(w) / len(w), 2) if w else None, 'avg_loss': round(sum(l) / len(l), 2) if l else None}
    return out
