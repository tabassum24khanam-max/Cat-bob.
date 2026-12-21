"""Does 'never short a clear uptrend / never buy a clear downtrend' remove the BAD trades?
Direction-agnostic test (no AI needed): enter a RANDOM direction on every 4th bar, exit with the
bot's real exit rules. Then split the trades into 'guard would block' vs 'guard allows'.
If blocked trades are clearly worse than allowed ones, the guard removes losers whatever the AI says.
usage: python guard_study.py <backend_dir> <out.json>
"""
import sys, os, json, random, asyncio, math, collections
backend = os.path.abspath(sys.argv[1]); out = os.path.abspath(sys.argv[2])
os.chdir(backend); sys.path.insert(0, backend)
from indicators import compute_indicators
from ml_trainer import fetch_history
from trading_engine import ROUND_TRIP_COST_BPS
from config import get_asset_type

ASSETS = ['BTC', 'ETH', 'SOL', 'SPY', 'NVDA', 'XOM']
STEP = 4
WARM = 300
MAXBARS = 40   # ~ stale timeout (12h) in hourly bars, stock bars are RTH so this is a few days; fine for a relative test


def sim(candles, i, side, atr, design, cost_pct):
    """Return net % return of a trade entered at open of bar i+1."""
    ent = candles[i + 1]['open']
    atr_pct = atr / ent * 100
    sl = max(1.0, min(3.0, atr_pct * 1.5)); trail = max(0.8, min(2.5, atr_pct * 1.2))
    tp = sl * (3.0 if design == 'v35' else 2.0)
    s = 1 if side == 'BUY' else -1
    stop = ent * (1 - s * sl / 100); target = ent * (1 + s * tp / 100)
    best = ent; be_off = cost_pct + 0.05
    for j in range(i + 1, min(len(candles), i + 1 + MAXBARS)):
        b = candles[j]
        hi, lo = b['high'], b['low']
        best = max(best, hi) if s > 0 else min(best, lo)
        peak = (best - ent) / ent * 100 * s
        if design == 'v35':
            if peak >= 0.3 + be_off:                      # break-even lock (fee-aware)
                lock = ent * (1 + s * be_off / 100)
                stop = max(stop, lock) if s > 0 else min(stop, lock)
            if peak >= trail * 2:
                lock = ent * (1 + s * trail / 100)
                stop = max(stop, lock) if s > 0 else min(stop, lock)
        else:                                              # v4: nothing until +1R, then break-even/trailing
            if peak >= sl:
                lock = ent * (1 + s * be_off / 100)
                stop = max(stop, lock) if s > 0 else min(stop, lock)
        if peak > trail and design == 'v35' or (design == 'v4' and peak >= sl):
            tr = best * (1 - s * trail / 100)
            stop = max(stop, tr) if s > 0 else min(stop, tr)
        hit_stop = (lo <= stop) if s > 0 else (hi >= stop)
        hit_tp = (hi >= target) if s > 0 else (lo <= target)
        if hit_stop:
            return (stop - ent) / ent * 100 * s - cost_pct
        if hit_tp:
            return (target - ent) / ent * 100 * s - cost_pct
    last = candles[min(len(candles) - 1, i + MAXBARS)]['close']
    return (last - ent) / ent * 100 * s - cost_pct


async def one(asset):
    candles = await fetch_history(asset, '1h', '2y')
    if not candles or len(candles) < WARM + 100:
        return asset, []
    cost = ROUND_TRIP_COST_BPS.get(get_asset_type(asset), 6) / 100.0
    rnd = random.Random(7)
    rows = []
    for i in range(WARM, len(candles) - MAXBARS - 2, STEP):
        ind = compute_indicators(candles[i - WARM + 1:i + 1])
        if not ind or not ind.get('atr'):
            continue
        bull, bear = ind.get('ema_align_bull', 0) or 0, ind.get('ema_align_bear', 0) or 0
        side = rnd.choice(['BUY', 'SELL'])
        trend_up = bull >= 3 and bear == 0; trend_down = bear >= 3 and bull == 0
        blocked = (side == 'SELL' and trend_up) or (side == 'BUY' and trend_down)
        rows.append({'asset': asset, 'side': side, 'blocked': blocked, 'trend_up': trend_up, 'trend_down': trend_down,
                     'v35': sim(candles, i, side, ind['atr'], 'v35', cost),
                     'v4': sim(candles, i, side, ind['atr'], 'v4', cost)})
    return asset, rows


async def main():
    res = {}
    for a in ASSETS:
        _, rows = await one(a); res[a] = rows; print(a, len(rows), 'trades', flush=True)
    json.dump(res, open(out, 'w'))

asyncio.run(main())
