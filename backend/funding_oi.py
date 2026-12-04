"""
Tier 1.1: Funding Rate + Open Interest + positioning.

Sourced through exchange_feed (OKX primary), NOT Binance. Binance answers
HTTP 451 from this host and from Railway's, so these three feeds returned
{'available': False} on every cycle for months -- a dead integration that
looked exactly like a quiet market.

Thresholds are PERCENTILE-based, not absolute. The previous Binance-tuned
rule `crowded_long = ratio > 2.5` fires on 79% of all hours when fed OKX's
long/short statistic (measured over 720 hourly points: min 1.51, median
2.86, max 4.29). Absolute cutoffs do not transfer between venues, and they
do not transfer across volatility regimes either, so crowding and funding
extremeness are both measured against each asset's own trailing window.
"""
import asyncio
import time
from typing import Dict, Optional

import exchange_feed as ef
from config import BINANCE_SYMBOLS

_cache: Dict[str, dict] = {}
_cache_ttl = 300  # 5 minutes

# Percentile cutoffs for "extreme" / "crowded". 90/10 means the reading is in
# the top or bottom decile of its own recent history.
EXTREME_PCTL = 90.0
CROWDED_PCTL = 90.0


async def get_funding_rate(asset: str) -> dict:
    """Current perp funding rate. Contract unchanged for downstream callers;
    `extreme_long`/`extreme_short` are now percentile-based."""
    if asset not in BINANCE_SYMBOLS:
        return {'available': False, 'reason': 'not crypto'}

    ck = f"funding_{asset}"
    if ck in _cache and time.time() - _cache[ck]['ts'] < _cache_ttl:
        return _cache[ck]['data']

    f = await ef.get_funding(asset)
    if not f.get('available'):
        return {'available': False, 'reason': f.get('reason', 'feed unavailable')}

    rate = f['funding_rate']
    pctl = f.get('percentile')
    # Percentile when we have history; fall back to the old absolute line only
    # if history is missing, so behavior degrades rather than disappearing.
    if pctl is not None:
        extreme_long = pctl >= EXTREME_PCTL and rate > 0
        extreme_short = pctl <= (100 - EXTREME_PCTL) and rate < 0
    else:
        extreme_long = rate > 0.0008
        extreme_short = rate < -0.0008

    result = {
        'available': True,
        'source': f.get('source'),
        'current_rate': rate,
        'current_pct': rate * 100,
        'avg_8h': f.get('avg_8h', rate),
        'avg_8h_pct': f.get('avg_8h', rate) * 100,
        'percentile': pctl,
        'extreme_long': extreme_long,
        'extreme_short': extreme_short,
        'signal': 'SELL' if extreme_long else 'BUY' if extreme_short else 'NEUTRAL',
        'ts': int(time.time()),
    }
    _cache[ck] = {'data': result, 'ts': time.time()}
    return result


async def get_open_interest(asset: str) -> dict:
    """Open interest plus its 24h change. Contract unchanged downstream.

    NOTE: the old Binance path reported a 1h change. OKX's OI history is
    hourly too, but the 24h change is the number that actually carries
    signal (rising OI into a directional move = new money, not churn), so
    `oi_change_1h_pct` is now derived from the most recent hourly step and
    `oi_change_24h_pct` from the full day.
    """
    if asset not in BINANCE_SYMBOLS:
        return {'available': False, 'reason': 'not crypto'}

    ck = f"oi_{asset}"
    if ck in _cache and time.time() - _cache[ck]['ts'] < _cache_ttl:
        return _cache[ck]['data']

    oi = await ef.get_open_interest(asset)
    if not oi.get('available'):
        return {'available': False, 'reason': oi.get('reason', 'feed unavailable')}

    chg_24h = oi.get('oi_change_pct_24h')
    chg_1h = oi.get('oi_change_pct_1h')
    # 1h step is optional; treat a missing value as flat rather than as 0%
    # change that then trips the rising/falling flags.
    rising = (chg_1h is not None and chg_1h > 2) or (chg_1h is None and (chg_24h or 0) > 5)
    falling = (chg_1h is not None and chg_1h < -2) or (chg_1h is None and (chg_24h or 0) < -5)

    result = {
        'available': True,
        'source': oi.get('source'),
        'oi': oi.get('oi', 0),
        'oi_change_1h_pct': round(chg_1h, 2) if chg_1h is not None else None,
        'oi_change_24h_pct': round(chg_24h, 2) if chg_24h is not None else None,
        'rising': rising,
        'falling': falling,
        'signal': _oi_signal(chg_1h or 0, chg_24h or 0),
        'ts': int(time.time()),
    }
    _cache[ck] = {'data': result, 'ts': time.time()}
    return result


async def get_long_short_ratio(asset: str) -> dict:
    """Long/short account ratio with percentile-based crowding.

    `crowded_long`/`crowded_short` now mean "in the top/bottom decile of
    this asset's own trailing window", which is what crowding actually is.
    The raw ratio is kept for display but must not be thresholded directly.
    """
    if asset not in BINANCE_SYMBOLS:
        return {'available': False, 'reason': 'not crypto'}

    ck = f"lsr_{asset}"
    if ck in _cache and time.time() - _cache[ck]['ts'] < _cache_ttl:
        return _cache[ck]['data']

    ls = await ef.get_long_short_ratio(asset)
    if not ls.get('available'):
        return {'available': False, 'reason': ls.get('reason', 'feed unavailable')}

    ratio = ls['ratio']
    pctl = ls.get('percentile')
    if pctl is not None:
        crowded_long = pctl >= CROWDED_PCTL
        crowded_short = pctl <= (100 - CROWDED_PCTL)
    else:
        crowded_long = crowded_short = False

    result = {
        'available': True,
        'source': ls.get('source'),
        'current_ratio': round(ratio, 3),
        'median': ls.get('median'),
        'percentile': pctl,
        'n_history': ls.get('n_history'),
        'trend': ls.get('trend'),
        # ratio = long accounts / short accounts, so share of longs:
        'longs_pct': round(ratio / (1 + ratio) * 100, 1),
        'shorts_pct': round(1 / (1 + ratio) * 100, 1),
        'crowded_long': crowded_long,
        'crowded_short': crowded_short,
        'signal': 'SELL' if crowded_long else 'BUY' if crowded_short else 'NEUTRAL',
        'ts': int(time.time()),
    }
    _cache[ck] = {'data': result, 'ts': time.time()}
    return result


async def get_funding_oi_combined(asset: str) -> dict:
    """Combined funding + OI + long/short — the full positioning picture."""
    funding, oi, lsr = await asyncio.gather(
        get_funding_rate(asset),
        get_open_interest(asset),
        get_long_short_ratio(asset),
    )

    bias = 0  # -10 to +10, negative = bearish
    reasons = []

    if funding.get('available'):
        if funding['extreme_long']:
            bias -= 3
            reasons.append(f"Funding extreme long ({funding['current_pct']:.3f}%)")
        elif funding['extreme_short']:
            bias += 3
            reasons.append(f"Funding extreme short ({funding['current_pct']:.3f}%)")
        elif funding['current_rate'] > 0.0003:
            bias -= 1
        elif funding['current_rate'] < -0.0003:
            bias += 1

    if oi.get('available'):
        # oi_change_1h_pct can now be None when the venue gave no hourly
        # step. It was never None before, so comparing it would raise.
        chg = oi.get('oi_change_1h_pct')
        if chg is not None:
            if oi['rising'] and chg > 5:
                reasons.append(f"OI surging +{chg:.1f}%/1h")
                bias += 1 if funding.get('current_rate', 0) < 0 else -1
            elif oi['falling'] and chg < -5:
                reasons.append(f"OI dropping {chg:.1f}%/1h (liquidations)")
        else:
            chg24 = oi.get('oi_change_24h_pct')
            if chg24 is not None and abs(chg24) > 10:
                reasons.append(f"OI {'+' if chg24 > 0 else ''}{chg24:.1f}%/24h")

    if lsr.get('available'):
        # Report the percentile, not the bare ratio: the raw number is
        # meaningless without the venue's own scale.
        pctl = lsr.get('percentile')
        pctl_txt = f", {pctl:.0f}th pctl" if pctl is not None else ""
        if lsr['crowded_long']:
            bias -= 2
            reasons.append(f"Crowd long ({lsr['longs_pct']:.0f}% of accounts{pctl_txt})")
        elif lsr['crowded_short']:
            bias += 2
            reasons.append(f"Crowd short ({lsr['shorts_pct']:.0f}% of accounts{pctl_txt})")

    return {
        'funding': funding,
        'oi': oi,
        'long_short': lsr,
        'bias': max(-10, min(10, bias)),
        'signal': 'BUY' if bias >= 3 else 'SELL' if bias <= -3 else 'NEUTRAL',
        'reasons': reasons,
        'available': funding.get('available', False) or oi.get('available', False),
    }


def _funding_signal(rate: float) -> str:
    if rate > 0.0008:
        return 'SELL'  # too many longs, expect correction
    if rate < -0.0008:
        return 'BUY'  # too many shorts, expect squeeze
    return 'NEUTRAL'


def _oi_signal(change_1h: float, change_24h: float) -> str:
    if change_1h > 5 and change_24h > 10:
        return 'MOMENTUM'  # new money entering
    if change_1h < -5:
        return 'LIQUIDATION'  # forced exits
    return 'NEUTRAL'
