"""
ULTRAMAX Exchange Feed — one adapter, several exchanges, automatic failover.

WHY THIS EXISTS
---------------
Every crypto microstructure feed in this project was hardwired to Binance
(api.binance.com / fapi.binance.com / stream.binance.com). Binance answers
HTTP 451 "Service unavailable from a restricted location" from this host and
from Railway's. Verified 2026-12-03:

    api.binance.com/api/v3/ticker/price   -> 451
    fapi.binance.com/fapi/v1/premiumIndex -> 451

The consequence was NOT a loud failure. Every one of those modules caught the
error and returned {'available': False}, so the bot ran for months reporting
"no funding data this cycle", "no order flow", "orderbook unavailable" as if
those were normal market conditions rather than a dead integration. Five
advertised intelligence feeds were permanently dark:

    orderbook.py        bid/ask imbalance, liquidity walls
    funding_oi.py       funding rate, open interest
    liquidations.py     liquidation cascades
    order_flow.py       depth + taker aggression (CVD)
    tick_engine.py      live tick stream / CVD

This module replaces the dead primitives with exchanges that DO answer, and
fails over between them instead of trusting any single venue. Verified
reachable from this host on 2026-12-03:

    OKX       (www.okx.com)                candles, books, funding, OI,
                                           trades, taker volume, long/short,
                                           liquidations                  200
    Coinbase  (api.exchange.coinbase.com)  candles, book L2, trades       200
    Kraken    (api.kraken.com)             OHLC                          200
    Bybit     (api.bybit.com)              403 CloudFront country block  DEAD
    Binance   (api/fapi.binance.com)       451 geo-restricted            DEAD

DESIGN RULES
------------
1. Never silently return "unavailable" for an integration failure. Every
   return carries `source` (which venue answered) and, on failure, `reason`
   (what actually went wrong). A dead integration must look different from a
   quiet market.
2. Perpetual-swap data (funding, OI, liquidations) only exists for perps. For
   an asset with no perp listing that is a legitimate 'no such market', and
   it says so.
3. All functions are read-only public endpoints. No API keys, no auth, no
   order placement. Nothing here can move money.
"""
import asyncio
import time
from typing import Optional

import httpx

# ── Symbol maps per venue ───────────────────────────────────────────────────
# Only assets that actually have liquid markets. An asset absent from a map
# means "this venue has no market for it", which is different from an error.
OKX_SPOT = {
    'BTC': 'BTC-USDT', 'ETH': 'ETH-USDT', 'SOL': 'SOL-USDT',
    'BNB': 'BNB-USDT', 'XRP': 'XRP-USDT', 'DOGE': 'DOGE-USDT',
}
OKX_SWAP = {
    'BTC': 'BTC-USDT-SWAP', 'ETH': 'ETH-USDT-SWAP', 'SOL': 'SOL-USDT-SWAP',
    'BNB': 'BNB-USDT-SWAP', 'XRP': 'XRP-USDT-SWAP', 'DOGE': 'DOGE-USDT-SWAP',
}
OKX_CCY = {
    'BTC': 'BTC', 'ETH': 'ETH', 'SOL': 'SOL',
    'BNB': 'BNB', 'XRP': 'XRP', 'DOGE': 'DOGE',
}
COINBASE_SPOT = {
    'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD',
    'XRP': 'XRP-USD', 'DOGE': 'DOGE-USD',
}
KRAKEN_PAIR = {
    'BTC': 'XBTUSD', 'ETH': 'ETHUSD', 'SOL': 'SOLUSD',
    'XRP': 'XRPUSD', 'DOGE': 'DOGEUSD',
}

OKX = "https://www.okx.com"
COINBASE = "https://api.exchange.coinbase.com"
KRAKEN = "https://api.kraken.com"

_UA = {"User-Agent": "Mozilla/5.0 (compatible; ULTRAMAX/1.0)"}
_TIMEOUT = 12.0

# Per-venue health, so a venue that is down stops being retried every cycle.
# {venue: {'fails': int, 'muted_until': ts}}
_health: dict = {}
_MUTE_AFTER_FAILS = 3
_MUTE_SECONDS = 600


def _venue_ok(venue: str) -> bool:
    h = _health.get(venue)
    if not h:
        return True
    return time.time() >= h.get('muted_until', 0)


def _mark(venue: str, ok: bool):
    h = _health.setdefault(venue, {'fails': 0, 'muted_until': 0})
    if ok:
        h['fails'] = 0
        h['muted_until'] = 0
    else:
        h['fails'] += 1
        if h['fails'] >= _MUTE_AFTER_FAILS:
            h['muted_until'] = time.time() + _MUTE_SECONDS
            h['fails'] = 0


def feed_health() -> dict:
    """Which venues are currently muted, for the dashboard/diagnostics."""
    now = time.time()
    return {
        v: {
            'muted': now < h.get('muted_until', 0),
            'muted_for_s': max(0, int(h.get('muted_until', 0) - now)),
            'recent_fails': h.get('fails', 0),
        }
        for v, h in _health.items()
    }


async def _get(venue: str, url: str, params: dict = None) -> tuple:
    """(json, error_string). Never raises."""
    if not _venue_ok(venue):
        return None, f"{venue} muted after repeated failures"
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, headers=_UA) as c:
            r = await c.get(url, params=params)
            if r.status_code != 200:
                _mark(venue, False)
                return None, f"{venue} HTTP {r.status_code}: {r.text[:90]}"
            _mark(venue, True)
            return r.json(), None
    except Exception as e:
        _mark(venue, False)
        return None, f"{venue} {type(e).__name__}: {str(e)[:80]}"


def _okx_rows(payload) -> list:
    """OKX wraps everything in {code:'0', data:[...]}. code != '0' is an error."""
    if not isinstance(payload, dict):
        return []
    if str(payload.get('code')) != '0':
        return []
    return payload.get('data') or []


# ── ORDER BOOK DEPTH ───────────────────────────────────────────────────────
async def get_depth(asset: str, levels: int = 100) -> dict:
    """Unified L2 order book.
    -> {available, source, bids: [[price, size]], asks: [[price, size]]}
    """
    errors = []

    if asset in OKX_SPOT:
        data, err = await _get('okx', f"{OKX}/api/v5/market/books",
                               {'instId': OKX_SPOT[asset], 'sz': min(levels, 400)})
        if err:
            errors.append(err)
        else:
            rows = _okx_rows(data)
            if rows:
                book = rows[0]
                bids = [[float(b[0]), float(b[1])] for b in book.get('bids', [])]
                asks = [[float(a[0]), float(a[1])] for a in book.get('asks', [])]
                if bids and asks:
                    return {'available': True, 'source': 'okx', 'bids': bids, 'asks': asks}
            errors.append('okx returned no book rows')

    if asset in COINBASE_SPOT:
        data, err = await _get('coinbase',
                               f"{COINBASE}/products/{COINBASE_SPOT[asset]}/book",
                               {'level': 2})
        if err:
            errors.append(err)
        else:
            bids = [[float(b[0]), float(b[1])] for b in (data or {}).get('bids', [])][:levels]
            asks = [[float(a[0]), float(a[1])] for a in (data or {}).get('asks', [])][:levels]
            if bids and asks:
                return {'available': True, 'source': 'coinbase', 'bids': bids, 'asks': asks}
            errors.append('coinbase returned no book rows')

    if asset not in OKX_SPOT and asset not in COINBASE_SPOT:
        return {'available': False, 'reason': f'no spot market mapped for {asset}'}
    return {'available': False, 'reason': '; '.join(errors) or 'all venues failed'}


# ── FUNDING RATE (perps) ───────────────────────────────────────────────────
async def get_funding(asset: str) -> dict:
    """-> {available, source, funding_rate (fraction, 0.0001 = 0.01%),
           funding_rate_pct, next_funding_time, avg_8h, percentile}

    `percentile` is the scale-free extremeness measure (see _percentile_of).
    Prefer it over absolute cutoffs: funding scales differ by venue and by
    market regime, so a fixed 0.08% "extreme" line misfires in both
    directions as volatility changes.
    """
    if asset not in OKX_SWAP:
        return {'available': False, 'reason': f'no perp market mapped for {asset}'}
    data, err = await _get('okx', f"{OKX}/api/v5/public/funding-rate",
                           {'instId': OKX_SWAP[asset]})
    if err:
        return {'available': False, 'reason': err}
    rows = _okx_rows(data)
    if not rows:
        return {'available': False, 'reason': 'okx returned no funding rows'}
    r = rows[0]
    try:
        rate = float(r.get('fundingRate', 0) or 0)
    except (TypeError, ValueError):
        return {'available': False, 'reason': 'okx funding rate unparseable'}

    avg_8h, pct, n_hist = rate, None, 0
    hist, herr = await _get('okx', f"{OKX}/api/v5/public/funding-rate-history",
                            {'instId': OKX_SWAP[asset], 'limit': '100'})
    if not herr:
        try:
            series = [float(h['fundingRate']) for h in _okx_rows(hist)]
        except (TypeError, ValueError, KeyError):
            series = []
        if series:
            n_hist = len(series)
            avg_8h = sum(series[:3]) / min(3, len(series))
            pct = _percentile_of(rate, series)

    return {
        'available': True, 'source': 'okx',
        'funding_rate': rate,
        'funding_rate_pct': round(rate * 100, 6),
        'next_funding_time': r.get('fundingTime'),
        'avg_8h': avg_8h,
        'percentile': pct,
        'n_history': n_hist,
    }


# ── OPEN INTEREST (perps) ──────────────────────────────────────────────────
async def get_open_interest(asset: str) -> dict:
    """-> {available, source, oi (contracts), oi_usd, oi_change_pct_24h}"""
    if asset not in OKX_SWAP:
        return {'available': False, 'reason': f'no perp market mapped for {asset}'}

    data, err = await _get('okx', f"{OKX}/api/v5/public/open-interest",
                           {'instType': 'SWAP', 'instId': OKX_SWAP[asset]})
    if err:
        return {'available': False, 'reason': err}
    rows = _okx_rows(data)
    if not rows:
        return {'available': False, 'reason': 'okx returned no OI rows'}
    try:
        oi = float(rows[0].get('oi', 0) or 0)
        oi_ccy = float(rows[0].get('oiCcy', 0) or 0)
    except (TypeError, ValueError):
        return {'available': False, 'reason': 'okx OI unparseable'}

    # OI history gives us the change, which is the part that actually carries
    # signal (rising OI into a move = new money, not just churn).
    change_24h = change_1h = None
    hist, herr = await _get('okx', f"{OKX}/api/v5/rubik/stat/contracts/open-interest-volume",
                            {'ccy': OKX_CCY.get(asset, asset), 'period': '1H'})
    if not herr:
        hrows = _okx_rows(hist)
        # rows: [ts, oi_usd, vol_usd], newest first
        try:
            if len(hrows) >= 2:
                now_oi = float(hrows[0][1])
                hr_ago = float(hrows[1][1])
                if hr_ago:
                    change_1h = round((now_oi - hr_ago) / hr_ago * 100, 2)
            if len(hrows) >= 25:
                now_oi = float(hrows[0][1])
                day_ago = float(hrows[24][1])
                if day_ago:
                    change_24h = round((now_oi - day_ago) / day_ago * 100, 2)
        except (TypeError, ValueError, IndexError):
            pass

    return {
        'available': True, 'source': 'okx',
        'oi': oi, 'oi_ccy': oi_ccy,
        'oi_change_pct_1h': change_1h,
        'oi_change_pct_24h': change_24h,
    }


# ── TAKER FLOW (the honest CVD replacement) ────────────────────────────────
async def get_taker_flow(asset: str, period: str = '1H') -> dict:
    """Aggregate taker buy vs sell volume — the same thing the dead tick-stream
    CVD was trying to measure, but from a REST endpoint that actually answers.
    -> {available, source, buy_vol, sell_vol, ratio, cvd_pct, bias}
    """
    if asset not in OKX_CCY:
        return {'available': False, 'reason': f'no market mapped for {asset}'}
    data, err = await _get('okx', f"{OKX}/api/v5/rubik/stat/taker-volume",
                           {'ccy': OKX_CCY[asset], 'instType': 'SPOT', 'period': period})
    if err:
        return {'available': False, 'reason': err}
    rows = _okx_rows(data)
    if not rows:
        return {'available': False, 'reason': 'okx returned no taker-volume rows'}
    # rows: [ts, sellVol, buyVol], newest first
    try:
        sell_v = sum(float(r[1]) for r in rows[:24])
        buy_v = sum(float(r[2]) for r in rows[:24])
    except (TypeError, ValueError, IndexError):
        return {'available': False, 'reason': 'okx taker volume unparseable'}
    total = buy_v + sell_v
    if total <= 0:
        return {'available': False, 'reason': 'zero taker volume'}
    cvd_pct = round((buy_v - sell_v) / total * 100, 2)
    return {
        'available': True, 'source': 'okx',
        'buy_vol': round(buy_v, 2), 'sell_vol': round(sell_v, 2),
        'ratio': round(buy_v / sell_v, 4) if sell_v else None,
        'cvd_pct': cvd_pct,
        'bias': 'bullish' if cvd_pct > 5 else 'bearish' if cvd_pct < -5 else 'neutral',
    }


def _percentile_of(value: float, history: list) -> Optional[float]:
    """Where `value` sits inside its OWN trailing distribution, 0-100.

    This exists because absolute thresholds do not transfer between venues.
    Binance's long/short ratio and OKX's are different statistics on
    different scales: the old Binance-tuned rule `crowded_long = ratio > 2.5`
    fires on 79% of all hours when fed OKX's numbers (measured over 720
    hourly points on 2026-12-03, where OKX BTC ran min 1.51 / median 2.86 /
    max 4.29). A signal that is on 79% of the time is not a signal.
    Percentile-of-own-history is scale-free, so it survives a venue swap and
    is a better crowding measure than a hardcoded constant either way.
    """
    if not history:
        return None
    below = sum(1 for h in history if h < value)
    return round(below / len(history) * 100, 1)


# ── LONG/SHORT ACCOUNT RATIO ───────────────────────────────────────────────
async def get_long_short_ratio(asset: str, period: str = '1H') -> dict:
    """-> {available, source, ratio, prev_ratio, trend, percentile, n_history}

    `percentile` is the honest crowding measure: 95 means positioning is more
    long-skewed than 95% of the trailing window. Callers should threshold on
    THAT, not on `ratio`.
    """
    if asset not in OKX_CCY:
        return {'available': False, 'reason': f'no market mapped for {asset}'}
    data, err = await _get('okx', f"{OKX}/api/v5/rubik/stat/contracts/long-short-account-ratio",
                           {'ccy': OKX_CCY[asset], 'period': period})
    if err:
        return {'available': False, 'reason': err}
    rows = _okx_rows(data)
    if not rows:
        return {'available': False, 'reason': 'okx returned no long/short rows'}
    try:
        series = [float(r[1]) for r in rows]
    except (TypeError, ValueError, IndexError):
        return {'available': False, 'reason': 'okx long/short unparseable'}
    ratio = series[0]
    prev = series[1] if len(series) > 1 else ratio
    return {
        'available': True, 'source': 'okx',
        'ratio': round(ratio, 4), 'prev_ratio': round(prev, 4),
        'trend': 'rising' if ratio > prev else 'falling' if ratio < prev else 'flat',
        'percentile': _percentile_of(ratio, series),
        'n_history': len(series),
        'median': round(sorted(series)[len(series) // 2], 4),
    }


# ── LIQUIDATIONS ───────────────────────────────────────────────────────────
async def get_liquidations(asset: str) -> dict:
    """Recent forced liquidations on the perp.
    -> {available, source, count, long_liq_usd, short_liq_usd, bias}
    """
    if asset not in OKX_CCY:
        return {'available': False, 'reason': f'no perp market mapped for {asset}'}
    data, err = await _get('okx', f"{OKX}/api/v5/public/liquidation-orders", {
        'instType': 'SWAP', 'uly': f"{OKX_CCY[asset]}-USDT",
        'state': 'filled', 'limit': '100',
    })
    if err:
        return {'available': False, 'reason': err}
    rows = _okx_rows(data)
    if not rows:
        return {'available': True, 'source': 'okx', 'count': 0,
                'long_liq_usd': 0.0, 'short_liq_usd': 0.0, 'bias': 'neutral',
                'note': 'no liquidations reported in window'}
    long_usd = short_usd = 0.0
    count = 0
    events = []
    for block in rows:
        for d in (block.get('details') or []):
            try:
                sz = float(d.get('sz', 0) or 0)
                px = float(d.get('bkPx', 0) or 0)
                ts = int(d.get('ts', 0) or 0)
            except (TypeError, ValueError):
                continue
            notional = sz * px
            count += 1
            # OKX reports the side of the liquidating ORDER: a long being
            # force-closed is sold, so side 'sell' == a long got liquidated.
            is_long_liq = d.get('side') == 'sell'
            if is_long_liq:
                long_usd += notional
            else:
                short_usd += notional
            events.append({
                # 'SELL' == a long was liquidated, matching the convention
                # the existing downstream summary builder already expects.
                'side': 'SELL' if is_long_liq else 'BUY',
                'price': px, 'qty': sz, 'usd': round(notional, 2), 'ts': ts,
            })
    total = long_usd + short_usd
    bias = 'neutral'
    if total > 0:
        skew = (short_usd - long_usd) / total
        # Shorts getting liquidated = forced buying = upward pressure.
        bias = 'bullish' if skew > 0.25 else 'bearish' if skew < -0.25 else 'neutral'
    events.sort(key=lambda e: e['ts'], reverse=True)
    return {
        'available': True, 'source': 'okx', 'count': count,
        'long_liq_usd': round(long_usd, 2), 'short_liq_usd': round(short_usd, 2),
        'bias': bias, 'events': events,
    }


# ── CANDLES (failover for the primary candle path) ─────────────────────────
_OKX_BAR = {'1m': '1m', '5m': '5m', '15m': '15m', '30m': '30m',
            '1h': '1H', '4h': '4H', '1d': '1D'}
_CB_GRAN = {'1m': 60, '5m': 300, '15m': 900, '1h': 3600, '6h': 21600, '1d': 86400}
_KR_INT = {'1m': 1, '5m': 5, '15m': 15, '30m': 30, '1h': 60, '4h': 240, '1d': 1440}


async def get_candles(asset: str, interval: str = '1h', limit: int = 300) -> dict:
    """OHLCV with venue failover, oldest-first (the convention the rest of
    this codebase expects).
    -> {available, source, candles: [{time, open, high, low, close, volume}]}
    """
    errors = []

    if asset in OKX_SPOT and interval in _OKX_BAR:
        data, err = await _get('okx', f"{OKX}/api/v5/market/candles", {
            'instId': OKX_SPOT[asset], 'bar': _OKX_BAR[interval],
            'limit': str(min(limit, 300)),
        })
        if err:
            errors.append(err)
        else:
            rows = _okx_rows(data)
            out = []
            for r in rows:  # [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
                try:
                    out.append({'time': int(r[0]) // 1000, 'open': float(r[1]),
                                'high': float(r[2]), 'low': float(r[3]),
                                'close': float(r[4]), 'volume': float(r[5])})
                except (TypeError, ValueError, IndexError):
                    continue
            if out:
                out.sort(key=lambda c: c['time'])
                return {'available': True, 'source': 'okx', 'candles': out}
            errors.append('okx returned no parseable candles')

    if asset in COINBASE_SPOT and interval in _CB_GRAN:
        data, err = await _get('coinbase',
                               f"{COINBASE}/products/{COINBASE_SPOT[asset]}/candles",
                               {'granularity': _CB_GRAN[interval]})
        if err:
            errors.append(err)
        else:
            out = []
            for r in (data or []):  # [ts, low, high, open, close, volume]
                try:
                    out.append({'time': int(r[0]), 'low': float(r[1]), 'high': float(r[2]),
                                'open': float(r[3]), 'close': float(r[4]),
                                'volume': float(r[5])})
                except (TypeError, ValueError, IndexError):
                    continue
            if out:
                out.sort(key=lambda c: c['time'])
                return {'available': True, 'source': 'coinbase', 'candles': out[-limit:]}
            errors.append('coinbase returned no parseable candles')

    if asset in KRAKEN_PAIR and interval in _KR_INT:
        data, err = await _get('kraken', f"{KRAKEN}/0/public/OHLC",
                               {'pair': KRAKEN_PAIR[asset], 'interval': _KR_INT[interval]})
        if err:
            errors.append(err)
        else:
            result = (data or {}).get('result', {}) or {}
            series = next((v for k, v in result.items() if k != 'last'), [])
            out = []
            for r in series:  # [ts, o, h, l, c, vwap, vol, count]
                try:
                    out.append({'time': int(r[0]), 'open': float(r[1]), 'high': float(r[2]),
                                'low': float(r[3]), 'close': float(r[4]),
                                'volume': float(r[6])})
                except (TypeError, ValueError, IndexError):
                    continue
            if out:
                out.sort(key=lambda c: c['time'])
                return {'available': True, 'source': 'kraken', 'candles': out[-limit:]}
            errors.append('kraken returned no parseable candles')

    if asset not in OKX_SPOT and asset not in COINBASE_SPOT and asset not in KRAKEN_PAIR:
        return {'available': False, 'reason': f'no crypto market mapped for {asset}'}
    return {'available': False, 'reason': '; '.join(errors) or 'all venues failed'}


async def selftest(assets=('BTC', 'ETH')) -> dict:
    """Probe every primitive so a dead integration is visible on demand
    instead of being discovered months later in a forensic export."""
    out = {}
    for a in assets:
        depth, fund, oi, taker, ls, liq, cnd = await asyncio.gather(
            get_depth(a), get_funding(a), get_open_interest(a),
            get_taker_flow(a), get_long_short_ratio(a), get_liquidations(a),
            get_candles(a, '1h', 50),
        )
        out[a] = {
            'depth': depth.get('available'), 'depth_src': depth.get('source'),
            'funding': fund.get('available'), 'funding_pct': fund.get('funding_rate_pct'),
            'open_interest': oi.get('available'), 'oi_chg_24h': oi.get('oi_change_pct_24h'),
            'taker_flow': taker.get('available'), 'cvd_pct': taker.get('cvd_pct'),
            'long_short': ls.get('available'), 'ls_ratio': ls.get('ratio'),
            'liquidations': liq.get('available'), 'liq_count': liq.get('count'),
            'candles': cnd.get('available'), 'candles_src': cnd.get('source'),
            'n_candles': len(cnd.get('candles', [])),
        }
        for label, res in (('depth', depth), ('funding', fund), ('oi', oi),
                           ('taker', taker), ('long_short', ls), ('liq', liq),
                           ('candles', cnd)):
            if not res.get('available'):
                out[a][f'{label}_reason'] = res.get('reason')
    out['_venue_health'] = feed_health()
    return out


# ── RECENT TRADES (taker aggression) ───────────────────────────────────────
async def get_recent_trades(asset: str, limit: int = 300) -> dict:
    """Recent trades normalized to the shape the existing order-flow analyzer
    expects: [{price, qty, isBuyerMaker, ts}].

    TAKER-SIDE SEMANTICS -- read carefully, these differ per venue and
    getting them backwards silently INVERTS the entire order-flow signal:

      OKX  /api/v5/market/trades -> `side` is the TAKER's side.
             side == 'sell'  =>  taker sold into the bid
                             =>  the buyer was the maker
                             =>  isBuyerMaker = True

      Coinbase /products/X/trades -> `side` is the MAKER's side.
             side == 'buy'   =>  the resting maker order was a buy
                             =>  the taker sold into it
                             =>  isBuyerMaker = True

    Both therefore map to isBuyerMaker=True in the "taker sold" case, but
    for opposite-looking reasons. Do not "simplify" this.
    """
    errors = []

    if asset in OKX_SPOT:
        data, err = await _get('okx', f"{OKX}/api/v5/market/trades",
                               {'instId': OKX_SPOT[asset], 'limit': str(min(limit, 500))})
        if err:
            errors.append(err)
        else:
            out = []
            for t in _okx_rows(data):
                try:
                    out.append({
                        'price': float(t['px']), 'qty': float(t['sz']),
                        'isBuyerMaker': t.get('side') == 'sell',
                        'ts': int(t.get('ts', 0) or 0),
                    })
                except (TypeError, ValueError, KeyError):
                    continue
            if out:
                return {'available': True, 'source': 'okx', 'trades': out}
            errors.append('okx returned no parseable trades')

    if asset in COINBASE_SPOT:
        data, err = await _get('coinbase',
                               f"{COINBASE}/products/{COINBASE_SPOT[asset]}/trades")
        if err:
            errors.append(err)
        else:
            out = []
            for t in (data or [])[:limit]:
                try:
                    out.append({
                        'price': float(t['price']), 'qty': float(t['size']),
                        'isBuyerMaker': t.get('side') == 'buy',
                        'ts': 0,
                    })
                except (TypeError, ValueError, KeyError):
                    continue
            if out:
                return {'available': True, 'source': 'coinbase', 'trades': out}
            errors.append('coinbase returned no parseable trades')

    if asset not in OKX_SPOT and asset not in COINBASE_SPOT:
        return {'available': False, 'reason': f'no spot market mapped for {asset}'}
    return {'available': False, 'reason': '; '.join(errors) or 'all venues failed'}
