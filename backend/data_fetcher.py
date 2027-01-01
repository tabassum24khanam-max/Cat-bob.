"""
ULTRAMAX Data Fetcher — Consolidated data fetching from all sources
Binance, Yahoo, Worker proxy, FRED, CoinGecko
"""
import asyncio
import importlib.util
from datetime import datetime
from zoneinfo import ZoneInfo
import httpx
from config import BINANCE_SYMBOLS, YAHOO_SYMBOLS, WORKER_URL, FRED_API_KEY, is_configured

# yfinance for direct Yahoo fallback (no worker needed). Loaded when it is needed: with pandas it takes 60 MB
HAS_YFINANCE = importlib.util.find_spec('yfinance') is not None


async def fetch_binance_candles(symbol: str, interval: str = '1h', limit: int = 300,
                                 end_time_ms: int = None) -> list:
    """Fetch candles from Binance API. Optionally pass end_time_ms for historical data."""
    try:
        params = {'symbol': symbol, 'interval': interval, 'limit': limit}
        if end_time_ms:
            params['endTime'] = int(end_time_ms)
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.get(
                "https://api.binance.com/api/v3/klines",
                params=params
            )
            if resp.status_code == 200:
                data = resp.json()
                return [{'time': int(k[0]) // 1000, 'open': float(k[1]), 'high': float(k[2]),
                         'low': float(k[3]), 'close': float(k[4]), 'volume': float(k[5])} for k in data]
    except Exception:
        pass
    return []


async def fetch_yahoo_candles(symbol: str, interval: str = '1h', limit: int = 300,
                               worker_url: str = None) -> list:
    """Fetch candles via Cloudflare Worker or direct Yahoo."""
    wurl = worker_url or WORKER_URL
    if wurl:
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                resp = await client.get(f"{wurl}/candles", params={'sym': symbol, 'iv': interval})
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get('candles', [])[-limit:]
        except Exception:
            pass

    # Direct Yahoo fallback
    try:
        range_map = {'1h': '60d', '4h': '3mo', '1d': '2y'}
        yrange = range_map.get(interval, '60d')
        async with httpx.AsyncClient(timeout=25) as client:
            resp = await client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                params={'range': yrange, 'interval': interval},
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            d = resp.json()
            res = d.get('chart', {}).get('result', [{}])[0]
            q = res.get('indicators', {}).get('quote', [{}])[0]
            ts_list = res.get('timestamp', [])
            candles = []
            for i, t in enumerate(ts_list):
                if q.get('close', [None])[i] is not None:
                    candles.append({'time': t, 'open': q['open'][i], 'high': q['high'][i],
                                   'low': q['low'][i], 'close': q['close'][i],
                                   'volume': (q.get('volume') or [0])[i] or 0})
            return candles[-limit:]
    except Exception:
        return []


async def fetch_candles(asset: str, interval: str = '1h', limit: int = 300,
                         worker_url: str = None) -> list:
    """Unified candle fetcher — picks Binance or Yahoo based on asset."""
    if asset in BINANCE_SYMBOLS:
        candles = await fetch_binance_candles(BINANCE_SYMBOLS[asset], interval, limit)
        if candles:
            return candles
        # Binance blocked — fall back to Yahoo for crypto (e.g. BTC-USD)
        crypto_yahoo = {'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD',
                        'BNB': 'BNB-USD', 'XRP': 'XRP-USD', 'DOGE': 'DOGE-USD',
                        'ADA': 'ADA-USD', 'AVAX': 'AVAX-USD', 'DOT': 'DOT-USD',
                        'MATIC': 'MATIC-USD', 'LINK': 'LINK-USD', 'UNI': 'UNI-USD'}
        yahoo_sym = crypto_yahoo.get(asset)
        if yahoo_sym:
            return await fetch_yahoo_candles(yahoo_sym, interval, limit, worker_url)
        return []

    symbol = YAHOO_SYMBOLS.get(asset, asset)
    if interval != '1d':
        return await fetch_yahoo_candles(symbol, interval, limit, worker_url)
    days, hours = await asyncio.gather(fetch_yahoo_candles(symbol, '1d', limit, worker_url), fetch_yahoo_candles(symbol, '1h', 60, worker_url))
    return fill_days(days, hours)[-limit:]


def fill_days(days: list, hours: list) -> list:
    """Yahoo leaves the newest daily candle empty until the next open, so the last market day was missing: on 23 Dec 2026
    NVDA looked +0.2% while it had fallen 4.6%. Missing days are put together from the hourly candles."""
    if not days or not hours:
        return days
    ny = lambda c: datetime.fromtimestamp(c['time'], ZoneInfo('America/New_York')).strftime('%Y-%m-%d')
    have, first, new = {ny(c) for c in days}, ny(hours[0]), {}
    for c in hours:
        if ny(c) not in have and ny(c) > max(first, ny(days[-6] if len(days) > 5 else days[0])):       # the first hourly day may be cut in half
            new.setdefault(ny(c), []).append(c)
    made = [{'time': h[0]['time'], 'open': h[0]['open'], 'high': max(x['high'] for x in h), 'low': min(x['low'] for x in h), 'close': h[-1]['close'],
             'volume': sum(x.get('volume') or 0 for x in h)} for h in new.values()]
    return sorted(days + made, key=lambda c: c['time'])


async def fetch_candles_before(asset: str, end_time_sec: int, interval: str = '1h',
                                limit: int = 300) -> list:
    """Fetch historical candles ending at `end_time_sec` (unix seconds).
    Used for backfilling indicator snapshots on past predictions.
    """
    # Crypto: use Binance endTime param
    if asset in BINANCE_SYMBOLS:
        candles = await fetch_binance_candles(
            BINANCE_SYMBOLS[asset], interval, limit,
            end_time_ms=end_time_sec * 1000,
        )
        if candles:
            return candles

        # Binance blocked — fall back to direct Yahoo with period window
        crypto_yahoo = {'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD',
                        'BNB': 'BNB-USD', 'XRP': 'XRP-USD', 'DOGE': 'DOGE-USD',
                        'ADA': 'ADA-USD', 'AVAX': 'AVAX-USD', 'DOT': 'DOT-USD',
                        'MATIC': 'MATIC-USD', 'LINK': 'LINK-USD', 'UNI': 'UNI-USD'}
        yahoo_sym = crypto_yahoo.get(asset)
        if not yahoo_sym:
            return []
    else:
        yahoo_sym = YAHOO_SYMBOLS.get(asset, asset)

    # Yahoo historical window
    return await _fetch_yahoo_window(yahoo_sym, end_time_sec, interval, limit)


async def _fetch_yahoo_window(symbol: str, end_time_sec: int, interval: str = '1h',
                               limit: int = 300) -> list:
    """Direct Yahoo fetch with period1/period2 window ending at end_time_sec."""
    # Interval spacing in seconds
    sec_per = {'1h': 3600, '4h': 14400, '1d': 86400}.get(interval, 3600)
    # Get extra buffer before (2x limit) to ensure enough indicator history
    period1 = end_time_sec - (limit * 2 * sec_per)
    period2 = end_time_sec
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            resp = await client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                params={'period1': period1, 'period2': period2, 'interval': interval},
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            d = resp.json()
            res = d.get('chart', {}).get('result', [{}])[0]
            q = res.get('indicators', {}).get('quote', [{}])[0]
            ts_list = res.get('timestamp', [])
            candles = []
            for i, t in enumerate(ts_list):
                if q.get('close', [None])[i] is not None:
                    candles.append({'time': t, 'open': q['open'][i], 'high': q['high'][i],
                                   'low': q['low'][i], 'close': q['close'][i],
                                   'volume': (q.get('volume') or [0])[i] or 0})
            return [c for c in candles if c['time'] <= end_time_sec][-limit:]
    except Exception:
        return []


async def fetch_macro(worker_url: str = None) -> dict:
    """Fetch macro data (VIX, DXY, etc.) from Worker or direct Yahoo/FRED."""
    # Try worker first
    wurl = worker_url or WORKER_URL
    if wurl:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(f"{wurl}/macro")
                if resp.status_code == 200:
                    return resp.json()
        except Exception:
            pass

    # Direct fallback via yfinance
    if HAS_YFINANCE:
        try:
            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(None, _fetch_macro_yfinance)
            if data:
                return data
        except Exception:
            pass

    # FRED fallback for VIX
    fred_data = await fetch_fred_macro()
    if fred_data:
        return fred_data

    return {}


def _fetch_macro_yfinance() -> dict:
    """Sync helper to fetch VIX/DXY/10Y from yfinance."""
    import yfinance as yf
    result = {}
    tickers = {'^VIX': 'vix', 'DX-Y.NYB': 'dxy', '^TNX': 'ten_year_yield'}
    for sym, key in tickers.items():
        try:
            t = yf.Ticker(sym)
            info = t.fast_info
            result[key] = round(info.last_price, 2)
        except Exception:
            pass
    return result


async def fetch_fear_greed() -> dict:
    """Fetch Crypto Fear & Greed Index."""
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.get("https://api.alternative.me/fng/?limit=2")
            d = resp.json()
            cur = d['data'][0]
            return {'value': int(cur['value']), 'label': cur['value_classification']}
    except Exception:
        return {'value': 50, 'label': 'Neutral'}


async def fetch_onchain(asset: str) -> dict:
    """Perp positioning: funding rate, open interest, long/short ratio.

    Sourced via exchange_feed (OKX), NOT Binance -- Binance answers HTTP 451
    from this host and from Railway's.

    The old Binance version called .json() WITHOUT checking status_code, so a
    451 error body parsed fine and `lastFundingRate` came back missing ->
    float(0) -> funding_rate silently became 0.0. A geo-block therefore
    rendered as "funding is exactly neutral", which is a plausible-looking
    number rather than an obvious failure.

    UNITS: `funding_rate` is a PERCENT (0.01 == 0.01%), matching what the
    news-agent prompt prints. `funding_rate_frac` is the raw fraction.
    Thresholding must use one or the other deliberately -- mixing them is
    what made the FUNDING RATE EXTREME gate fire on any positive funding.
    """
    if asset not in BINANCE_SYMBOLS:
        return {}
    try:
        import exchange_feed as ef
        funding, oi, lsr = await asyncio.gather(
            ef.get_funding(asset),
            ef.get_open_interest(asset),
            ef.get_long_short_ratio(asset),
            return_exceptions=True,
        )
        data = {}
        if isinstance(funding, dict) and funding.get('available'):
            data['funding_rate'] = round(funding['funding_rate'] * 100, 6)  # percent
            data['funding_rate_frac'] = funding['funding_rate']
            data['funding_percentile'] = funding.get('percentile')
            data['funding_source'] = funding.get('source')
        if isinstance(oi, dict) and oi.get('available'):
            data['open_interest'] = oi.get('oi', 0)
            data['oi_change_24h_pct'] = oi.get('oi_change_pct_24h')
        if isinstance(lsr, dict) and lsr.get('available'):
            data['long_short_ratio'] = lsr['ratio']
            data['long_short_percentile'] = lsr.get('percentile')
        return data
    except Exception:
        return {}


async def fetch_fred_data(series_id: str) -> float:
    """Fetch latest value from FRED API. Returns None if key not set."""
    if not is_configured('FRED_API_KEY'):
        return None
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    'series_id': series_id,
                    'api_key': FRED_API_KEY,
                    'file_type': 'json',
                    'sort_order': 'desc',
                    'limit': 1
                }
            )
            if resp.status_code == 200:
                obs = resp.json().get('observations', [])
                if obs and obs[0].get('value') != '.':
                    return float(obs[0]['value'])
    except Exception:
        pass
    return None


async def fetch_fred_macro() -> dict:
    """Fetch key macro indicators from FRED."""
    if not is_configured('FRED_API_KEY'):
        return {}

    series = {
        'VIXCLS': 'vix',
        'DTWEXBGS': 'dxy',
        'DGS10': 'ten_year_yield',
        'FEDFUNDS': 'fed_rate',
        'CPIAUCSL': 'cpi',
    }
    results = {}
    tasks = {name: fetch_fred_data(sid) for sid, name in series.items()}
    for sid, name in series.items():
        val = await fetch_fred_data(sid)
        if val is not None:
            results[name] = val
    return results


async def fetch_coingecko_dominance() -> dict:
    """Fetch BTC dominance and total market cap from CoinGecko."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get("https://api.coingecko.com/api/v3/global")
            if resp.status_code == 200:
                data = resp.json().get('data', {})
                return {
                    'btc_dominance': data.get('market_cap_percentage', {}).get('btc', 0),
                    'total_market_cap': data.get('total_market_cap', {}).get('usd', 0),
                    'total_volume': data.get('total_volume', {}).get('usd', 0),
                }
    except Exception:
        pass
    return {}


async def fetch_current_price(asset: str, worker_url: str = None) -> dict:
    """Fetch current price for a single asset. Returns {'price': float, 'chg': float|None}.
    Priority: Worker (fast) → Binance (crypto only) → yfinance (slow fallback).
    """
    wurl = worker_url or WORKER_URL

    # 1. Worker proxy — fastest for all assets (crypto + stocks + macro)
    if wurl:
        try:
            sym = YAHOO_SYMBOLS.get(asset, asset)
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(f"{wurl}/price?sym={sym}")
                if resp.status_code == 200:
                    d = resp.json()
                    return {'price': d['price'], 'chg': d.get('chg')}
        except Exception:
            pass

    # 2. Binance direct — crypto only, may be blocked on some hosts
    if asset in BINANCE_SYMBOLS:
        try:
            async with httpx.AsyncClient(timeout=12) as client:
                resp = await client.get(
                    f"https://api.binance.com/api/v3/ticker/price?symbol={BINANCE_SYMBOLS[asset]}"
                )
                if resp.status_code == 200:
                    return {'price': float(resp.json()['price'])}
        except Exception:
            pass

    # 3. yfinance — slow but reliable last resort
    if HAS_YFINANCE:
        try:
            crypto_yahoo = {'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD',
                            'BNB': 'BNB-USD', 'XRP': 'XRP-USD', 'DOGE': 'DOGE-USD',
                            'ADA': 'ADA-USD', 'AVAX': 'AVAX-USD', 'DOT': 'DOT-USD',
                            'MATIC': 'MATIC-USD', 'LINK': 'LINK-USD', 'UNI': 'UNI-USD'}
            symbol = crypto_yahoo.get(asset) or YAHOO_SYMBOLS.get(asset, asset)
            loop = asyncio.get_event_loop()
            price = await loop.run_in_executor(None, _get_yfinance_price, symbol)
            if price:
                return {'price': price}
        except Exception:
            pass

    raise Exception(f"Could not fetch price for {asset}")


def _get_yfinance_price(symbol: str) -> float:
    """Sync helper to get latest price from yfinance."""
    import yfinance as yf
    t = yf.Ticker(symbol)
    return t.fast_info.last_price
