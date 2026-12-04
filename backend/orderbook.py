"""ULTRAMAX Order Book — bid/ask imbalance and liquidity walls.

Sourced through exchange_feed (OKX primary, Coinbase fallback), NOT Binance.
Binance's depth endpoint answers HTTP 451 from this host and from Railway's,
so this module returned {'available': False} on every single cycle for
months while looking like a normal "no data" condition.
"""
import numpy as np

import exchange_feed as ef
from config import BINANCE_SYMBOLS


async def get_orderbook_imbalance(asset: str) -> dict:
    """Fetch order book and compute bid/ask imbalance.
    Returns: {available, source, bid_volume, ask_volume, imbalance_ratio,
              large_walls: [{side, price, size}], bias}
    """
    if asset not in BINANCE_SYMBOLS:
        return {'available': False, 'reason': 'not crypto'}

    book = await ef.get_depth(asset, levels=100)
    if not book.get('available'):
        return {'available': False, 'reason': book.get('reason', 'feed unavailable')}

    bids = book['bids']
    asks = book['asks']
    bid_prices = [b[0] for b in bids]
    bid_sizes = [b[1] for b in bids]
    ask_prices = [a[0] for a in asks]
    ask_sizes = [a[1] for a in asks]

    bid_volume = float(np.sum(bid_sizes)) if bid_sizes else 0.0
    ask_volume = float(np.sum(ask_sizes)) if ask_sizes else 0.0
    total = bid_volume + ask_volume
    if total <= 0:
        return {'available': False, 'reason': 'book has zero volume'}

    imbalance_ratio = round((bid_volume - ask_volume) / total, 4)

    # Large walls: resting orders more than 3x the average order size.
    all_sizes = bid_sizes + ask_sizes
    avg_size = float(np.mean(all_sizes)) if all_sizes else 0.0
    wall_threshold = avg_size * 3

    large_walls = []
    for price, size in zip(bid_prices, bid_sizes):
        if size > wall_threshold:
            large_walls.append({'side': 'bid', 'price': round(price, 8),
                                'size': round(size, 8)})
    for price, size in zip(ask_prices, ask_sizes):
        if size > wall_threshold:
            large_walls.append({'side': 'ask', 'price': round(price, 8),
                                'size': round(size, 8)})
    large_walls.sort(key=lambda w: w['size'], reverse=True)
    large_walls = large_walls[:10]

    if imbalance_ratio > 0.1:
        bias = 'bullish'
    elif imbalance_ratio < -0.1:
        bias = 'bearish'
    else:
        bias = 'neutral'

    return {
        'available': True,
        'source': book.get('source'),
        'bid_volume': round(bid_volume, 4),
        'ask_volume': round(ask_volume, 4),
        'imbalance_ratio': imbalance_ratio,
        'large_walls': large_walls,
        'bias': bias,
    }
