"""Is the win rate real edge, or a lucky sample? Statistics on the bot's OWN trades.

A win rate alone can't answer that: an 87% win rate over 15 trades has a 95%
interval of roughly 62-96%, and a high win rate with small wins and a few large
losses still loses money. This reports, per book:
  - win rate with a 95% Wilson interval (how sure we are of the number)
  - expectancy per trade with a 95% bootstrap interval
  - profit factor, payoff ratio (avg win / avg loss)
  - break-even win rate implied by the payoff ratio
  - a verdict: EDGE only if the LOWER bound of expectancy is above zero.
"""
import math
import random


def _wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def _boot_mean(xs, iters=2000, seed=7):
    if len(xs) < 2:
        return (None, None)
    rnd = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (round(means[int(0.025 * iters)], 2), round(means[int(0.975 * iters)], 2))


def report(pnls: list, open_pnls: list = None) -> dict:
    """pnls: closed-trade P&L in USD. open_pnls: open positions marked to market."""
    open_pnls = open_pnls or []
    allp = list(pnls) + list(open_pnls)          # 'real' view: open trades count
    n = len(allp)
    if n == 0:
        return {'n': 0, 'verdict': 'NO TRADES YET'}
    wins = [x for x in allp if x > 0]
    losses = [-x for x in allp if x < 0]
    w = len(wins)
    avg_w = sum(wins) / w if w else 0.0
    avg_l = sum(losses) / len(losses) if losses else 0.0
    payoff = (avg_w / avg_l) if avg_l > 0 else None
    breakeven_wr = (100 / (1 + payoff)) if payoff else None
    exp = sum(allp) / n
    lo, hi = _boot_mean(allp)
    wr_lo, wr_hi = _wilson(w, n)
    pf = (sum(wins) / sum(losses)) if losses else None
    if n < 30:
        verdict = f'TOO FEW TRADES ({n}) — need 30+ before this means anything'
    elif lo is not None and lo > 0:
        verdict = 'EDGE: expectancy is positive even at the pessimistic end of its range'
    elif hi is not None and hi < 0:
        verdict = 'NEGATIVE EDGE: losing money even at the optimistic end'
    else:
        verdict = 'UNPROVEN: expectancy range still includes zero — keep paper trading'
    return {
        'n': n, 'closed': len(pnls), 'open': len(open_pnls),
        'win_rate_real': round(100 * w / n, 1), 'win_rate_95ci': [wr_lo, wr_hi],
        'expectancy_usd': round(exp, 2), 'expectancy_95ci': [lo, hi],
        'profit_factor': round(pf, 2) if pf else None,
        'avg_win_usd': round(avg_w, 2), 'avg_loss_usd': round(avg_l, 2),
        'payoff_ratio': round(payoff, 2) if payoff else None,
        'breakeven_win_rate': round(breakeven_wr, 1) if breakeven_wr else None,
        'total_usd': round(sum(allp), 2),
        'verdict': verdict,
    }
