"""
ULTRAMAX Backtest Harness — the gate that decides whether real money is justified.

WHY THIS EXISTS
---------------
Before this file, the project had no way to measure whether any of its ~40
features produced edge. `walkforward.py` is NOT a backtester: it replays the
bot's own past live predictions, needs 30+ already-rated trades to say
anything, trains nothing (its `train_set` is computed and never used), and
applies no trading costs. It is an accuracy reporter for trades already made.

So the only evidence the system has ever produced about itself is a handful
of live paper runs. That is not enough to conclude anything. From the
look-ahead-free LLM-agent benchmark (arXiv 2611.19530): two runs of the SAME
model differing only in random seed finished 5.2 percentage points apart on
average -- more than half the 8.7-point spread between the best and worst
model tested. A handful of runs cannot separate skill from seed noise.

WHAT THIS MEASURES
------------------
The MECHANICAL core, bar by bar, over 2 years of real hourly history, with
real costs. Not the LLM layer -- replaying thousands of LLM calls is
expensive, and the published evidence says prompt-only LLM agents produce no
significant alpha anyway (median 78% of their return was explained by market
and style exposure). So the question this answers is the one that actually
matters first:

    Does the bot's mechanical core beat buy-and-hold and a plain
    trend-following rule, after costs?

If it does not, the LLM layer is decorating a losing core, and no amount of
agent engineering fixes that.

WHY THE ML ENSEMBLE IS NOT IN HERE
----------------------------------
The per-asset models in data/ml_*.pkl.gz were trained by ml_trainer on
~2 years of Yahoo hourly history -- the SAME period this harness tests on.
Scoring them here would be pure in-sample leakage and would produce a
flattering, meaningless number. Validating the ML layer requires retraining
inside each walk-forward fold on that fold's past only. That is a separate
job, flagged in the master plan, and it must not be faked by reusing the
existing artifacts.

NO LOOK-AHEAD
-------------
Indicators at decision bar i use candles[.. i] inclusive and nothing later.
Orders fill at bar i+1's OPEN, never bar i's close. Costs are charged on
every change in position size. These three rules are the difference between
a real backtest and a flattering one.
"""
import asyncio
import math
import sys
import time
import warnings
from typing import Callable, Optional

warnings.filterwarnings("ignore")

from indicators import compute_indicators
from trading_engine import ROUND_TRIP_COST_BPS
from config import get_asset_type

WARMUP = 300          # bars of history each indicator computation sees
HOURS_PER_YEAR = 24 * 365


# ── STRATEGIES ─────────────────────────────────────────────────────────────
# Each takes the indicator dict at the decision bar and returns a target
# position: +1 long, -1 short, 0 flat. Pure functions of present data only.

def s_buy_hold(ind) -> int:
    return 1


def s_trend_ma(ind) -> int:
    """Classic trend following: price above/below its own moving averages.
    This is the baseline that beat every LLM agent in the benchmark paper
    (+19.0% vs +12.1% SPY in 2026, while no model averaged above 8.1%)."""
    if ind.get('dist_e20', 0) > 0 and ind.get('dist_e50', 0) > 0:
        return 1
    if ind.get('dist_e20', 0) < 0 and ind.get('dist_e50', 0) < 0:
        return -1
    return 0


def s_trend_long_only(ind) -> int:
    """Same trend rule, long or flat. Shorting crypto spot is not free, and
    buy-and-hold is a brutal benchmark in this asset class, so the long-only
    variant is the honest comparison for a spot account."""
    return 1 if (ind.get('dist_e20', 0) > 0 and ind.get('dist_e50', 0) > 0) else 0


def s_supertrend_adx(ind) -> int:
    """The bot's own supertrend, filtered by ADX so it stands down in chop."""
    if ind.get('adx', 0) < 20:
        return 0
    return 1 if ind.get('supertrend_bull') else -1


def s_bot_consensus(ind) -> int:
    """THE BOT'S OWN FALLBACK RULE, lifted verbatim from main.py.

    When the judge returns NO_TRADE in bot mode, the autotrader derives a
    direction from exactly this 5-signal majority vote. In practice -- with
    no API keys, with a dead agent, or any time the judge abstains -- this
    IS what the bot trades. It has never been measured.
    """
    score = sum([
        1 if ind.get('macd_hist', 0) > 0 else -1,
        1 if ind.get('dist_e20', 0) > 0 else -1,
        1 if ind.get('trend_slope', 0) > 0 else -1,
        1 if ind.get('supertrend_bull', False) else -1,
        1 if ind.get('kalman_trend', 0) > 0 else -1,
    ])
    return 1 if score > 0 else -1


def s_bot_consensus_chopfilter(ind) -> int:
    """The bot's consensus rule PLUS its own chop detector as a gate.
    Tests directly whether the chop filter adds or destroys value -- it was
    silently dead for months (adx/bb_width missing from the dict it read),
    so its contribution has never been observed either."""
    adx = ind.get('adx', 25)
    hurst = ind.get('hurst_exp', 0.5)
    entropy = ind.get('entropy_ratio', 0.5)
    bb_w = ind.get('bb_width', 0.03)
    chop = 0.0
    if adx < 20: chop += 0.25
    if adx < 15: chop += 0.20
    if 0.45 <= hurst <= 0.55: chop += 0.20
    if entropy > 0.85: chop += 0.15
    if 0 < bb_w < 0.02: chop += 0.20
    if chop >= 0.5:
        return 0
    return s_bot_consensus(ind)


def s_rsi_meanrev(ind) -> int:
    """Mean reversion on RSI extremes, only when Hurst says mean-reverting."""
    if ind.get('hurst_exp', 0.5) > 0.5:
        return 0
    rsi = ind.get('rsi14', 50)
    if rsi < 30: return 1
    if rsi > 70: return -1
    return 0


STRATEGIES: dict = {
    'buy_hold': s_buy_hold,
    'trend_ma': s_trend_ma,
    'trend_long_only': s_trend_long_only,
    'supertrend_adx': s_supertrend_adx,
    'bot_consensus': s_bot_consensus,
    'bot_consensus_chopfilter': s_bot_consensus_chopfilter,
    'rsi_meanrev': s_rsi_meanrev,
}


# ── METRICS ────────────────────────────────────────────────────────────────
def _metrics(equity: list, rets: list, trades: list, exposure_bars: int,
             n_bars: int, bars_per_year: float) -> dict:
    if not equity or len(equity) < 2:
        return {'error': 'no equity curve'}

    total_ret = (equity[-1] / equity[0] - 1) * 100
    years = n_bars / bars_per_year if bars_per_year else 0
    cagr = ((equity[-1] / equity[0]) ** (1 / years) - 1) * 100 if years > 0.1 else float('nan')

    mean_r = sum(rets) / len(rets) if rets else 0.0
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1) if len(rets) > 1 else 0.0
    sd = math.sqrt(var)
    sharpe = (mean_r / sd * math.sqrt(bars_per_year)) if sd > 0 else 0.0

    down = [r for r in rets if r < 0]
    dsd = math.sqrt(sum(r * r for r in down) / len(down)) if down else 0.0
    sortino = (mean_r / dsd * math.sqrt(bars_per_year)) if dsd > 0 else 0.0

    peak = equity[0]
    max_dd = 0.0
    for e in equity:
        peak = max(peak, e)
        if peak > 0:
            max_dd = max(max_dd, (peak - e) / peak * 100)

    wins = [t for t in trades if t > 0]
    hit = len(wins) / len(trades) * 100 if trades else 0.0
    gross_win = sum(wins)
    gross_loss = -sum(t for t in trades if t < 0)
    pf = (gross_win / gross_loss) if gross_loss > 0 else float('inf') if gross_win > 0 else 0.0

    return {
        'total_return_pct': round(total_ret, 2),
        'cagr_pct': round(cagr, 2) if cagr == cagr else None,
        'sharpe': round(sharpe, 2),
        'sortino': round(sortino, 2),
        'max_drawdown_pct': round(max_dd, 2),
        'calmar': round(cagr / max_dd, 2) if (max_dd > 0 and cagr == cagr) else None,
        'n_trades': len(trades),
        'hit_rate_pct': round(hit, 1),
        'profit_factor': round(pf, 2) if pf != float('inf') else None,
        'avg_trade_pct': round(sum(trades) / len(trades) * 100, 3) if trades else 0.0,
        'exposure_pct': round(exposure_bars / n_bars * 100, 1) if n_bars else 0.0,
    }


def _deflated_note(sharpe: float, n_strategies: int, n_bars: int) -> str:
    """Testing N strategies on one history inflates the best observed Sharpe.
    Expected max |Sharpe| under the null (no skill) grows with sqrt(log N),
    so a 'winner' must clear that bar before it means anything."""
    if n_bars < 2 or n_strategies < 2:
        return ""
    se = 1.0  # SE of an annualized Sharpe over ~1-2y is roughly 1/sqrt(years)
    expected_max = se * math.sqrt(2 * math.log(n_strategies))
    verdict = "ABOVE" if sharpe > expected_max else "BELOW"
    return (f"best Sharpe {sharpe:.2f} vs ~{expected_max:.2f} expected as the max of "
            f"{n_strategies} no-skill strategies -> {verdict} the selection-bias bar")


# ── ENGINE ─────────────────────────────────────────────────────────────────
async def run_asset(asset: str, interval: str = '1h', rng: str = '2y',
                    step: int = 1, allow_short: bool = True) -> dict:
    """Walk every bar, run every strategy, charge real costs."""
    from ml_trainer import fetch_history
    candles = await fetch_history(asset, interval, rng)
    if len(candles) < WARMUP + 100:
        return {'asset': asset, 'ok': False,
                'error': f'only {len(candles)} bars (need {WARMUP + 100})'}

    decision_idx = list(range(WARMUP, len(candles) - 1, step))
    cost_bps = ROUND_TRIP_COST_BPS.get(get_asset_type(asset), 6)
    # Round-trip cost is charged per unit of position CHANGE, so a flat->long
    # entry pays half the round trip and the matching exit pays the other half.
    one_way = cost_bps / 2.0 / 10000.0

    # Annualization MUST come from the actual timestamps, not from the
    # interval label. A stock's "1h" bars only exist during market hours
    # (~1638/year for SPY), not 8760/year. Assuming 24/7 inflated SPY's
    # Sharpe by sqrt(8760/1638) = 2.3x and reported a 135% CAGR on a 36%
    # two-year return. Derive the real cadence from the data.
    _spans = [candles[i + 1]['time'] - candles[i]['time']
              for i in range(min(len(candles) - 1, 500))]
    _spans = [s for s in _spans if s > 0]
    _median_span = sorted(_spans)[len(_spans) // 2] if _spans else 3600
    _total_span = max(1, candles[-1]['time'] - candles[WARMUP]['time'])
    _years = _total_span / (365.25 * 24 * 3600)
    # Periods per year as actually observed, accounting for the decision step.
    bars_per_year = (len(decision_idx) / _years) if _years > 0 else HOURS_PER_YEAR / step

    inds = {}
    for i in decision_idx:
        try:
            ind = compute_indicators(candles[max(0, i - WARMUP):i + 1])
            if ind:
                inds[i] = ind
        except Exception:
            continue

    out = {'asset': asset, 'ok': True, 'n_bars': len(candles),
           'n_decisions': len(inds), 'cost_bps_round_trip': cost_bps,
           'years': round(_years, 2), 'periods_per_year': round(bars_per_year),
           'median_bar_seconds': _median_span,
           'from': time.strftime('%Y-%m-%d', time.gmtime(candles[WARMUP]['time'])),
           'to': time.strftime('%Y-%m-%d', time.gmtime(candles[-1]['time'])),
           'strategies': {}}

    for name, fn in STRATEGIES.items():
        equity = [1.0]
        rets = []
        trades = []
        pos = 0            # current position: -1/0/+1
        entry_px = None
        exposure = 0
        n_periods = 0

        for n, i in enumerate(decision_idx):
            ind = inds.get(i)
            if ind is None:
                continue
            try:
                target = fn(ind)
            except Exception:
                target = 0
            if not allow_short and target < 0:
                target = 0

            # Fill at the NEXT bar's open -- never the current close.
            fill_px = candles[i + 1]['open']
            # Return earned over this period by the position we were ALREADY
            # holding, measured open-to-open so it lines up with fills.
            nxt = decision_idx[n + 1] if n + 1 < len(decision_idx) else None
            period_ret = 0.0
            if pos != 0 and nxt is not None:
                nxt_px = candles[nxt + 1]['open']
                if fill_px:
                    period_ret = (nxt_px - fill_px) / fill_px * pos

            if target != pos:
                turnover = abs(target - pos)
                cost = turnover * one_way
                if pos != 0 and entry_px:
                    trade_ret = (fill_px - entry_px) / entry_px * pos - (2 * one_way)
                    trades.append(trade_ret)
                entry_px = fill_px if target != 0 else None
                period_ret -= cost
                pos = target

            if pos != 0:
                exposure += 1
            equity.append(equity[-1] * (1 + period_ret))
            rets.append(period_ret)
            n_periods += 1

        if pos != 0 and entry_px:
            last_px = candles[-1]['open']
            trades.append((last_px - entry_px) / entry_px * pos - (2 * one_way))

        out['strategies'][name] = _metrics(equity, rets, trades, exposure,
                                           max(1, n_periods), bars_per_year)
    return out


def print_report(results: list):
    hdr = (f"{'STRATEGY':27s} {'RET%':>8s} {'CAGR%':>7s} {'SHARPE':>7s} "
           f"{'MAXDD%':>7s} {'TRADES':>7s} {'HIT%':>6s} {'EXP%':>6s}")
    for r in results:
        if not r.get('ok'):
            print(f"\n{r['asset']}: FAILED — {r.get('error')}")
            continue
        print(f"\n{'=' * 86}")
        print(f"{r['asset']}   {r['from']} -> {r['to']}   "
              f"{r['n_decisions']} decisions over {r.get('years')}y   "
              f"{r.get('periods_per_year')} periods/yr (derived)   "
              f"cost {r['cost_bps_round_trip']}bps round trip")
        print('=' * 86)
        print(hdr)
        print('-' * 86)
        bh = r['strategies'].get('buy_hold', {})
        rows = sorted(r['strategies'].items(),
                      key=lambda kv: -(kv[1].get('sharpe') or -99))
        for name, m in rows:
            if m.get('error'):
                print(f"{name:27s} {m['error']}")
                continue
            print(f"{name:27s} {m['total_return_pct']:8.1f} "
                  f"{(m['cagr_pct'] if m['cagr_pct'] is not None else float('nan')):7.1f} "
                  f"{m['sharpe']:7.2f} {m['max_drawdown_pct']:7.1f} "
                  f"{m['n_trades']:7d} {m['hit_rate_pct']:6.1f} {m['exposure_pct']:6.1f}")
        print('-' * 86)
        best = max((m for m in r['strategies'].values() if not m.get('error')),
                   key=lambda m: m.get('sharpe', -99), default={})
        best_name = next((n for n, m in r['strategies'].items() if m is best), '?')
        if bh and not bh.get('error'):
            print(f"  buy_hold benchmark : {bh['total_return_pct']:+.1f}% "
                  f"| Sharpe {bh['sharpe']:.2f} | maxDD {bh['max_drawdown_pct']:.1f}%")
        print(f"  best by Sharpe     : {best_name} ({best.get('sharpe')})")
        note = _deflated_note(best.get('sharpe', 0), len(r['strategies']), r['n_decisions'])
        if note:
            print(f"  selection-bias     : {note}")


async def main_cli():
    assets = (sys.argv[1].split(',') if len(sys.argv) > 1
              else ['BTC', 'ETH', 'SOL', 'SPY', 'NVDA'])
    interval = sys.argv[2] if len(sys.argv) > 2 else '1h'
    rng = sys.argv[3] if len(sys.argv) > 3 else '2y'
    print(f"ULTRAMAX backtest — {len(assets)} assets, {interval} bars, {rng} history")
    print("No look-ahead: indicators use bars <= i, fills at bar i+1 open, costs on every turnover.\n")
    results = []
    for a in assets:
        t0 = time.time()
        print(f"  running {a} ...", end='', flush=True)
        r = await run_asset(a, interval, rng)
        print(f" {time.time() - t0:.0f}s")
        results.append(r)
    print_report(results)
    return results


if __name__ == '__main__':
    asyncio.run(main_cli())
