"""Exit-structure lab: same entries, different payoff shapes.
Entry signal is held CONSTANT (supertrend direction, re-enter whenever flat -- the
same "always re-decide each cycle" behavior as the bot), so any difference in
win rate / profit factor / drawdown comes only from how positions are EXITED.
Reports win rate three ways so a high number can't hide a blowup:
  closed   = closed trades only (what a headline tile shows)
  real     = closed + the position still open at the end, marked to market
  maxDD    = worst drop of MARK-TO-MARKET equity (open losers included)
No look-ahead: signal from bars <= i, fill at bar i+1 open; stop checked before
target when a bar touches both (conservative)."""
import asyncio, sys, math
from indicators import compute_indicators
from trading_engine import ROUND_TRIP_COST_BPS
from config import get_asset_type
WARMUP = 300

# leg = (size_fraction, tp_atr or None, trail_atr or None)
DESIGNS = {
 'A_current_3to1':   dict(legs=[(1.0, 4.5, None)], stop=1.5, tmax=None, dd_cap=None),
 'B_nostop_scalp':   dict(legs=[(1.0, 0.5, None)], stop=None, tmax=None, dd_cap=None),
 'C_scalp+runner':   dict(legs=[(0.5, 0.5, None), (0.5, None, 2.0)], stop=2.0, tmax=72, dd_cap=None),
 'D_scalp+runner+breaker': dict(legs=[(0.5, 0.5, None), (0.5, None, 2.0)], stop=2.0, tmax=72, dd_cap=0.12),
}

def sim(candles, inds, d, one_way):
    legs_cfg, stop_atr, tmax, dd_cap = d['legs'], d['stop'], d['tmax'], d['dd_cap']
    realized = 0.0; peak = 0.0; maxdd = 0.0
    closed = []; pos = None; pause_until = -1
    n = len(candles)
    for i in range(WARMUP, n - 1):
        px_open_next = candles[i + 1]['open']
        # --- manage open position on bar i+1 (decided at i) ---
        if pos:
            b = candles[i]  # bar i's range governs exits taken before next decision
            side, ent, atr = pos['side'], pos['entry'], pos['atr']
            for L in pos['legs']:
                if L['open'] is False: continue
                hi, lo = b['high'], b['low']
                best = hi if side > 0 else lo
                L['best'] = max(L['best'], best) if side > 0 else min(L['best'], best)
                exit_px = None
                stop_px = ent - side * stop_atr * atr if stop_atr else None
                if L['trail']:
                    t = L['best'] - side * L['trail'] * atr
                    stop_px = max(stop_px, t) if (stop_px is not None and side > 0) else (min(stop_px, t) if (stop_px is not None) else t)
                if stop_px is not None and ((side > 0 and lo <= stop_px) or (side < 0 and hi >= stop_px)):
                    exit_px = stop_px
                elif L['tp'] and ((side > 0 and hi >= ent + L['tp'] * atr) or (side < 0 and lo <= ent - L['tp'] * atr)):
                    exit_px = ent + side * L['tp'] * atr
                elif tmax and (i - pos['i0']) >= tmax and L['trail'] and ((b['close'] - ent) * side < 0 or True):
                    exit_px = b['close']
                if exit_px is not None:
                    L['pnl'] = (exit_px - ent) / ent * side * L['size'] - 2 * one_way * L['size']
                    L['open'] = False
            if all(not L['open'] for L in pos['legs']):
                t = sum(L['pnl'] for L in pos['legs']); realized += t; closed.append(t); pos = None
        # --- mark-to-market equity & breaker ---
        unreal = 0.0
        if pos:
            for L in pos['legs']:
                unreal += L['pnl'] if not L['open'] else (candles[i]['close'] - pos['entry']) / pos['entry'] * pos['side'] * L['size']
        eq = realized + unreal; peak = max(peak, eq); maxdd = max(maxdd, peak - eq)
        if dd_cap and pos and (peak - eq) > dd_cap:
            for L in pos['legs']:
                if L['open']:
                    L['pnl'] = (candles[i]['close'] - pos['entry']) / pos['entry'] * pos['side'] * L['size'] - 2 * one_way * L['size']; L['open'] = False
            t = sum(L['pnl'] for L in pos['legs']); realized += t; closed.append(t); pos = None; pause_until = i + 48
        # --- entry (only when flat) ---
        if pos is None and i >= pause_until and inds.get(i):
            ind = inds[i]; side = 1 if ind.get('supertrend_bull') else -1
            atr = ind.get('atr') or 0
            if atr > 0:
                pos = dict(side=side, entry=px_open_next, atr=atr, i0=i + 1, legs=[
                    dict(size=s, tp=tp, trail=tr, best=px_open_next, open=True, pnl=0.0) for (s, tp, tr) in legs_cfg])
    # end: mark open position
    open_pnl = None
    if pos:
        open_pnl = sum((L['pnl'] if not L['open'] else (candles[-1]['close'] - pos['entry']) / pos['entry'] * pos['side'] * L['size']) for L in pos['legs'])
    wins = sum(1 for t in closed if t > 0); gw = sum(t for t in closed if t > 0); gl = -sum(t for t in closed if t < 0)
    n_real = len(closed) + (1 if open_pnl is not None else 0)
    w_real = wins + (1 if (open_pnl or 0) > 0 else 0)
    return dict(trades=len(closed), win_closed=100 * wins / len(closed) if closed else 0,
                win_real=100 * w_real / n_real if n_real else 0, pf=(gw / gl if gl > 0 else float('inf')),
                total=100 * (realized + (open_pnl or 0)), maxdd=100 * maxdd,
                avg_win=100 * gw / wins if wins else 0, avg_loss=100 * gl / max(1, len(closed) - wins))

async def main():
    from ml_trainer import fetch_history
    assets = sys.argv[1].split(',')
    for a in assets:
        c = await fetch_history(a, '1h', '2y')
        inds = {}
        for i in range(WARMUP, len(c) - 1):
            try: inds[i] = compute_indicators(c[max(0, i - WARMUP):i + 1])
            except Exception: pass
        one_way = ROUND_TRIP_COST_BPS.get(get_asset_type(a), 6) / 2 / 10000
        bh = (c[-1]['close'] / c[WARMUP]['open'] - 1) * 100
        print(f"\n{a}  buy&hold {bh:+.1f}%   ({len(c)} bars, cost {2*one_way*1e4:.0f}bps)")
        print(f"{'DESIGN':26s} {'TRADES':>6s} {'WIN%cl':>7s} {'WIN%real':>8s} {'PF':>5s} {'TOTAL%':>8s} {'MTM-DD%':>8s} {'avgW%':>6s} {'avgL%':>6s}")
        for name, d in DESIGNS.items():
            r = sim(c, inds, d, one_way)
            print(f"{name:26s} {r['trades']:6d} {r['win_closed']:7.1f} {r['win_real']:8.1f} {r['pf']:5.2f} {r['total']:8.1f} {r['maxdd']:8.1f} {r['avg_win']:6.2f} {r['avg_loss']:6.2f}", flush=True)
asyncio.run(main())
