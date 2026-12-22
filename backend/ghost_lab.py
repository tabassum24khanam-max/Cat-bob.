"""
GHOST LAB — free side-books that test one stricter rule each on V3.5's own AI calls.

Every time V3.5 pays for an AI decision, each ghost book reuses that exact decision
(same coin, same moment, same price) at ZERO extra AI cost, and differs from V3.5
in exactly ONE rule, so any gap in results comes from that rule alone:

  unanimous  — opens only when all 3 judge framings (bull / bear / neutral) agreed
               and the judge made the call itself (no analyst fallback).
  confident  — opens only when the judge made the call itself at 60%+ final
               confidence.
  fastlock   — opens exactly what V3.5 opens, but its break-even lock (+0.3% peak
               → stop to entry + fees) is checked every 30 s by the position
               monitor instead of once per cycle.

Everything else mirrors V3.5's own rules: ATR stops (1–3%), take-profit 3x,
trailing stop, fee-aware break-even, hold-winners, thesis flip, time-decaying
stop, time decay, stale timeout, 5% daily loss limit, 8% mark-to-market breaker.

Safety:
  * The ghosts NEVER touch V3.5's book, its AI calls, its prompts or its learning
    memory (no record_lesson, no voter grading). They only read the result.
  * Every entry point is wrapped so a ghost error can never break the main loop.
  * Their closed trades go to the durable ledger as boxes v35_ghost_<name>.

Known limit: a ghost only gets a new signal on cycles where V3.5 actually ran the
AI. When V3.5 skips the AI (e.g. it is holding a winner on that coin), a ghost
that is flat on that coin waits for the next cycle. Price-based exits still run.
"""
import time
from typing import Optional

import trade_ledger

from trading_engine import TradingEngine, breakeven_offset_pct, market_open

FAST_LOCK_TRIGGER_PCT = 0.3     # same trigger V3.5 uses at cycle time (BREAKEVEN_TRIGGER_PCT)
CONF_RULE_MIN = 60              # 'confident' ghost threshold
MTM_DD_LIMIT_PCT = 8.0          # same as V3.5
MTM_PAUSE_HOURS = 12.0          # same as V3.5

GHOSTS = {
    'unanimous': {
        'label': 'Unanimous only',
        'rule': 'Trades only when all 3 judges (bull, bear, neutral) agree.',
    },
    'confident': {
        'label': 'Confident only',
        'rule': f'Trades only when the judge itself says {CONF_RULE_MIN}%+ (no fallback calls).',
    },
    'fastlock': {
        'label': 'Fast lock',
        'rule': 'Same trades as V3.5; locks break-even every 30 s instead of once per cycle.',
    },
    'v4': {
        'label': 'V4 (fixes)',
        'rule': ('Strong lean only, never against the trend, 1 trade per asset group, '
                 'winners get room (2R target, no early lock). Same AI, $0 extra.'),
    },
}

# V4 settings (the fixes found in the Dec 2026 audit; see signal_from / entry_allowed / stops_for)
V4_MIN_LEAN = 10                # |prob_up - prob_down| needed for a 'strong lean' call
V4_WEAK_CONF = 55               # a weak-lean call is still taken if it goes WITH the trend and conf >= this
V4_TP_R = 2.0                   # take-profit = 2 x the stop distance (3x was never reached)
GROUPS = {'crypto': ('BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE'),
          'commodity': ('GC=F', 'CL=F', 'SI=F')}


def asset_group(asset: str) -> str:
    for g, members in GROUPS.items():
        if asset in members:
            return g
    return 'equity'

# AI TWINS (compare mode only): two books with NO rule difference at all. One is fed the
# FULL AI answer, the other the EFFICIENT AI answer, for the same coin at the same moment.
# Same rules, same sizing formula, same stops -> any gap in results comes from the AI
# setting alone. This is the fair FULL-vs-EFFICIENT test.
TWINS = {
    'twin_full': {'label': 'V3.5 FULL (twin)', 'rule': 'AI thinking ON. Same rules as V3.5.'},
    'twin_efficient': {'label': 'V3.5 EFFICIENT (twin)', 'rule': 'AI thinking OFF. Same rules as V3.5.'},
}


def _all():
    return list(GHOSTS) + list(TWINS)


PX_TTL_S = 5                    # dedupe price lookups within one burst of calls

_books: dict = {}          # name -> TradingEngine
_px_cache: dict = {}       # asset -> (ts, {'price': ...})
_tasks: set = set()        # background on_decision runs (kept referenced until done)


def _cached(fetch_price):
    """Wrap a price fetcher with a tiny cache: several ghost books asking for the
    same coin within a few seconds cost one network call, not one each."""
    async def f(asset):
        now = time.time()
        hit = _px_cache.get(asset)
        if hit and now - hit[0] < PX_TTL_S:
            return hit[1]
        r = await fetch_price(asset)
        if (r or {}).get('price'):
            _px_cache[asset] = (now, r)
        return r
    return f


def spawn(coro):
    """Run a ghost coroutine beside the main loop (fire-and-forget) so V3.5's own
    cycle timing is untouched. Never raises."""
    import asyncio
    try:
        t = asyncio.get_running_loop().create_task(coro)
        _tasks.add(t)
        t.add_done_callback(_tasks.discard)
    except Exception as e:
        print(f'ghost spawn: {e}')
        try:
            coro.close()
        except Exception:
            pass


def spawn_decision(*args, **kwargs):
    spawn(on_decision(*args, **kwargs))
_extra: dict = {}          # name -> {'mtm_peak': float, 'pause_until': int, 'skipped': int}


def box_name(name: str) -> str:
    return f'v35_ghost_{name}'


def book(name: str) -> TradingEngine:
    if name not in _books:
        _books[name] = TradingEngine(box_name(name))
        _extra[name] = {'mtm_peak': _books[name]._equity, 'pause_until': 0, 'skipped': 0}
    return _books[name]


def reset_all(starting_equity: float = 10000.0):
    """Fresh ghost books (called on START and on RESET, like the shadow book)."""
    for name in _all():
        b = TradingEngine(box_name(name))
        b._equity = float(starting_equity)
        _books[name] = b
        _extra[name] = {'mtm_peak': b._equity, 'pause_until': 0, 'skipped': 0}


# ── signal → entry rule ─────────────────────────────────────────────────────

def signal_from(result: dict, direction: str, confidence) -> dict:
    """What a ghost needs to know about V3.5's decision this cycle."""
    judge_dir = (result.get('decision') or '').upper()
    # In V3 bot mode, original_decision is only set when the judge gave no
    # direction and the analyst's direction was used instead.
    judge_own = judge_dir in ('BUY', 'SELL') and not result.get('original_decision') \
        and judge_dir == direction
    ind = result.get('ind') or {}
    try:
        lean = float(result.get('prob_up') if result.get('prob_up') is not None else 50) \
            - float(result.get('prob_down') if result.get('prob_down') is not None else 50)
    except Exception:
        lean = 0.0
    bull, bear = ind.get('ema_align_bull', 0) or 0, ind.get('ema_align_bear', 0) or 0
    return {
        'direction': direction,
        'confidence': float(confidence or 0),
        'unanimous': bool(result.get('genuine_unanimity')),
        'judge_own': bool(judge_own),
        'lean': lean,                                   # >0 = AI leans up, <0 = leans down
        'trend_up': bull >= 3 and bear == 0,            # EMA 9>20>50>200 all stacked up
        'trend_down': bear >= 3 and bull == 0,
        'trend_with': (bull >= 2 and bull > bear) if direction == 'BUY' else (bear >= 2 and bear > bull),
    }


def entry_allowed(name: str, sig: dict) -> tuple:
    if name == 'unanimous':
        if not sig['judge_own']:
            return False, 'judge gave no direction itself'
        if not sig['unanimous']:
            return False, 'judges did not all agree'
        return True, 'all 3 judges agree'
    if name == 'confident':
        if not sig['judge_own']:
            return False, 'judge gave no direction itself'
        if sig['confidence'] < CONF_RULE_MIN:
            return False, f"confidence {sig['confidence']:.0f}% < {CONF_RULE_MIN}%"
        return True, f"confidence {sig['confidence']:.0f}%"
    if name == 'v4':
        d = sig['direction']
        if d == 'SELL' and sig.get('trend_up'):
            return False, 'no shorting into a clear uptrend'
        if d == 'BUY' and sig.get('trend_down'):
            return False, 'no buying into a clear downtrend'
        lean_dir = sig.get('lean', 0) * (1 if d == 'BUY' else -1)   # lean in the trade's direction
        if lean_dir >= V4_MIN_LEAN:
            return True, f'strong lean ({lean_dir:+.0f})'
        if sig.get('trend_with') and sig['judge_own'] and sig['confidence'] >= V4_WEAK_CONF:
            return True, 'weak lean but with the trend'
        return False, f'weak lean ({lean_dir:+.0f}) and not with the trend'
    return True, 'same entry as V3.5'


# ── stops / size (same formulas as the V3.5 loop) ───────────────────────────

def stops_for(result: dict, price: float, pqs_score) -> tuple:
    atr = (result.get('ind') or {}).get('atr', 0)
    if atr and price:
        atr_pct = (atr / price) * 100
        sl_pct = max(1.0, min(3.0, atr_pct * 1.5))
        tp_pct = sl_pct * 3.0
        trail_pct = max(0.8, min(2.5, atr_pct * 1.2))
    else:
        sl_pct = 1.5
        tp_pct = sl_pct * 3.0
        trail_pct = 1.2
    if (pqs_score or 0) < 5:
        sl_pct = min(sl_pct, 1.2)
        tp_pct = sl_pct * 3.0
    return sl_pct, tp_pct, trail_pct


def stops_for_v4(result: dict, price: float) -> tuple:
    """V4 exits: same ATR stop (1-3%), but the target is only 2R (reachable) and the trailing
    stop / break-even only start after +1R, so a winner is not cut at +0.3%."""
    atr = (result.get('ind') or {}).get('atr', 0)
    if atr and price:
        sl_pct = max(1.0, min(3.0, (atr / price) * 100 * 1.5))
    else:
        sl_pct = 1.5
    return sl_pct, sl_pct * V4_TP_R, sl_pct


def size_for(b: TradingEngine, ctx: dict) -> float:
    """Simple, deterministic sizing. Win rate and % return don't depend on size;
    the lab compares books in %, never in $."""
    scale = ctx.get('pqs_scale', 1.0) * ctx.get('adx_scale', 1.0) * ctx.get('chop_scale', 1.0)
    custom = ctx.get('trade_size', 0) or 0
    if custom > 0:
        return round(min(custom * scale, b._equity * 0.25), 2)
    base = max(min(b._equity * 0.02, 50000), 500)
    return round(min(base * scale, b._equity * 0.25), 2)


def _time_decay_stop(hard_stop_pct: float, age_seconds: int, max_hold_seconds: int) -> float:
    if max_hold_seconds <= 0:
        return hard_stop_pct
    ratio = min(1.0, age_seconds / max_hold_seconds)
    return hard_stop_pct - (hard_stop_pct - 0.5) * ratio


# ── per-cycle management (mirrors the V3.5 loop's V3 branch) ────────────────

async def _manage_open(b: TradingEngine, pos, sig: Optional[dict], price: float, ctx: dict, name: str = '') -> str:
    """Cycle-time rules for an open ghost position. Returns 'hold' (no new open
    this cycle) or 'closed' / 'flat' (may open)."""
    if pos.direction == 'BUY':
        pnl_pct = (price - pos.entry_price) / pos.entry_price * 100
        peak_pnl = (pos.highest_price - pos.entry_price) / pos.entry_price * 100
        pos.highest_price = max(pos.highest_price, price)
    else:
        pnl_pct = (pos.entry_price - price) / pos.entry_price * 100
        peak_pnl = (pos.entry_price - pos.lowest_price) / pos.entry_price * 100
        pos.lowest_price = min(pos.lowest_price, price)
    hard_stop_pct = ctx.get('hard_stop_pct', 5.0)
    age = int(time.time()) - pos.entry_time
    max_hold = int(float(ctx.get('time_decay_hours', 7.0)) * 3600)
    be_off = breakeven_offset_pct(pos.asset)

    if name == 'v4':
        # V4: no +0.3% break-even lock and no decaying stop. The engine's own stop (ATR), 2R target
        # and +1R trail/break-even manage the trade; only a strong opposite call closes it early.
        if pnl_pct > 0:
            return 'hold'
        if sig and pnl_pct < 0 and sig['direction'] != pos.direction and sig['confidence'] >= 65 \
                and abs(sig.get('lean', 0)) >= V4_MIN_LEAN:
            await b.close_position(pos.id, price, 'thesis_flip')
            return 'closed'
        if pnl_pct < 0 and age > max_hold:
            await b.close_position(pos.id, price, 'time_decay')
            return 'closed'
        return 'hold'
    if peak_pnl >= FAST_LOCK_TRIGGER_PCT + be_off and pnl_pct <= be_off:
        await b.close_position(pos.id, price, 'breakeven_stop')
        return 'closed'
    if pnl_pct > 0:
        return 'hold'                       # hold winners; trailing stop manages the exit
    if sig and pnl_pct < 0 and sig['direction'] != pos.direction and sig['confidence'] >= 60:
        await b.close_position(pos.id, price, 'thesis_flip')
        return 'closed'
    eff = _time_decay_stop(hard_stop_pct, age, max_hold)
    if pnl_pct <= -eff:
        await b.close_position(pos.id, price, 'decaying_stop')
        return 'closed'
    if pnl_pct < 0 and age > max_hold:
        await b.close_position(pos.id, price, 'time_decay')
        return 'closed'
    return 'hold'


async def _mtm_check(name: str, b: TradingEngine, fetch_price) -> bool:
    """Own 8% mark-to-market breaker per ghost. Returns True while paused."""
    ex = _extra[name]
    now = int(time.time())
    if now < ex.get('pause_until', 0):
        return True
    unreal = 0.0
    opens = [p for p in b.positions.values() if p.status == 'open']
    prices = {}
    for p in opens:
        pr = (await fetch_price(p.asset)).get('price', 0)
        prices[p.id] = pr
        if pr:
            unreal += (pr - p.entry_price) / p.entry_price * (1 if p.direction == 'BUY' else -1) * p.size
    mtm = b._equity + unreal
    peak = max(ex.get('mtm_peak', 0) or 0, mtm)
    ex['mtm_peak'] = peak
    if peak > 0 and (peak - mtm) / peak * 100 >= MTM_DD_LIMIT_PCT:
        for p in opens:
            await b.close_position(p.id, prices.get(p.id) or p.entry_price, 'mtm_breaker')
        ex['pause_until'] = now + int(MTM_PAUSE_HOURS * 3600)
        ex['mtm_peak'] = b._equity
        return True
    return False


async def _act(name, asset, result, sig, direction, price, ctx, fetch_price) -> str:
    """One book acts on one decision. Never raises."""
    try:
        b = book(name)
        b._maybe_roll_day()
        if await _mtm_check(name, b, fetch_price):
            return (f'{name}: paused (8% breaker)')
        mine = [p for p in b.positions.values() if p.status == 'open' and p.asset == asset]
        if mine:
            state = await _manage_open(b, mine[0], sig, price, ctx, name)
            if state == 'hold':
                return (f'{name}: hold')
        if b.daily_pnl <= -(b._equity * 0.05):
            return (f'{name}: daily loss limit')
        if not ctx.get('force_trade', True):
            if sig['confidence'] < 60 or (ctx.get('is_chop') and ctx.get('chop_severity', 0) >= 0.5):
                return (f'{name}: no conviction (force trade off)')
        ok, why = entry_allowed(name, sig)
        if not ok:
            _extra[name]['skipped'] = _extra[name].get('skipped', 0) + 1
            return (f'{name}: skip — {why}')
        if name == 'v4':
            g = asset_group(asset)
            same = [p for p in b.positions.values() if p.status == 'open'
                    and p.direction == direction and asset_group(p.asset) == g]
            if same:
                _extra[name]['skipped'] = _extra[name].get('skipped', 0) + 1
                return (f'{name}: skip — already {direction} in {g} ({same[0].asset})')
            sl_pct, tp_pct, trail_pct = stops_for_v4(result, price)
        else:
            sl_pct, tp_pct, trail_pct = stops_for(result, price, ctx.get('pqs_score', 0))
        signal_price = price
        try:      # honest fill, same as V3.5: the price now, after the AI finished thinking
            now_px = (await fetch_price(asset)).get('price', 0)
            if now_px and abs(now_px - price) / price < 0.03:
                price = float(now_px)
        except Exception:
            pass
        r = await b.open_position(asset, direction, price, size_for(b, ctx),
                                  stop_loss_pct=sl_pct, take_profit_pct=tp_pct, trailing=trail_pct)
        pid = (r.get('position') or {}).get('id')
        if pid and pid in b.positions:
            p = b.positions[pid]
            p.entry_confidence = int(sig['confidence'])
            p.ai_mode = ctx.get('ai_mode', '')
            p.regime = str(result.get('regime') or '')
            p.analysis_price = float(signal_price)
            p.check_price = float(price)
            p.fee_aware_be = True
            if name == 'fastlock':
                p.fast_lock_pct = FAST_LOCK_TRIGGER_PCT
            return (f'{name}: OPEN {direction} ({why})')
        else:
            return (f"{name}: open failed ({r.get('error', '?')})")
    except Exception as e:
        return f'{name}: error {str(e)[:80]}'
    return f'{name}: done'


async def on_decision(asset: str, result: dict, direction: str, confidence, price: float,
                      ctx: dict, fetch_price) -> list:
    """V3.5 just made a paid decision for `asset`. Let every ghost act on it.
    Returns a short note per ghost (for logs/tests). Never raises."""
    notes = []
    if not price or direction not in ('BUY', 'SELL'):
        return notes
    fetch_price = _cached(fetch_price)
    try:
        sig = signal_from(result, direction, confidence)
    except Exception as e:
        return [f'ghost signal error: {e}']
    for name in GHOSTS:
        notes.append(await _act(name, asset, result, sig, direction, price, ctx, fetch_price))
    return notes


async def on_ai_skipped(asset: str, ctx: dict, fetch_price) -> list:
    """V3.5 skipped the AI for `asset` this cycle (its answer couldn't change V3.5's
    book). Ghosts get no new signal, but their price-based cycle exits still run."""
    notes = []
    fetch_price = _cached(fetch_price)
    try:
        price = (await fetch_price(asset)).get('price', 0)
    except Exception:
        price = 0
    if not price:
        return notes
    for name in _all():
        try:
            b = book(name)
            mine = [p for p in b.positions.values() if p.status == 'open' and p.asset == asset]
            if mine:
                notes.append(f'{name}: ' + await _manage_open(b, mine[0], None, price, ctx, name))
        except Exception as e:
            notes.append(f'{name}: error {str(e)[:80]}')
    return notes


async def monitor_tick(fetch_price):
    """Called by the 30-s position monitor: stops / take-profit / trailing (+ the
    fast lock), and the same stale timeout V3.5 uses. Never raises."""
    fetch_price = _cached(fetch_price)
    for name in _all():
        try:
            b = book(name)
            opens = [p for p in b.positions.values() if p.status == 'open']
            if not opens:
                continue
            await b.check_all_positions(fetch_price)
            now = int(time.time())
            for p in [p for p in b.positions.values() if p.status == 'open']:
                hold_h = (now - p.entry_time) / 3600
                if hold_h < 8 or not market_open(p.asset):
                    continue
                pr = (await fetch_price(p.asset)).get('price', 0)
                if not pr:
                    continue
                pnl_pct = (pr - p.entry_price) / p.entry_price * 100 * (1 if p.direction == 'BUY' else -1)
                if (8 <= hold_h < 12 and pnl_pct < -0.5) or hold_h >= 12:
                    await b.close_position(p.id, pr, 'stale_timeout')
        except Exception as e:
            print(f'ghost monitor ({name}): {e}')


# ── persistence ─────────────────────────────────────────────────────────────

def dump(pos_asdict) -> dict:
    out = {}
    for name in _all():
        b = book(name)
        out[name] = {
            'equity': b._equity, 'daily_pnl': b.daily_pnl, 'lifetime_pnl': b.lifetime_pnl,
            'day_stamp': b._day_stamp, 'counters': b.counters,
            'positions': [pos_asdict(p) for p in b.positions.values()],
            'trade_log': b._trade_log[-500:],
            'extra': dict(_extra.get(name, {})),
        }
    return out


def load(data: dict, restore_book):
    for name in _all():
        d = (data or {}).get(name)
        if not d:
            continue
        b = TradingEngine(box_name(name))
        restore_book(b, d)
        _books[name] = b
        _extra[name] = {'mtm_peak': b._equity, 'pause_until': 0, 'skipped': 0, **(d.get('extra') or {})}


# ── report ──────────────────────────────────────────────────────────────────

def _cost_pct(asset: str) -> float:
    from trading_engine import ROUND_TRIP_COST_BPS
    from config import get_asset_type
    return ROUND_TRIP_COST_BPS.get(get_asset_type(asset), 6) / 100.0


def _trade_pct(t: dict) -> float:
    d = 1 if t.get('direction') == 'BUY' else -1
    e = t.get('entry') or 0
    if not e:
        return 0.0
    return (t.get('exit', e) - e) / e * 100 * d - _cost_pct(t.get('asset', ''))


async def book_report(b: TradingEngine, fetch_price) -> dict:
    """Book stats in % per trade (books have different sizes, % compares fairly).
    'Real' win rate counts open trades marked to market, like the dashboards."""
    from edge_report import report
    # all-time, from the saved ledger: a restart or a new START no longer sets the count to zero
    closed = trade_ledger.returns(b.box) if b.box else [_trade_pct(t) for t in b._trade_log]
    open_pct = []
    for p in [p for p in b.positions.values() if p.status == 'open']:
        try:
            pr = (await fetch_price(p.asset)).get('price', 0)
        except Exception:
            pr = 0
        if pr:
            open_pct.append((pr - p.entry_price) / p.entry_price * 100
                            * (1 if p.direction == 'BUY' else -1))
    r = report(closed, open_pct)
    wins_c = sum(1 for x in closed if x > 0)
    losses_c = sum(1 for x in closed if x < 0)
    return {
        'trades': r.get('n', 0), 'closed': len(closed), 'open': len(open_pct),
        'win_rate_closed': round(wins_c / (wins_c + losses_c) * 100, 1) if (wins_c + losses_c) else None,
        'win_rate_real': r.get('win_rate_real'),
        'win_rate_95ci': r.get('win_rate_95ci'),
        'avg_return_pct': round(sum(closed + open_pct) / len(closed + open_pct), 3) if (closed or open_pct) else None,
        'total_return_pct': round(sum(closed + open_pct), 2) if (closed or open_pct) else None,
        'profit_factor': r.get('profit_factor'),
        'verdict': r.get('verdict', 'NO TRADES YET'),
        'equity': round(b._equity, 2),
    }


async def report_all(main_book: TradingEngine, fetch_price) -> dict:
    fetch_price = _cached(fetch_price)
    out = {'main': {'label': 'V3.5 (real book)', 'rule': 'Takes every trade the AI gives.',
                    **(await book_report(main_book, fetch_price))}, 'ghosts': {}}
    for name, meta in GHOSTS.items():
        b = book(name)
        ex = _extra.get(name, {})
        out['ghosts'][name] = {**meta, 'box': box_name(name),
                               'skipped_signals': ex.get('skipped', 0),
                               'paused_until': ex.get('pause_until', 0) or None,
                               **(await book_report(b, fetch_price))}
    out['twins'] = {}
    for name, meta in TWINS.items():
        out['twins'][name] = {**meta, 'box': box_name(name), **(await book_report(book(name), fetch_price))}
    out['twins_note'] = ('Only fills while COMPARE MODE is on: the FULL and the EFFICIENT AI answer for the '
                         'same coin at the same moment, traded with identical rules. Needs 30+ trades each.')
    out['note'] = ('Same AI answers, one rule different per ghost, $0 extra AI cost. '
                   'Returns are % per trade after costs. Needs 30+ trades per book before a '
                   'difference means anything.')
    return out


# ── AI twins (FULL vs EFFICIENT, compare mode) ──────────────────────────────

def twin_direction(result: dict):
    """The tradeable direction exactly as the V3.5 loop picks it: the judge's call,
    else its pre-gate call (conf 50-60), else the analyst's call (conf 50-58), else
    no trade (V3.5 abstains instead of the indicator-vote fallback)."""
    direction = (result.get('decision') or 'NO_TRADE').upper()
    confidence = result.get('confidence', 0) or 0
    if direction in ('BUY', 'SELL'):
        return direction, confidence
    orig = (result.get('original_decision') or '').upper()
    quant_dir = ((result.get('quant') or {}).get('direction') or '').upper()
    if orig in ('BUY', 'SELL'):
        return orig, max(50, min(60, confidence))
    if quant_dir in ('BUY', 'SELL'):
        return quant_dir, max(50, min(58, (result.get('quant') or {}).get('confidence', 55) or 55))
    return None, 0


def twin_ctx(result: dict, base: dict, detect_chop) -> dict:
    """Sizing inputs computed from THIS result with the same formulas as the V3.5 loop."""
    ind = result.get('ind') or {}
    adx = ind.get('adx', 0) or 0
    adx_scale = 1.0 if adx >= 25 else 0.6 if adx >= 15 else 0.4
    try:
        is_chop, sev = detect_chop(ind)
    except Exception:
        is_chop, sev = False, 0.0
    chop_scale = max(0.15, 1.0 - sev) if is_chop else 1.0
    pqs = (result.get('pqs') or {}).get('score', 0) or 0
    pqs_scale = 1.0 if pqs >= 7 else 0.75 if pqs >= 5 else 0.5 if pqs >= 3 else 0.35
    return {**base, 'pqs_score': pqs, 'pqs_scale': pqs_scale, 'adx_scale': adx_scale,
            'chop_scale': chop_scale, 'is_chop': is_chop, 'chop_severity': sev}


async def on_twin_pair(asset: str, answers: dict, base_ctx: dict, detect_chop, fetch_price) -> list:
    """answers = {'full': result_or_None, 'efficient': result_or_None}, same coin, same moment.
    Each twin trades its own answer with identical rules. Never raises."""
    notes = []
    fetch_price = _cached(fetch_price)
    for mode, result in answers.items():
        name = f'twin_{mode}'
        if name not in TWINS:
            continue
        try:
            b = book(name)
            price = ((result or {}).get('ind') or {}).get('cur', 0) if result else 0
            direction, conf = twin_direction(result) if result else (None, 0)
            if not price or direction is None:
                # no usable answer: still run price-based cycle exits on an open position
                if not price:
                    price = (await fetch_price(asset)).get('price', 0)
                mine = [p for p in b.positions.values() if p.status == 'open' and p.asset == asset]
                if mine and price:
                    notes.append(f'{name}: ' + await _manage_open(b, mine[0], None, price,
                                                                   {**base_ctx, 'ai_mode': mode}))
                else:
                    notes.append(f'{name}: no direction')
                continue
            ctx = twin_ctx(result, {**base_ctx, 'ai_mode': mode}, detect_chop)
            sig = signal_from(result, direction, conf)
            notes.append(await _act(name, asset, result, sig, direction, price, ctx, fetch_price))
        except Exception as e:
            notes.append(f'{name}: error {str(e)[:80]}')
    return notes
