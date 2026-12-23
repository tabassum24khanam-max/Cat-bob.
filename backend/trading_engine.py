"""
ULTRAMAX Trading Engine — Autonomous trading with safety controls
Supports: Alpaca (stocks), Binance (crypto), Paper trading (all)
"""
import asyncio
import itertools
import time
import json
import os
import httpx
from typing import Optional, Dict, List
from dataclasses import dataclass, field, asdict
import config
from config import ALPACA_KEY, ALPACA_SECRET, BINANCE_SYMBOLS, get_asset_type

# Monotonic counter appended to pos_id -- two positions on the same asset
# opened within the same wall-clock second used to collide on
# f"pos_{int(time.time())}_{asset}" and silently overwrite each other in
# self.positions. Not reachable via the current autotrader loop (one position
# per asset per cycle), but a real footgun for any faster caller.
_pos_id_counter = itertools.count()

# Round-trip trading cost (fees + slippage), in basis points, deducted from
# every close. Paper mode previously assumed free fills, flattering every P&L
# number vs reality — with ~0.2-1% typical moves on $10k positions, a 5-12bps
# round trip is a material share of the edge and must be in the baseline.
ROUND_TRIP_COST_BPS = {'crypto': 12, 'stock': 5, 'macro': 6}
_NEW_VOLATILE = set(config.VOLATILE) - set(config.ALL_ASSETS)


def cost_bps(asset: str) -> float:
    """Round-trip cost. The volatile stocks added in Dec 2026 have wider spreads: 0.20%, same as in their test."""
    return 20 if asset in _NEW_VOLATILE else ROUND_TRIP_COST_BPS.get(get_asset_type(asset), 6)


def breakeven_offset_pct(asset: str) -> float:
    """Price move (%) needed for a close to be NET positive: round-trip cost
    plus a 0.05% cushion for slippage on the stop fill itself."""
    return cost_bps(asset) / 100.0 + 0.05

# Set by main.py: asset -> bool, can this asset really be traded right now? A stock stop can
# not fill while the exchange is shut; 47 of the first 91 stock trades were 'closed' at night.
MARKET_OPEN = None

def market_open(asset: str) -> bool:
    try:
        return True if MARKET_OPEN is None else bool(MARKET_OPEN(asset))
    except Exception:
        return True

# D10: Safety Controls — V4: raised floors, quality-first philosophy
MAX_POSITIONS = 10
MAX_DAILY_LOSS_PCT = 5.0
MAX_POSITION_SIZE_PCT = 20.0
MIN_CONFIDENCE = 55   # V4: was 40 — need real edge, not coin-flip
MIN_PQS = 5           # V4: was 3 — require strong signal confluence

@dataclass
class Position:
    id: str
    asset: str
    direction: str  # BUY or SELL
    entry_price: float
    size: float  # in USD
    entry_time: int
    stop_loss: float = 0.0
    take_profit: float = 0.0
    trailing_stop_pct: float = 0.0
    highest_price: float = 0.0  # for trailing stop
    lowest_price: float = 0.0
    status: str = 'open'  # open, closed, stopped
    pnl: float = 0.0
    exit_price: float = 0.0
    exit_time: int = 0
    paper: bool = True
    entry_confidence: int = 0
    stop_breach_count: int = 0  # anti-wick-out: a stop must stay breached across checks, not flicker
    # Fee-aware break-even (set True by V3 only). A "break-even" stop at the
    # exact entry price nets -round_trip_cost after fees, so every one of
    # them was booked as a LOSS. With this on, the break-even stop sits at
    # entry + cost + 0.05% so it locks a small NET win instead.
    fee_aware_be: bool = False
    ai_mode: str = ''   # 'full' | 'efficient' | '' -- which AI setting made this trade (V3.5 comparison)
    regime: str = ''    # market regime at entry (for the durable trade ledger)
    # Paper-fill audit (logged only; fills are unchanged): the price the analysis saw, the price
    # re-read right when the trade opened (after the AI finished), and how long that took.
    analysis_price: float = 0.0
    check_price: float = 0.0
    open_delay_s: float = 0.0
    # Ghost Lab 'fast lock' (0 = off, the default for every real book): once the
    # PEAK gain reaches this % (+ fees), the stop moves to entry + fees, checked
    # every 30 s here instead of once per cycle in the loop.
    fast_lock_pct: float = 0.0
    # 'pick' = chosen by V3.5's line of all funds and stocks (picker.py). Picks are closed by their own rules there, never by check_all_positions.
    kind: str = ''
    fee_bps: float = 0.0        # its own cost of buying and selling, in 0.01%. 0 = the usual one from cost_bps()

class TradingEngine:
    def __init__(self, box: str = ''):
        self.box = box   # which dashboard box this book belongs to (trade ledger label)
        self.positions: Dict[str, Position] = {}
        self.paper_mode = True
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.lifetime_pnl = 0.0
        # All-time closed-trade counters. ONE definition everywhere:
        # win = pnl > 0, loss = pnl < 0, flat = pnl == 0. The dashboard's
        # headline tile only saw the last 20 closed trades and the W/L tile
        # counted >= 0 as a win, so two tiles disagreed about the same run.
        self.counters = {'n': 0, 'wins': 0, 'losses': 0, 'flat': 0,
                         'gross_win': 0.0, 'gross_loss': 0.0}
        self._day_stamp = time.strftime('%Y-%m-%d', time.gmtime())
        self.last_heartbeat = 0
        self._equity = 10000.0  # paper trading starting equity
        self._trade_log = []

    def _maybe_roll_day(self):
        """daily_pnl (and every safety control built on it -- the circuit
        breaker, can_trade's daily-loss check, the per-asset daily loss limit)
        must reset at UTC midnight. Before this, daily_pnl only ever
        accumulated -- it was really lifetime P&L since the last full RESET
        ALL, so once cumulative losses crossed the 5% threshold the bot would
        halt on cycle 1 of every future restart, forever."""
        today = time.strftime('%Y-%m-%d', time.gmtime())
        if today != self._day_stamp:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self._day_stamp = today

    # D1: Heartbeat
    def heartbeat(self) -> dict:
        self._maybe_roll_day()
        self.last_heartbeat = int(time.time())
        return {
            'status': 'alive',
            'ts': self.last_heartbeat,
            'positions': len([p for p in self.positions.values() if p.status == 'open']),
            'daily_pnl': round(self.daily_pnl, 2),
            'lifetime_pnl': round(self.lifetime_pnl, 2),
            'paper_mode': self.paper_mode,
            'equity': round(self._equity, 2),
        }

    def all_time_stats(self, open_pnls: list = None) -> dict:
        """Closed-trade stats over the WHOLE run, plus 'real' stats that also
        count open positions at their current mark-to-market P&L.
        win_rate_closed   = what the headline tile shows (open losers hidden)
        win_rate_real     = closed + open marked to market (the honest one)
        profit_factor / expectancy stop a high win rate from hiding a loser."""
        c = self.counters
        open_pnls = open_pnls or []
        ow = sum(1 for x in open_pnls if x > 0)
        ol = sum(1 for x in open_pnls if x < 0)
        n_real = c['n'] + len(open_pnls)
        wins_real = c['wins'] + ow
        gw = c['gross_win'] + sum(x for x in open_pnls if x > 0)
        gl = c['gross_loss'] + sum(-x for x in open_pnls if x < 0)
        decided = c['wins'] + c['losses']
        return {
            'closed_trades': c['n'], 'wins': c['wins'], 'losses': c['losses'], 'flat': c['flat'],
            'open_winners': ow, 'open_losers': ol,
            'win_rate_closed': round(c['wins'] / decided * 100, 1) if decided else None,
            'win_rate_real': round(wins_real / n_real * 100, 1) if n_real else None,
            'profit_factor': round(gw / gl, 2) if gl > 0 else None,
            'expectancy_usd': round((gw - gl) / n_real, 2) if n_real else None,
            'avg_win_usd': round(c['gross_win'] / c['wins'], 2) if c['wins'] else None,
            'avg_loss_usd': round(c['gross_loss'] / c['losses'], 2) if c['losses'] else None,
            'unrealized_usd': round(sum(open_pnls), 2),
        }

    # D8: Kelly Criterion
    def kelly_size(self, win_rate: float, avg_win: float, avg_loss: float, equity: float) -> float:
        """Calculate Kelly criterion position size."""
        if avg_loss == 0 or win_rate <= 0:
            return 0
        b = avg_win / abs(avg_loss)  # win/loss ratio
        kelly = (win_rate * b - (1 - win_rate)) / b
        kelly = max(0, min(kelly, 0.25))  # cap at 25% (half-Kelly)
        return round(equity * kelly, 2)

    # D10: Safety checks
    def can_trade(self, confidence: int, pqs_score: int = 0) -> tuple:
        """Check all safety controls. Returns (allowed, reason)."""
        self._maybe_roll_day()
        open_count = len([p for p in self.positions.values() if p.status == 'open'])
        if open_count >= MAX_POSITIONS:
            return False, f'Max positions reached ({MAX_POSITIONS})'
        if self.daily_pnl <= -(self._equity * MAX_DAILY_LOSS_PCT / 100):
            return False, f'Daily loss limit hit ({MAX_DAILY_LOSS_PCT}%)'
        if confidence < MIN_CONFIDENCE:
            return False, f'Confidence too low ({confidence}% < {MIN_CONFIDENCE}%)'
        if pqs_score < MIN_PQS:
            return False, f'PQS too low ({pqs_score} < {MIN_PQS})'
        return True, 'OK'

    # D2: Open position
    async def open_position(self, asset: str, direction: str, price: float,
                           size_usd: float, stop_loss_pct: float = 2.0,
                           take_profit_pct: float = 4.0, trailing: float = 1.5,
                           kind: str = '', fee_bps: float = 0.0) -> dict:
        """Open a new position (paper or live)."""
        # MAX_POSITIONS was only ever enforced by can_trade(), which nothing in
        # the autotrader loop calls -- naturally bounded to one position per
        # selected asset today, but selecting 11+ assets that all signal in the
        # same cycle would silently exceed it. Enforced here so it holds on
        # every path (main engine, shadow book, V2 dashboard bot) instead of
        # being a safety control that only exists on paper. Picks and AI trades have their own ten places.
        open_count = len([p for p in self.positions.values() if p.status == 'open' and p.kind == kind])
        if open_count >= MAX_POSITIONS:
            return {'ok': False, 'error': f'Max positions reached ({MAX_POSITIONS})'}

        pos_id = f"pos_{int(time.time())}_{next(_pos_id_counter)}_{asset}"

        sl = price * (1 - stop_loss_pct/100) if direction == 'BUY' else price * (1 + stop_loss_pct/100)
        tp = price * (1 + take_profit_pct/100) if direction == 'BUY' else price * (1 - take_profit_pct/100)

        pos = Position(
            id=pos_id, asset=asset, direction=direction,
            entry_price=price, size=size_usd,
            entry_time=int(time.time()),
            stop_loss=sl, take_profit=tp,
            trailing_stop_pct=trailing,
            highest_price=price, lowest_price=price,
            paper=self.paper_mode, kind=kind, fee_bps=fee_bps,
        )

        # D3/D4: Execute on exchange if live mode
        if not self.paper_mode:
            asset_type = get_asset_type(asset)
            if asset_type == 'crypto':
                result = await self._binance_order(asset, direction, size_usd, price)
            else:
                result = await self._alpaca_order(asset, direction, size_usd, price)
            if not result.get('ok'):
                return {'ok': False, 'error': result.get('error', 'Exchange order failed')}

        self.positions[pos_id] = pos
        self.daily_trades += 1
        return {'ok': True, 'position': asdict(pos)}

    # D7: Stay/Exit — dynamic breakeven + trailing based on position's own stop size
    # Anti-wick-out: momentary spikes shouldn't stop us out — the thesis is about
    # the next half hour, not the next second. A stop must stay breached for this
    # many consecutive 30s checks (~1 min) before we act on it. Take-profit is
    # exempt (grabbing a profit on a spike is fine).
    STOP_CONFIRM_CHECKS = 2

    def _confirm_stop(self, pos: Position) -> bool:
        pos.stop_breach_count = (pos.stop_breach_count or 0) + 1
        return pos.stop_breach_count >= self.STOP_CONFIRM_CHECKS

    def check_exit(self, pos: Position, current_price: float) -> dict:
        """Decide whether to stay or exit a position."""
        trail_pct = pos.trailing_stop_pct or 0.5
        # Break-even offset in %: 0 keeps the old exact-entry behavior (V2).
        be_off = (breakeven_offset_pct(pos.asset) if pos.fee_aware_be else 0.0)

        if pos.direction == 'BUY':
            pnl_pct = (current_price - pos.entry_price) / pos.entry_price * 100
            pos.highest_price = max(pos.highest_price, current_price)
            trailing_stop = pos.highest_price * (1 - trail_pct / 100)

            if pos.fast_lock_pct and pos.stop_loss < pos.entry_price * (1 + be_off / 100) and \
                    (pos.highest_price - pos.entry_price) / pos.entry_price * 100 >= pos.fast_lock_pct + be_off:
                pos.stop_loss = pos.entry_price * (1 + be_off / 100)

            # Break-even: once profit >= trail_pct, move SL to entry (protect capital)
            if pnl_pct >= trail_pct and pos.stop_loss < pos.entry_price * (1 + be_off / 100):
                pos.stop_loss = pos.entry_price * (1 + be_off / 100)

            # Profit ratchet: once up 2x trail, lock in 1x trail profit
            if pnl_pct >= trail_pct * 2:
                lock_price = pos.entry_price * (1 + trail_pct / 100)
                if pos.stop_loss < lock_price:
                    pos.stop_loss = lock_price

            if current_price <= pos.stop_loss:
                if self._confirm_stop(pos):
                    return {'action': 'exit', 'reason': 'stop_loss', 'pnl_pct': pnl_pct}
                return {'action': 'hold', 'pnl_pct': pnl_pct, 'note': 'stop breached, awaiting confirmation'}
            if current_price >= pos.take_profit:
                return {'action': 'exit', 'reason': 'take_profit', 'pnl_pct': pnl_pct}
            # Trailing activates once peak exceeded entry by trail_pct
            if current_price <= trailing_stop and pos.highest_price > pos.entry_price * (1 + trail_pct / 100):
                if self._confirm_stop(pos):
                    return {'action': 'exit', 'reason': 'trailing_stop', 'pnl_pct': pnl_pct}
                return {'action': 'hold', 'pnl_pct': pnl_pct, 'note': 'trailing breached, awaiting confirmation'}
            pos.stop_breach_count = 0  # back inside — reset the wick counter
        else:  # SELL
            pnl_pct = (pos.entry_price - current_price) / pos.entry_price * 100
            pos.lowest_price = min(pos.lowest_price, current_price)
            trailing_stop = pos.lowest_price * (1 + trail_pct / 100)

            if pos.fast_lock_pct and pos.stop_loss > pos.entry_price * (1 - be_off / 100) and \
                    (pos.entry_price - pos.lowest_price) / pos.entry_price * 100 >= pos.fast_lock_pct + be_off:
                pos.stop_loss = pos.entry_price * (1 - be_off / 100)

            if pnl_pct >= trail_pct and pos.stop_loss > pos.entry_price * (1 - be_off / 100):
                pos.stop_loss = pos.entry_price * (1 - be_off / 100)

            if pnl_pct >= trail_pct * 2:
                lock_price = pos.entry_price * (1 - trail_pct / 100)
                if pos.stop_loss > lock_price:
                    pos.stop_loss = lock_price

            if current_price >= pos.stop_loss:
                if self._confirm_stop(pos):
                    return {'action': 'exit', 'reason': 'stop_loss', 'pnl_pct': pnl_pct}
                return {'action': 'hold', 'pnl_pct': pnl_pct, 'note': 'stop breached, awaiting confirmation'}
            if current_price <= pos.take_profit:
                return {'action': 'exit', 'reason': 'take_profit', 'pnl_pct': pnl_pct}
            if current_price >= trailing_stop and pos.lowest_price < pos.entry_price * (1 - trail_pct / 100):
                if self._confirm_stop(pos):
                    return {'action': 'exit', 'reason': 'trailing_stop', 'pnl_pct': pnl_pct}
                return {'action': 'hold', 'pnl_pct': pnl_pct, 'note': 'trailing breached, awaiting confirmation'}
            pos.stop_breach_count = 0  # back inside — reset the wick counter

        return {'action': 'hold', 'pnl_pct': pnl_pct}

    async def close_position(self, pos_id: str, current_price: float, reason: str = 'manual') -> dict:
        """Close a position."""
        pos = self.positions.get(pos_id)
        if not pos or pos.status != 'open':
            return {'ok': False, 'error': 'Position not found or already closed'}

        self._maybe_roll_day()

        if pos.direction == 'BUY':
            pnl = (current_price - pos.entry_price) / pos.entry_price * pos.size
        else:
            pnl = (pos.entry_price - current_price) / pos.entry_price * pos.size

        cost = pos.fee_bps or cost_bps(pos.asset)
        fee = pos.size * cost / 10000.0
        pnl -= fee

        pos.status = 'closed'
        pos.exit_price = current_price
        pos.exit_time = int(time.time())
        pos.pnl = round(pnl, 2)
        self.daily_pnl += pnl
        self.lifetime_pnl += pnl
        c = self.counters
        c['n'] += 1
        if pos.pnl > 0:
            c['wins'] += 1; c['gross_win'] += pos.pnl
        elif pos.pnl < 0:
            c['losses'] += 1; c['gross_loss'] += -pos.pnl
        else:
            c['flat'] += 1
        self._equity += pnl

        self._trade_log.append({
            'id': pos_id, 'asset': pos.asset, 'direction': pos.direction,
            'entry': pos.entry_price, 'exit': current_price,
            'pnl': pos.pnl, 'fee': round(fee, 2), 'reason': reason, 'ts': pos.exit_time,
            'ai_mode': pos.ai_mode,
        })
        try:
            import trade_ledger
            _d = 1 if pos.direction == 'BUY' else -1
            _pct = (current_price - pos.entry_price) / pos.entry_price * 100 * _d \
                   - cost / 100.0
            _gap = ((pos.check_price - pos.analysis_price) / pos.analysis_price * 100) if (pos.check_price and pos.analysis_price) else None
            trade_ledger.record({
                'id': pos_id, 'box': self.box or 'unknown', 'asset': pos.asset, 'side': pos.direction,
                'entry_time': pos.entry_time, 'exit_time': pos.exit_time,
                'entry_price': pos.entry_price, 'exit_price': current_price, 'size_usd': pos.size,
                'pnl_usd': pos.pnl, 'pnl_pct_net': round(_pct, 4), 'exit_reason': reason,
                'confidence': pos.entry_confidence, 'regime': pos.regime, 'ai_mode': pos.ai_mode,
                'analysis_price': pos.analysis_price or None, 'check_price': pos.check_price or None,
                'check_gap_pct': round(_gap, 4) if _gap is not None else None,
                'open_delay_s': pos.open_delay_s or None, 'kind': pos.kind or None,
            })
        except Exception as _le:
            print(f"ledger: {_le}")

        return {'ok': True, 'pnl': pos.pnl, 'reason': reason}

    # D9: Paper trading toggle
    def set_paper_mode(self, enabled: bool):
        self.paper_mode = enabled
        return {'paper_mode': enabled}

    def get_positions(self, status: str = None) -> list:
        positions = list(self.positions.values())
        if status:
            positions = [p for p in positions if p.status == status]
        return [asdict(p) for p in positions]

    def get_trade_log(self, limit: int = 50) -> list:
        return self._trade_log[-limit:]

    def get_equity_curve(self) -> list:
        """Build equity curve from trade log."""
        curve = [{'ts': 0, 'equity': 10000.0}]
        equity = 10000.0
        for trade in self._trade_log:
            equity += trade['pnl']
            curve.append({'ts': trade['ts'], 'equity': round(equity, 2)})
        return curve

    # D5: TradingView webhook handler
    async def handle_webhook(self, payload: dict) -> dict:
        """Process TradingView webhook alert."""
        asset = payload.get('ticker', '').replace('USDT', '')
        action = payload.get('action', '').upper()  # BUY or SELL
        price = float(payload.get('price', 0))

        if not asset or action not in ('BUY', 'SELL') or not price:
            return {'ok': False, 'error': 'Invalid webhook payload'}

        size = self.kelly_size(0.55, 2.0, 1.0, self._equity)
        if size < 10:
            size = min(100, self._equity * 0.05)

        return await self.open_position(asset, action, price, size)

    # D3: Alpaca order
    async def _alpaca_order(self, asset: str, direction: str, size_usd: float, price: float) -> dict:
        if not ALPACA_KEY or not ALPACA_SECRET:
            return {'ok': False, 'error': 'Alpaca keys not configured'}
        try:
            qty = max(1, int(size_usd / price))
            base_url = os.getenv('ALPACA_BASE_URL', 'https://paper-api.alpaca.markets')
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    f"{base_url}/v2/orders",
                    headers={
                        'APCA-API-KEY-ID': ALPACA_KEY,
                        'APCA-API-SECRET-KEY': ALPACA_SECRET,
                    },
                    json={
                        'symbol': asset, 'qty': str(qty),
                        'side': 'buy' if direction == 'BUY' else 'sell',
                        'type': 'market', 'time_in_force': 'day',
                    }
                )
                if resp.status_code in (200, 201):
                    return {'ok': True, 'order': resp.json()}
                return {'ok': False, 'error': f'Alpaca HTTP {resp.status_code}: {resp.text[:100]}'}
        except Exception as e:
            return {'ok': False, 'error': str(e)[:100]}

    # D4: Binance order
    async def _binance_order(self, asset: str, direction: str, size_usd: float, price: float) -> dict:
        # Binance requires API keys and HMAC signing — stubbed for paper mode
        return {'ok': False, 'error': 'Binance live trading not yet configured — use paper mode'}

    async def check_all_positions(self, fetch_price_fn) -> list:
        """Check all open positions against current prices."""
        actions = []
        for pos in list(self.positions.values()):
            if pos.status != 'open' or pos.kind == 'pick' or not market_open(pos.asset):
                continue
            try:
                result = await fetch_price_fn(pos.asset)
                current_price = result.get('price', 0)
                if not current_price:
                    continue
                check = self.check_exit(pos, current_price)
                if check['action'] == 'exit':
                    entry_time_snapshot = pos.entry_time  # capture before close_position mutates status
                    close_result = await self.close_position(pos.id, current_price, check['reason'])
                    actions.append({**close_result, 'asset': pos.asset, 'reason': check['reason'],
                                    'position_id': pos.id, 'entry_time': entry_time_snapshot,
                                    'position': {'direction': pos.direction, 'entry_price': pos.entry_price, 'exit_price': current_price}})
            except Exception:
                continue
        return actions


# Singleton
_engine = TradingEngine('v35')

def get_engine() -> TradingEngine:
    return _engine
