"""
ULTRAMAX Backend — FastAPI
All prediction logic, database queries, API orchestration
"""
import asyncio
import json
import os
import re
import sys
import time
from typing import Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from config import BINANCE_SYMBOLS, ASSET_NAMES, WORKER_URL, ALL_ASSETS, TRADEABLE, get_asset_type, set_setting, is_configured, DEEPSEEK_CHAT_URL, KEYS, missing_keys
from database import (init_db, get_predictions, save_prediction, update_prediction_outcome,
                      similarity_search, get_news_history, get_macro_history, DB_PATH,
                      get_accuracy_stats, update_accuracy_stats, get_upcoming_events)
from data_fetcher import fetch_candles, fetch_candles_before, fetch_macro, fetch_fear_greed, fetch_onchain, fetch_current_price
from indicators import compute_indicators, monte_carlo
from ml_engine import predict_ensemble, train_ensemble, bayesian_confidence, extract_features
from agents.quant_agent import run_quant_agent, build_quant_prompt, build_quant_prompt_v3
from agents.news_agent import fetch_asset_news, filter_headlines_ai, run_news_agent, finbert_active, add_moves
from agents.decision_agent import run_decision_agent
from sentiment import get_sentiment_snapshot
from macro_engine import get_macro_context
from correlation_engine import get_correlation_summary
from cluster_engine import assign_cluster
from alert_engine import scan_for_alerts, get_latest_alerts
from telegram_bot import send_prediction, send_scanner_summary
import frozen_box
import ai_guard
import llm_gate
import trade_ledger
import snapshots
from trading_engine import get_engine as get_trading_engine, TradingEngine, Position, breakeven_offset_pct
from dataclasses import asdict as _pos_asdict
import ghost_lab
import carry_bot
import coin_bot
import dip_bot
import night_bot
import pick_news
import picker
from us_calendar import closes_at
import exam
import claude_bot
import claude_menu
import app_lock
import friend
import rounds
import auto
import votes
import export_pack
import trading_engine as _tengine
from portfolio import scan_portfolio
from calibration import calibrate_confidence
from equity_tracker import EquityTracker
from ws_manager import ws_manager
from smc_engine import detect_smc
from orderbook import get_orderbook_imbalance
from whale_monitor import get_whale_activity
from options_flow import get_options_sentiment
from smart_money import analyze_smart_money
from smart_money_intel import get_smart_money_score
import forensic_log
# V5: New intelligence modules
from funding_oi import get_funding_oi_combined
from liquidations import get_liquidation_intel
from volume_profile import compute_volume_profile, volume_profile_signal
from order_flow import get_order_flow
from walkforward import get_walkforward_tester
from feature_pruner import get_feature_pruner
from model_retrainer import get_retrainer
from regime_strategies import apply_regime_adjustments, regime_confidence_adjustment, get_regime_from_hmm
from pre_event import get_pre_event_adjustments, should_skip_trade
from disagreement_signal import compute_disagreement, apply_disagreement
from rl_lite import get_rl_lite
from tick_engine import get_tick_engine, start_tick_stream, get_micro_structure_async
from execution_optimizer import get_execution_optimizer

app = FastAPI(title="ULTRAMAX Backend", version="4.0")

# Singletons
_equity_tracker = EquityTracker()

# A6: Session Intelligence — track recent predictions per asset
_session_predictions: dict = {}  # {asset: [{'ts': int, 'direction': str, 'confidence': int}]}

# ─── Autonomous Trader State ────────────────────────────────────────────────
_autotrader = {
    'enabled': False,
    'assets': [],
    'interval_minutes': 60,
    'last_cycle': 0,
    'total_cycles': 0,
    'trades_opened': 0,
    'trades_closed': 0,
    'status': 'stopped',
    'cycle_log': [],
    'trade_size': 0,
    'starting_equity': 10000,
    'force_trade': True,
    '_loop_running': False,
    '_run_generation': 0,   # bumped on every START; stale loops self-exit
    'use_local': False,
    'local_url': 'http://localhost:11434',
    'local_model': 'qwen2.5:7b',
    'hard_stop_pct': 5.0,  # emergency close if loss exceeds this %
    'pipeline_version': 3,   # 3 = ungagged-judge pipeline, 2 = classic (pre-2026-07)
    'ai_mode': 'efficient',  # 'efficient' (thinking off + skips; the default since Dec 2026) | 'full' (thinking on) | 'off' (no AI calls)
    'compare_mode': False,   # run BOTH pipelines each cycle; trade active one, score the other as shadow
    'time_decay_hours': 7.0, # force-close losers held longer than this
    'picks': True,           # US stocks and funds are chosen by the line of picker.py; the AI path below only trades the coins that were selected
    'sentry_enabled': True,  # cheap always-awake watcher can wake the bot early on a real break
    '_wake_signal': False,   # set by sentry, consumed by the loop to break its sleep early
    '_wake_count': 0,        # early wakes used this interval (hard cap 2)
    '_wake_reason': '',      # what the sentry saw — fed to the agents so they "listen" not re-derive
}

# Shadow book: in COMPARE mode the inactive brain trades its OWN paper ledger,
# viewable on its own dashboard (bot.html?brain=shadow). Exits are evaluated at
# cycle boundaries only (no intra-cycle trailing).
_shadow_engine_inst: Optional[TradingEngine] = None

def get_shadow_engine() -> TradingEngine:
    global _shadow_engine_inst
    if _shadow_engine_inst is None:
        _shadow_engine_inst = TradingEngine('v35_shadow')
    return _shadow_engine_inst


# ─── V2 Standalone Bot: an independent, real, always-tradeable second bot ───
# User-requested: a genuinely separate V2 dashboard -- NOT the Compare-Mode
# shadow above (which is read-only and only ticks when the V3 main loop runs).
# This has its own book, its own start/stop, its own clock, and a choice of
# decision source:
#   'ai'  = the real V2 LLM pipeline (pipeline_version=2, the exact same call
#           V2 already makes elsewhere -- V2 itself is never touched)
#   'bot' = zero-LLM: the trained ML ensemble (ml_engine) directly, no agents,
#           no API cost at all
_autotrader_v2 = {
    'enabled': False,
    'assets': [],
    'interval_minutes': 60,
    'last_cycle': 0,
    'total_cycles': 0,
    'trades_opened': 0,
    'trades_closed': 0,
    'status': 'stopped',
    'cycle_log': [],
    'trade_size': 0,
    'starting_equity': 10000,
    'hard_stop_pct': 5.0,
    'time_decay_hours': 7.0,
    'engine_mode': 'ai',   # 'ai' or 'bot'
    '_loop_running': False,
    '_run_generation': 0,
}

_v2_engine_inst: Optional[TradingEngine] = None

def get_v2_engine() -> TradingEngine:
    global _v2_engine_inst
    if _v2_engine_inst is None:
        _v2_engine_inst = TradingEngine('botv2')
    return _v2_engine_inst


def _asset_tradeable_now(asset: str) -> tuple:
    """(tradeable, reason) — the token-saver. Crypto trades 24/7. US equities
    (incl. XOM/LMT/RTX, typed 'macro') only during regular NYSE hours
    9:30-16:00 ET Mon-Fri. Futures (=F) skip weekends. Outside those windows
    the asset is skipped BEFORE any API call — zero tokens burned."""
    if get_asset_type(asset) == 'crypto':
        return True, ''
    try:
        from zoneinfo import ZoneInfo
        from datetime import datetime as _dt
        now_et = _dt.now(ZoneInfo("America/New_York"))
    except Exception:
        from datetime import datetime as _dt, timezone as _tz, timedelta as _td
        now_et = _dt.now(_tz(_td(hours=-5)))  # EST fallback if tzdata missing
    if asset.endswith('=F'):
        if now_et.weekday() >= 5:
            return False, 'futures weekend'
        if closes_at(now_et.strftime('%Y-%m-%d')) is None:
            return False, 'US market holiday'
        return True, ''
    if now_et.weekday() >= 5:
        return False, 'weekend'
    shut = closes_at(now_et.strftime('%Y-%m-%d'))      # 13:00 on half days like Christmas Eve
    if shut is None:
        return False, 'US market holiday'
    minutes = now_et.hour * 60 + now_et.minute
    if not (9 * 60 + 30 <= minutes < shut):
        return False, 'market closed'
    return True, ''


def _picks_on() -> bool:
    return bool(_autotrader['enabled'] and _autotrader.get('picks', True) and int(_autotrader.get('pipeline_version', 3) or 3) >= 3)


def _ai_trades(engine) -> list:
    """Open V3.5 trades the AI path looks after. The picks have their own rules and prices (picker.py)."""
    return [p for p in engine.positions.values() if p.status == 'open' and p.kind != 'pick']


async def _price_of(p) -> float:
    """The newest price of an open V3.5 trade. picker.py refreshes the prices of the picks every 30 seconds."""
    return picker.price_of(p) if p.kind == 'pick' else float((await fetch_current_price(p.asset)).get('price') or 0)


trade_ledger.on_close.append(rounds.closed)
_tengine.MARKET_OPEN = lambda a: _asset_tradeable_now(a)[0]   # stops can only fill while the market is open


async def _predict_as(mode: str, book: str, req, worker, start_time, logs, slog):
    """Run one prediction with the given AI mode. Each call sets its own mode
    in its own async context, so a FULL and an EFFICIENT run can go side by side."""
    llm_gate.MODE.set(mode)
    llm_gate.BOOK.set(book)
    return await _run_prediction(req, worker, start_time, logs, slog)


_news_reuse = {}   # asset -> {sig, ts, articles, result}  (EFFICIENT mode only)


async def _efficient_skip_reason(asset: str, engine, pipe_version: int):
    """EFFICIENT mode only: a reason the AI call cannot change anything this
    cycle, or None. Each rule mirrors what the loop would do anyway:
      - no position yet and the daily loss limit is hit / all slots are full:
        the loop would refuse to open anything."""
    import trading_engine as _te
    open_all = _ai_trades(engine)
    mine = [p for p in open_all if p.asset == asset]
    if mine:
        return None          # the AI decides again at every check, also on a winner (Bob's rule, rounds.py)
    if engine.daily_pnl <= -(engine._equity * 0.05):
        return "daily loss limit hit, no new trades"
    if len(open_all) >= _te.MAX_POSITIONS:
        return "all position slots full"
    return None


def _is_ai_dead(result: dict) -> bool:
    """True when every LLM agent failed (bad/missing API keys, no credit, outage):
    the judge errored AND the quant analyst produced no direction. In that state
    any trade would be a blind indicator coin flip — refuse it, loudly."""
    quant_dir = (result.get('quant', {}).get('direction') or '').upper()
    return result.get('agent_model') == 'error' and quant_dir not in ('BUY', 'SELL')


async def _manage_shadow_book(asset: str, direction: str, price: float,
                               shadow_version: int = 2, shadow_confidence: int = 0,
                               ai_mode: str = ''):
    """Cash-out cycle rules applied to the shadow brain's own paper ledger.
    The rules the shadow book follows must match the RULES of the shadow brain
    itself -- otherwise the comparison is silently invalid. Before this fix,
    the shadow book always followed V2 rules regardless of which brain was
    shadow, so flipping ACTIVE V3 -> ACTIVE V2 would have graded a "V3 shadow"
    that was actually trading V2's rules.

    - V2 shadow: cash-out winners at any green, hold losers to hard-stop/time.
    - V3 shadow: hold winners for the trailing stop; thesis-flip on adverse
      high-conviction reads; time-decaying stop; breakeven lock. Simplified
      but rule-matched to V3's active book -- shadow gets only cycle-boundary
      granularity so intra-cycle trailing isn't simulated.

    Exits evaluated only at cycle boundaries; this is not a live risk layer,
    it's a scoreboard bookkeeper."""
    sh = get_shadow_engine()
    hard_stop_pct = _autotrader.get('hard_stop_pct', 5.0)
    max_hold = int(float(_autotrader.get('time_decay_hours', 7.0)) * 3600)
    size = _autotrader.get('trade_size') or min(10000.0, sh._equity * 0.05)
    open_pos = [p for p in sh.positions.values() if p.status == 'open' and p.asset == asset]
    if open_pos:
        pos = open_pos[0]
        pnl_pct = (price - pos.entry_price) / pos.entry_price * 100
        if pos.direction == 'SELL':
            pnl_pct = -pnl_pct
        age = int(time.time()) - pos.entry_time

        if shadow_version >= 3:
            # V3 shadow rules (must match _autotrader_loop's V3 branch)
            if pnl_pct > 0 and direction == pos.direction:
                # HOLD-LONG: don't clip a winner just because time passed
                return
            elif pnl_pct > 0 and direction != pos.direction and shadow_confidence >= 60:
                # THESIS FLIP on a winner: V3 will follow high-conviction reversal
                await sh.close_position(pos.id, price, 'shadow_thesis_flip')
            elif pnl_pct > 0:
                # Winner + agreeing direction + no strong reversal signal -> hold
                return
            elif pnl_pct < 0 and direction != pos.direction and shadow_confidence >= 60:
                # THESIS FLIP on a loser
                await sh.close_position(pos.id, price, 'shadow_thesis_flip')
            elif pnl_pct <= -hard_stop_pct:
                await sh.close_position(pos.id, price, 'shadow_hard_stop')
            elif age > max_hold:
                await sh.close_position(pos.id, price, 'shadow_time_decay')
            else:
                return
        else:
            # V2 shadow rules (original behavior, unchanged)
            if pnl_pct > 0:
                await sh.close_position(pos.id, price, 'shadow_cashout')
            elif pnl_pct <= -hard_stop_pct:
                await sh.close_position(pos.id, price, 'shadow_hard_stop')
            elif age > max_hold:
                await sh.close_position(pos.id, price, 'shadow_time_decay')
            else:
                return
    _r = await sh.open_position(asset, direction, price, size,
                                stop_loss_pct=2.0, take_profit_pct=6.0, trailing=0.8)
    try:
        _pid = (_r.get('position') or {}).get('id')
        if _pid and _pid in sh.positions:
            sh.positions[_pid].ai_mode = ai_mode
            if ai_mode:
                sh.positions[_pid].fee_aware_be = True   # same break-even rule as the main V3.5 book
    except Exception:
        pass


def _v2_bot_decision(ind: dict, asset: str) -> tuple:
    """Zero-LLM decision source for the V2 dashboard's 'bot' engine mode: the
    trained ML ensemble (ml_engine, real 2y historical training) directly, no
    agents, no API call, no cost. Returns (direction, confidence) or
    (None, 0) if there's no model yet for this asset, or the score is too
    close to 50 to call either way."""
    ml = predict_ensemble(ind, asset=asset)
    if not ml.get('available'):
        return None, 0
    score = ml['score']
    if score > 55:
        return 'BUY', round(score)
    if score < 45:
        return 'SELL', round(100 - score)
    return None, 0


def _v2_synth_quant(ind: dict, ml_result: dict) -> dict:
    """Non-LLM stand-in for the quant agent's output shape, used by the V2
    dashboard's HYBRID engine mode. Built straight from indicators + the
    trained ML ensemble -- feeds the one real LLM call (the decision agent)
    without spending any tokens on a quant read. Must carry every key
    run_decision_agent's prompt accesses directly (quant['direction'],
    quant['confidence'], quant['prob_up'], quant['prob_down'])."""
    if ml_result.get('available'):
        score = ml_result['score']
        direction = 'BUY' if score >= 50 else 'SELL'
        confidence = round(max(score, 100 - score))
        reasoning = (f"ML ensemble (no LLM): score {score:.1f}/100, "
                     f"{'models agree' if ml_result.get('agreement') else 'models split'}, "
                     f"trained on {ml_result.get('n_train', 0):,} samples")
    else:
        macd_bull = ind.get('macd_hist', 0) > 0
        direction = 'BUY' if macd_bull else 'SELL'
        confidence = 50
        score = 55 if macd_bull else 45
        reasoning = (f"No ML model yet -- mechanical fallback from regime={ind.get('regime')}, "
                     f"MACD {'bull' if macd_bull else 'bear'} (no LLM)")
    return {
        'direction': direction, 'confidence': confidence,
        'prob_up': round(score, 1), 'prob_down': round(100 - score, 1),
        'reasoning': reasoning,
        'counter_argument': 'Not evaluated -- this read is mechanical, not an LLM judgment.',
        'stop_loss_pct': 2.0, 'key_levels': {},
    }


def _v2_synth_news(articles: list) -> dict:
    """Non-LLM stand-in for the news agent's output shape, used by the V2
    dashboard's HYBRID engine mode: aggregate keyword/FinBERT sentiment over
    the freely-fetched headlines (fetch_asset_news costs $0), no LLM reasoning
    about which headlines actually matter. Must carry every key
    run_decision_agent's prompt accesses directly (news['sentiment'],
    news['sentiment_score'] as an int for the ':+d' format, news['market_regime'])."""
    if not articles:
        return {
            'sentiment': 'neutral', 'sentiment_score': 0, 'confidence': 50,
            'market_regime': 'neutral', 'key_catalysts': [],
            'reasoning': 'No headlines fetched (no LLM read)', 'macro_warning': None,
            'catalyst_override': False,
        }
    avg_sent = sum(a.get('sentiment', 0) for a in articles) / len(articles)
    top = sorted(articles, key=lambda a: a.get('tier', 0.5) * a.get('impact', 0.3), reverse=True)[:3]
    sentiment = 'bullish' if avg_sent > 0.15 else 'bearish' if avg_sent < -0.15 else 'neutral'
    return {
        'sentiment': sentiment, 'sentiment_score': int(round(avg_sent * 100)),
        'confidence': 50, 'market_regime': 'neutral',
        'key_catalysts': [a.get('headline', '')[:80] for a in top],
        'reasoning': f"Aggregate keyword/FinBERT sentiment over {len(articles)} headlines (no LLM read)",
        'macro_warning': None, 'catalyst_override': False,
    }


async def _autotrader_v2_loop():
    """Independent second bot -- its own book, its own cycle clock, its own
    start/stop, driven by either the real V2 AI pipeline or the zero-LLM ML
    bot (engine_mode). Deliberately simple: V2's classic cash-out-on-any-green
    exit style only -- no sentry, no trailing stop, no meta-labeling. This
    dashboard exists specifically to test whether that simplicity is what's
    actually winning, not to become a second copy of V3's machinery."""
    my_gen = _autotrader_v2['_run_generation']
    _autotrader_v2['_loop_running'] = True
    from config import OPENAI_API_KEY, DEEPSEEK_API_KEY
    llm_gate.BOOK.set('v2dash')   # this book's AI spend is metered separately from V3.5's

    await asyncio.sleep(10)
    v2engine = get_v2_engine()

    while True:
        if my_gen != _autotrader_v2['_run_generation']:
            print(f"AUTOTRADER-V2: loop gen {my_gen} superseded -- exiting")
            return
        if not _autotrader_v2['enabled'] or not _autotrader_v2['assets']:
            _autotrader_v2['_loop_running'] = False
            return

        interval = max(10, _autotrader_v2['interval_minutes']) * 60
        _autotrader_v2['status'] = 'running'
        _autotrader_v2['last_cycle'] = int(time.time())
        _autotrader_v2['total_cycles'] += 1
        cycle = _autotrader_v2['total_cycles']
        cycle_summary = []
        engine_mode = _autotrader_v2.get('engine_mode', 'ai')

        for asset_name in _autotrader_v2['assets']:
            _a_start = time.time()
            try:
                if my_gen != _autotrader_v2['_run_generation']:
                    break
                tradeable, closed_why = _asset_tradeable_now(asset_name)
                if not tradeable:
                    cycle_summary.append(f"{asset_name}: {closed_why} — skipped")
                    continue

                direction = None
                confidence = 0
                price = 0
                ind = None
                result = None

                if engine_mode == 'bot':
                    # Zero-LLM path: indicators only, no agents, $0 cost.
                    candles = await fetch_candles(asset_name, '1h', 300)
                    if not candles:
                        cycle_summary.append(f"{asset_name}: no candle data")
                        continue
                    ind = compute_indicators(candles)
                    if not ind:
                        cycle_summary.append(f"{asset_name}: insufficient data")
                        continue
                    price = ind.get('cur', 0)
                    direction, confidence = await asyncio.to_thread(_v2_bot_decision, ind, asset_name)   # beside the app: the first use loads the model for seconds
                    if direction is None:
                        cycle_summary.append(f"{asset_name}: no ML model / no conviction — flat")
                        print(f"  V2-BOT {asset_name}: SKIP — no model or score too close to 50")
                        continue
                    print(f"  V2-BOT {asset_name}: {direction} {confidence}% (ML only, $0 cost) @ {price}")
                elif engine_mode == 'hybrid':
                    # ONE real LLM call (the decision agent) instead of three.
                    # Quant + news are synthesized for free from indicators/ML
                    # and freely-fetched headlines -- no quant-agent or
                    # news-agent LLM call, no headline-filter LLM call either.
                    api_key = OPENAI_API_KEY or ''
                    ds_key = DEEPSEEK_API_KEY or ''
                    if not api_key and not ds_key:
                        cycle_summary.append(f"{asset_name}: no API keys")
                        continue
                    candles = await fetch_candles(asset_name, '1h', 300)
                    if not candles:
                        cycle_summary.append(f"{asset_name}: no candle data")
                        continue
                    ind = compute_indicators(candles)
                    if not ind:
                        cycle_summary.append(f"{asset_name}: insufficient data")
                        continue
                    price = ind.get('cur', 0)
                    is_crypto_asset = asset_name in BINANCE_SYMBOLS
                    interval_min = _autotrader_v2.get('interval_minutes', 30)
                    bot_horizon = max(1, round(interval_min * 1.5 / 60))
                    mc = monte_carlo(ind['cur'], ind['atr'], bot_horizon, is_crypto_asset)
                    ml_result = await asyncio.to_thread(predict_ensemble, ind, asset=asset_name)
                    asset_type = ('crypto' if is_crypto_asset else
                                  'macro' if asset_name in ['GC=F', 'CL=F', 'SI=F'] else 'stock')
                    try:
                        articles = await fetch_asset_news(asset_name, ASSET_NAMES.get(asset_name, asset_name), asset_type)
                    except Exception:
                        articles = []
                    quant_stub = _v2_synth_quant(ind, ml_result)
                    news_stub = _v2_synth_news(articles)
                    decision = await run_decision_agent(
                        asset_name, ind, bot_horizon, quant_stub, news_stub,
                        mtf_data={}, mc=mc, similarity_results=[],
                        ds_key=ds_key, api_key=api_key, use_r1=True,
                        ml_result=ml_result, bot_mode=True, version=2,
                    )
                    if decision.get('_model') == 'error':
                        cycle_summary.append(f"{asset_name}: ⚠ AI OFFLINE — no trade")
                        continue
                    direction = decision.get('decision')
                    confidence = decision.get('confidence', 50)
                    if direction not in ('BUY', 'SELL'):
                        # Decision agent passed on it -- fall back to the free ML/indicator lean
                        direction = quant_stub['direction']
                        confidence = min(58, quant_stub['confidence'])
                    print(f"  V2-HYBRID {asset_name}: {direction} {confidence}% (1 LLM call) @ {price}")
                else:
                    api_key = OPENAI_API_KEY or ''
                    ds_key = DEEPSEEK_API_KEY or ''
                    if not api_key and not ds_key:
                        cycle_summary.append(f"{asset_name}: no API keys")
                        continue
                    interval_min = _autotrader_v2.get('interval_minutes', 30)
                    bot_horizon = max(1, round(interval_min * 1.5 / 60))
                    req = PredictRequest(
                        asset=asset_name, horizon=bot_horizon,
                        api_key=api_key, ds_key=ds_key,
                        use_r1=True, bot_mode=True,
                        pipeline_version=2, shadow=True,
                    )
                    start_time = time.time()
                    logs = []
                    def slog(msg): logs.append({"ts": int((time.time() - start_time) * 1000), "msg": msg})
                    try:
                        result = await _run_prediction(req, WORKER_URL, start_time, logs, slog)
                    except Exception as e:
                        cycle_summary.append(f"{asset_name}: prediction error")
                        forensic_log.log_error(asset_name, 'v2dash_ai', str(e)[:150])
                        continue
                    if _is_ai_dead(result):
                        cycle_summary.append(f"{asset_name}: ⚠ AI OFFLINE — no trade")
                        continue
                    direction, confidence = _bot_direction_from_result(result)
                    price = result.get('ind', {}).get('cur', 0)
                    print(f"  V2-AI {asset_name}: {direction} {confidence}% @ {price}")

                if not price or price <= 0 or direction not in ('BUY', 'SELL'):
                    continue

                # ── V2-classic exit rules: cash out any green, hard stop, time decay
                hard_stop_pct = _autotrader_v2.get('hard_stop_pct', 5.0)
                max_hold = int(float(_autotrader_v2.get('time_decay_hours', 7.0)) * 3600)
                open_for_asset = [p for p in v2engine.positions.values()
                                   if p.status == 'open' and p.asset == asset_name]
                if open_for_asset:
                    pos = open_for_asset[0]
                    if pos.direction == 'BUY':
                        pnl_pct = (price - pos.entry_price) / pos.entry_price * 100
                    else:
                        pnl_pct = (pos.entry_price - price) / pos.entry_price * 100
                    age = int(time.time()) - pos.entry_time
                    if pnl_pct > 0:
                        close_result = await v2engine.close_position(pos.id, price, 'cycle_cashout')
                        cashed = close_result.get('pnl', 0)
                        _autotrader_v2['trades_closed'] += 1
                        cycle_summary.append(f"{asset_name}: CASHOUT +{pnl_pct:.1f}% → {direction}")
                        print(f"  V2 {asset_name}: CASHOUT +{pnl_pct:.2f}% (${cashed:+.2f}), reopening {direction}")
                    elif pnl_pct <= -hard_stop_pct:
                        await v2engine.close_position(pos.id, price, 'hard_stop')
                        _autotrader_v2['trades_closed'] += 1
                        cycle_summary.append(f"{asset_name}: HARD STOP {pnl_pct:.1f}% → {direction}")
                    elif age > max_hold:
                        await v2engine.close_position(pos.id, price, 'time_decay')
                        _autotrader_v2['trades_closed'] += 1
                        cycle_summary.append(f"{asset_name}: TIME DECAY → {direction}")
                    else:
                        cycle_summary.append(f"{asset_name}: HOLD {pos.direction} ({pnl_pct:+.1f}%)")
                        continue

                # ── Open the trade
                custom_size = _autotrader_v2.get('trade_size', 0)
                size = round(min(custom_size, v2engine._equity * 0.25), 2) if custom_size > 0 \
                    else round(max(min(v2engine._equity * 0.02, 50000), 500), 2)
                _fill_check2 = 0.0
                try:
                    _fill_check2 = (await fetch_current_price(asset_name)).get('price', 0) or 0.0
                except Exception:
                    pass
                trade_result = await v2engine.open_position(
                    asset_name, direction, price, size,
                    stop_loss_pct=2.0, take_profit_pct=6.0, trailing=0.8,
                )
                if trade_result.get('ok'):
                    try:
                        _pid2 = (trade_result.get('position') or {}).get('id')
                        if _pid2 and _pid2 in v2engine.positions:
                            _p2 = v2engine.positions[_pid2]
                            _p2.entry_confidence = int(confidence or 0)
                            _p2.analysis_price = float(price or 0)
                            _p2.check_price = float(_fill_check2 or 0)
                            _p2.open_delay_s = round(time.time() - _a_start, 1)
                            _p2.regime = str((result or {}).get('regime') or (ind or {}).get('regime') or '')
                    except Exception:
                        pass
                    _autotrader_v2['trades_opened'] += 1
                    cycle_summary.append(f"{asset_name}: OPEN {direction} {confidence}% (${size:.0f})")
                    forensic_log.log_trade_open(
                        asset_name, direction, price, size, 0, 0, 0.8,
                        f"v2dash_{engine_mode}_cycle_{cycle}", confidence, 0,
                    )
            except Exception as e:
                cycle_summary.append(f"{asset_name}: error")
                forensic_log.log_error(asset_name, 'v2dash_loop', str(e)[:150])

        _autotrader_v2['cycle_log'].append({'ts': int(time.time()), 'cycle': cycle, 'summaries': cycle_summary})
        _autotrader_v2['cycle_log'] = _autotrader_v2['cycle_log'][-50:]
        _autotrader_v2['status'] = 'sleeping'
        save_bot_state()

        slept = 0
        while slept < interval:
            await asyncio.sleep(5)
            slept += 5
            if my_gen != _autotrader_v2['_run_generation'] or not _autotrader_v2['enabled']:
                break


# V3 vs V2 comparison scoreboard — each side tracks its own calls, resolved
# against actual price movement one cycle later.
_version_scoreboard = {
    'v3': {'decisions': 0, 'resolved': 0, 'wins': 0, 'losses': 0, 'sum_ret': 0.0, 'open': {}},
    'v2': {'decisions': 0, 'resolved': 0, 'wins': 0, 'losses': 0, 'sum_ret': 0.0, 'open': {}},
    'mode_full': {'decisions': 0, 'resolved': 0, 'wins': 0, 'losses': 0, 'sum_ret': 0.0, 'open': {}},
    'mode_efficient': {'decisions': 0, 'resolved': 0, 'wins': 0, 'losses': 0, 'sum_ret': 0.0, 'open': {}},
}


def _scoreboard_record(vkey: str, asset: str, direction: str, confidence: float, price: float):
    """Resolve this asset's previous call for `vkey` against the current price,
    then store the new call. Direction-correctness at next-cycle price."""
    sb = _version_scoreboard.get(vkey)
    if sb is None or not price or direction not in ('BUY', 'SELL'):
        return
    prev = sb['open'].get(asset)
    if prev and prev.get('price'):
        ret = (price - prev['price']) / prev['price'] * 100
        if prev['direction'] == 'SELL':
            ret = -ret
        sb['resolved'] += 1
        sb['sum_ret'] += ret
        if ret > 0:
            sb['wins'] += 1
        elif ret < 0:
            sb['losses'] += 1
    sb['decisions'] += 1
    sb['open'][asset] = {'direction': direction, 'price': price, 'ts': int(time.time()), 'confidence': confidence}


def _bot_direction_from_result(result: dict) -> tuple:
    """Resolve the tradeable direction+confidence from a prediction result,
    mirroring the bot's always-trade chain: decision → original → quant → indicators."""
    direction = result.get('decision', 'NO_TRADE')
    confidence = result.get('confidence', 0)
    if direction == 'NO_TRADE':
        orig = result.get('original_decision')
        quant_dir = (result.get('quant', {}).get('direction') or '').upper()
        if orig and orig in ('BUY', 'SELL'):
            direction = orig
            confidence = max(50, min(60, confidence))
        elif quant_dir in ('BUY', 'SELL'):
            direction = quant_dir
            confidence = max(50, min(58, result.get('quant', {}).get('confidence', 55) or 55))
        else:
            ind_data = result.get('ind', {})
            score_buy = sum([
                1 if ind_data.get('macd_hist', 0) > 0 else -1,
                1 if ind_data.get('dist_e20', 0) > 0 else -1,
                1 if ind_data.get('trend_slope', 0) > 0 else -1,
                1 if ind_data.get('supertrend_bull', False) else -1,
                1 if ind_data.get('kalman_trend', 0) > 0 else -1,
            ])
            direction = 'BUY' if score_buy > 0 else 'SELL'
            confidence = 52
    return direction, confidence

# ─── Crash-proof memory ──────────────────────────────────────────────────
# The bot's whole state is saved to disk every cycle and restored on boot, so a
# Railway restart/redeploy can no longer erase a run. With a Railway Volume
# mounted at /data it survives redeploys too; locally it just works.
_STATE_DIR = '/data' if os.path.isdir('/data') else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
_STATE_FILE = os.path.join(_STATE_DIR, 'bot_state.json')


_state_save_info = {'ok_at': 0, 'failed_at': 0, 'last_error': ''}


def save_bot_state():
    """Persist the bot's memory (settings, both books, scoreboard, forensics)."""
    try:
        engine = get_trading_engine()
        sh = get_shadow_engine()
        v2e = get_v2_engine()
        state = {
            'saved_at': int(time.time()),
            # Filter out ephemeral runtime fields -- if we persist the sentry
            # wake signal/count/reason, the next boot inherits a stale "BREAKING"
            # trigger from before the restart and feeds a phantom reason to the
            # first cycle's news agent. These belong to a live loop only.
            'autotrader': {k: v for k, v in _autotrader.items()
                            if k not in ('_loop_running', '_wake_signal', '_wake_count',
                                          '_wake_reason', '_interval_start')},
            'autotrader_v2': {k: v for k, v in _autotrader_v2.items()
                               if k not in ('_loop_running',)},
            'engine': {
                'equity': engine._equity, 'daily_pnl': engine.daily_pnl,
                'lifetime_pnl': engine.lifetime_pnl, 'day_stamp': engine._day_stamp, 'counters': engine.counters,
                'positions': [_pos_asdict(p) for p in engine.positions.values()],
                'trade_log': engine._trade_log[-500:],
            },
            'shadow': {
                'equity': sh._equity, 'daily_pnl': sh.daily_pnl,
                'lifetime_pnl': sh.lifetime_pnl, 'day_stamp': sh._day_stamp, 'counters': sh.counters,
                'positions': [_pos_asdict(p) for p in sh.positions.values()],
                'trade_log': sh._trade_log[-500:],
            },
            'v2_engine': {
                'equity': v2e._equity, 'daily_pnl': v2e.daily_pnl,
                'lifetime_pnl': v2e.lifetime_pnl, 'day_stamp': v2e._day_stamp, 'counters': v2e.counters,
                'positions': [_pos_asdict(p) for p in v2e.positions.values()],
                'trade_log': v2e._trade_log[-500:],
            },
            'ghosts': ghost_lab.dump(_pos_asdict),
            'scoreboard': _version_scoreboard,
            'lessons': _trade_lessons,
            'forensic': forensic_log.get_events(10000),
        }
        os.makedirs(_STATE_DIR, exist_ok=True)
        tmp = _STATE_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(state, f, default=forensic_log.json_safe)
        os.replace(tmp, _STATE_FILE)
        _state_save_info.update(ok_at=int(time.time()), last_error='')
    except Exception as e:
        # This used to be a print-only failure: for 10 days the bot's memory silently
        # stopped updating. Keep the error where /storage/status can show it.
        _state_save_info['last_error'] = f"{type(e).__name__}: {str(e)[:150]}"
        _state_save_info['failed_at'] = int(time.time())
        print(f"⚠ Bot memory save failed: {e}")


def _reconcile_with_ledger(book: TradingEngine):
    """A trade the permanent ledger says is closed must never come back open after a restart.
    Close it in memory with the ledger's own numbers and give the book its profit or loss."""
    try:
        still_open = {p.id: p for p in book.positions.values() if p.status == 'open'}
        if not still_open or not book.box:
            return
        for r in trade_ledger.read_all():
            p = still_open.pop(r.get('id'), None) if r.get('box') == book.box else None
            if p is None:
                continue
            pnl = float(r.get('pnl_usd') or 0)
            p.status, p.exit_price, p.exit_time, p.pnl = 'closed', r.get('exit_price') or 0, r.get('exit_time') or 0, pnl
            book._equity += pnl; book.lifetime_pnl += pnl
            if time.strftime('%Y-%m-%d', time.gmtime(p.exit_time)) == book._day_stamp:
                book.daily_pnl += pnl
            c = book.counters; c['n'] += 1
            if pnl > 0: c['wins'] += 1; c['gross_win'] += pnl
            elif pnl < 0: c['losses'] += 1; c['gross_loss'] += -pnl
            else: c['flat'] += 1
            book._trade_log.append({'id': p.id, 'asset': p.asset, 'direction': p.direction, 'entry': p.entry_price,
                                    'exit': p.exit_price, 'pnl': pnl, 'fee': 0, 'reason': r.get('exit_reason'),
                                    'ts': p.exit_time, 'ai_mode': p.ai_mode})
            print(f"💾 {book.box}: {p.asset} was already closed (${pnl:+.2f}), memory corrected from the ledger")
    except Exception as e:
        print(f"⚠ ledger reconcile failed for {book.box}: {e}")


async def _state_saver():
    """Save the bots' memory within seconds of any close, also while a bot is OFF (its stops still work then)."""
    saved = trade_ledger.writes
    while True:
        await asyncio.sleep(10)
        n = trade_ledger.writes
        if n != saved:
            save_bot_state()
            if not _state_save_info.get('last_error'):
                saved = n


def _restore_book(book: TradingEngine, data: dict):
    book._equity = data.get('equity', book._equity)
    book.daily_pnl = data.get('daily_pnl', 0.0)
    book.lifetime_pnl = data.get('lifetime_pnl', book.daily_pnl)
    book._day_stamp = data.get('day_stamp', book._day_stamp)
    if data.get('counters'):
        book.counters.update(data['counters'])
    else:  # older save: rebuild from whatever trade log survived
        for t in data.get('trade_log', []):
            pnl = t.get('pnl', 0); c = book.counters; c['n'] += 1
            if pnl > 0: c['wins'] += 1; c['gross_win'] += pnl
            elif pnl < 0: c['losses'] += 1; c['gross_loss'] += -pnl
            else: c['flat'] += 1
    book._trade_log = data.get('trade_log', [])
    book.positions = {}
    for d in data.get('positions', []):
        try:
            p = Position(**d)
            book.positions[p.id] = p
        except Exception:
            continue
    _reconcile_with_ledger(book)
    # Restoring an old save from a previous UTC day must roll daily_pnl
    # immediately, not wait for the next close/heartbeat.
    book._maybe_roll_day()


def load_bot_state() -> tuple:
    """Restore memory after a restart. Returns (resume_v3, resume_v2) -- whether
    the main autotrader and/or the independent V2 dashboard bot should auto-resume."""
    global _shadow_engine_inst, _v2_engine_inst
    try:
        if not os.path.exists(_STATE_FILE):
            return False, False
        with open(_STATE_FILE) as f:
            state = json.load(f)
        _restore_book(get_trading_engine(), state.get('engine', {}))
        _shadow_engine_inst = TradingEngine('v35_shadow')
        _restore_book(_shadow_engine_inst, state.get('shadow', {}))
        _v2_engine_inst = TradingEngine('botv2')
        _restore_book(_v2_engine_inst, state.get('v2_engine', {}))
        try:
            ghost_lab.load(state.get('ghosts') or {}, _restore_book)
        except Exception as _ge:
            print(f"⚠ Ghost Lab restore failed (ghosts start fresh): {_ge}")
        sb = state.get('scoreboard') or {}
        for k in ('v3', 'v2'):
            if k in sb and isinstance(sb[k], dict):
                _version_scoreboard[k].update(sb[k])
        _trade_lessons.update(state.get('lessons', {}))
        try:
            for ev in state.get('forensic', []):
                forensic_log._events.append(ev)
        except Exception:
            pass
        saved = state.get('autotrader', {})
        _autotrader.update({k: v for k, v in saved.items() if k != '_loop_running'})
        _autotrader['_loop_running'] = False
        # Belt-and-suspenders: even if an older saved state still has these
        # ephemeral wake fields, clear them so the resumed loop starts clean.
        _autotrader['_wake_signal'] = False
        _autotrader['_wake_count'] = 0
        _autotrader['_wake_reason'] = ''
        _autotrader['_interval_start'] = int(time.time())
        saved_v2 = state.get('autotrader_v2', {})
        _autotrader_v2.update({k: v for k, v in saved_v2.items() if k != '_loop_running'})
        _autotrader_v2['_loop_running'] = False
        age_min = (time.time() - state.get('saved_at', 0)) / 60
        # A save happens right after every close, so a trade closed 10+ minutes after this save means
        # the save is out of date (the old save bug).
        # Never restart a bot from out-of-date memory: it could be one the owner has stopped.
        _last_exit = max([r.get('exit_time') or 0 for r in trade_ledger.read_all() if r.get('box') == 'v35'] or [0])
        if _last_exit - state.get('saved_at', 0) > 600:
            _autotrader['enabled'] = False; _autotrader['status'] = 'stopped'
            _autotrader_v2['enabled'] = False
            print('⚠ Saved memory is older than the last trades: bots stay STOPPED until START is pressed')
        engine = get_trading_engine()
        print(f"💾 Bot memory restored (saved {age_min:.0f} min ago): "
              f"{len([p for p in engine.positions.values() if p.status == 'open'])} open positions, "
              f"equity ${engine._equity:,.2f}, enabled={_autotrader.get('enabled')}; "
              f"V2 dashboard enabled={_autotrader_v2.get('enabled')}")
        forensic_log.log_event_simple(
            'memory_restored', '*',
            f"Bot memory restored after restart ({age_min:.0f} min gap); "
            f"auto-resume={'YES' if _autotrader.get('enabled') else 'no (bot was stopped)'}")
        return bool(_autotrader.get('enabled')), bool(_autotrader_v2.get('enabled'))
    except Exception as e:
        print(f"⚠ Bot memory load failed — starting fresh: {e}")
        return False, False


def clear_bot_state():
    try:
        if os.path.exists(_STATE_FILE):
            os.remove(_STATE_FILE)
    except Exception:
        pass


# Self-correction: per-asset accuracy tracker
_asset_accuracy: dict[str, dict] = {}

def _update_asset_accuracy(asset: str, was_correct: bool, pnl_pct: float):
    if asset not in _asset_accuracy:
        _asset_accuracy[asset] = {'wins': 0, 'losses': 0, 'total': 0, 'streak': 0, 'pnl_sum': 0.0}
    a = _asset_accuracy[asset]
    a['total'] += 1
    a['pnl_sum'] += pnl_pct
    if was_correct:
        a['wins'] += 1
        a['streak'] = max(0, a['streak']) + 1
    else:
        a['losses'] += 1
        a['streak'] = min(0, a['streak']) - 1

def _get_asset_size_factor(asset: str) -> float:
    """Self-correction: reduce size for assets that keep losing, increase for winners."""
    a = _asset_accuracy.get(asset)
    if not a or a['total'] < 3:
        return 1.0
    win_rate = a['wins'] / a['total']
    if win_rate >= 0.6:
        return 1.2
    if win_rate >= 0.45:
        return 1.0
    if win_rate >= 0.3:
        return 0.6
    return 0.35

# ─── Feature Registry ──────────────────────────────────────────────────────
# Single source of truth for toggleable features. Frontend fetches this list
# via GET /api/features, persists user choices in localStorage, and sends them
# back with every /predict call. Server applies exactly what was sent, echoes
# back which features actually ran. No drift possible.
FEATURES_REGISTRY = {
    "trade_history": {
        "default": True,
        "label": "Trade history in AI prompt",
        "description": "Inject recent W/L track record per asset into the Decision agent prompt so it can see its own performance. Risk: confirmation bias on streaks — toggle off to A/B test.",
    },
    "volume_confirm": {
        "default": True,
        "label": "Volume confirmation gate",
        "description": "Penalise confidence when OBV slope or volume z-score disagrees with the trade direction. Risk: hoax-driven volume can look like real conviction — toggle off if news-driven moves are being filtered out.",
    },
}

def feature_enabled(req_features, name: str) -> bool:
    """Returns True if the feature is enabled for this request.
    Falls back to the registry default if the request didn't send a flag
    (forward-compatible with old clients)."""
    if req_features is None:
        return FEATURES_REGISTRY.get(name, {}).get("default", True)
    if name in req_features:
        return bool(req_features[name])
    return FEATURES_REGISTRY.get(name, {}).get("default", True)


# ─── Learning Memory ────────────────────────────────────────────────────────
from typing import Dict
_trade_lessons: Dict[str, list] = {}

def record_lesson(asset: str, direction: str, entry: float, exit_price: float,
                   pnl: float, reason: str):
    if asset not in _trade_lessons:
        _trade_lessons[asset] = []
    was_correct = pnl > 0
    pnl_pct = (exit_price - entry) / entry * 100 if direction == 'BUY' else (entry - exit_price) / entry * 100
    if was_correct:
        lesson = f"{direction} was correct ({pnl_pct:+.2f}%). Closed via {reason}."
    else:
        lesson = f"{direction} was WRONG ({pnl_pct:+.2f}%). Lost ${abs(pnl):.2f}."
    _trade_lessons[asset].append({
        'ts': int(time.time()),
        'direction': direction,
        'entry': entry,
        'exit': exit_price,
        'pnl': round(pnl, 2),
        'pnl_pct': round(pnl_pct, 2),
        'reason': reason,
        'was_correct': was_correct,
        'lesson': lesson,
    })
    _trade_lessons[asset] = _trade_lessons[asset][-20:]
    _update_asset_accuracy(asset, was_correct, pnl_pct)

    # V5: RL-Lite — update trust scores from trade outcome
    try:
        rl = get_rl_lite()
        trade_signals = {
            'funding_oi': direction == 'BUY',
            'order_flow': direction == 'BUY',
            'volume_profile': direction == 'BUY',
            'tick_structure': direction == 'BUY',
            'model_disagreement': False,
        }
        rl.record_outcome(trade_signals, was_correct, pnl_pct)
    except Exception:
        pass

# ── V6 UPGRADE: Chop Detector ───────────────────────────────────────────────
def _detect_chop(ind: dict) -> tuple:
    """Returns (is_chop, severity 0.0-1.0). High chop = shrink position size."""
    adx = ind.get('adx', 25)
    hurst = ind.get('hurst_exp', 0.5)
    entropy = ind.get('entropy_ratio', 0.5)
    bb_width = ind.get('bb_width', 0.03)
    score = 0.0
    if adx < 20: score += 0.25
    if adx < 15: score += 0.20
    if 0.45 <= hurst <= 0.55: score += 0.20
    if entropy > 0.85: score += 0.15
    if bb_width > 0 and bb_width < 0.02: score += 0.20
    return score >= 0.5, min(1.0, score)


# ── V6 UPGRADE: Correlation Veto ────────────────────────────────────────────
_CORR_MAP = {
    'BTC': ['ETH', 'SOL'], 'ETH': ['BTC', 'SOL'], 'SOL': ['BTC', 'ETH'],
    'AAPL': ['MSFT', 'GOOGL', 'SPY', 'NVDA'], 'MSFT': ['AAPL', 'GOOGL', 'SPY'],
    'GOOGL': ['AAPL', 'MSFT', 'SPY'], 'NVDA': ['SPY', 'MSFT', 'AAPL'],
    'SPY': ['AAPL', 'MSFT', 'NVDA', 'GOOGL'],
    'RTX': ['LMT'], 'LMT': ['RTX'],
    'XOM': ['CL=F'], 'CL=F': ['XOM'],
}

def _correlation_veto(asset: str, direction: str, engine) -> tuple:
    """Returns (vetoed, reason). Vetoed = cut size to 25%, not skip."""
    related = _CORR_MAP.get(asset, [])
    if not related:
        return False, ''
    opposing = aligned = 0
    for pos in _ai_trades(engine):
        if pos.asset not in related:
            continue
        if pos.direction == direction:
            aligned += 1
        else:
            opposing += 1
    if opposing >= 3 and aligned == 0:
        return True, f"{opposing} correlated positions oppose {direction}"
    return False, ''


# ── V6 UPGRADE: Time-Decaying Stop ──────────────────────────────────────────
# When the judge returns no direction in bot mode, the old code derived one
# from a 5-signal indicator vote. backtest.py measured that rule losing on 5 of
# 5 assets versus buy-and-hold (see the block in _autotrader_loop for numbers).
# V3 now abstains. Flip to True to restore the old behavior.
DERIVE_DIRECTION_WHEN_JUDGE_ABSTAINS = False

# Mark-to-market drawdown breaker (V3). See the block in _autotrader_loop.
MTM_DD_LIMIT_PCT = 8.0     # flatten if equity incl. open positions drops this far below peak
MTM_PAUSE_HOURS = 12.0     # then stand aside this long

BREAKEVEN_TRIGGER_PCT = 0.3

def _time_decay_stop(hard_stop_pct: float, age_seconds: int, max_hold_seconds: int) -> float:
    """Tighten hard stop linearly as a red position ages. At max age: 0.5%."""
    if max_hold_seconds <= 0:
        return hard_stop_pct
    ratio = min(1.0, age_seconds / max_hold_seconds)
    return hard_stop_pct - (hard_stop_pct - 0.5) * ratio


# ── V6 UPGRADE: Market Mode Detection ──────────────────────────────────────
def _detect_market_mode(ind: dict) -> str:
    hurst = ind.get('hurst_exp', 0.5)
    adx = ind.get('adx', 20)
    if hurst > 0.55 and adx > 25:
        return 'trend'
    if hurst < 0.45 and adx < 20:
        return 'mean_revert'
    return 'chop'


# ── V6 UPGRADE: Per-Asset Humility Memory ──────────────────────────────────
def _get_humility_context(asset: str) -> str:
    acc = _asset_accuracy.get(asset)
    if not acc or acc['total'] < 3:
        return ''
    wr = acc['wins'] / acc['total'] * 100
    streak = acc['streak']
    s_txt = f"{abs(streak)}-trade {'WIN' if streak > 0 else 'LOSS'} streak" if streak else 'no streak'
    avg = acc['pnl_sum'] / acc['total']
    hot = ' You are HOT on this asset — trust your read.' if wr >= 65 else ''
    cold = ' You have been COLD — second-guess your instinct, weigh the math heavier.' if wr <= 40 else ''
    return (f"YOUR TRACK RECORD ON {asset}: {acc['wins']}W/{acc['losses']}L "
            f"({wr:.0f}% win rate, avg {avg:+.2f}%/trade, {s_txt}).{hot}{cold}")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app_lock.load()
app.add_middleware(app_lock.Lock)      # the outermost layer: added last, asked first

# Mount frontend
frontend_path = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend'))
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")
    print(f"✓ Frontend mounted from: {frontend_path}")


# ─── Startup ────────────────────────────────────────────────────────────────

def say_missing_keys() -> str:
    """One line for every key that is not set, for the log of Railway. Names only, never a value."""
    return '\n'.join(f"✗ MISSING in Railway -> Variables: {k} ({KEYS[k]})" for k in missing_keys())


@app.on_event("startup")
async def startup():
    await init_db()
    if missing_keys():
        print(say_missing_keys())
    # Frozen V2 box (original V3 code, own process + own book). Never let it block the live app.
    try:
        _b = trade_ledger.boot()
        print(f"💾 storage: volume={'YES' if trade_ledger.VOLUME else 'NO (data is wiped on every deploy!)'} dir={trade_ledger.STORAGE_DIR} boots={_b.get('boots')}")
        from telegram_bot import send_document as _sd, send_message as _sm
        asyncio.create_task(trade_ledger.daily_backup_loop(_sd, _sm, _backup_spend_text))
        asyncio.create_task(_snapshot_loop())
    except Exception as _se:
        print(f"⚠ trade ledger startup: {_se}")
    try:
        # lowest layer first: counts EVERY AI request (retries, failures, fallbacks), caps all
        # boxes together, and brakes a provider that says "no money" (402/401)
        ai_guard.install(trade_ledger.USAGE_DIR, "live")
        from telegram_bot import send_message as _tg_send

        def _brake_alert(provider, status, txt):
            try:
                asyncio.get_running_loop().create_task(_tg_send(
                    f"🛑 AI BRAKE: {provider} answered HTTP {status} (no money / bad key). "
                    f"No more {provider} requests for {ai_guard.BRAKE_MINUTES:.0f} min from any box. "
                    f"Top up or replace the key, then /keys/health lifts it."))
            except Exception:
                pass
        ai_guard.on_brake = _brake_alert
    except Exception as _ag:
        print(f"⚠ ai_guard failed to install: {_ag}")
    try:
        llm_gate.install(_STATE_DIR)
    except Exception as _ge:
        print(f"⚠ llm_gate failed to install: {_ge}")
    try:
        await frozen_box.start()
    except Exception as _fe:
        print(f"⚠ frozen V2 box failed to start: {_fe}")
    print(f"✓ ULTRAMAX Backend started")
    print(f"  Database: {DB_PATH}")
    print(f"  Worker: {WORKER_URL}")
    asyncio.create_task(warm_ml_models())
    # V5: Start tick stream for crypto assets
    asyncio.create_task(start_tick_stream(['BTC', 'ETH', 'SOL']))
    # V5: Schedule periodic model retraining check
    asyncio.create_task(_periodic_retrain_check())
    asyncio.create_task(_safe_refresh_calendar())
    asyncio.create_task(_continuous_scanner())
    asyncio.create_task(_trading_position_monitor())
    asyncio.create_task(_v2_position_monitor())
    asyncio.create_task(_ghost_monitor())
    asyncio.create_task(carry_bot.loop())
    asyncio.create_task(coin_bot.loop())
    asyncio.create_task(dip_bot.loop())
    asyncio.create_task(night_bot.loop())
    asyncio.create_task(picker.loop(_PickHands))
    asyncio.create_task(exam.loop(fetch_current_price))
    asyncio.create_task(claude_bot.loop(_claude_price))
    asyncio.create_task(auto.loop(_Hands))
    asyncio.create_task(friend.loop(get_trading_engine))
    asyncio.create_task(votes.loop(fetch_current_price))
    asyncio.create_task(_resolve_outcomes_loop())
    asyncio.create_task(_event_sentry_loop())
    asyncio.create_task(_stay_awake())
    # Crash-proof memory: restore the previous run and auto-resume if it was live
    resume_v3, resume_v2 = load_bot_state()
    if resume_v3:
        print("💾 Auto-resuming the autotrader from restored memory...")
        asyncio.create_task(_autotrader_loop())
    if resume_v2:
        print("💾 Auto-resuming the V2 dashboard bot from restored memory...")
        asyncio.create_task(_autotrader_v2_loop())
    asyncio.create_task(ws_manager.price_feed(fetch_current_price, ALL_ASSETS[:6]))


# ─── Models ─────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    asset: str
    horizon: int
    api_key: str
    ds_key: Optional[str] = None
    worker_url: Optional[str] = None
    use_r1: Optional[bool] = True
    bot_mode: Optional[bool] = False
    use_local: Optional[bool] = False
    local_url: Optional[str] = "http://localhost:11434"
    local_model: Optional[str] = "qwen2.5:7b"
    features: Optional[dict] = None
    pipeline_version: Optional[int] = 2  # 2 = classic, 3 = ungagged-judge pipeline
    shadow: Optional[bool] = False       # compare-mode shadow run: no telegram, no session memory
    breaking_context: Optional[str] = None  # sentry's reason for an early wake — agents "listen" to it
    ensemble_shadow: Optional[bool] = False  # shadow run that still does the full 3-framing judge (FULL-vs-EFFICIENT compare)

class OutcomeRequest(BaseModel):
    pred_id: str
    asset: str
    entry_price: float
    target_price: Optional[float] = None
    predicted_price: Optional[float] = None
    original_decision: Optional[str] = None
    decision: Optional[str] = None
    horizon: int
    api_key: Optional[str] = None
    worker_url: Optional[str] = None

class SavePredRequest(BaseModel):
    prediction: dict


# ─── Helpers ────────────────────────────────────────────────────────────────

def _score_prediction(decision: str, original_decision: str, entry_price: float,
                      outcome_price: float, predicted_price: float = None) -> str:
    """Score a prediction's accuracy based on direction + target proximity.
    For NO_TRADE with original_decision: evaluates the AI's original prediction.
    For NO_TRADE with predicted_price: checks if direction was right.
    """
    if not entry_price:
        return 'skipped'
    moved = outcome_price - entry_price
    moved_pct = moved / entry_price * 100

    if decision == 'BUY':
        return 'correct' if moved > 0 else 'wrong'
    if decision == 'SELL':
        return 'correct' if moved < 0 else 'wrong'

    # NO_TRADE — evaluate based on AI's original intent + target accuracy
    direction = original_decision
    target = predicted_price

    if not direction and not target:
        return 'skipped'

    if direction and direction != 'NO_TRADE':
        if direction == 'BUY':
            return 'correct' if moved_pct > 0.3 else 'wrong'
        elif direction == 'SELL':
            return 'correct' if moved_pct < -0.3 else 'wrong'

    if target:
        predicted_move_pct = (target - entry_price) / entry_price * 100
        if abs(predicted_move_pct) < 0.01:
            return 'skipped'
        direction_correct = (predicted_move_pct > 0 and moved_pct > 0) or \
                            (predicted_move_pct < 0 and moved_pct < 0)
        return 'correct' if direction_correct else 'wrong'

    return 'skipped'


def _postmortem_analysis(req, feedback: str, moved_pct: float, outcome_price: float) -> str:
    """A10: Simple post-mortem — compare decision vs actual move and note what went wrong/right."""
    decision = req.decision or 'NO_TRADE'
    orig = req.original_decision or decision
    parts = []

    if feedback == 'correct':
        parts.append(f"CORRECT — {orig} was right, price moved {moved_pct:+.2f}%.")
    elif feedback == 'wrong':
        parts.append(f"WRONG — {orig} predicted but price moved {moved_pct:+.2f}% (opposite).")
    else:
        parts.append(f"SKIPPED — no clear direction to evaluate.")

    # Compare predicted target vs actual
    pred_price = req.predicted_price or req.target_price
    if pred_price and req.entry_price:
        expected_pct = (pred_price - req.entry_price) / req.entry_price * 100
        parts.append(f"Expected {expected_pct:+.2f}%, got {moved_pct:+.2f}%.")
        if abs(expected_pct) > 0.01:
            accuracy_ratio = moved_pct / expected_pct if expected_pct != 0 else 0
            if accuracy_ratio > 0.8:
                parts.append("Target accuracy: GOOD (>80% of predicted move).")
            elif accuracy_ratio > 0.3:
                parts.append("Target accuracy: PARTIAL (direction right, magnitude off).")
            else:
                parts.append("Target accuracy: POOR.")

    # Gate override analysis
    if decision == 'NO_TRADE' and orig and orig != 'NO_TRADE':
        if feedback == 'correct':
            parts.append(f"Gate overrode {orig} to NO_TRADE — original call was correct, gate was too cautious.")
        elif feedback == 'wrong':
            parts.append(f"Gate overrode {orig} to NO_TRADE — gate correctly prevented a bad trade.")

    return ' '.join(parts) if parts else ''


async def _safe_refresh_calendar():
    """Refresh the economic calendar (FOMC/CPI/NFP) AND the per-asset earnings
    calendar. Was startup-only before -- now loops every 12h so newly-scheduled
    events (a freshly-announced earnings date, a new Fed meeting) keep showing
    up instead of freezing at whatever existed when the bot last restarted."""
    await asyncio.sleep(3)
    while True:
        try:
            from macro_engine import refresh_calendar
            n_macro = await refresh_calendar()
        except Exception:
            n_macro = 0
        try:
            from earnings_calendar import refresh_earnings_calendar
            n_earn = await refresh_earnings_calendar()
        except Exception:
            n_earn = 0
        if n_macro or n_earn:
            print(f"📅 Calendar refreshed: {n_macro} macro events, {n_earn} earnings dates")
        await asyncio.sleep(12 * 3600 if n_macro else 3600)      # the free file refuses too many reads: try again in an hour


async def _safe_assign_cluster(asset: str, ind: dict) -> dict:
    """Safely assign cluster — returns {available: False} on error."""
    try:
        return await assign_cluster(asset, ind)
    except Exception:
        return {'available': False}


def build_state_vector(ind: dict) -> list:
    """Build 13-dimension feature vector for similarity search."""
    return [
        ind.get('rsi14', 50) / 100,
        max(-1, min(1, ind.get('macd_hist', 0) / (abs(ind.get('cur', 1)) * 0.001 + 0.0001))),
        max(-1, min(1, ind.get('dist_vwap', 0) / 5)),
        max(-1, min(1, ind.get('trend_slope', 0) / 0.3)),
        ind.get('trend_stability', 0),
        ind.get('vol_percentile', 50) / 100,
        max(-1, min(1, ind.get('momentum_score', 0) / 5)),
        ind.get('hurst_exp', 0.5),
        ind.get('entropy_ratio', 0.5),
        max(-1, min(1, ind.get('autocorr', 0))),
        ind.get('hmm_probs', {}).get('TRENDING', 0.33),
        ind.get('hmm_probs', {}).get('RANGING', 0.33),
        ind.get('hmm_probs', {}).get('VOLATILE', 0.33),
    ]


_ml_cache = {}  # asset -> trained ensemble model artifact
_training, _trainer = asyncio.Lock(), None


async def _train_apart(assets: list):
    """Trains the old per-asset models (Predict page, V2) in a process of its own with the lowest priority, one after the other: about a minute of
    work each that does not slow the bots, and its 250 MB are free again afterwards (Railway bills memory by the second). Saved to data/ml_*.pkl.gz."""
    global _trainer
    async with _training:
        _trainer = await asyncio.create_subprocess_exec(sys.executable, 'ml_trainer.py', ','.join(assets), cwd=os.path.dirname(os.path.abspath(__file__)))
        code = await _trainer.wait()
    print(f"🎓 ML training of {len(assets)} model(s) ended with code {code}")


async def _async_retrain(asset_name: str):
    """Retrain this asset's ML model in the background after new feedback —
    on real 2y history PLUS our accumulated trades (honest, per-asset)."""
    await asyncio.sleep(1)
    try:
        await _train_apart([asset_name])
    except Exception as e:
        print(f"⚠ retrain {asset_name} failed: {str(e)[:80]}")


async def warm_ml_models():
    """Refreshes missing and old per-asset models in the background. They are read from disk when somebody asks for a prediction, not kept in memory from the start."""
    await asyncio.sleep(2)  # Let DB init complete
    asyncio.create_task(_state_saver())
    asyncio.create_task(_ensure_ml_models_fresh())


async def _ensure_ml_models_fresh(max_age_days: float = 7.0):
    """Train per-asset models that are missing or older than max_age_days."""
    from ml_engine import _asset_model_path
    stale = [a for a in ALL_ASSETS if not _asset_model_path(a).exists() or time.time() - _asset_model_path(a).stat().st_mtime > max_age_days * 86400]
    if stale:
        print(f"🎓 Training {len(stale)} ML models on real historical data: {stale}")
        try:
            await _train_apart(stale)
        except Exception as e:
            print(f"⚠ ML training failed: {str(e)[:80]}")


def compute_pqs(quant_result: dict, news_result: dict, ml_result: dict,
                 ind: dict, decision: dict, mtf_data: dict = None,
                 funding_oi: dict = None, order_flow: dict = None,
                 vp_signal: dict = None, tick_data: dict = None) -> dict:
    """Prediction Quality Score 0-10 — measures signal confluence.
    Redesigned: uses indicators available for ALL assets (stocks, crypto, futures)
    so PQS is never stuck at 0-2 just because V5 crypto modules return unavailable."""
    score = 0
    reasons = []
    d_dir = decision.get('decision', '')

    # 1. Agent agreement (0-2) — quant, news, ML all agree on direction
    q_dir = quant_result.get('direction', '').upper()
    n_sent = news_result.get('sentiment', '').upper()
    ml_dir = None
    if ml_result and ml_result.get('available'):
        ms = ml_result.get('score', 50)
        ml_dir = 'BUY' if ms > 55 else 'SELL' if ms < 45 else None
    agree = sum([
        q_dir == d_dir,
        (n_sent == 'BULLISH' and d_dir == 'BUY') or (n_sent == 'BEARISH' and d_dir == 'SELL'),
        ml_dir == d_dir if ml_dir else False,
    ])
    if agree >= 3:
        score += 2; reasons.append('All agents agree')
    elif agree >= 2:
        score += 1; reasons.append('2/3 agents agree')

    # 2. Trend alignment — MACD, EMA20, EMA50 all agree with direction (0-1)
    macd_agrees = (d_dir == 'BUY' and ind.get('macd_hist', 0) > 0) or \
                  (d_dir == 'SELL' and ind.get('macd_hist', 0) < 0)
    ema20_agrees = (d_dir == 'BUY' and ind.get('dist_e20', 0) > 0) or \
                   (d_dir == 'SELL' and ind.get('dist_e20', 0) < 0)
    ema50_agrees = (d_dir == 'BUY' and ind.get('dist_e50', 0) > 0) or \
                   (d_dir == 'SELL' and ind.get('dist_e50', 0) < 0)
    trend_count = sum([macd_agrees, ema20_agrees, ema50_agrees])
    if trend_count >= 2:
        score += 1; reasons.append(f'Trend aligned ({trend_count}/3)')

    # 3. RSI confirms (not overbought for BUY, not oversold for SELL) (0-1)
    rsi = ind.get('rsi14', 50)
    rsi_ok = (d_dir == 'BUY' and 30 < rsi < 68) or (d_dir == 'SELL' and 32 < rsi < 70)
    if rsi_ok:
        score += 1; reasons.append(f'RSI confirms ({rsi:.0f})')

    # 4. Momentum score agrees with direction (0-1)
    mom = ind.get('momentum_score', 0)
    if (d_dir == 'BUY' and mom > 0) or (d_dir == 'SELL' and mom < 0):
        score += 1; reasons.append(f'Momentum aligned ({mom:+.1f})')

    # 5. Supertrend + Ichimoku agree (0-1)
    st_agrees = (d_dir == 'BUY' and ind.get('supertrend_bull', False)) or \
                (d_dir == 'SELL' and not ind.get('supertrend_bull', True))
    ich_agrees = (d_dir == 'BUY' and ind.get('ich_bull', False)) or \
                 (d_dir == 'SELL' and ind.get('ich_bear', False))
    if st_agrees or ich_agrees:
        score += 1; reasons.append('Supertrend/Ichimoku agrees')

    # 6. Volume above average (0-1)
    if ind.get('vol_percentile', 50) > 45:
        score += 1; reasons.append('Volume active')

    # 7. Regime clarity (0-1) — HMM has a clear dominant state
    hmm = ind.get('hmm_probs', {})
    max_prob = max(hmm.values()) if hmm else 0
    if max_prob > 0.45:
        score += 1; reasons.append(f'Clear regime ({max_prob:.0%})')

    # 8. Daily timeframe alignment (0-1)
    if mtf_data:
        if (mtf_data.get('daily_bull') and d_dir == 'BUY') or \
           (mtf_data.get('daily_bear') and d_dir == 'SELL'):
            score += 1; reasons.append('Daily aligned')

    # 9. V5 bonus: if crypto modules available and confirm, add a point (0-1)
    v5_confirms = 0
    if funding_oi and funding_oi.get('available'):
        foi_bias = funding_oi.get('bias', 0)
        if (d_dir == 'BUY' and foi_bias >= 2) or (d_dir == 'SELL' and foi_bias <= -2):
            v5_confirms += 1
    if order_flow and order_flow.get('available'):
        of_bias = order_flow.get('bias', 0)
        if (d_dir == 'BUY' and of_bias >= 2) or (d_dir == 'SELL' and of_bias <= -2):
            v5_confirms += 1
    if tick_data and tick_data.get('available'):
        tick_bias = tick_data.get('bias', 0)
        if (d_dir == 'BUY' and tick_bias >= 2) or (d_dir == 'SELL' and tick_bias <= -2):
            v5_confirms += 1
    if v5_confirms >= 1:
        score += 1; reasons.append(f'V5 confirms ({v5_confirms} sources)')

    # 10. Kalman trend agrees (0-1)
    kalman = ind.get('kalman_trend', 0)
    if (d_dir == 'BUY' and kalman > 0) or (d_dir == 'SELL' and kalman < 0):
        score += 1; reasons.append('Kalman trend agrees')

    return {'score': min(10, score), 'reasons': reasons, 'max': 10}


# ─── Adaptive Gate Thresholds (A5) ────────────────────────────────────────
_gate_stats = {'trades': 0, 'wins': 0}


def get_adaptive_floor():
    """Confidence floor adapts — with capped gates, floor can be lower since
    confidence values are more meaningful (not death-by-a-thousand-cuts)."""
    if _gate_stats['trades'] < 20:
        return 48
    win_rate = _gate_stats['wins'] / _gate_stats['trades']
    if win_rate > 0.60:
        return 45
    if win_rate > 0.50:
        return 48
    return 52


# Cheap always-awake sentry: watches price velocity (and, less often, news) for
# a REAL break between analysis cycles. It IGNORES normal wiggle — the thesis is
# about the next half hour, not the next second — and only wakes the bot when a
# move is far outside the asset's own recent noise. Hard cap: 2 early wakes per
# interval. Zero LLM cost; the expensive 3-agent analysis still runs on the slow
# clock, it just gets triggered early when something genuinely happens.
_sentry_price_hist: dict = {}      # asset -> list[(ts, price)]
_sentry_last_news = 0              # throttles the news FETCH (not the wake)
_sentry_last_8k = 0               # throttles the 8-K FETCH
_sentry_wake_times: list = []     # wall-clock ts of recent wakes (rolling-window budget)
_sentry_seen_headlines: dict = {} # asset -> set(headline hashes already woken on)
# Real names/aliases a headline must contain to count as actually ABOUT this
# asset. Fixes: a Zcash headline tightening BTC's stop, an Avengers-movie
# headline tightening SPY's stop -- generic feeds return off-topic headlines,
# and with no AI review step in the cheap path, relevance must be checked by hand.
_ASSET_ALIASES = {
    'BTC': ['bitcoin', 'btc'], 'ETH': ['ethereum', 'eth', 'ether'],
    'SOL': ['solana', 'sol'], 'BNB': ['bnb', 'binance coin'],
    'XRP': ['xrp', 'ripple'], 'DOGE': ['dogecoin', 'doge'],
    'AAPL': ['apple', 'aapl', 'iphone'], 'TSLA': ['tesla', 'tsla', 'elon musk'],
    'NVDA': ['nvidia', 'nvda'], 'MSFT': ['microsoft', 'msft'],
    'GOOGL': ['google', 'alphabet', 'googl'], 'SPY': ['s&p 500', 's&p500', 'spy etf'],
    'GC=F': ['gold'], 'CL=F': ['crude oil', 'wti', 'oil price'], 'SI=F': ['silver'],
    'XOM': ['exxon', 'exxonmobil'], 'LMT': ['lockheed'], 'RTX': ['raytheon'],
}

def _headline_mentions_asset(headline: str, asset: str) -> bool:
    h = headline.lower()
    for alias in _ASSET_ALIASES.get(asset, [asset.lower()]):
        if alias in h:
            return True
    return False


_news_stop_last_check = 0          # throttles the news-trailing-stop protective check
_news_stop_seen_headlines: dict = {}  # asset -> set(headline hashes already used to tighten a stop)
_news_stop_last_check_warned = [False]  # one-shot flag: warn once if FinBERT is unavailable
_sentry_price_cooldown: dict = {} # asset -> ts until which price-wakes are muted

# Rolling-window budget so a wake can NEVER reset its own cap (the bug that made
# V3 re-run every ~5 min for 5 hours). At most this many early wakes per window,
# and never two closer together than the min-gap.
SENTRY_MAX_WAKES = 2
SENTRY_WINDOW_S = 1800   # 30 min rolling window
SENTRY_MIN_GAP_S = 600   # >=10 min between any two early wakes


def _sentry_can_wake(now: int) -> bool:
    """True only if the rolling-window budget AND min-gap both allow a wake."""
    global _sentry_wake_times
    _sentry_wake_times = [t for t in _sentry_wake_times if now - t <= SENTRY_WINDOW_S]
    if len(_sentry_wake_times) >= SENTRY_MAX_WAKES:
        return False
    if _sentry_wake_times and (now - _sentry_wake_times[-1]) < SENTRY_MIN_GAP_S:
        return False
    return True


def _sentry_fire(now: int, asset: str, reason: str, kind: str):
    """Single guarded entry point for ALL wakes — records the wall-clock time so
    the budget is real, and sets the signal the loop consumes."""
    _sentry_wake_times.append(now)
    _autotrader['_wake_signal'] = True
    _autotrader['_wake_count'] = _autotrader.get('_wake_count', 0) + 1
    _autotrader['_wake_reason'] = reason
    _autotrader['_wake_asset'] = asset     # which coin tripped it: only that one gets re-analysed
    forensic_log.log_event_simple(kind, asset, reason)


async def _event_sentry_loop():
    """Runs every 10s. Wakes the slow AI loop early ONLY on a genuine, never-seen
    break — real price move, brand-new headline, or fresh SEC filing — capped hard
    at 2 wakes / 30 min with a 10-min floor between them. Zero LLM cost."""
    global _sentry_last_news, _sentry_last_8k, _news_stop_last_check
    await asyncio.sleep(60)
    engine = get_trading_engine()
    while True:
        try:
            now = int(time.time())
            if (_autotrader.get('enabled') and _autotrader.get('sentry_enabled')
                    and int(_autotrader.get('pipeline_version', 3)) >= 3
                    and _autotrader.get('status') == 'sleeping'
                    and _sentry_can_wake(now)):
                open_assets = list({p.asset for p in _ai_trades(engine)})

                # ── 1. PRICE VELOCITY — real straight-line break, once per move ──
                for asset in open_assets:
                    if now < _sentry_price_cooldown.get(asset, 0):
                        continue  # already woke on this move; muted until it resets
                    try:
                        r = await fetch_current_price(asset)
                        price = r.get('price', 0)
                    except Exception:
                        continue
                    if not price:
                        continue
                    hist = _sentry_price_hist.setdefault(asset, [])
                    hist.append((now, price))
                    _sentry_price_hist[asset] = [(t, p) for (t, p) in hist if now - t <= 240]
                    hist = _sentry_price_hist[asset]
                    if len(hist) < 8:
                        continue
                    prices = [p for _, p in hist]
                    ref = prices[0]
                    move = (price - ref) / ref * 100 if ref else 0
                    path = sum(abs(prices[i] - prices[i-1]) / prices[i-1] * 100
                               for i in range(1, len(prices)) if prices[i-1]) or 0.001
                    efficiency = abs(move) / path
                    floor = 0.8 if get_asset_type(asset) == 'crypto' else 0.5
                    if abs(move) > floor and efficiency > 0.6 and _sentry_can_wake(now):
                        _sentry_fire(now, asset,
                            f"{asset} moved {move:+.2f}% straight-line (directionality {efficiency:.0%}) — checking if a real catalyst broke",
                            'sentry_trigger')
                        # Mute this asset for 20 min AND wipe its window so it must
                        # rebuild fresh ticks — a single move can't fire twice.
                        _sentry_price_cooldown[asset] = now + 1200
                        _sentry_price_hist[asset] = []
                        break

                # ── 2. NEWS BURST — only BRAND-NEW headlines, each usable once ──
                # Fetch every position's news IN PARALLEL. Sequential fetches
                # blocked the 10s price-velocity watcher for 30-60s while news
                # ran; parallel completes in the slowest single-asset time.
                if now - _sentry_last_news > 300 and open_assets and _sentry_can_wake(now):
                    _sentry_last_news = now
                    async def _fetch_one(asset):
                        atype = 'crypto' if asset in BINANCE_SYMBOLS else ('macro' if asset in ['GC=F','CL=F','SI=F'] else 'stock')
                        try:
                            arts = await fetch_asset_news(asset, ASSET_NAMES.get(asset, asset), atype)
                            return (asset, arts)
                        except Exception:
                            return (asset, [])
                    burst_results = await asyncio.gather(*[_fetch_one(a) for a in open_assets],
                                                          return_exceptions=False)
                    for asset, arts in burst_results:
                        seen = _sentry_seen_headlines.setdefault(asset, set())
                        first_time = len(seen) == 0
                        new_hi = []
                        for a in arts:
                            h = a.get('headline', '')
                            hid = hash(h)
                            fresh = (now - a.get('ts', now)) < 1200
                            strong = abs(a.get('sentiment', 0)) >= 0.5
                            if fresh and strong and hid not in seen:
                                new_hi.append(a)
                            seen.add(hid)  # every headline seen is remembered forever
                        if first_time:
                            continue
                        if len(new_hi) >= 2 and _sentry_can_wake(now):
                            top = new_hi[0].get('headline', 'breaking news')[:90]
                            _sentry_fire(now, asset,
                                f"{asset}: {len(new_hi)} brand-new high-impact headlines — top: {top}",
                                'sentry_news')
                            break

                # ── 3. SEC 8-K — brand-new material filing (stocks) ──
                if now - _sentry_last_8k > 600 and open_assets and _sentry_can_wake(now):
                    _sentry_last_8k = now
                    for asset in open_assets:
                        if get_asset_type(asset) != 'stock':
                            continue
                        try:
                            hit = await _check_fresh_8k(asset)
                            if hit and _sentry_can_wake(now):
                                _sentry_fire(now, asset,
                                    f"{asset} just filed a new SEC 8-K (material corporate event): {hit}",
                                    'sentry_8k')
                                break
                        except Exception:
                            continue

                # ── 4. NEWS TRAILING-STOP (hardened) — free, no LLM cost, but with
                # guards added after a real misfire: an Avengers-movie headline
                # tightened SPY's stop and a Zcash headline tightened BTC's,
                # because (a) the keyword-fallback scorer calls ANY headline
                # with generic words like "record"/"boost"/"up" bullish
                # regardless of subject, and (b) nothing checked the headline
                # was actually ABOUT the asset. Fixed:
                #   1. Headline must literally mention the asset/company (see
                #      _headline_mentions_asset) -- off-topic headlines can't
                #      qualify no matter how they score. This alone would have
                #      caught both real misfires.
                #   2. Requires 2 independent qualifying adverse headlines, not
                #      1 -- same bar the sentry's news-wake already uses.
                #   3. Widened tighten distance (0.5-0.8% vs the old 0.3%) so a
                #      real adverse read doesn't hair-trigger on normal noise.
                # Does NOT hard-require FinBERT: Railway's deploy deliberately
                # excludes torch/transformers to save 2GB RAM, so FinBERT never
                # loads in production -- gating on it would silently disable
                # this feature forever. Still never force-closes outright.
                if now - _news_stop_last_check > 180 and open_assets:
                    _news_stop_last_check = now
                    # NOTE: Railway's deploy deliberately excludes torch/transformers
                    # (requirements-deploy.txt, saves 2GB RAM) -- FinBERT NEVER loads
                    # in production, so gating this feature on it would silently kill
                    # it forever. The relevance filter below is the real fix: both
                    # real misfires (Avengers headline on SPY, Zcash headline on BTC)
                    # were OFF-TOPIC headlines, not just mis-scored ones -- neither
                    # would have passed _headline_mentions_asset. We log which scorer
                    # is active once, for visibility, but don't block on it.
                    if not _news_stop_last_check_warned[0]:
                        _news_stop_last_check_warned[0] = True
                        scorer = "FinBERT" if finbert_active() else "keyword fallback (FinBERT not installed on this deploy)"
                        forensic_log.log_event_simple('news_trailing_stop_active', '*',
                            f"News trailing-stop running with {scorer} sentiment scoring "
                            f"+ mandatory relevance filter + 2-headline requirement")
                    # Fetch all positions' news in parallel -- was sequential (30-60s)
                    # blocking the 10s price watcher; now completes in the slowest
                    # single-asset time.
                    open_positions_here = _ai_trades(engine)
                    async def _fetch_pos_news(pos):
                        atype = ('crypto' if pos.asset in BINANCE_SYMBOLS else
                                  'macro' if pos.asset in ['GC=F', 'CL=F', 'SI=F'] else 'stock')
                        try:
                            arts = await fetch_asset_news(pos.asset, ASSET_NAMES.get(pos.asset, pos.asset), atype)
                            return (pos, arts)
                        except Exception:
                            return (pos, [])
                    pos_news_pairs = await asyncio.gather(*[_fetch_pos_news(p) for p in open_positions_here],
                                                          return_exceptions=False) if open_positions_here else []
                    for pos, arts in pos_news_pairs:
                            try:
                                seen = _news_stop_seen_headlines.setdefault(pos.asset, set())
                                first_time = len(seen) == 0
                                qualifying = []
                                for a in arts:
                                    h = a.get('headline', '')
                                    hid = hash(h)
                                    if hid in seen:
                                        continue
                                    seen.add(hid)
                                    if first_time:
                                        continue  # baseline silently -- don't react to pre-existing news
                                    if not _headline_mentions_asset(h, pos.asset):
                                        continue  # off-topic -- the Zcash/Avengers case
                                    fresh = (now - a.get('ts', now)) < 900
                                    sent = a.get('sentiment', 0)
                                    strong = abs(sent) >= 0.5
                                    adverse = (pos.direction == 'BUY' and sent <= -0.5) or \
                                              (pos.direction == 'SELL' and sent >= 0.5)
                                    if fresh and strong and adverse:
                                        qualifying.append((h, sent))
                                if len(qualifying) >= 2:
                                    pr = await fetch_current_price(pos.asset)
                                    cur = pr.get('price', 0)
                                    if cur:
                                        widen = 0.008 if get_asset_type(pos.asset) == 'crypto' else 0.005
                                        h, sent = qualifying[0]
                                        if pos.direction == 'BUY':
                                            tight = cur * (1 - widen)
                                            if tight > pos.stop_loss:
                                                pos.stop_loss = tight
                                                forensic_log.log_event_simple('news_trailing_stop', pos.asset,
                                                    f"{len(qualifying)} adverse relevant headlines tightened stop to \${tight:.2f}: "
                                                    f"\"{h[:80]}\" (sentiment {sent:+.2f})")
                                        else:
                                            tight = cur * (1 + widen)
                                            if pos.stop_loss == 0 or tight < pos.stop_loss:
                                                pos.stop_loss = tight
                                                forensic_log.log_event_simple('news_trailing_stop', pos.asset,
                                                    f"{len(qualifying)} adverse relevant headlines tightened stop to \${tight:.2f}: "
                                                    f"\"{h[:80]}\" (sentiment {sent:+.2f})")
                            except Exception:
                                continue
        except Exception as e:
            print(f"[sentry] error: {e}")
        await asyncio.sleep(10)


# EDGAR's full-text search only reports a filing DATE, not a timestamp, so we
# can't honestly compute "N minutes ago" from it. Instead we track which
# accession numbers we've already seen per ticker -- a filing that's new
# TODAY and wasn't in our last check is the real signal, no fake precision.
_seen_8k_ids: dict = {}  # ticker -> set(accession numbers already seen)

async def _check_fresh_8k(ticker: str) -> Optional[str]:
    """Returns a short description if this stock has a same-day SEC 8-K
    (Current Report -- material corporate event) we haven't seen before,
    else None. Free, official, no API key required -- EDGAR full-text search."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(
                "https://efts.sec.gov/LATEST/search-index",
                params={"q": f'"{ticker}"', "forms": "8-K", "dateRange": "custom",
                        "startdt": _today_utc_str(), "enddt": _today_utc_str()},
                headers={"User-Agent": "ULTRAMAX/1.0 (research@ultramax.app)"},
            )
            if r.status_code != 200:
                return None
            hits = (r.json() or {}).get("hits", {}).get("hits", [])
            if not hits:
                return None
            seen = _seen_8k_ids.setdefault(ticker, set())
            is_first_check = len(seen) == 0
            for h in hits:
                acc_id = h.get("_id") or h.get("_source", {}).get("adsh")
                if not acc_id or acc_id in seen:
                    continue
                seen.add(acc_id)
                if is_first_check:
                    continue  # first check just baselines what already existed today
                names = h.get("_source", {}).get("display_names", [ticker])
                return f"{names[0] if names else ticker} (filed today, form 8-K)"
    except Exception:
        pass
    return None


def _today_utc_str() -> str:
    from datetime import datetime as _dt, timezone as _tz
    return _dt.now(_tz.utc).strftime("%Y-%m-%d")


async def _resolve_outcomes_loop():
    """Every 15 min, score predictions whose horizon has expired. This closes the
    learning loop: bot saves a trade at open -> we resolve it here -> ML retrains
    on real outcomes. Previously nothing ran this and outcomes never accrued."""
    await asyncio.sleep(120)
    while True:
        try:
            preds = await get_predictions(None, 500)
            now = int(time.time())
            resolved = 0
            for p in preds:
                if p.get('feedback'):
                    continue
                expires_at = (p.get('saved_at', 0) // 1000) + (p.get('horizon', 4) * 3600)
                if now < expires_at:
                    continue
                entry_price = p.get('entry_price', 0)
                if not entry_price:
                    continue
                try:
                    r = await fetch_current_price(p['asset'])
                    price = r.get('price', 0)
                    if not price:
                        continue
                    orig = p.get('original_decision')
                    decision = p.get('decision', 'NO_TRADE')
                    pred_price = p.get('predicted_price') or p.get('target_price')
                    feedback = _score_prediction(decision, orig, entry_price, price, pred_price)
                    moved = price - entry_price
                    note = f"{entry_price:.4f} -> {price:.4f} ({moved/entry_price*100:+.2f}%)"
                    await update_prediction_outcome(p['id'], price, now, feedback, None, note)
                    resolved += 1
                except Exception:
                    continue
            if resolved:
                print(f"[outcomes] resolved {resolved} expired prediction(s)")
        except Exception as e:
            print(f"[outcomes] loop error: {e}")
        await asyncio.sleep(15 * 60)


async def _continuous_scanner():
    """Background scanner — every 5 min (was 60 s), sends Telegram alerts. It only feeds Telegram
    alerts and the Predict page, so scanning 18 assets every minute was wasted CPU on Railway."""
    await asyncio.sleep(30)
    while True:
        try:
            alerts = await scan_for_alerts()
            if alerts:
                print(f"Scanner: {len(alerts)} high-confluence alert(s)")
                asyncio.create_task(send_scanner_summary(alerts))
        except Exception as e:
            print(f"Scanner error: {e}")
        await asyncio.sleep(300)


async def _autotrader_loop():
    """The autonomous trading brain. Wakes up every interval, runs predictions, opens trades."""
    my_gen = _autotrader['_run_generation']  # this loop's identity
    _autotrader['_loop_running'] = True
    from config import OPENAI_API_KEY, DEEPSEEK_API_KEY
    from telegram_bot import send_message

    await asyncio.sleep(10)
    engine = get_trading_engine()
    _partial = None   # set when a sentry wake interrupts a sleep: {'assets': {coin}, 'deadline': ts}

    while True:
        if my_gen != _autotrader['_run_generation']:
            print(f"AUTOTRADER: loop gen {my_gen} superseded by {_autotrader['_run_generation']} -- exiting")
            return
        if not _autotrader['enabled'] or not (_autotrader['assets'] or _picks_on()):
            _autotrader['_loop_running'] = False
            return

        interval = max(10, _autotrader['interval_minutes']) * 60
        # A sentry wake now re-analyses ONLY the coin that tripped it, and the regular
        # schedule is NOT restarted (before: every coin was re-run and the clock reset,
        # so the next regular scan drifted by up to a full interval).
        only_assets = _partial['assets'] if _partial else None
        _deadline_override = _partial['deadline'] if _partial else None
        is_partial = _partial is not None
        _partial = None
        # CYCLE-RATE ALARM: independent of the sentry's own budget (which has
        # already been the source of one real runaway bug this session) --
        # this catches ANY future path that makes cycles fire too fast,
        # sentry-related or not. Pure observability, changes no behavior.
        _prev_cycle_ts = _autotrader.get('last_cycle', 0)
        _gap_s = int(time.time()) - _prev_cycle_ts if _prev_cycle_ts else interval
        if _prev_cycle_ts and _gap_s < min(600, interval * 0.34):
            forensic_log.log_event_simple('cycle_rate_alarm', '*',
                f"Cycle fired {_gap_s}s after the previous one (configured interval "
                f"is {interval}s) -- well outside the sentry's own >=600s floor. "
                f"Investigate: this pattern preceded a real runaway bug before.")
            print(f"⚠⚠ CYCLE-RATE ALARM: only {_gap_s}s since last cycle (interval={interval}s)")
        _autotrader['status'] = 'running'
        if not is_partial:
            _autotrader['last_cycle'] = int(time.time())   # a partial (single-coin) check does not move the regular schedule
        _autotrader['total_cycles'] += 1
        cycle = _autotrader['total_cycles']
        # New interval → the sentry gets a fresh budget of 2 early wakes
        woke_reason = _autotrader.get('_wake_reason', '')
        woke_asset = _autotrader.get('_wake_asset', '')
        _autotrader['_wake_asset'] = ''
        _autotrader['_wake_signal'] = False
        _autotrader['_wake_count'] = 0
        _autotrader['_interval_start'] = int(time.time())
        if woke_reason:
            print(f"⚡ SENTRY WAKE: {woke_reason}")
            forensic_log.log_event_simple('sentry_wake', '*', f"Bot woken early by sentry: {woke_reason}")

        print(f"\n{'='*60}")
        print(f"AUTOTRADER CYCLE #{cycle} — {len(_autotrader['assets'])} assets")
        print(f"{'='*60}")

        cycle_id = forensic_log.log_cycle_start(
            cycle, _autotrader['assets'], _autotrader['interval_minutes'],
            engine._equity, _autotrader.get('trade_size', 0), engine.paper_mode,
        )

        # ── DAILY DRAWDOWN CIRCUIT BREAKER — checked ONCE per cycle, not per
        # asset. The old 5% check only skipped opening a NEW position on the
        # asset that happened to trip it; existing positions kept running and
        # the bot kept trying every other asset. A real circuit breaker stops
        # the whole machine and says so loudly, the same way a real trading
        # desk would halt for the day rather than quietly keep placing bets.
        # _maybe_roll_day() first: daily_pnl must reset at UTC midnight, or
        # this reads as LIFETIME drawdown and can permanently brick every
        # future restart once cumulative losses cross 5% once.
        engine._maybe_roll_day()
        _dd_pct = (engine.daily_pnl / engine._equity * 100) if engine._equity else 0
        if _dd_pct <= -5.0:
            _autotrader['enabled'] = False
            _autotrader['status'] = 'stopped'
            _autotrader['_loop_running'] = False  # every other exit path clears this; must match
            forensic_log.log_event_simple('circuit_breaker', '*',
                f"DAILY DRAWDOWN CIRCUIT BREAKER: {_dd_pct:+.2f}% (${engine.daily_pnl:+,.2f}) -- "
                f"autotrader STOPPED. Existing positions remain open under their own stops; "
                f"no new cycles will run until manually restarted.")
            asyncio.create_task(send_message(
                f"🛑 CIRCUIT BREAKER: daily P&L {_dd_pct:+.2f}% (${engine.daily_pnl:+,.2f}) -- "
                f"autotrader STOPPED for the day. Existing positions still protected by their own "
                f"stops. Restart manually when ready."
            ))
            save_bot_state()
            break

        cycle_summary = []

        # ── MARK-TO-MARKET DRAWDOWN BREAKER (V3) ────────────────────────────
        # The daily breaker above only sees REALIZED P&L. A strategy that
        # banks small wins and holds losers open can show a near-100% win rate
        # while the account is deep underwater -- the exit lab measured exactly
        # that: a no-stop scalp showed 97.7% win rate on BTC with a 59% drop in
        # mark-to-market equity. This breaker watches equity INCLUDING open
        # positions at current prices. If it falls more than MTM_DD_LIMIT_PCT
        # below its peak, it flattens everything and stands aside for
        # MTM_PAUSE_HOURS. In the same lab this cut BTC's loss from -392% to
        # -64% and NVDA's from -32% to -14%. V2 is untouched.
        _mtm_paused = False
        if int(_autotrader.get('pipeline_version', 3) or 3) >= 3:
            try:
                _now = int(time.time())
                if _now < _autotrader.get('_mtm_pause_until', 0):
                    _mtm_paused = True
                    _left_h = (_autotrader['_mtm_pause_until'] - _now) / 3600
                    cycle_summary.append(f"MTM BREAKER: standing aside {_left_h:.1f}h more")
                else:
                    _unreal = 0.0
                    for _p in [p for p in engine.positions.values() if p.status == 'open']:
                        _pr = await _price_of(_p)
                        if _pr:
                            _unreal += ((_pr - _p.entry_price) / _p.entry_price
                                        * (1 if _p.direction == 'BUY' else -1) * _p.size)
                    _mtm = engine._equity + _unreal
                    _peak = max(_autotrader.get('_mtm_peak', 0) or 0, _mtm)
                    _autotrader['_mtm_peak'] = _peak
                    _mdd = (_peak - _mtm) / _peak * 100 if _peak > 0 else 0
                    if _mdd >= MTM_DD_LIMIT_PCT:
                        _closed_n, _closed_pnl = 0, 0.0
                        for _p in [p for p in engine.positions.values() if p.status == 'open' and _tengine.market_open(p.asset)]:
                            _pr = await _price_of(_p) or _p.entry_price
                            if _p.kind == 'pick':
                                _r = await picker.close(_PickHands, _p, _pr, 'mtm_breaker')
                            else:
                                _r = await engine.close_position(_p.id, _pr, 'mtm_breaker')
                                forensic_log.log_trade_close(_p.asset, _p.direction, _p.entry_price, _pr,
                                    _r.get('pnl', 0), 'mtm_breaker',
                                    hold_seconds=_now - _p.entry_time, was_correct=_r.get('pnl', 0) > 0)
                            _closed_n += 1; _closed_pnl += _r.get('pnl', 0)
                        _autotrader['_mtm_pause_until'] = _now + int(MTM_PAUSE_HOURS * 3600)
                        # reset the peak to post-flatten equity so the next run
                        # is measured from where we actually stand
                        _autotrader['_mtm_peak'] = engine._equity
                        _mtm_paused = True
                        _msg = (f"MTM DRAWDOWN BREAKER: equity incl. open positions fell {_mdd:.1f}% "
                                f"from peak ${_peak:,.0f} (limit {MTM_DD_LIMIT_PCT}%). Flattened "
                                f"{_closed_n} positions (${_closed_pnl:+,.2f}); standing aside "
                                f"{MTM_PAUSE_HOURS}h.")
                        print(f"🛑 {_msg}")
                        forensic_log.log_event_simple('mtm_breaker', '*', _msg)
                        cycle_summary.append(_msg)
                        asyncio.create_task(send_message(f"🛑 {_msg}"))
            except Exception as _be:
                forensic_log.log_error('*', 'mtm_breaker', str(_be)[:150])

        if _picks_on() and not is_partial:
            cycle_summary.append(picker.summary(engine))
        for asset_name in (_autotrader['assets'] if not _mtm_paused else []):
            if only_assets is not None and asset_name not in only_assets:
                continue   # partial cycle: only the woken coin
            if _picks_on() and asset_name in picker.LISTED:
                continue   # stands in the line of picker.py: no AI analysis of its own
            try:
                if my_gen != _autotrader['_run_generation']:
                    break  # superseded by a newer START -- abandon this cycle
                # Market-hours token-saver: closed market = zero API calls
                tradeable, closed_why = _asset_tradeable_now(asset_name)
                if not tradeable:
                    cycle_summary.append(f"{asset_name}: {closed_why} — skipped (0 tokens)")
                    continue

                # Run the full prediction — ALWAYS, even if holding
                api_key = OPENAI_API_KEY or ''
                ds_key = DEEPSEEK_API_KEY or ''

                if not api_key and not ds_key:
                    print(f"  {asset_name}: SKIP — no API keys")
                    continue

                interval_min = _autotrader.get('interval_minutes', 30)
                bot_horizon = max(1, round(interval_min * 1.5 / 60))
                pipe_version = int(_autotrader.get('pipeline_version', 3) or 3)

                # ── AI MODE: full (thinking on, as always) | efficient | off ──
                ai_mode = _autotrader.get('ai_mode', 'efficient')
                if ai_mode == 'off':
                    cycle_summary.append(f"{asset_name}: AI OFF — no analysis (open positions stay protected by their stops)")
                    llm_gate._bucket('main', 'off', 'skipped')['calls'] += 1
                    continue
                if ai_mode in ('full', 'efficient') and not _autotrader.get('compare_mode'):
                    # decision-neutral: the answer could not change anything this cycle (all modes)
                    _skip_why = await _efficient_skip_reason(asset_name, engine, pipe_version)
                    if _skip_why:
                        cycle_summary.append(f"{asset_name}: AI skipped — {_skip_why}")
                        print(f"  {asset_name}: EFFICIENT skip — {_skip_why}")
                        llm_gate._bucket('main', ai_mode, 'skipped')['calls'] += 1
                        if pipe_version >= 3:
                            try:   # GHOST LAB: no new signal, but their price-based exits still run
                                ghost_lab.spawn(ghost_lab.on_ai_skipped(asset_name, {
                                    'hard_stop_pct': _autotrader.get('hard_stop_pct', 5.0),
                                    'time_decay_hours': _autotrader.get('time_decay_hours', 7.0),
                                }, fetch_current_price))
                            except Exception as _ge:
                                forensic_log.log_error(asset_name, 'ghost_lab', str(_ge)[:150])
                        continue

                # ── Conviction mode (force_trade=False): cheap pre-check, ZERO LLM
                # tokens. If we're flat (no open position) and the market is pure
                # chop by indicators alone (free, no API cost), skip the expensive
                # 3-agent analysis entirely this cycle — there's nothing to have
                # conviction ABOUT. Existing positions are still fully managed.
                if not _autotrader.get('force_trade', True):
                    _open_now = any(p.asset == asset_name for p in _ai_trades(engine))
                    if not _open_now:
                        try:
                            _pre_iv = '15m' if bot_horizon <= 1 else '1h' if bot_horizon <= 8 else '4h'
                            _pre_candles = await fetch_candles(asset_name, _pre_iv, 300)
                            _pre_ind = compute_indicators(_pre_candles) if _pre_candles else None
                            if _pre_ind:
                                _pre_chop, _pre_sev = _detect_chop(_pre_ind)
                                if _pre_chop and _pre_sev >= 0.65:
                                    cycle_summary.append(f"{asset_name}: pure chop, flat — skipped (0 tokens)")
                                    print(f"  {asset_name}: CHOP pre-check ({_pre_sev:.2f}) — skipping AI, 0 tokens")
                                    continue
                        except Exception:
                            pass  # pre-check failing should never block real analysis

                req = PredictRequest(
                    asset=asset_name, horizon=bot_horizon,
                    api_key=api_key, ds_key=ds_key,
                    # V3 thinks with V4 (fast). Classic V2 keeps R1 for authentic comparison.
                    use_r1=(pipe_version < 3) and not _autotrader.get('use_local', False),
                    bot_mode=True,
                    use_local=_autotrader.get('use_local', False),
                    local_url=_autotrader.get('local_url', 'http://localhost:11434'),
                    local_model=_autotrader.get('local_model', 'qwen2.5:7b'),
                    features=_autotrader.get('features'),
                    pipeline_version=pipe_version,
                    breaking_context=((woke_reason or None) if (not woke_asset or asset_name == woke_asset) else None),
                )

                start_time = time.time()
                logs = []
                def slog(msg):
                    logs.append({"ts": int((time.time() - start_time) * 1000), "msg": msg})

                if _autotrader.get('compare_mode'):
                    # COMPARE MODE: run both brains — trade the active one, shadow-score the other
                    # V3.5: compare = same brain, FULL vs EFFICIENT AI settings, same
                    # coin, same moment. (Classic V2.4 active: old brain-vs-brain compare.)
                    if pipe_version >= 3:
                        other_v = pipe_version
                        shadow_mode = 'efficient' if ai_mode != 'efficient' else 'full'
                    else:
                        other_v = 3
                        shadow_mode = 'full'
                    shadow_req = req.copy(update={
                        'pipeline_version': other_v,
                        'use_r1': (other_v < 3) and not _autotrader.get('use_local', False),
                        'shadow': True,
                        'ensemble_shadow': pipe_version >= 3,
                    })
                    shadow_logs = []
                    def shadow_slog(msg):
                        shadow_logs.append({"ts": int((time.time() - start_time) * 1000), "msg": msg})
                    result, shadow_result = await asyncio.gather(
                        _predict_as(ai_mode, 'main', req, WORKER_URL, start_time, logs, slog),
                        _predict_as(shadow_mode, 'shadow', shadow_req, WORKER_URL, start_time, shadow_logs, shadow_slog),
                        return_exceptions=True,
                    )
                    if isinstance(result, Exception):
                        raise result
                    if not isinstance(shadow_result, Exception):
                        if _is_ai_dead(shadow_result):
                            forensic_log.log_error(asset_name, 'shadow_ai_offline',
                                                   f"V{other_v} shadow: all LLM calls failed — not scored, not traded")
                        else:
                            s_dir, s_conf = _bot_direction_from_result(shadow_result)
                            s_price = shadow_result.get('ind', {}).get('cur', 0)
                            if pipe_version >= 3:
                                _scoreboard_record(f'mode_{shadow_mode}', asset_name, s_dir, s_conf, s_price)
                            else:
                                _scoreboard_record(f'v{other_v}', asset_name, s_dir, s_conf, s_price)
                            forensic_log.log_event_simple(
                                'shadow_decision', asset_name,
                                f"{('AI-' + shadow_mode.upper()) if pipe_version >= 3 else 'V' + str(other_v)} (shadow) says {s_dir} {s_conf}% — trading its own shadow book",
                                direction=s_dir, confidence=s_conf, version=other_v, price=s_price,
                            )
                            if s_price and s_dir in ('BUY', 'SELL'):
                                try:
                                    await _manage_shadow_book(asset_name, s_dir, s_price,
                                                              shadow_version=other_v, shadow_confidence=s_conf,
                                                              ai_mode=shadow_mode if pipe_version >= 3 else '')
                                except Exception as she:
                                    forensic_log.log_error(asset_name, 'shadow_book', str(she)[:150])
                    # AI TWINS: the FULL and the EFFICIENT answer for this coin, same moment,
                    # each traded by its own Ghost Lab book with identical rules (fair test).
                    if pipe_version >= 3 and ai_mode in ('full', 'efficient'):
                        try:
                            _answers = {
                                ai_mode: None if _is_ai_dead(result) else result,
                                shadow_mode: (None if (isinstance(shadow_result, Exception) or _is_ai_dead(shadow_result))
                                              else shadow_result),
                            }
                            ghost_lab.spawn(ghost_lab.on_twin_pair(asset_name, _answers, {
                                'force_trade': _autotrader.get('force_trade', True),
                                'hard_stop_pct': _autotrader.get('hard_stop_pct', 5.0),
                                'time_decay_hours': _autotrader.get('time_decay_hours', 7.0),
                                'trade_size': _autotrader.get('trade_size', 0),
                            }, _detect_chop, fetch_current_price))
                        except Exception as _te:
                            forensic_log.log_error(asset_name, 'ai_twins', str(_te)[:150])
                else:
                    result = await _predict_as(ai_mode, 'main', req, WORKER_URL, start_time, logs, slog)
                if pipe_version >= 3 and _autotrader.get('compare_mode'):
                    # main-side decision also feeds the per-mode scoreboard
                    try:
                        _m_dir, _m_conf = _bot_direction_from_result(result)
                        _scoreboard_record(f'mode_{ai_mode}', asset_name, _m_dir, _m_conf,
                                           result.get('ind', {}).get('cur', 0))
                    except Exception:
                        pass

                # ── AI-DEAD GUARD: if every LLM call failed (bad keys / no credit),
                # refuse to trade a blind coin flip. SL/TP still protect open positions.
                if _is_ai_dead(result):
                    forensic_log.log_error(asset_name, 'ai_offline',
                        "ALL LLM calls failed — check API keys / credit in Railway Variables. "
                        "Refusing to trade blind. "
                        f"Judge said: {(result.get('insight') or '')[:150]}")
                    cycle_summary.append(f"{asset_name}: ⚠ AI OFFLINE — no trade (fix API keys)")
                    print(f"  {asset_name}: ⚠ AI OFFLINE — skipping (all LLM calls failing)")
                    continue

                direction = result.get('decision', 'NO_TRADE')
                confidence = result.get('confidence', 0)
                pqs_score = result.get('pqs', {}).get('score', 0)
                price = result.get('ind', {}).get('cur', 0)
                stop_loss = result.get('quant', {}).get('stop_loss_pct', 2.0) or 2.0

                print(f"  {asset_name}: {direction} {confidence}% PQS:{pqs_score} @ {price}")

                # VOTING POWER (V3): every opinion is written down with this price, the market marks it a day later (votes.py)
                said = votes.said(result) if pipe_version >= 3 else {}
                votes.note(asset_name, price, said)
                if said and claude_bot.view(asset_name):
                    said['claude'] = claude_bot.view(asset_name)      # what Claude holds right now sits at the same table. Its finished trades are its marks (claude_bot.py), so it is not noted here a second time

                # ── ADX, chop and PQS size rules: V2 only. On 107,750 old moments a high score was right as often as a low one (47-55%), so in V3
                # they have no say in the size of a bet.
                adx = result.get('ind', {}).get('adx', 0)
                if pipe_version >= 3 or adx >= 25:
                    adx_scale = 1.0
                elif adx >= 15:
                    adx_scale = 0.6
                    print(f"  {asset_name}: ADX {adx:.1f} weak trend — 60% size")
                else:
                    adx_scale = 0.4
                    print(f"  {asset_name}: ADX {adx:.1f} very weak — 40% size")

                # V6: CHOP DETECTOR — shrink to near-zero in choppy markets
                is_chop, chop_severity = _detect_chop(result.get('ind', {}))
                chop_scale = 1.0
                if is_chop and pipe_version < 3:
                    chop_scale = max(0.15, 1.0 - chop_severity)
                    print(f"  {asset_name}: CHOP detected (severity {chop_severity:.2f}) — {chop_scale:.0%} size")

                # V6: MARKET MODE — trend-follow vs mean-revert
                market_mode = _detect_market_mode(result.get('ind', {}))
                if market_mode != 'chop':
                    print(f"  {asset_name}: Market mode: {market_mode}")

                # ── PQS Sizing Factor — low quality = smaller position, never skip (V2)
                if pipe_version >= 3 or pqs_score >= 7:
                    pqs_scale = 1.0
                elif pqs_score >= 5:
                    pqs_scale = 0.75
                elif pqs_score >= 3:
                    pqs_scale = 0.5
                else:
                    pqs_scale = 0.35
                    print(f"  {asset_name}: PQS {pqs_score}/10 low — 35% size")

                # ── ALWAYS TRADE: If AI says NO_TRADE, use AI's original direction
                if direction == 'NO_TRADE':
                    orig = result.get('original_decision')
                    quant_dir = result.get('quant', {}).get('direction', '').upper()
                    # Priority: 1) AI's original direction (pre-gate), 2) Quant agent direction
                    if orig and orig in ('BUY', 'SELL'):
                        direction = orig
                        confidence = max(50, min(60, confidence))
                        print(f"  {asset_name}: RESTORED AI direction {direction} (was gated to NO_TRADE)")
                    elif quant_dir in ('BUY', 'SELL'):
                        direction = quant_dir
                        confidence = max(50, min(58, result.get('quant', {}).get('confidence', 55)))
                        print(f"  {asset_name}: USING quant direction {direction}")
                    else:
                        # Last resort: simple indicator consensus.
                        #
                        # MEASURED 2026-12-04 by backtest.py over ~2 years of
                        # real hourly history, after costs. This exact rule,
                        # versus simply holding:
                        #     SPY  -28.6% vs +22.5%   Sharpe -1.01
                        #     NVDA -30.9% vs +16.5%   Sharpe -0.13
                        #     BTC  -88.3% vs -51.0%   Sharpe -2.20  (hit rate
                        #                              24.5% over 1722 trades)
                        #     ETH  -92.2% vs -59.5%   Sharpe -1.63
                        #     SOL  -84.3% vs -68.5%   Sharpe -0.86
                        # Losing on 5 of 5 assets across equities and crypto is
                        # not noise. A 5-signal trend vote at 100% exposure in a
                        # choppy market buys every bounce, sells every dip, and
                        # pays the spread each time.
                        #
                        # So V3 now ABSTAINS instead of deriving a direction.
                        # When the judge has no opinion, flat is the correct
                        # position -- not a coin flip dressed up as a consensus.
                        #
                        # V2 deliberately keeps the old behavior: it is the
                        # untouched reference baseline, and changing it would
                        # silently redefine what every V2-vs-V3 comparison
                        # means. Set DERIVE_DIRECTION_WHEN_JUDGE_ABSTAINS=True
                        # to restore the old V3 behavior.
                        ind_data = result.get('ind', {})
                        score_buy = sum([
                            1 if ind_data.get('macd_hist', 0) > 0 else -1,
                            1 if ind_data.get('dist_e20', 0) > 0 else -1,
                            1 if ind_data.get('trend_slope', 0) > 0 else -1,
                            1 if ind_data.get('supertrend_bull', False) else -1,
                            1 if ind_data.get('kalman_trend', 0) > 0 else -1,
                        ])
                        if pipe_version >= 3 and not DERIVE_DIRECTION_WHEN_JUDGE_ABSTAINS:
                            msg = (f"{asset_name}: ABSTAIN — judge gave no direction and the "
                                   f"indicator-consensus fallback is a measured loser "
                                   f"(-29% to -92% vs buy-and-hold on 5/5 assets). Staying flat.")
                            print(f"  {msg}")
                            cycle_summary.append(f"{asset_name}: abstain (no judge direction)")
                            forensic_log.log_event_simple('abstain_no_direction', asset_name, msg)
                            continue
                        direction = 'BUY' if score_buy > 0 else 'SELL'
                        confidence = 52
                        print(f"  {asset_name}: DERIVED {direction} (indicator score={score_buy}/5)")

                if not price or price <= 0:
                    cycle_summary.append(f"{asset_name}: no price data")
                    continue

                # Record the active version's call on the comparison scoreboard
                _scoreboard_record(f'v{pipe_version}', asset_name, direction, confidence, price)
                exam.note_bot(asset_name, direction, confidence)   # so Claude's next call can be compared with this one

                # GHOST LAB: free side-books reuse this exact decision, one rule
                # different each. They read `result`; they never touch this book.
                if pipe_version >= 3:
                    try:
                        ghost_lab.spawn_decision(asset_name, result, direction, confidence, price, {
                            'pqs_score': pqs_score, 'is_chop': is_chop, 'chop_severity': chop_severity,
                            'force_trade': _autotrader.get('force_trade', True),
                            'hard_stop_pct': _autotrader.get('hard_stop_pct', 5.0),
                            'time_decay_hours': _autotrader.get('time_decay_hours', 7.0),
                            'trade_size': _autotrader.get('trade_size', 0), 'ai_mode': ai_mode,
                        }, fetch_current_price)
                    except Exception as _ge:
                        forensic_log.log_error(asset_name, 'ghost_lab', str(_ge)[:150])

                # ── Cash-out Cycles (V6): breakeven stop, thesis-flip, time-decaying stop
                open_for_asset = [p for p in _ai_trades(engine) if p.asset == asset_name]

                if open_for_asset:
                    current_pos = open_for_asset[0]
                    if current_pos.direction == 'BUY':
                        pnl_pct = (price - current_pos.entry_price) / current_pos.entry_price * 100
                        peak_pnl = (current_pos.highest_price - current_pos.entry_price) / current_pos.entry_price * 100
                        current_pos.highest_price = max(current_pos.highest_price, price)
                    else:
                        pnl_pct = (current_pos.entry_price - price) / current_pos.entry_price * 100
                        peak_pnl = (current_pos.entry_price - current_pos.lowest_price) / current_pos.entry_price * 100
                        current_pos.lowest_price = min(current_pos.lowest_price, price)

                    hard_stop_pct = _autotrader.get('hard_stop_pct', 5.0)
                    age_seconds = int(time.time()) - current_pos.entry_time
                    max_hold_seconds = int(float(_autotrader.get('time_decay_hours', 7.0)) * 3600)

                    # V6: BREAKEVEN STOP — once position was green by +0.3%, can never turn red
                    # Fee-aware for V3: "break-even" at pnl<=0 nets -fees, i.e. a booked
                    # LOSS on a trade that was green. V3 arms once the peak clears
                    # cost+trigger and exits while still net-positive. V2 unchanged.
                    _v3_be = int(_autotrader.get('pipeline_version', 3) or 3) >= 3
                    _be_off = breakeven_offset_pct(asset_name) if _v3_be else 0.0
                    if peak_pnl >= BREAKEVEN_TRIGGER_PCT + _be_off and pnl_pct <= _be_off:
                        print(f"  {asset_name}: BREAKEVEN STOP — was +{peak_pnl:.2f}%, now {pnl_pct:+.2f}%")
                        close_result = await engine.close_position(current_pos.id, price, 'breakeven_stop')
                        be_pnl = close_result.get('pnl', 0)
                        _autotrader['trades_closed'] += 1
                        record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, be_pnl, 'breakeven_stop')
                        forensic_log.log_trade_flip(
                            asset_name, current_pos.direction, direction,
                            current_pos.entry_price, price, be_pnl, 0,
                            parent_id=cycle_id,
                        )
                        # trade_flip alone loses exit_reason/hold_seconds/was_correct --
                        # the forensic export had no clean way to see WHY any managed
                        # close happened, only that a flip occurred. Same fix at all
                        # 5 managed-close sites below.
                        forensic_log.log_trade_close(
                            asset_name, current_pos.direction, current_pos.entry_price, price,
                            be_pnl, 'breakeven_stop', hold_seconds=age_seconds,
                            was_correct=be_pnl > 0, parent_id=cycle_id,
                        )
                        asyncio.create_task(send_message(
                            f"🛡 BREAKEVEN {asset_name}: was +{peak_pnl:.1f}%, closed {pnl_pct:+.1f}% | ${be_pnl:+.2f} | Reopening {direction}"
                        ))
                        cycle_summary.append(f"{asset_name}: BREAKEVEN → {direction}")

                    elif pnl_pct > 0 and pipe_version < 3:
                        # V2 unchanged: cash out any green position on the clock.
                        print(f"  {asset_name}: CASHOUT {current_pos.direction} +{pnl_pct:.2f}% profit, reopening {direction}")
                        close_result = await engine.close_position(current_pos.id, price, 'cycle_cashout')
                        cashed_pnl = close_result.get('pnl', 0)
                        _autotrader['trades_closed'] += 1
                        record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, cashed_pnl, 'cycle_cashout')
                        forensic_log.log_trade_flip(
                            asset_name, current_pos.direction, direction,
                            current_pos.entry_price, price, cashed_pnl, 0,
                            parent_id=cycle_id,
                        )
                        forensic_log.log_trade_close(
                            asset_name, current_pos.direction, current_pos.entry_price, price,
                            cashed_pnl, 'cycle_cashout', hold_seconds=age_seconds,
                            was_correct=cashed_pnl > 0, parent_id=cycle_id,
                        )
                        asyncio.create_task(send_message(
                            f"💰 CASHOUT {asset_name}: {current_pos.direction} +{pnl_pct:.2f}% | +${cashed_pnl:.2f} | Reopening {direction}"
                        ))
                        cycle_summary.append(f"{asset_name}: CASHOUT +{pnl_pct:.1f}% → {direction}")

                    elif pnl_pct > _tengine.cost_bps(asset_name) / 100 and direction in ('BUY', 'SELL') and direction != current_pos.direction:
                        # WINNER, BUT THE AI NOW SEES IT TURN: take the profit (fees are covered) and turn around
                        close_result = await engine.close_position(current_pos.id, price, 'took_profit_flip')
                        won = close_result.get('pnl', 0)
                        _autotrader['trades_closed'] += 1
                        record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, won, 'took_profit_flip')
                        forensic_log.log_trade_flip(asset_name, current_pos.direction, direction, current_pos.entry_price, price, won, 0, parent_id=cycle_id)
                        forensic_log.log_trade_close(asset_name, current_pos.direction, current_pos.entry_price, price, won, 'took_profit_flip', hold_seconds=age_seconds, was_correct=won > 0, parent_id=cycle_id)
                        asyncio.create_task(send_message(f"💰 TOOK PROFIT {asset_name}: {current_pos.direction} +{pnl_pct:.2f}% | ${won:+.2f} | Turning to {direction}"))
                        cycle_summary.append(f"{asset_name}: TOOK PROFIT +{pnl_pct:.1f}% → {direction}")

                    elif pnl_pct > 0:
                        # V3 HOLD-LONG: don't bank a winner on the clock. The mechanical
                        # trailing stop (trading_engine.check_exit, checked every 30s,
                        # zero AI cost) manages the real exit at the actual peak instead
                        # of an arbitrary 30-min tick. Thesis-flip/decaying-stop below
                        # still apply if the position turns red first.
                        print(f"  {asset_name}: HOLD WINNER {current_pos.direction} +{pnl_pct:.2f}% — trailing stop manages exit")
                        rounds.note(current_pos.id, asset_name, current_pos.direction, current_pos.size, current_pos.entry_price, price, current_pos.entry_time, 'kept')
                        cycle_summary.append(f"{asset_name}: HOLD WINNER +{pnl_pct:.1f}% (trailing stop active)")
                        continue

                    elif pnl_pct < 0 and direction != current_pos.direction and confidence >= 60:
                        # V6: THESIS-FLIP — judge disagrees with position at high confidence
                        print(f"  {asset_name}: THESIS FLIP — holding {current_pos.direction} at {pnl_pct:+.2f}% but AI says {direction} at {confidence}%")
                        close_result = await engine.close_position(current_pos.id, price, 'thesis_flip')
                        flip_pnl = close_result.get('pnl', 0)
                        _autotrader['trades_closed'] += 1
                        record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, flip_pnl, 'thesis_flip')
                        forensic_log.log_trade_flip(
                            asset_name, current_pos.direction, direction,
                            current_pos.entry_price, price, flip_pnl, 0,
                            parent_id=cycle_id,
                        )
                        forensic_log.log_trade_close(
                            asset_name, current_pos.direction, current_pos.entry_price, price,
                            flip_pnl, 'thesis_flip', hold_seconds=age_seconds,
                            was_correct=flip_pnl > 0, parent_id=cycle_id,
                        )
                        asyncio.create_task(send_message(
                            f"🔄 THESIS FLIP {asset_name}: {current_pos.direction} {pnl_pct:+.2f}% → {direction} ({confidence}%) | ${flip_pnl:+.2f}"
                        ))
                        cycle_summary.append(f"{asset_name}: THESIS FLIP → {direction} ({confidence}%)")

                    else:
                        # V6: TIME-DECAYING STOP — tightens as position ages red
                        effective_stop = _time_decay_stop(hard_stop_pct, age_seconds, max_hold_seconds)

                        if pnl_pct <= -effective_stop:
                            age_hrs = round(age_seconds / 3600, 1)
                            print(f"  {asset_name}: DECAYING STOP {pnl_pct:+.2f}% hit -{effective_stop:.1f}% (age {age_hrs}h)")
                            close_result = await engine.close_position(current_pos.id, price, 'decaying_stop')
                            stop_pnl = close_result.get('pnl', 0)
                            _autotrader['trades_closed'] += 1
                            record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, stop_pnl, 'decaying_stop')
                            forensic_log.log_trade_flip(
                                asset_name, current_pos.direction, direction,
                                current_pos.entry_price, price, stop_pnl, 0,
                                parent_id=cycle_id,
                            )
                            forensic_log.log_trade_close(
                                asset_name, current_pos.direction, current_pos.entry_price, price,
                                stop_pnl, 'decaying_stop', hold_seconds=age_seconds,
                                was_correct=stop_pnl > 0, parent_id=cycle_id,
                            )
                            asyncio.create_task(send_message(
                                f"📉 DECAYING STOP {asset_name}: {pnl_pct:+.2f}% (limit -{effective_stop:.1f}% at {age_hrs}h) | ${stop_pnl:+.2f}"
                            ))
                            cycle_summary.append(f"{asset_name}: DECAYING STOP {pnl_pct:+.1f}% → {direction}")

                        elif pnl_pct < 0 and age_seconds > max_hold_seconds:
                            age_hrs = round(age_seconds / 3600, 1)
                            print(f"  {asset_name}: TIME DECAY {pnl_pct:+.2f}% held {age_hrs}h > limit")
                            close_result = await engine.close_position(current_pos.id, price, 'time_decay')
                            decay_pnl = close_result.get('pnl', 0)
                            _autotrader['trades_closed'] += 1
                            record_lesson(asset_name, current_pos.direction, current_pos.entry_price, price, decay_pnl, 'time_decay')
                            forensic_log.log_trade_flip(
                                asset_name, current_pos.direction, direction,
                                current_pos.entry_price, price, decay_pnl, 0,
                                parent_id=cycle_id,
                            )
                            forensic_log.log_trade_close(
                                asset_name, current_pos.direction, current_pos.entry_price, price,
                                decay_pnl, 'time_decay', hold_seconds=age_seconds,
                                was_correct=decay_pnl > 0, parent_id=cycle_id,
                            )
                            asyncio.create_task(send_message(
                                f"⏰ TIME DECAY {asset_name}: {pnl_pct:+.2f}% after {age_hrs}h | ${decay_pnl:+.2f} | Reopening {direction}"
                            ))
                            cycle_summary.append(f"{asset_name}: TIME DECAY {pnl_pct:+.1f}% → {direction}")

                        else:
                            print(f"  {asset_name}: HOLD {current_pos.direction} {pnl_pct:+.2f}% (stop -{effective_stop:.1f}%, hard -{hard_stop_pct:.1f}%)")
                            rounds.note(current_pos.id, asset_name, current_pos.direction, current_pos.size, current_pos.entry_price, price, current_pos.entry_time, 'kept')
                            cycle_summary.append(f"{asset_name}: HOLD {current_pos.direction} ({pnl_pct:+.1f}% loss)")
                            continue

                # ── Daily loss limit: only hard stop
                if engine.daily_pnl <= -(engine._equity * 0.05):
                    cycle_summary.append(f"{asset_name}: daily loss limit (5%)")
                    continue

                # ── R:R always 3:1 -- ATR-based stops with realistic floors
                atr = result.get('ind', {}).get('atr', 0)
                if atr and price:
                    atr_pct = (atr / price) * 100
                    sl_pct = max(1.0, min(3.0, atr_pct * 1.5))
                    tp_pct = sl_pct * 3.0
                    trail_pct = max(0.8, min(2.5, atr_pct * 1.2))
                else:
                    sl_pct = 1.5
                    tp_pct = sl_pct * 3.0
                    trail_pct = 1.2

                # ── Position sizing
                custom_size = _autotrader.get('trade_size', 0)
                if custom_size > 0:
                    size = round(min(custom_size, engine._equity * 0.25), 2)
                else:
                    base_size = max(min(engine._equity * 0.02, 50000), 500)
                    stats = _equity_tracker.get_stats()
                    if stats.get('n_trades', 0) >= 10 and pipe_version < 3:
                        win_rate = 0.5
                        rated = await get_predictions(asset_name, 100)
                        wins = sum(1 for p in rated if p.get('feedback') == 'correct')
                        total_rated = sum(1 for p in rated if p.get('feedback') in ('correct', 'wrong'))
                        if total_rated >= 5:
                            win_rate = wins / total_rated
                        kelly = engine.kelly_size(win_rate, 2.0, 1.0, engine._equity)
                        if kelly > 100:
                            base_size = kelly
                    if base_size < 10:
                        base_size = max(engine._equity * 0.02, 500)
                    asset_factor = _get_asset_size_factor(asset_name) if pipe_version < 3 else 1.0
                    size = round(base_size * pqs_scale * asset_factor * adx_scale * chop_scale, 2)

                # ── VOTING POWER (V3): every bet has the size Bob typed, until a voter has proven itself. Then voters with power that agree make it
                # up to half bigger, and voters with power that disagree up to half smaller.
                push = votes.push(said, direction)
                if pipe_version >= 3:
                    if push:
                        size = round(min(size * (1 + push / 2), engine._equity * 0.25), 2)
                        print(f"  {asset_name}: VOTING POWER {push:+.2f} — size ${size:.0f}")
                    # QUORUM SIZE CUT: the confidence haircut above already
                    # discounts a dead quant agent's ruling; size needs its own
                    # cut too, since a dead agent means the judge traded on 2 of
                    # 3 real voices, not 3 -- the exact quorum gap the
                    # quant_dead flag exists to surface (documented but never
                    # actually enforced anywhere until now).
                    if result.get('quant_dead'):
                        size = round(size * 0.5, 2)
                        print(f"  {asset_name}: QUORUM CUT — quant dead, size halved to ${size:.0f}")

                if pqs_score < 5:
                    sl_pct = min(sl_pct, 1.2)
                    tp_pct = sl_pct * 3.0

                # ── Conviction gate (force_trade OFF): only OPEN when the signal is
                # genuinely strong. This gates fresh entries AND reopens-after-exit
                # the same way — it never touches exits/holds, only new openings.
                # force_trade ON (default) preserves the old always-trade behavior.
                if not _autotrader.get('force_trade', True):
                    CONVICTION_FLOOR = 60
                    if pipe_version >= 3:      # calls of 60% and up were right only 38% of the time, so V3 waits for a voter with power
                        if push <= 0:
                            cycle_summary.append(f"{asset_name}: no voter with power agrees — staying flat")
                            continue
                    elif confidence < CONVICTION_FLOOR or (is_chop and chop_severity >= 0.5):
                        reason = (f"confidence {confidence}% < {CONVICTION_FLOOR}%" if confidence < CONVICTION_FLOOR
                                  else f"chop severity {chop_severity:.2f}")
                        cycle_summary.append(f"{asset_name}: no conviction ({reason}) — staying flat")
                        print(f"  {asset_name}: SKIP OPEN — {reason} (force_trade is OFF)")
                        continue

                # V6: CORRELATION VETO — cut size if opposing correlated positions
                corr_vetoed, corr_reason = _correlation_veto(asset_name, direction, engine)
                if corr_vetoed:
                    size = round(size * 0.25, 2)
                    print(f"  {asset_name}: CORR VETO — {corr_reason} — size cut to ${size:.0f}")

                print(f"  {asset_name}: size=${size:.0f} PQS={pqs_score} ADX={adx:.0f} SL={sl_pct:.1f}% TP={tp_pct:.1f}% mode={market_mode}")

                # Open the trade. Re-read the live price right now, after the AI finished, and
                # keep both prices on record.
                _fill_check = 0.0
                try:
                    _fill_check = (await fetch_current_price(asset_name)).get('price', 0) or 0.0
                except Exception:
                    pass
                _open_delay = time.time() - start_time
                # HONEST FILL: the AI takes ~1 min, so the trade gets the price at the END of the
                # analysis, not the older one it looked at. A wild re-read (>3% off) is a bad quote.
                _signal_price = price
                if _fill_check and abs(_fill_check - price) / price < 0.03:
                    price = float(_fill_check)
                trade_result = await engine.open_position(
                    asset_name, direction, price, size,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                    trailing=trail_pct,
                )

                if trade_result.get('ok'):
                    _autotrader['trades_opened'] += 1
                    pos_data = trade_result.get('position', {})
                    # Store entry confidence for anti-whipsaw Rule 3
                    pos_id = pos_data.get('id', '')
                    if pos_id and pos_id in engine.positions:
                        engine.positions[pos_id].entry_confidence = confidence
                        engine.positions[pos_id].ai_mode = ai_mode
                        engine.positions[pos_id].regime = str(result.get('regime') or '')
                        engine.positions[pos_id].analysis_price = float(_signal_price or 0)
                        engine.positions[pos_id].check_price = float(_fill_check or 0)
                        engine.positions[pos_id].open_delay_s = round(_open_delay, 1)
                        if int(_autotrader.get('pipeline_version', 3) or 3) >= 3:
                            engine.positions[pos_id].fee_aware_be = True
                    _autopsy = {
                        "judge": {
                            "primary_reason": result.get('primary_reason'),
                            "insight": result.get('insight'),
                            "flip_trigger": result.get('flip_trigger'),
                            "catalyst_override": result.get('catalyst_override'),
                            "ensemble": result.get('ensemble'),
                            "genuine_unanimity": result.get('genuine_unanimity', False),
                            "agent_agreement": result.get('agent_agreement'),
                            "volatility": result.get('volatility'),
                            "judge_votes": result.get('judge_votes', []),
                        },
                        "quant": {
                            "direction": result.get('quant', {}).get('direction'),
                            "confidence": result.get('quant', {}).get('confidence'),
                            "prob_up": result.get('quant', {}).get('prob_up'),
                            "prob_down": result.get('quant', {}).get('prob_down'),
                            "reasoning": result.get('quant', {}).get('reasoning'),
                            "counter_argument": result.get('quant', {}).get('counter_argument'),
                            "stop_loss_pct": result.get('quant', {}).get('stop_loss_pct'),
                            "inputs_snapshot": result.get('ind'),
                        },
                        "news": {
                            "sentiment": result.get('news', {}).get('sentiment'),
                            "sentiment_score": result.get('news', {}).get('sentiment_score'),
                            "catalysts": result.get('news', {}).get('key_catalysts'),
                            "reasoning": result.get('news', {}).get('reasoning'),
                            "dominant_catalyst": result.get('news', {}).get('dominant_catalyst'),
                            "catalyst_direction": result.get('news', {}).get('catalyst_direction'),
                            "expected_move_pct": result.get('news', {}).get('expected_move_pct'),
                            "noise_discarded": result.get('news', {}).get('noise_discarded'),
                            "priced_in": result.get('news', {}).get('priced_in'),
                            "headlines_used": result.get('headlines_used', []),
                            "market_data": result.get('news_market_data'),
                        },
                        "ml_witness": {
                            "score": result.get('ml', {}).get('score'),
                            "agreement": result.get('ml', {}).get('agreement'),
                            "cv_accuracy": result.get('ml', {}).get('cv_accuracy'),
                        },
                        "risk_notes": result.get('risk_evidence'),
                        "pipeline_version": result.get('pipeline_version'),
                        "quant_dead": result.get('quant_dead', False),
                        "fill_audit": {
                            "analysis_price": _signal_price, "price_at_open": _fill_check or None,
                            "gap_pct": round((_fill_check - _signal_price) / _signal_price * 100, 4) if (_fill_check and _signal_price) else None,
                            "seconds_from_analysis_start": round(_open_delay, 1),
                            "filled_at": price,
                        },
                        "market_mode": market_mode,
                        "chop_severity": chop_severity if is_chop else 0,
                        "votes": {"said": said, "push": push},
                        "corr_vetoed": corr_vetoed,
                    }
                    forensic_log.log_trade_open(
                        asset_name, direction, price, size,
                        pos_data.get('stop_loss', 0), pos_data.get('take_profit', 0),
                        pos_data.get('trailing_stop_pct', 1.5),
                        f"autotrader_cycle_{cycle}", confidence, pqs_score,
                        parent_id=cycle_id, autopsy=_autopsy,
                    )
                    # "Our data": persist entry indicators + decision so the background
                    # resolver can score it at horizon and future ML retrains learn from it.
                    try:
                        await save_prediction({
                            'id': f"auto_{asset_name}_{int(time.time())}_{cycle}",
                            'saved_at': int(time.time() * 1000),
                            'asset': asset_name,
                            'horizon': bot_horizon,
                            'decision': direction,
                            'original_decision': direction,
                            'confidence': confidence,
                            'entry_price': price,
                            'ind_snapshot': result.get('ind_snapshot'),
                            'ml_score': result.get('ml', {}).get('score'),
                            'agent_model': result.get('agent_model'),
                        })
                    except Exception as _se:
                        forensic_log.log_error(asset_name, 'save_our_data', str(_se)[:120])
                    _quorum_tag = " [QUORUM 2/3 - quant dead]" if result.get('quant_dead') else ""
                    msg = f"OPENED {direction} {asset_name} @ ${price:,.2f} size=${size:.0f} conf={confidence}% PQS={pqs_score}{_quorum_tag}"
                    print(f"  >>> {msg}")
                    cycle_summary.append(f"{asset_name}: {direction} ${size:.0f}{_quorum_tag}")
                    asyncio.create_task(send_message(f"🤖 AUTO-TRADE: {msg}"))
                else:
                    cycle_summary.append(f"{asset_name}: trade failed ({trade_result.get('error', '?')})")

            except Exception as e:
                print(f"  {asset_name}: ERROR — {str(e)[:100]}")
                forensic_log.log_error(asset_name, "autotrader_loop", str(e))
                cycle_summary.append(f"{asset_name}: error")

        # Save cycle log for frontend
        _autotrader['cycle_log'].append({
            'ts': int(time.time()),
            'cycle': cycle,
            'summaries': cycle_summary,
        })
        _autotrader['cycle_log'] = _autotrader['cycle_log'][-50:]

        # Per-cycle dashboard snapshot: the exact numbers /autotrader/status would
        # show right now, saved as a forensic event, so the export can be checked
        # against a screenshot number-for-number by timestamp.
        try:
            _st = await autotrader_status()
            forensic_log.log_event_simple('dashboard_snapshot', '*',
                f"cycle {cycle} snapshot", snapshot={
                    'cycle': cycle, 'equity': _st.get('heartbeat', {}).get('equity'),
                    'mtm_equity': _st.get('mtm_equity'), 'unrealized': _st.get('unrealized_pnl'),
                    'win_rate_last20': _st.get('win_rate'), 'true_win_rate_last20': _st.get('true_win_rate'),
                    'all_time': _st.get('all_time'), 'open_positions': len(_st.get('open_positions', [])),
                    'positions': [{k: h.get(k) for k in ('asset','direction','entry_price','current_price','unrealized_pnl_pct','unrealized_pnl_usd','age_minutes')}
                                  for h in _st.get('position_health', [])]})
        except Exception as _e:
            forensic_log.log_error('*', 'dashboard_snapshot', str(_e)[:150])
        forensic_log.log_cycle_end(
            cycle, engine._equity, cycle_summary,
            _autotrader['trades_opened'], _autotrader['trades_closed'],
            parent_id=cycle_id,
        )

        save_bot_state()  # crash-proof memory: checkpoint after every cycle

        # Send cycle summary to Telegram
        hb = engine.heartbeat()
        summary = (
            f"🤖 AUTOTRADER CYCLE #{cycle}\n"
            f"Assets: {', '.join(cycle_summary)}\n"
            f"Equity: ${hb['equity']:,.2f} | Open: {hb['positions']} | Daily P&L: ${hb['daily_pnl']:+,.2f}\n"
            f"Next scan in {_autotrader['interval_minutes']}min"
        )
        asyncio.create_task(send_message(summary))

        # Should I keep going? Check equity health
        if hb['equity'] < 5000:  # lost 50% of starting capital
            asyncio.create_task(send_message(
                f"⚠️ AUTOTRADER WARNING: Equity ${hb['equity']:,.2f} is below $5,000. "
                f"Consider stopping. Daily P&L: ${hb['daily_pnl']:+,.2f}"
            ))
        elif hb['equity'] > 15000:  # up 50%
            asyncio.create_task(send_message(
                f"🎯 AUTOTRADER: Equity ${hb['equity']:,.2f} — up {((hb['equity']-10000)/10000*100):.1f}% from start. "
                f"Consider taking profits."
            ))

        _autotrader['status'] = 'sleeping'
        print(f"Autotrader sleeping up to {_autotrader['interval_minutes']}min (sentry can wake it early)...")
        _autotrader['_wake_reason'] = ''
        # An early wake can never start a cycle within MIN_EARLY_GAP of the last
        # cycle start — a hard floor on cadence so nothing (bug or storm) can make
        # V3 spin faster than this. Interval itself is the normal cadence.
        MIN_EARLY_GAP = min(interval, 600)  # >=10 min between cycles even on a wake
        sleep_budget = interval
        if is_partial and _deadline_override:
            sleep_budget = max(0, int(_deadline_override - time.time()))   # back to the regular schedule
        _sleep_deadline = time.time() + sleep_budget
        slept = 0
        while slept < sleep_budget:
            await asyncio.sleep(5)
            slept += 5
            if my_gen != _autotrader['_run_generation'] or not _autotrader['enabled']:
                break
            if _autotrader.get('_wake_signal') and slept >= MIN_EARLY_GAP:
                # Genuine break AND enough time since last cycle.
                _wa = _autotrader.get('_wake_asset', '')
                if _wa and _wa in _autotrader['assets'] and (sleep_budget - slept) > 300:
                    # re-check just that coin now; the regular scan stays on its own schedule
                    _partial = {'assets': {_wa}, 'deadline': _sleep_deadline}
                    break
                if not _wa:
                    break          # unknown trigger: old behaviour (full cycle now)
                # woken coin unknown/not selected, or the regular scan is <5 min away anyway:
                # let the regular scan handle it (it still carries the wake reason for that coin)
                if (sleep_budget - slept) <= 300:
                    _autotrader['_wake_signal'] = False
                    continue
                break


async def _trading_position_monitor():
    """Background task: check open trading positions every 30s + stale position timeout."""
    await asyncio.sleep(15)
    engine = get_trading_engine()
    while True:
        try:
            if _autotrader.get('compare_mode') and int(_autotrader.get('pipeline_version', 3) or 3) >= 3:
                try:
                    _sh = get_shadow_engine()
                    if any(p.status == 'open' for p in _sh.positions.values()):
                        await _sh.check_all_positions(fetch_current_price)
                except Exception as _she:
                    print(f"shadow monitor: {_she}")
            open_positions = _ai_trades(engine)
            if open_positions:
                actions = await engine.check_all_positions(fetch_current_price)
                for act in actions:
                    asset = act.get('asset')
                    reason = act.get('reason')
                    pnl = act.get('pnl', 0)
                    posinfo = act.get('position', {})
                    direction = posinfo.get('direction')
                    entry = posinfo.get('entry_price')
                    exit_price = posinfo.get('exit_price')
                    entry_time = act.get('entry_time')  # exact, from trading_engine -- no guessing
                    print(f"Trading: auto-closed {asset} ({reason}) P&L: {pnl}")
                    # V6 FIX: mechanical stop/trailing/take-profit closes were
                    # invisible before -- no forensic entry, no learning-memory
                    # entry. 15 of 19 closes in one real run vanished this way.
                    try:
                        hold_s = int(time.time()) - entry_time if entry_time else 0
                        forensic_log.log_trade_close(
                            asset, direction, entry, exit_price, pnl, reason,
                            hold_seconds=hold_s, was_correct=pnl > 0,
                        )
                        record_lesson(asset, direction, entry, exit_price, pnl, reason)
                    except Exception as _le:
                        forensic_log.log_error(asset, 'mechanical_close_logging', str(_le)[:150])

                # V5: Stale position timeout — close positions stuck for 6+ hours not making progress
                now = int(time.time())
                for pos in open_positions:
                    hold_hours = (now - pos.entry_time) / 3600
                    if hold_hours < 6 or not _tengine.market_open(pos.asset):
                        continue
                    try:
                        result = await fetch_current_price(pos.asset)
                        cur_price = result.get('price', 0)
                        if not cur_price:
                            continue
                        if pos.direction == 'BUY':
                            pnl_pct = (cur_price - pos.entry_price) / pos.entry_price * 100
                        else:
                            pnl_pct = (pos.entry_price - cur_price) / pos.entry_price * 100
                        # Close stale at 8h if losing — frees the slot
                        # Close stale at 12h regardless — slot must rotate
                        should_close = False
                        reason = ''
                        if 8 <= hold_hours < 12 and pnl_pct < -0.5:
                            should_close = True
                            reason = f"stale losing {pnl_pct:+.2f}% after {hold_hours:.1f}h"
                        elif hold_hours >= 12:
                            should_close = True
                            reason = f"hard timeout {hold_hours:.1f}h ({pnl_pct:+.2f}%)"
                        if should_close:
                            close_result = await engine.close_position(pos.id, cur_price, 'stale_timeout')
                            stale_pnl = close_result.get('pnl', 0)
                            forensic_log.log_trade_close(
                                pos.asset, pos.direction, pos.entry_price, cur_price, stale_pnl,
                                'stale_timeout', hold_seconds=int(hold_hours * 3600), was_correct=stale_pnl > 0,
                            )
                            record_lesson(pos.asset, pos.direction, pos.entry_price, cur_price, stale_pnl, 'stale_timeout')
                            print(f"Trading: stale timeout {pos.asset} — {reason} — P&L: {stale_pnl}")
                    except Exception:
                        continue
        except Exception as e:
            print(f"Position monitor error: {e}")
        await asyncio.sleep(30)


async def _ghost_monitor():
    """Ghost Lab books: stops / trailing / fast lock / stale timeout every 30 s.
    Its own task, so the real V3.5 monitor's timing is untouched."""
    await asyncio.sleep(15)
    while True:
        try:
            await ghost_lab.monitor_tick(fetch_current_price)   # never raises
        except Exception as e:
            print(f"ghost monitor: {e}")
        await asyncio.sleep(30)


async def _v2_position_monitor():
    """Same mechanical stop/take-profit/trailing enforcement as the main
    monitor above, but for the independent V2 dashboard's book. Written as a
    separate task (not folded into the function above) so touching it can
    never risk the already-tested main-engine monitor."""
    await asyncio.sleep(20)
    v2engine = get_v2_engine()
    while True:
        try:
            open_positions = [p for p in v2engine.positions.values() if p.status == 'open']
            if open_positions:
                actions = await v2engine.check_all_positions(fetch_current_price)
                for act in actions:
                    asset = act.get('asset')
                    reason = act.get('reason')
                    pnl = act.get('pnl', 0)
                    posinfo = act.get('position', {})
                    direction = posinfo.get('direction')
                    entry = posinfo.get('entry_price')
                    exit_price = posinfo.get('exit_price')
                    entry_time = act.get('entry_time')
                    print(f"V2-Trading: auto-closed {asset} ({reason}) P&L: {pnl}")
                    try:
                        hold_s = int(time.time()) - entry_time if entry_time else 0
                        forensic_log.log_trade_close(
                            asset, direction, entry, exit_price, pnl, reason,
                            hold_seconds=hold_s, was_correct=pnl > 0,
                        )
                    except Exception as _le:
                        forensic_log.log_error(asset, 'v2_mechanical_close_logging', str(_le)[:150])
        except Exception as e:
            print(f"V2 position monitor error: {e}")
        await asyncio.sleep(30)


@app.post("/retrain")
async def retrain(asset_name: str = None):
    """Retrain ML ensemble after new feedback arrives."""
    try:
        preds = await get_predictions(asset_name, 500)
        model = await train_ensemble(preds)
        if model:
            key = asset_name or 'all'
            _ml_cache[key] = model
            return {"ok": True, "samples": model['n_samples'], "accuracy": model.get('train_accuracy', 0)}
        return {"ok": False, "reason": "Not enough rated predictions (need 20+)"}
    except Exception as e:
        return {"ok": False, "reason": str(e)}


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    fp = os.path.join(frontend_path, 'index.html')
    if os.path.exists(fp):
        return FileResponse(fp)
    return {"status": "ULTRAMAX Backend v3.0", "endpoints": ["/predict", "/history", "/health"]}


@app.get("/app.js")
async def serve_appjs():
    fp = os.path.join(frontend_path, 'app.js')
    if os.path.exists(fp):
        return FileResponse(fp, media_type="application/javascript")
    raise HTTPException(404, "app.js not found")


@app.on_event("shutdown")
async def _stop_children():
    if _trainer and _trainer.returncode is None:
        _trainer.kill()
    await frozen_box.stop()


@app.get("/v2o")
@app.get("/v2")
async def frozen_box_redirect():
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/v2o/bot")


@app.api_route("/v2o/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def frozen_box_proxy(path: str, request: Request):
    """Everything under /v2o/ is served by the frozen V2 box (see frozen_box.py)."""
    return await frozen_box.proxy(path, request)


@app.get("/bot")
@app.get("/bot.html")
async def serve_bot():
    fp = os.path.join(frontend_path, 'bot.html')
    if os.path.exists(fp):
        return FileResponse(fp)
    raise HTTPException(404, "bot.html not found")


@app.get("/bot2")
@app.get("/bot2.html")
async def serve_bot_v2():
    fp = os.path.join(frontend_path, 'bot_v2.html')
    if os.path.exists(fp):
        return FileResponse(fp)
    raise HTTPException(404, "bot_v2.html not found")


@app.get("/health")
async def health():
    return {"status": "ok", "version": "5.0", "ts": int(time.time())}


@app.get("/api/features")
async def get_features():
    """Returns the feature registry so the frontend can render toggles.
    Single source of truth — frontend never hardcodes feature names."""
    return {"features": FEATURES_REGISTRY}


@app.get("/ollama/status")
async def ollama_status(url: str = "http://localhost:11434"):
    """Check if Ollama is running and list available models."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{url}/api/tags")
            if resp.status_code == 200:
                models = [m['name'] for m in resp.json().get('models', [])]
                return {"ok": True, "models": models, "url": url}
            return {"ok": False, "error": f"HTTP {resp.status_code}"}
    except httpx.ConnectError:
        return {"ok": False, "error": "Ollama not running. Start it with: ollama serve"}
    except Exception as e:
        return {"ok": False, "error": str(e)[:100]}


@app.post("/predict")
async def predict(req: PredictRequest):
    """Main prediction endpoint — orchestrates all 3 agents."""
    from config import OPENAI_API_KEY, DEEPSEEK_API_KEY
    # Use server-side keys as fallback if frontend didn't provide them
    # SECURITY: this endpoint is public. It used to fall back to the SERVER's keys, so anyone
    # who found the URL could spend the owner's DeepSeek/OpenAI credit. Off unless explicitly enabled.
    if os.environ.get('ALLOW_PUBLIC_PREDICT', '') == '1':
        if not req.api_key or len(req.api_key) < 10:
            req.api_key = OPENAI_API_KEY
        if not req.ds_key or len(req.ds_key) < 10:
            req.ds_key = DEEPSEEK_API_KEY
    if not req.api_key or len(req.api_key) < 10:
        raise HTTPException(400, "Predict mode needs your own API key in the request (the server's keys are not lent out). "
                                 "The trading bots do not use this endpoint.")
    start_time = time.time()
    worker = req.worker_url or WORKER_URL
    logs = []

    def slog(msg: str):
        logs.append({"ts": int((time.time() - start_time) * 1000), "msg": msg})
        print(f"  [{logs[-1]['ts']}ms] {msg}")

    try:
        return await _run_prediction(req, worker, start_time, logs, slog)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        total_ms = int((time.time() - start_time) * 1000)
        raise HTTPException(500, f"Prediction failed after {total_ms}ms: {str(e)[:200]}")


def build_risk_evidence(asset: str, ind: dict, mtf_data: dict, macro_data: dict,
                        fg_data: dict, onchain_data: dict, macro_context: dict,
                        is_crypto: bool) -> list:
    """V3: the Risk Officer's notes — direction-free FACTS handed to the judge
    BEFORE it rules. These replace the old confidence-subtracting gates."""
    ev = []
    try:
        is_open, why = _asset_tradeable_now(asset)
        if not is_open:
            ev.append(f"This market is CLOSED right now ({why}) — any position will freeze until it opens")
        macro = macro_data or {}
        vix = macro.get('vix', 0) or 0
        dxy = macro.get('dxy', 0) or 0
        if vix > 30:
            ev.append(f"VIX {vix:.1f} — high fear regime")
        elif vix > 0 and vix < 15:
            ev.append(f"VIX {vix:.1f} — complacent/calm regime")
        if dxy > 107:
            ev.append(f"DXY {dxy:.1f} — very strong dollar (risk-asset headwind)")
        fg_val = (fg_data or {}).get('value', 50) if is_crypto else 50      # it is a crypto index
        if fg_val < 25:
            ev.append(f"Fear&Greed {fg_val}/100 — extreme fear")
        elif fg_val > 75:
            ev.append(f"Fear&Greed {fg_val}/100 — extreme greed")
        if mtf_data:
            d = 'BULL' if mtf_data.get('daily_bull') else 'BEAR' if mtf_data.get('daily_bear') else 'NEUTRAL'
            h4 = 'BULL' if mtf_data.get('h4_bull') else 'BEAR' if mtf_data.get('h4_bear') else 'NEUTRAL'
            h1 = 'BULL' if mtf_data.get('h1_bull') else 'BEAR' if mtf_data.get('h1_bear') else 'NEUTRAL'
            ev.append(f"Higher timeframes: Daily {d}, 4H {h4}, 1H {h1}")
        if not ind.get('ich_bull') and not ind.get('ich_bear'):
            ev.append("Price INSIDE the Ichimoku cloud — structurally indecisive zone")
        hurst = ind.get('hurst_exp', 0.5)
        entropy = ind.get('entropy_ratio', 0.5)
        if entropy > 0.87 and 0.45 <= hurst <= 0.55:
            ev.append(f"Hurst {hurst:.2f} + entropy {entropy:.2f} — market statistically indistinguishable from noise right now")
        cmf = ind.get('cmf', 0)
        if abs(cmf) > 0.15:
            ev.append(f"CMF {cmf:+.2f} — strong money {'inflow' if cmf > 0 else 'outflow'}")
        if is_crypto and onchain_data:
            funding = onchain_data.get('funding_rate', 0) or 0
            if funding > 0.08:            # percent per 8 hours; 0.01 is the normal fee (was 0.0008, so it warned every time)
                ev.append(f"Funding rate {funding:.4f}% — longs are crowded (squeeze risk on BUY)")
            elif funding < -0.08:
                ev.append(f"Funding rate {funding:.4f}% — shorts are crowded (squeeze risk on SELL)")
        upcoming = (macro_context or {}).get('upcoming_events', [])
        soon = {(e['event_ts'], e['description']): e['hours_until'] for e in upcoming if e.get('impact_level') == 'high' and e.get('hours_until', 99) <= 24
                and str(e.get('event_type', '')) in (f'EARNINGS_{asset}', *([] if str(e.get('event_type', '')).startswith('EARNINGS_') else [str(e.get('event_type', ''))]))}
        if soon:                                # a dict, because the same event is stored again at every refresh
            ev.append('BIG NEWS AHEAD: ' + ', '.join(f"{name} in {h:.1f}h" for (_, name), h in sorted(soon.items())[:3]) + ' — prices can jump either way')
        # Correlated assets' recent calls this session
        rel_map = {'BTC': ['ETH', 'SOL'], 'ETH': ['BTC', 'SOL'], 'SOL': ['BTC', 'ETH'],
                   'AAPL': ['MSFT', 'SPY'], 'MSFT': ['AAPL', 'SPY'], 'NVDA': ['SPY', 'MSFT'],
                   'GOOGL': ['MSFT', 'SPY'], 'SPY': ['AAPL', 'MSFT', 'NVDA']}
        for rel in rel_map.get(asset, []):
            sess = _session_predictions.get(rel, [])
            if sess and (time.time() - sess[-1]['ts']) < 7200 and sess[-1]['direction'] in ('BUY', 'SELL'):
                ago = int((time.time() - sess[-1]['ts']) / 60)
                ev.append(f"Correlated asset {rel} was called {sess[-1]['direction']} {ago}min ago")
    except Exception as e:
        ev.append(f"(risk evidence partially unavailable: {str(e)[:60]})")
    return ev


async def _gather_data_safely(*coros):
    """asyncio.gather for the data layer, with failures contained per-feed.

    The data gather had no return_exceptions, so ONE raising fetch killed the
    whole prediction for that asset. Most of these functions catch internally
    and return {'available': False}, but not all of them do -- a SQLite
    "database is locked" under concurrent writes, or any schema drift, takes
    out the entire cycle for that asset rather than just the one feed.

    A failed feed becomes {'available': False, 'reason': ...} so every
    downstream `.get('available')` check behaves exactly as it would for a
    genuinely unavailable feed, and the failure is logged rather than silent.
    """
    results = await asyncio.gather(*coros, return_exceptions=True)
    out = []
    for i, r in enumerate(results):
        if isinstance(r, BaseException):
            print(f"⚠ data feed #{i} raised: {type(r).__name__}: {str(r)[:120]}")
            forensic_log.log_error('*', f'data_feed_{i}', f"{type(r).__name__}: {str(r)[:200]}")
            out.append({'available': False, 'reason': f'{type(r).__name__}: {str(r)[:80]}'})
        else:
            out.append(r)
    return out


async def _big_picture(asset: str, bars: list) -> list:
    """How far this asset and its whole market (SPY, for coins BTC) already moved: the judge never saw that NVDA was down 4.6%."""
    out = [f"{asset} {add_moves([], bars)}"] if bars else []
    lead = 'BTC' if get_asset_type(asset) == 'crypto' else 'SPY'
    if asset != lead:
        try:
            line = add_moves([], await asyncio.wait_for(fetch_candles(lead, '1h', 200), 15))
            if line:
                out.append(f"THE WHOLE MARKET ({lead}) {line}")
        except Exception as e:
            print(f"big picture: {type(e).__name__} {str(e)[:80]}")
    return out


async def _run_prediction(req, worker, start_time, logs, slog):
    """Internal prediction logic — separated so top-level can catch errors."""
    llm_gate.ASSET.set(getattr(req, 'asset', '') or '')   # so each AI call is logged against its coin

    version = int(getattr(req, 'pipeline_version', 2) or 2)
    slog(f"🚀 PREDICT {req.asset} {req.horizon}H [pipeline V{version}]")

    # ── Fetch candles ────────────────────────────────────────────────────
    iv = '15m' if req.horizon <= 1 else '1h' if req.horizon <= 8 else '4h' if req.horizon <= 72 else '1d'
    slog(f"📊 Fetching candles ({iv})...")
    candles = await fetch_candles(req.asset, iv, 300)
    if not candles:
        raise HTTPException(400, "Failed to fetch candle data")
    slog(f"✓ {len(candles)} candles loaded")

    # ── Compute indicators ───────────────────────────────────────────────
    slog("⚙️ Computing 30+ indicators...")
    ind = compute_indicators(candles)
    if not ind:
        raise HTTPException(400, "Insufficient candle data for indicators")

    # Add recent price list for display
    recent_prices = [c['close'] for c in candles[-8:]]
    slog(f"✓ Indicators: RSI={ind['rsi14']:.1f} MACD={'▲' if ind['macd_hist']>0 else '▼'} Regime={ind['regime']}")

    # ── Monte Carlo ──────────────────────────────────────────────────────
    is_crypto = req.asset in BINANCE_SYMBOLS
    mc = monte_carlo(ind['cur'], ind['atr'], req.horizon, is_crypto)
    slog(f"✓ Monte Carlo: median={mc['median']:.4f} probUp={mc['prob_up']*100:.0f}%")

    # ── Historical similarity ────────────────────────────────────────────
    state_vec = build_state_vector(ind)
    slog("🔍 Running similarity search...")
    similar = await similarity_search(req.asset, state_vec, 50)
    if similar:
        wins = sum(1 for s in similar if
                   (s.get('fwd_4h') or 0) > 0.2)
        slog(f"✓ Found {len(similar)} similar periods — {wins/len(similar)*100:.0f}% were up")

    # ── Fetch parallel data ──────────────────────────────────────────────
    slog("🌐 Fetching macro, on-chain, sentiment, correlation, cluster, SMC, orderbook, whales, funding, liquidations, order flow...")
    asset_type = 'crypto' if is_crypto else 'macro' if req.asset in ['GC=F','CL=F','SI=F'] else 'stock'
    (macro_data, fg_data, onchain_data, sentiment_data, macro_context, correlation_data,
     cluster_data, smc_data, orderbook_data, whale_data, options_data,
     funding_oi_data, liquidation_data, order_flow_data) = await _gather_data_safely(
        fetch_macro(), fetch_fear_greed(), fetch_onchain(req.asset),
        get_sentiment_snapshot(req.asset),
        get_macro_context(req.asset, req.horizon),
        get_correlation_summary(req.asset),
        _safe_assign_cluster(req.asset, ind),
        detect_smc(candles),
        get_orderbook_imbalance(req.asset),
        get_whale_activity(req.asset),
        get_options_sentiment(req.asset),
        get_funding_oi_combined(req.asset),
        get_liquidation_intel(req.asset, ind.get('cur', 0)),
        get_order_flow(req.asset),
    )
    smart_money_data = analyze_smart_money(candles)
    # V5: Volume Profile
    vp_data = compute_volume_profile(candles)
    vp_signal = volume_profile_signal(vp_data, ind.get('cur', 0)) if vp_data.get('available') else {}
    # V5: Tick engine micro-structure
    # async variant: falls back to OKX REST taker volume when the Binance
    # tick websocket is unreachable (451), instead of silently reporting
    # 'insufficient tick data' forever.
    tick_data = await get_micro_structure_async(req.asset)

    if funding_oi_data.get('available'):
        slog(f"✓ Funding/OI: bias={funding_oi_data.get('bias',0):+d} ({funding_oi_data.get('signal')})")
    if liquidation_data.get('available'):
        slog(f"✓ Liquidations: bias={liquidation_data.get('bias',0):+d} ({liquidation_data.get('signal')})")
    if order_flow_data.get('available'):
        slog(f"✓ Order flow: bias={order_flow_data.get('bias',0):+d} ({order_flow_data.get('signal')})")
    if vp_data.get('available'):
        slog(f"✓ Volume Profile: VPOC={vp_data.get('vpoc',0):.2f} VAH={vp_data.get('vah',0):.2f} VAL={vp_data.get('val',0):.2f}")
    if tick_data.get('available'):
        slog(f"✓ Tick engine: CVD={tick_data.get('cvd_pct',0):+.1f}% ({tick_data.get('signal')})")
    if sentiment_data.get('available'):
        slog(f"✓ Sentiment: score={sentiment_data.get('composite', 0):.2f}")
    if macro_context.get('warnings'):
        slog(f"⚠ Macro: {'; '.join(macro_context['warnings'][:2])}")
    if correlation_data.get('available'):
        slog(f"✓ Correlations loaded")
    if cluster_data.get('available'):
        slog(f"✓ Cluster #{cluster_data.get('cluster_id', '?')} ({cluster_data.get('members', 0)} members)")
    if smc_data.get('available'):
        slog(f"✓ SMC: bias={smc_data.get('bias')} OBs={len(smc_data.get('order_blocks',[]))} FVGs={len(smc_data.get('fair_value_gaps',[]))}")
    if orderbook_data.get('available'):
        slog(f"✓ Orderbook: imbalance={orderbook_data.get('imbalance_ratio',0):+.3f} ({orderbook_data.get('bias')})")
    if whale_data.get('available'):
        slog(f"✓ Whale flow: net={whale_data.get('net_flow',0):,.0f} USD ({whale_data.get('bias')})")
    if options_data.get('available'):
        slog(f"✓ Options: P/C={options_data.get('put_call_ratio',0):.2f} max_pain={options_data.get('max_pain',0):.2f}")
    if smart_money_data.get('available'):
        slog(f"✓ Smart Money: SMI={smart_money_data.get('smart_money_index',0):+.4f} ({smart_money_data.get('bias')})")

    # ── Fetch news ───────────────────────────────────────────────────────
    slog("📰 Fetching news from 10+ sources...")
    articles = await fetch_asset_news(req.asset, ASSET_NAMES.get(req.asset, req.asset), asset_type)
    slog(f"✓ {len(articles)} headlines collected")

    # EFFICIENT mode: if this asset's headline set is identical to the last
    # cycle's (same headlines, order ignored) and no breaking-news wake is in
    # play, reuse the previous filter + news reading instead of paying for the
    # same analysis twice. Reuse expires after 100 minutes.
    _reuse_on = (llm_gate.MODE.get() in ('full', 'efficient') and version >= 3
                 and not getattr(req, 'breaking_context', None))
    _reuse_key = (req.asset, llm_gate.MODE.get())   # FULL and EFFICIENT never share a cached reading
    _news_sig = hash(tuple(sorted(str(a.get('headline', '')) for a in articles if a.get('own', True))))     # only news about this asset asks for a new reading
    _reuse = _news_reuse.get(_reuse_key) if _reuse_on else None
    if _reuse and _reuse['sig'] == _news_sig and time.time() - _reuse['ts'] < 6000:
        articles = _reuse['articles']
        _reused_news = dict(_reuse['result'])
        slog("♻ headlines unchanged since last cycle — reusing the news analysis (0 tokens)")
        llm_gate._bucket(llm_gate.BOOK.get(), llm_gate.MODE.get(), 'news_reused')['calls'] += 1
    else:
        _reused_news = None
        headline_keep = 20 if version >= 3 else 8
        if len(articles) > headline_keep:
            slog("🤖 AI filtering headlines...")
            articles = await filter_headlines_ai(articles, req.asset, ASSET_NAMES.get(req.asset, req.asset),
                                                  req.api_key, req.ds_key, keep=headline_keep)
    slog(f"✓ {len(articles)} headlines after AI filter")

    # BLINDED (was: raw news brief fed to quant pre-analysis). An agent that
    # reads the other's read before forming its own isn't an independent voice
    # -- it's anchored. Quant now forms its view from indicators alone; the
    # judge is where the two independent reads get weighed against each other.
    news_brief = ""

    # Get DB sentiment memory
    db_news = await get_news_history(req.asset, 24)
    db_sentiment = None
    if db_news:
        avg_24h = sum(r.get('avg_sentiment', 0) for r in db_news) / len(db_news)
        if len(db_news) >= 2:
            trend = db_news[-1].get('avg_sentiment', 0) - db_news[0].get('avg_sentiment', 0)
        else:
            trend = 0
        db_sentiment = {'hours': len(db_news), 'avg_24h': avg_24h, 'trend': trend}
        slog(f"✓ Sentiment memory: {len(db_news)}h history, avg={avg_24h:+.2f}, trend={trend:+.3f}")

    # ── MTF: 1H + 4H + Daily context ──────────────────────────────────
    slog("📅 Fetching MTF trend context (1H + 4H + Daily)...")
    # compute_indicators needs 60 finished candles. 32 and 60 (minus the open one) were too few, so this never said a word. V2 stays as it was.
    n_d, n_h = (200, 200) if version >= 3 else (32, 60)
    daily_candles, h4_candles, h1_candles = await asyncio.gather(
        fetch_candles(req.asset, '1d', n_d),
        fetch_candles(req.asset, '4h', n_h),
        fetch_candles(req.asset, '1h', n_h),
    )
    mtf_data = {}
    if daily_candles and len(daily_candles) >= 20:
        dc = daily_candles[:-1]
        daily_ind = compute_indicators(dc)
        if daily_ind:
            mtf_data = {
                'daily_macd_hist': daily_ind['macd_hist'],
                'daily_dist_e20': daily_ind['dist_e20'],
                'daily_bull': daily_ind['dist_e20'] > 1 and daily_ind['macd_hist'] > 0,
                'daily_bear': daily_ind['dist_e20'] < -1 and daily_ind['macd_hist'] < 0,
            }
            slog(f"✓ Daily: {'BULL' if mtf_data['daily_bull'] else 'BEAR' if mtf_data['daily_bear'] else 'NEUTRAL'}")
    if h4_candles and len(h4_candles) >= 20:
        h4c = h4_candles[:-1]
        h4_ind = compute_indicators(h4c)
        if h4_ind:
            mtf_data['h4_macd_hist'] = h4_ind['macd_hist']
            mtf_data['h4_dist_e20'] = h4_ind['dist_e20']
            mtf_data['h4_bull'] = h4_ind['dist_e20'] > 0.5 and h4_ind['macd_hist'] > 0
            mtf_data['h4_bear'] = h4_ind['dist_e20'] < -0.5 and h4_ind['macd_hist'] < 0
            mtf_data['h4_rsi'] = h4_ind['rsi14']
            slog(f"✓ 4H: {'BULL' if mtf_data['h4_bull'] else 'BEAR' if mtf_data['h4_bear'] else 'NEUTRAL'} RSI={h4_ind['rsi14']:.1f}")
    if h1_candles and len(h1_candles) >= 20:
        h1c = h1_candles[:-1]
        h1_ind = compute_indicators(h1c)
        if h1_ind:
            mtf_data['h1_macd_hist'] = h1_ind['macd_hist']
            mtf_data['h1_dist_e20'] = h1_ind['dist_e20']
            mtf_data['h1_bull'] = h1_ind['dist_e20'] > 0.3 and h1_ind['macd_hist'] > 0
            mtf_data['h1_bear'] = h1_ind['dist_e20'] < -0.3 and h1_ind['macd_hist'] < 0
            mtf_data['h1_rsi'] = h1_ind['rsi14']
            slog(f"✓ 1H: {'BULL' if mtf_data['h1_bull'] else 'BEAR' if mtf_data['h1_bear'] else 'NEUTRAL'} RSI={h1_ind['rsi14']:.1f}")

    # ── ML Ensemble (per-asset, trained on real 2y history by ml_trainer) ──
    ml_result = await asyncio.to_thread(predict_ensemble, ind, asset=req.asset)   # beside the app: the first use loads the model for seconds
    if ml_result.get('available'):
        cv = ml_result.get('cv_accuracy')
        cv_txt = f"{cv}% real out-of-sample" if cv is not None else "accuracy n/a"
        slog(f"✓ ML[{req.asset}]: score={ml_result.get('score', 0):.1f} ({cv_txt}, "
             f"n={ml_result.get('n_train',0)}, agree={ml_result.get('agreement', False)})")
    else:
        slog("⚠ ML ensemble: no per-asset model yet (train via /ml/train-historical)")

    # ── Agent 1: Quant (DeepSeek V4 primary, GPT-4o-mini fallback) ─────
    quant_model_label = 'DeepSeek V4' if req.ds_key else 'GPT-4o-mini'
    slog(f"📐 Agent 1 (Quant/{quant_model_label}) analyzing...")
    if version >= 3:
        quant_prompt = build_quant_prompt_v3(req.asset, ind, mc, req.horizon,
                                              cluster_data=cluster_data, correlation_data=correlation_data,
                                              bot_mode=getattr(req, 'bot_mode', False),
                                              news_brief=news_brief)
    else:
        quant_prompt = build_quant_prompt(req.asset, ind, mc, req.horizon,
                                           cluster_data=cluster_data, correlation_data=correlation_data,
                                           bot_mode=getattr(req, 'bot_mode', False))
    quant_result = await run_quant_agent(req.asset, ind, mc, req.horizon, quant_prompt, req.api_key, ds_key=req.ds_key or '')
    slog(f"✓ Quant[{quant_result.get('_quant_model','?')}]: {quant_result.get('direction')} {quant_result.get('confidence')}% — {quant_result.get('reasoning','')[:60]}")
    # QUORUM RULE: the quant agent has gone silently dead for entire runs
    # twice now, invisible on the dashboard, only found by reading the
    # exported forensic log after the fact. This flag now travels with the
    # response so the cycle summary (what the dashboard actually shows)
    # says it plainly, and the V3 blend below applies a real penalty instead
    # of quietly running the judge on 2 of 3 voices as if nothing happened.
    quant_dead = not quant_result.get('_quant_model')
    if quant_dead:
        slog(f"⚠⚠ QUANT AGENT FAILED — no LLM reachable (bad key / no credit?): {quant_result.get('reasoning','')[:90]}")

    # ── Bayesian + 4-way confidence blending ────────────────────────────
    rated_preds = await get_predictions(req.asset, 200)
    raw_ai_conf = quant_result.get('confidence', 50)
    bayes_conf = bayesian_confidence(rated_preds, req.asset, req.horizon, raw_ai_conf)
    ml_conf = ml_result.get('score', 50) if ml_result['available'] else None
    cluster_conf = cluster_data.get('win_rate_4h') if cluster_data.get('available') else None

    # A3: Regime-adaptive weights — adjust blending based on market regime
    regime = ind.get('regime', 'NEUTRAL')
    hurst = ind.get('hurst_exp', 0.5)
    regime_ml_boost = 0.0
    if regime == 'TRENDING' and hurst > 0.55:
        regime_ml_boost = 0.05
    elif regime in ('RANGING', 'LOW_VOLATILITY') and hurst < 0.45:
        regime_ml_boost = 0.03
    elif regime == 'HIGH_VOLATILITY':
        regime_ml_boost = -0.05

    if version >= 3:
        # V3: the analyst's own confidence goes UNTOUCHED to the judge.
        # The numbers (ML/cluster/Bayes) join AFTER the ruling — 50% judge, 50% numbers.
        slog(f"✓ V3: quant keeps raw {raw_ai_conf}% (Bayes={bayes_conf:.0f} ML={ml_conf or 'N/A'} Cluster={cluster_conf or 'N/A'} join after the ruling)")
    else:
        if ml_conf is not None and cluster_conf is not None:
            ml_w = 0.45 + regime_ml_boost
            blended_conf = raw_ai_conf * 0.15 + bayes_conf * 0.20 + ml_conf * ml_w + cluster_conf * (0.20 - regime_ml_boost)
        elif ml_conf is not None:
            ml_w = 0.55 + regime_ml_boost
            blended_conf = raw_ai_conf * (0.20 - regime_ml_boost) + bayes_conf * 0.25 + ml_conf * ml_w
        elif cluster_conf is not None:
            blended_conf = raw_ai_conf * 0.35 + bayes_conf * 0.35 + cluster_conf * 0.30
        else:
            blended_conf = raw_ai_conf * 0.55 + bayes_conf * 0.45
        quant_result['confidence'] = round(blended_conf)
        slog(f"✓ Blended: AI={raw_ai_conf}% Bayes={bayes_conf:.0f}% ML={ml_conf or 'N/A'} Cluster={cluster_conf or 'N/A'} → {quant_result['confidence']}%")

    # ── Smart-money intelligence (V3): insiders, politicians, options flow,
    # dark pool, top traders — THE EYES. Degrades gracefully without keys.
    smi_data = {}
    smi_ctx = ""
    if version >= 3:
        try:
            smi_data = await asyncio.wait_for(get_smart_money_score(req.asset), timeout=25)
            flags = "; ".join((smi_data.get('high_quality_flags') or [])[:3])
            smi_ctx = (f"score {smi_data.get('score', 0)}/100, direction {smi_data.get('direction', 'neutral')}, "
                       f"confirmed by 3+ sources: {smi_data.get('confirmed', False)}, "
                       f"data completeness {smi_data.get('data_completeness', 0)}%")
            if smi_data.get('top_signal'):
                smi_ctx += f" | top signal: {smi_data['top_signal']}"
            if flags:
                smi_ctx += f" | flags: {flags}"
            slog(f"🕵️ Smart-money intel: {smi_data.get('direction')} {smi_data.get('score')}/100 "
                 f"(confirmed={smi_data.get('confirmed')}, data={smi_data.get('data_completeness')}%)")
        except Exception as e:
            smi_data = {}
            slog(f"⚠ Smart-money intel unavailable this cycle: {str(e)[:60]}")

    # ── Agent 2: News ────────────────────────────────────────────────────
    slog(f"📰 Agent 2 (News/{'DeepSeek V4' if req.ds_key else 'GPT-4o-mini'}) analyzing...")
    # BLINDED (was: quant's direction+reasoning fed to news pre-analysis) --
    # same anchoring problem in the other direction. News now forms its read
    # from headlines alone.
    quant_brief = ""
    if _reused_news is not None:
        news_result = _reused_news
    else:
        price_line = add_moves(articles, sorted((h1_candles or [])[:-1] + candles, key=lambda c: c.get('time') or 0))
        news_result = await run_news_agent(
            req.asset, ASSET_NAMES.get(req.asset, req.asset), asset_type,
            articles, macro_data, onchain_data, fg_data, {},
            req.horizon, req.api_key, req.ds_key, db_sentiment,
            quant_brief=quant_brief, version=version,
            smart_money_ctx=smi_ctx,
            breaking_context=getattr(req, 'breaking_context', None) or '', price_line=price_line,
        )
        if (_reuse_on and news_result.get('sentiment') in ('bullish', 'bearish', 'neutral')
                and news_result.get('reasoning') and 'error' not in str(news_result.get('reasoning', '')).lower()[:40]):
            _news_reuse[_reuse_key] = {'sig': _news_sig, 'ts': time.time(),
                                      'articles': articles, 'result': dict(news_result)}
    slog(f"✓ News: {news_result.get('sentiment')} ({news_result.get('sentiment_score',0):+d}) — {news_result.get('reasoning','')[:60]}")

    # ── Agent 3: Decision (R1 / V4 / LOCAL) ────────────────────────────
    use_local = bool(req.use_local)
    use_r1 = bool(req.ds_key) and (req.use_r1 is not False) and not use_local
    model_name = 'LOCAL' if use_local else ('R1' if use_r1 else ('V4' if req.ds_key else 'GPT-4o'))
    slog(f"🧠 Agent 3 ({model_name}) making final decision...")

    # Feature: trade_history — inject recent W/L track record into AI prompt
    features_applied = []
    features_skipped = []
    recent_trades_ctx = ""
    if feature_enabled(req.features, 'trade_history'):
        lessons = _trade_lessons.get(req.asset, [])
        if lessons:
            recent = lessons[-5:]
            wins = sum(1 for l in recent if l['was_correct'])
            losses = len(recent) - wins
            lines = []
            for l in recent:
                ago = int((time.time() - l['ts']) / 60)
                status = "WIN" if l['was_correct'] else "LOSS"
                lines.append(f"  {l['direction']} {ago}min ago → {status} ({l['pnl_pct']:+.2f}%) closed via {l['reason']}")
            recent_trades_ctx = f"""
YOUR RECENT TRACK RECORD ON {req.asset} (last {len(recent)} trades):
Record: {wins}W {losses}L
{chr(10).join(lines)}
NOTE: This is factual history. Do NOT blindly repeat your last direction — evaluate the CURRENT signals independently. If your last 3 calls were all BUY but indicators now say SELL, follow the indicators."""
            slog(f"📜 [trade_history] Loaded {len(recent)} lessons for {req.asset} ({wins}W {losses}L)")
        else:
            slog(f"📜 [trade_history] No lessons yet for {req.asset}")
        features_applied.append('trade_history')
    else:
        slog("⏭ [trade_history] Skipped (disabled)")
        features_skipped.append('trade_history')

    # V3: the Risk Officer's notes — facts handed to the judge BEFORE it rules
    risk_evidence = None
    if version >= 3:
        risk_evidence = build_risk_evidence(req.asset, ind, mtf_data, macro_data,
                                            fg_data, onchain_data, macro_context,
                                            is_crypto)
        risk_evidence = await _big_picture(req.asset, sorted((h1_candles or [])[:-1] + candles, key=lambda c: c.get('time') or 0)) + risk_evidence
        if getattr(req, 'breaking_context', None):
            risk_evidence.insert(0, f"⚡ BREAKING (sentry woke the desk early): {req.breaking_context}. "
                                    f"Something moved outside normal noise — decide if it is a real catalyst or a fakeout.")
        if smi_data and smi_data.get('direction') not in (None, '', 'neutral'):
            sm_line = (f"SMART MONEY is {smi_data['direction'].upper()} (score {smi_data.get('score', 0)}/100"
                       + (", CONFIRMED by 3+ independent sources" if smi_data.get('confirmed') else "") + ")")
            for fl in (smi_data.get('high_quality_flags') or [])[:2]:
                sm_line += f"; {fl}"
            risk_evidence.append(sm_line)
        slog(f"📋 Risk Officer's notes: {len(risk_evidence)} facts for the judge")

    # V6: Per-asset humility memory — judge sees its own track record
    humility_ctx = _get_humility_context(req.asset)
    if humility_ctx:
        recent_trades_ctx = humility_ctx + "\n" + recent_trades_ctx if recent_trades_ctx else humility_ctx

    # Judge ensemble — 3 votes with GENUINELY DIFFERENT framings (bull/bear/
    # neutral), not the same prompt resampled 3x. Running one prompt through
    # one model three times measures sampling temperature, not disagreement --
    # it can't produce a real conviction signal because there's no independent
    # error to cancel out. Forcing one run to steelman the bull case and
    # another to steelman the bear case means unanimity across them is a real,
    # rare event: the machine tried hard to argue against itself and failed.
    # THAT'S the high-confidence trigger -- not a bigger number, a rarer one.
    if version >= 3 and (not getattr(req, 'shadow', False) or getattr(req, 'ensemble_shadow', False)):
        ensemble_results = []
        for _framing in ('bull', 'bear', 'neutral'):
            _vote = await run_decision_agent(
                req.asset, ind, req.horizon, quant_result, news_result,
                mtf_data, mc, similar, req.ds_key or '', req.api_key, use_r1,
                ml_result=ml_result,
                use_local=use_local,
                local_url=req.local_url or "http://localhost:11434",
                local_model=req.local_model or "qwen2.5:7b",
                recent_trades_ctx=recent_trades_ctx,
                risk_evidence=risk_evidence,
                bot_mode=getattr(req, 'bot_mode', False),
                version=version,
                framing=_framing,
            )
            ensemble_results.append(_vote)
        buy_votes = sum(1 for r in ensemble_results if r.get('decision') == 'BUY')
        sell_votes = sum(1 for r in ensemble_results if r.get('decision') == 'SELL')
        genuine_unanimity = (buy_votes == 3 or sell_votes == 3)
        if buy_votes >= 2:
            decision = max([r for r in ensemble_results if r.get('decision') == 'BUY'],
                          key=lambda r: r.get('confidence', 0))
            decision['_ensemble'] = f"BUY {buy_votes}/3 votes (bull/bear/neutral framings)"
        elif sell_votes >= 2:
            decision = max([r for r in ensemble_results if r.get('decision') == 'SELL'],
                          key=lambda r: r.get('confidence', 0))
            decision['_ensemble'] = f"SELL {sell_votes}/3 votes (bull/bear/neutral framings)"
        else:
            decision = max(ensemble_results, key=lambda r: r.get('confidence', 0))
            decision['_ensemble'] = "split vote (bull/bear/neutral disagree) — highest confidence wins"
        # ── CONFIDENCE FROM AGREEMENT, not from averaging ──────────────
        # The old line averaged confidence across all three framings. That
        # threw away the one thing adversarial framing exists to measure.
        # Worked example of the bug:
        #   unanimous  BUY 72 / BUY 70 / BUY 68          -> avg 70
        #   total split BUY 92 / SELL 40 / BUY 78        -> avg 70
        # Identical output, opposite meaning. And a WEAK unanimous read
        # (55/52/54 -> 54) scored BELOW a total disagreement. The number the
        # rest of the system gates on was uncorrelated with whether the
        # machine actually agreed with itself.
        #
        # Correct construction: take the mean confidence of the votes that
        # AGREED with the winning direction, then scale by how much of the
        # bench agreed. Unanimity keeps its full conviction; a split is
        # explicitly penalised, because a split IS low conviction.
        # Construction: SIGNED MEAN across the three framings. A framing that
        # agrees with the ruling contributes +its confidence; a framing that
        # opposes contributes -its confidence. Dissent therefore genuinely
        # subtracts instead of being averaged away.
        #
        # A flat "multiply by 0.85 if only 2 of 3 agreed" does NOT work here.
        # Worked example: split BUY 92 / SELL 40 / BUY 78 has agreeing votes
        # averaging 85, and 85 * 0.85 = 72.2 -- HIGHER than a genuinely
        # unanimous 72/70/68 (= 70). Of course the bull-framed run said 92:
        # it was instructed to steelman the bull case. A bear framing strong
        # enough to flip all the way to SELL is maximum disagreement, not
        # conviction, and a multiplier cannot express that.
        #
        # Signed mean gives, for the same inputs:
        #   unanimous 72/70/68      -> 70.0
        #   split     92/-40/78     -> 43.3
        #   2 of 3    70/-55/66     -> 27.0
        #   unanimous 90/88/92      -> 90.0
        # which is the ordering the adversarial-framing design intends:
        # unanimity across framings is the rare real conviction signal.
        _win_dir = decision.get('decision')
        _signed = [
            (r.get('confidence', 50) if r.get('decision') == _win_dir
             else -r.get('confidence', 50))
            for r in ensemble_results
        ]
        _n_agree = sum(1 for r in ensemble_results if r.get('decision') == _win_dir)
        decision['confidence'] = int(round(max(0, min(100, sum(_signed) / 3))))
        decision['_judge_agreement'] = f"{_n_agree}/3"
        decision['_judge_signed_votes'] = _signed
        decision['_genuine_unanimity'] = genuine_unanimity
        # Full per-framing votes -- WHY the judge ruled the way it did, not just
        # the summary count. Each framing steelmanned a different case; this is
        # the actual reasoning trace, not a "2/3 voted BUY" headline.
        decision['_judge_votes'] = [
            {"framing": f, "decision": r.get('decision'), "confidence": r.get('confidence'),
             "primary_reason": r.get('primary_reason'), "insight": r.get('insight'),
             "flip_trigger": r.get('flip_trigger')}
            for f, r in zip(('bull', 'bear', 'neutral'), ensemble_results)
        ]
        if genuine_unanimity:
            slog(f"⭐ GENUINE UNANIMITY: bull-framed, bear-framed, AND neutral-framed runs all landed on {decision.get('decision')} — rare, real conviction signal")
        slog(f"✓ Judge ensemble: {decision.get('_ensemble')} → {decision.get('decision')} {decision['confidence']}%")
    else:
        decision = await run_decision_agent(
            req.asset, ind, req.horizon, quant_result, news_result,
            mtf_data, mc, similar, req.ds_key or '', req.api_key, use_r1,
            ml_result=ml_result,
            use_local=use_local,
            local_url=req.local_url or "http://localhost:11434",
            local_model=req.local_model or "qwen2.5:7b",
            recent_trades_ctx=recent_trades_ctx,
            risk_evidence=risk_evidence,
            bot_mode=getattr(req, 'bot_mode', False),
            version=version,
        )
    model_used = decision.get('_model', 'unknown')
    slog(f"✓ Decision: {decision.get('decision')} {decision.get('confidence')}% [{model_used}]")
    if model_used == 'gpt-4o' and decision.get('_r1_error'):
        slog(f"⚠ R1 fallback reason: {decision['_r1_error']}")
    if model_used == 'error':
        slog(f"⚠⚠ DECISION AGENT FAILED — every LLM errored (check API keys/credit): {(decision.get('insight') or '')[:120]}")

    # ── V4 ML OVERRIDE: Only when ML is VERY confident ──────────────────
    # (V3 pipeline: the judge's ruling is FINAL — ML is a witness, never an override)
    if version < 3 and ml_result.get('available'):
        ml_score = ml_result.get('score', 50)
        ml_dir = 'BUY' if ml_score > 62 else 'SELL' if ml_score < 38 else None
        ai_dir = decision.get('decision')

        if ml_dir and ai_dir != ml_dir:
            if ml_score > 68 or ml_score < 32:
                slog(f"🔄 ML OVERRIDE: ML says {ml_dir} ({ml_score:.1f}%) but AI said {ai_dir} — forcing ML direction")
                decision['_original_decision'] = ai_dir
                decision['decision'] = ml_dir
                decision['confidence'] = max(decision.get('confidence', 50), int(ml_score if ml_dir == 'BUY' else 100 - ml_score))
            elif ai_dir == 'NO_TRADE' and ml_dir and (ml_score > 70 or ml_score < 30):
                slog(f"🔄 ML activates trade: ML says {ml_dir} ({ml_score:.1f}%) — overriding NO_TRADE (very high ML confidence)")
                decision['_original_decision'] = 'NO_TRADE'
                decision['decision'] = ml_dir
                decision['confidence'] = max(decision.get('confidence', 55), int(ml_score if ml_dir == 'BUY' else 100 - ml_score))
            elif ai_dir == 'NO_TRADE':
                slog(f"ML suggests {ml_dir} ({ml_score:.1f}%) but not strong enough to override NO_TRADE (need >70%)")

    # ── A6: Session Intelligence — track recent predictions per asset ────
    recent_session = _session_predictions.get(req.asset, [])
    if recent_session:
        last = recent_session[-1]
        if last['direction'] != 'NO_TRADE' and decision.get('decision') != 'NO_TRADE':
            if last['direction'] != decision.get('decision') and (time.time() - last['ts']) < 3600:
                slog(f"⚠ Session flip: was {last['direction']} {int(time.time()-last['ts'])}s ago, now {decision['decision']}")

    # ── A8: Cross-prediction contradiction check ─────────────────────────
    corr_assets = {'BTC': ['ETH', 'SOL'], 'ETH': ['BTC', 'SOL'], 'SOL': ['BTC', 'ETH'],
                   'AAPL': ['MSFT', 'GOOGL', 'SPY'], 'MSFT': ['AAPL', 'GOOGL', 'SPY'],
                   'GOOGL': ['AAPL', 'MSFT', 'SPY'], 'NVDA': ['SPY', 'MSFT'],
                   'SPY': ['AAPL', 'MSFT', 'NVDA', 'GOOGL']}
    related = corr_assets.get(req.asset, [])
    contradictions = 0
    for rel_asset in related:
        rel_session = _session_predictions.get(rel_asset, [])
        if rel_session and (time.time() - rel_session[-1]['ts']) < 7200:
            rel_dir = rel_session[-1]['direction']
            cur_dir = decision.get('decision')
            if (rel_dir == 'BUY' and cur_dir == 'SELL') or (rel_dir == 'SELL' and cur_dir == 'BUY'):
                contradictions += 1
    if contradictions >= 2 and decision.get('decision') != 'NO_TRADE':
        if version >= 3:
            slog(f"⚠ Cross-prediction contradiction noted: {contradictions} correlated assets disagree (V3: fact only, judge already saw correlations)")
        else:
            old_conf = decision.get('confidence', 50)
            decision['confidence'] = max(0, old_conf - 10)
            slog(f"⚠ Cross-prediction contradiction: {contradictions} correlated assets disagree — confidence {old_conf}% → {decision['confidence']}%")

    # ── CONSOLIDATED GATE SYSTEM ──────────────────────────────────────────
    # Instead of 24 sequential penalties that stack to -80%, collect all
    # signals and apply a SINGLE capped adjustment. Max total penalty: -25%.
    # This prevents confidence death-by-a-thousand-cuts.
    gate_reason = None
    gate_penalties = []   # (name, penalty_amount)
    gate_boosts = []      # (name, boost_amount)
    gate_kill = None      # if set, force NO_TRADE with this reason

    from datetime import datetime, timedelta, timezone
    riyadh_tz = timezone(timedelta(hours=3))
    now_riyadh = datetime.now(riyadh_tz)

    d_dir = decision.get('decision', '')

    # --- Collect gate signals (don't apply yet) ---

    # WEEKEND + MARKET HOURS (stocks only)
    if get_asset_type(req.asset) == 'stock':
        if now_riyadh.weekday() in (5, 6):
            gate_penalties.append(('weekend', 12))
        riyadh_hour = now_riyadh.hour + now_riyadh.minute / 60.0
        if riyadh_hour < 16.5 or riyadh_hour >= 23.0:
            gate_penalties.append(('market_closed', 8))

    # MACRO VIX+DXY extreme
    if d_dir != 'NO_TRADE':
        macro = macro_data or {}
        if macro.get('vix', 0) > 30 and macro.get('dxy', 0) > 107 and d_dir == 'BUY':
            gate_penalties.append(('macro_bear_extreme', 15))
        if macro.get('vix', 0) < 15 and macro.get('dxy', 0) < 100 and d_dir == 'SELL':
            gate_penalties.append(('macro_bull_extreme', 15))

    # MACRO BEAR/BULL CONFLUENCE — only kills trade if 5/5 signals agree
    if d_dir != 'NO_TRADE':
        fg_val = fg_data.get('value', 50)
        news_score = news_result.get('sentiment_score', 0)
        bear_signals = [ind['macd_hist'] < 0, ind['dist_e20'] < 0,
                        (macro_data.get('vix') or 0) > 18, news_score < 0, fg_val < 40]
        bull_signals = [ind['macd_hist'] > 0, ind['dist_e20'] > 0,
                        (macro_data.get('vix') or 0) < 15, news_score > 0, fg_val > 60]
        bear_count = sum(bear_signals)
        bull_count = sum(bull_signals)
        if bear_count >= 5 and d_dir == 'BUY':
            gate_kill = f"MACRO BEAR GATE — {bear_count}/5 bearish signals vs BUY"
        elif bull_count >= 5 and d_dir == 'SELL':
            gate_kill = f"MACRO BULL GATE — {bull_count}/5 bullish signals vs SELL"
        elif bear_count >= 4 and d_dir == 'BUY':
            gate_penalties.append(('macro_bear', 10))
        elif bull_count >= 4 and d_dir == 'SELL':
            gate_penalties.append(('macro_bull', 10))

    # MTF COUNTER-TREND — 1H + 4H + Daily alignment check
    if d_dir != 'NO_TRADE' and mtf_data:
        h1_opposes = (mtf_data.get('h1_bear') and d_dir == 'BUY') or \
                     (mtf_data.get('h1_bull') and d_dir == 'SELL')
        h4_opposes = (mtf_data.get('h4_bear') and d_dir == 'BUY') or \
                     (mtf_data.get('h4_bull') and d_dir == 'SELL')
        daily_opposes = (mtf_data.get('daily_bear') and d_dir == 'BUY') or \
                        (mtf_data.get('daily_bull') and d_dir == 'SELL')
        oppose_count = sum([h1_opposes, h4_opposes, daily_opposes])
        if oppose_count >= 2:
            gate_kill = f"MTF rejection — {oppose_count}/3 timeframes (1H+4H+Daily) oppose {d_dir}"
        elif daily_opposes:
            gate_penalties.append(('counter_trend_daily', 8))
        elif h4_opposes:
            gate_penalties.append(('counter_trend_4h', 5))
        elif h1_opposes:
            gate_penalties.append(('counter_trend_1h', 3))

    # ICHIMOKU CLOUD — only kill if confidence already very low
    if d_dir != 'NO_TRADE':
        inside_cloud = not ind.get('ich_bull') and not ind.get('ich_bear')
        if inside_cloud and decision.get('confidence', 0) < 52:
            gate_kill = f"Ichimoku inside cloud + very low confluence ({decision.get('confidence', 0)}%)"
        elif inside_cloud:
            gate_penalties.append(('ichimoku_cloud', 5))

    # VWAP
    if d_dir == 'BUY' and ind.get('dist_vwap', 0) < 0:
        gate_penalties.append(('vwap_below', 5))

    # HURST RANDOM WALK
    hurst = ind.get('hurst_exp', 0.5)
    if 0.45 <= hurst <= 0.55:
        gate_penalties.append(('hurst_random', 5))

    # ENTROPY
    entropy = ind.get('entropy_ratio', 0.5)
    if entropy > 0.9:
        gate_penalties.append(('entropy_noise', 5))

    # FUNDING RATE EXTREME (crypto only)
    # UNIT BUG (fixed): onchain_data['funding_rate'] is a PERCENT (rate*100),
    # but this compared it against 0.0008, which is the FRACTION form of
    # 0.08%. The gate therefore fired whenever funding exceeded 0.0008
    # PERCENT (8e-06 as a fraction) -- i.e. on essentially every crypto BUY,
    # since perp funding is normally slightly positive. That applied a
    # standing -8 confidence penalty to crypto longs.
    # Prefer the percentile when the feed supplies it: "extreme" means
    # extreme for this asset right now, not a constant borrowed from
    # another venue's scale.
    if d_dir == 'BUY' and is_crypto and onchain_data:
        f_pctl = onchain_data.get('funding_percentile')
        f_pct = onchain_data.get('funding_rate', 0) or 0   # percent units
        crowded = (f_pctl >= 90) if f_pctl is not None else (f_pct > 0.08)
        if crowded:
            gate_penalties.append(('funding_extreme', 8))

    # AGENT CONFLICT — quant vs news disagree
    q_dir = quant_result.get('direction', '').upper()
    n_sent = news_result.get('sentiment', '').upper()
    agents_disagree = (q_dir == 'BUY' and n_sent == 'BEARISH') or (q_dir == 'SELL' and n_sent == 'BULLISH')
    if agents_disagree and d_dir != 'NO_TRADE':
        gate_penalties.append(('agent_conflict', 5))

    # CMF CONTRADICTION
    cmf = ind.get('cmf', 0)
    if d_dir != 'NO_TRADE':
        if (d_dir == 'BUY' and cmf < -0.15) or (d_dir == 'SELL' and cmf > 0.15):
            gate_penalties.append(('cmf_contradiction', 5))

    # OBV DIVERGENCE
    obv_slope = ind.get('obv_slope', 0)
    if d_dir != 'NO_TRADE':
        if (d_dir == 'BUY' and obv_slope < -0.15) or (d_dir == 'SELL' and obv_slope > 0.15):
            gate_penalties.append(('obv_divergence', 5))

    # VOLUME CONFIRMATION (feature-gated)
    if feature_enabled(req.features, 'volume_confirm'):
        if d_dir != 'NO_TRADE':
            vol_z = ind.get('vol_zscore', 0)
            vol_pct = ind.get('vol_percentile', 50)
            obv_s = ind.get('obv_slope', 0)
            vol_problems = []
            if vol_pct < 25:
                vol_problems.append('low_volume')
            if (d_dir == 'BUY' and obv_s < -0.05) or (d_dir == 'SELL' and obv_s > 0.05):
                vol_problems.append('obv_opposes')
            if vol_z < -0.5:
                vol_problems.append('below_avg')
            if len(vol_problems) >= 2:
                gate_penalties.append(('volume_unconfirmed', 7))
                slog(f"📉 [volume_confirm] Volume does NOT confirm {d_dir}: {', '.join(vol_problems)} → -7 penalty")
            elif vol_problems:
                gate_penalties.append(('volume_weak', 3))
                slog(f"📉 [volume_confirm] Weak volume for {d_dir}: {', '.join(vol_problems)} → -3 penalty")
            else:
                slog(f"📈 [volume_confirm] Volume confirms {d_dir}: z={vol_z:.1f} pct={vol_pct:.0f} obv={obv_s:+.2f}")
        features_applied.append('volume_confirm')
    else:
        slog("⏭ [volume_confirm] Skipped (disabled)")
        features_skipped.append('volume_confirm')

    # ML DISAGREEMENT
    if d_dir != 'NO_TRADE' and ml_result.get('available'):
        ml_score = ml_result.get('score', 50)
        ml_says_up = ml_score > 58
        ml_says_down = ml_score < 42
        if (d_dir == 'BUY' and ml_says_down) or (d_dir == 'SELL' and ml_says_up):
            gate_penalties.append(('ml_disagree', 8))
        elif (d_dir == 'BUY' and ml_score > 62) or (d_dir == 'SELL' and ml_score < 38):
            gate_boosts.append(('ml_confirms', min(10, int(abs(ml_score - 50) * 0.5))))

    # V5 GATES — lighter touch, capped in aggregate
    if d_dir != 'NO_TRADE' and funding_oi_data.get('available'):
        foi_bias = funding_oi_data.get('bias', 0)
        if (d_dir == 'BUY' and foi_bias <= -3) or (d_dir == 'SELL' and foi_bias >= 3):
            gate_penalties.append(('funding_oi_oppose', 5))
        elif (d_dir == 'BUY' and foi_bias >= 3) or (d_dir == 'SELL' and foi_bias <= -3):
            gate_boosts.append(('funding_oi_confirm', 3))

    if d_dir != 'NO_TRADE' and order_flow_data.get('available'):
        of_bias = order_flow_data.get('bias', 0)
        if (d_dir == 'BUY' and of_bias <= -3) or (d_dir == 'SELL' and of_bias >= 3):
            gate_penalties.append(('order_flow_oppose', 5))

    if d_dir != 'NO_TRADE' and vp_signal.get('signal'):
        if vp_signal['signal'] != 'NEUTRAL' and vp_signal['signal'] != d_dir:
            gate_penalties.append(('vp_oppose', 4))
        elif vp_signal['signal'] == d_dir:
            gate_boosts.append(('vp_confirm', 3))

    if d_dir != 'NO_TRADE' and liquidation_data.get('available'):
        liq_bias = liquidation_data.get('bias', 0)
        if (d_dir == 'BUY' and liq_bias >= 2) or (d_dir == 'SELL' and liq_bias <= -2):
            gate_boosts.append(('liq_confirm', 3))
        elif (d_dir == 'BUY' and liq_bias <= -2) or (d_dir == 'SELL' and liq_bias >= 2):
            gate_penalties.append(('liq_oppose', 4))

    if d_dir != 'NO_TRADE' and tick_data.get('available'):
        tick_bias = tick_data.get('bias', 0)
        if (d_dir == 'BUY' and tick_bias <= -3) or (d_dir == 'SELL' and tick_bias >= 3):
            gate_penalties.append(('tick_oppose', 4))

    # UPCOMING EVENT
    if d_dir != 'NO_TRADE' and macro_context.get('upcoming_events'):
        high_impact = [e for e in macro_context['upcoming_events'] if e.get('impact') == 'high']
        if high_impact:
            gate_penalties.append(('upcoming_event', 8))

    # MODEL DISAGREEMENT (V5)
    model_preds = {
        'quant_agent': {'direction': quant_result.get('direction', ''), 'confidence': quant_result.get('confidence', 50)},
        'news_agent': {'direction': 'BUY' if news_result.get('sentiment','').upper() == 'BULLISH' else 'SELL' if news_result.get('sentiment','').upper() == 'BEARISH' else '', 'confidence': news_result.get('confidence', 50)},
        'ml_ensemble': {'direction': 'BUY' if ml_result.get('score', 50) > 55 else 'SELL' if ml_result.get('score', 50) < 45 else '', 'confidence': ml_result.get('score', 50)},
        'decision_agent': {'direction': decision.get('decision', ''), 'confidence': decision.get('confidence', 50)},
    }
    disagreement = compute_disagreement(model_preds)
    if disagreement.get('available') and disagreement.get('disagreement_score', 0) >= 6:
        gate_penalties.append(('model_disagreement', min(8, disagreement['disagreement_score'])))

    # PRE-EVENT (V5)
    upcoming = macro_context.get('upcoming_events', [])
    pre_event_adj = get_pre_event_adjustments(upcoming, hours_ahead=4.0)
    if pre_event_adj.get('active') and d_dir != 'NO_TRADE':
        skip, skip_reason = should_skip_trade(pre_event_adj, decision.get('confidence', 50))
        if skip and not getattr(req, 'bot_mode', False):
            gate_kill = f"Pre-event: {skip_reason}"
        elif pre_event_adj.get('confidence_penalty', 0) > 0:
            gate_penalties.append(('pre_event', min(8, pre_event_adj['confidence_penalty'])))

    # REGIME ADJUSTMENT (V5)
    hmm_probs = ind.get('hmm_probs', {})
    regime_name = get_regime_from_hmm(hmm_probs)
    if d_dir != 'NO_TRADE':
        regime_adj_conf = regime_confidence_adjustment(
            regime_name, decision.get('confidence', 50),
            d_dir, ind.get('trend_slope', 0)
        )
        diff = regime_adj_conf - decision.get('confidence', 50)
        if diff < 0:
            gate_penalties.append(('regime', abs(diff)))
        elif diff > 0:
            gate_boosts.append(('regime', diff))

    # RL-LITE
    rl = get_rl_lite()
    active_gates_list = []
    if funding_oi_data.get('available') and abs(funding_oi_data.get('bias',0)) >= 2:
        active_gates_list.append('funding_oi')
    if order_flow_data.get('available') and abs(order_flow_data.get('bias',0)) >= 2:
        active_gates_list.append('order_flow')
    if vp_signal.get('signal') and vp_signal['signal'] != 'NEUTRAL':
        active_gates_list.append('volume_profile')
    if tick_data.get('available') and abs(tick_data.get('bias',0)) >= 2:
        active_gates_list.append('tick_structure')
    if disagreement.get('disagreement_score', 0) >= 3:
        active_gates_list.append('model_disagreement')
    rl_adj = rl.get_confidence_adjustment(active_gates_list)
    if rl_adj < 0:
        gate_penalties.append(('rl_lite', abs(rl_adj)))
    elif rl_adj > 0:
        gate_boosts.append(('rl_lite', rl_adj))

    # --- APPLY: single capped adjustment ---
    total_penalty = sum(p for _, p in gate_penalties)
    total_boost = sum(b for _, b in gate_boosts)
    MAX_PENALTY = 25
    MAX_BOOST = 15
    capped_penalty = min(total_penalty, MAX_PENALTY)
    capped_boost = min(total_boost, MAX_BOOST)

    # Log all fired gates
    if gate_penalties:
        names = [f"{n}(-{p})" for n, p in gate_penalties]
        slog(f"Gates fired: {', '.join(names)} | raw=-{total_penalty} capped=-{capped_penalty}")
    if gate_boosts:
        names = [f"{n}(+{b})" for n, b in gate_boosts]
        slog(f"Boosts: {', '.join(names)} | raw=+{total_boost} capped=+{capped_boost}")

    # Apply kill gate first
    # V3: gates NEVER veto — they were already handed to the judge as the Risk
    # Officer's notes. The only V3 kill that survives is the pre-event blackout
    # in predict mode. Everything else is logged as post-decision critique.
    v3_kill_allowed = version >= 3 and gate_kill and gate_kill.startswith('Pre-event')
    if gate_kill and d_dir != 'NO_TRADE' and (version < 3 or v3_kill_allowed):
        decision['_original_decision'] = d_dir
        decision['decision'] = 'NO_TRADE'
        gate_reason = gate_kill
        slog(f"GATE KILL: {gate_kill}")
    elif version >= 3 and d_dir != 'NO_TRADE':
        # V3: pure critique — record what the old gates WOULD have done, touch nothing
        if gate_kill:
            slog(f"📋 V3 critique: old pipeline would have KILLED this trade ({gate_kill}) — judge already weighed the facts")
        if gate_penalties or gate_boosts:
            slog(f"📋 V3 critique: old gates would have adjusted {capped_boost - capped_penalty:+d} — not applied, judge's ruling stands")
    elif d_dir != 'NO_TRADE':
        old_conf = decision.get('confidence', 50)
        net_adj = capped_boost - capped_penalty
        new_conf = max(40, min(90, old_conf + net_adj))
        decision['confidence'] = new_conf
        if net_adj != 0:
            slog(f"Gate net adjustment: {old_conf}% → {new_conf}% (net {net_adj:+d})")

    # CONFIDENCE FLOOR — only after consolidated gates (V2 only; V3 has no floor kill)
    conf_floor = get_adaptive_floor()
    if version < 3 and decision.get('decision') != 'NO_TRADE' and decision.get('confidence', 0) < conf_floor:
        decision['_original_decision'] = decision.get('decision')
        decision['decision'] = 'NO_TRADE'
        gate_reason = f"Confidence floor: {decision.get('confidence', 0)}% < {conf_floor}%"
        slog(f"Confidence floor: {decision.get('confidence', 0)}% (floor={conf_floor}%)")

    # ── V3 FINAL: guarantee a direction in bot mode, then blend judge + numbers ──
    if version >= 3:
        if getattr(req, 'bot_mode', False) and decision.get('decision') not in ('BUY', 'SELL'):
            q_dir_v3 = (quant_result.get('direction') or '').upper()
            if q_dir_v3 in ('BUY', 'SELL'):
                decision['_original_decision'] = decision.get('decision')
                decision['decision'] = q_dir_v3
                decision['confidence'] = max(45, min(60, int(quant_result.get('confidence', 55) or 55)))
                slog(f"V3 bot mode: judge gave no direction — using analyst's {q_dir_v3} at {decision['confidence']}%")
        if decision.get('decision') in ('BUY', 'SELL'):
            judge_conf = float(decision.get('confidence', 55) or 55)
            # The numbers that used to push this up or down (model, cluster, Bayes) never proved they can. A say in the size of a bet is earned
            # in votes.py; this is simply what the judge said.
            final_conf = judge_conf
            # QUORUM HAIRCUT: quant_dead means the judge ruled on only 2 of 3
            # voices (news + ML), yet was fed the dead quant agent's fallback
            # reading (NO_TRADE at 40%) as if it were a real read. The
            # quant_dead flag existed and was logged/displayed since the
            # previous fix, but nothing ever actually penalized confidence for
            # it -- this was the missing half of that fix.
            if quant_dead:
                final_conf *= 0.85
                slog(f"⚠ QUORUM HAIRCUT: quant agent dead, judge ruled on 2/3 voices — confidence ×0.85")
            decision['_judge_confidence'] = round(judge_conf)
            decision['confidence'] = int(round(max(40, min(95, final_conf))))
            slog(f"✓ V3 final: judge {judge_conf:.0f}% ({decision.get('_judge_agreement','?')} agree) → {decision['confidence']}%")

    # Save predicted price BEFORE nulling target for NO_TRADE
    # Use ML-informed direction for target instead of bland MC median
    predicted_price = None
    if decision.get('decision') == 'NO_TRADE':
        ml_score_final = ml_result.get('score', 50) if ml_result.get('available') else 50
        if ml_score_final > 55:
            predicted_price = decision.get('price_target') or mc.get('bull')
        elif ml_score_final < 45:
            predicted_price = decision.get('price_target') or mc.get('bear')
        else:
            predicted_price = decision.get('price_target') or mc.get('median')
        decision['price_target'] = None
        decision['price_target_bull'] = None
        decision['price_target_bear'] = None

    # ── PQS (A2) + Update gate stats (A5) ─────────────────────────────────
    pqs = compute_pqs(quant_result, news_result, ml_result, ind, decision, mtf_data,
                       funding_oi=funding_oi_data, order_flow=order_flow_data,
                       vp_signal=vp_signal, tick_data=tick_data)
    slog(f"✓ PQS: {pqs['score']}/10 [{', '.join(pqs['reasons'][:3])}]")

    # Update adaptive gate stats from recent outcomes
    try:
        recent = await get_predictions(req.asset, 50)
        rated = [p for p in recent if p.get('feedback') in ('correct', 'wrong')]
        _gate_stats['trades'] = len(rated)
        _gate_stats['wins'] = sum(1 for p in rated if p['feedback'] == 'correct')
    except Exception:
        pass

    total_ms = int((time.time() - start_time) * 1000)
    slog(f"✅ Complete in {total_ms}ms")

    response = {
        "decision": decision.get('decision', 'NO_TRADE'),
        "confidence": decision.get('confidence', 50),
        "prob_up": decision.get('prob_up', mc['prob_up'] * 100),
        "prob_down": decision.get('prob_down', (1 - mc['prob_up']) * 100),
        "price_target": decision.get('price_target'),
        "price_target_bull": decision.get('price_target_bull', mc['bull']),
        "price_target_bear": decision.get('price_target_bear', mc['bear']),
        "predicted_price": predicted_price,
        "predicted_path": decision.get('predicted_path', []),
        "insight": decision.get('insight', ''),
        "primary_reason": decision.get('primary_reason', ''),
        "agent_model": decision.get('_model', 'gpt-4o'),
        "ensemble": decision.get('_ensemble'),
        "genuine_unanimity": decision.get('_genuine_unanimity', False),
        "quant_dead": quant_dead,
        "original_decision": decision.get('_original_decision'),
        "gate_reason": gate_reason,
        "pipeline_version": version,
        "risk_evidence": risk_evidence,
        "smart_money_intel": smi_data or None,
        "judge_confidence": decision.get('_judge_confidence'),
        "flip_trigger": decision.get('flip_trigger'),
        "catalyst_override": news_result.get('catalyst_override', False),
        "agent_agreement": decision.get('agent_agreement', 'partial'),
        "volatility": decision.get('volatility', 'moderate'),
        # Agent details
        "quant": {
            "direction": quant_result.get('direction'),
            "confidence": quant_result.get('confidence'),
            "prob_up": quant_result.get('prob_up'),
            "prob_down": quant_result.get('prob_down'),
            "reasoning": quant_result.get('reasoning'),
            "counter_argument": quant_result.get('counter_argument'),
            "stop_loss_pct": quant_result.get('stop_loss_pct'),
            "mtf_alignment": quant_result.get('mtf_alignment'),
            "key_levels": quant_result.get('key_levels', {})
        },
        "news": {
            "sentiment": news_result.get('sentiment'),
            "sentiment_score": news_result.get('sentiment_score'),
            "confidence": news_result.get('confidence'),
            "market_regime": news_result.get('market_regime'),
            "reasoning": news_result.get('reasoning'),
            "key_catalysts": news_result.get('key_catalysts', []),
            "macro_warning": news_result.get('macro_warning'),
            "dominant_catalyst": news_result.get('dominant_catalyst'),
            "catalyst_direction": news_result.get('catalyst_direction'),
            "expected_move_pct": news_result.get('expected_move_pct'),
            "time_to_impact": news_result.get('time_to_impact'),
            "noise_discarded": news_result.get('noise_discarded'),
            "priced_in": news_result.get('priced_in'),
            "flip_trigger": news_result.get('flip_trigger'),
        },
        # WHY the judge ruled this way -- each framing's own vote + reasoning,
        # not just the "2/3 voted BUY" summary string.
        "judge_votes": decision.get('_judge_votes', []),
        # What the news agent actually READ -- the raw scored headlines, not
        # just its conclusion. Lets a post-mortem check the input, not just the output.
        "headlines_used": [
            {"source": a.get('source'), "headline": a.get('headline'),
             "sentiment": round(a.get('sentiment', 0), 2), "impact": a.get('impact'), "ts": a.get('ts'), "about_asset": a.get('own'),
             "papers": a.get('papers'), "price_since_pct": a.get('since')}
            for a in articles[:20]
        ],
        # What the news agent's macro/on-chain inputs actually were (VIX, DXY,
        # fear&greed, funding rate) -- previously computed but discarded after
        # building the prompt, never visible in any log.
        "news_market_data": {
            "vix": macro_data.get('vix'), "dxy": macro_data.get('dxy'),
            "fear_greed": fg_data.get('value'), "fear_greed_label": fg_data.get('label'),
            "funding_rate": onchain_data.get('funding_rate'),
            "long_short_ratio": onchain_data.get('long_short_ratio'),
        },
        # Indicator snapshot (full, for ML training)
        "ind": {
            "cur": ind['cur'], "atr": ind['atr'],
            "rsi14": ind['rsi14'], "macd_hist": ind['macd_hist'],
            "regime": ind['regime'], "hmm_probs": ind['hmm_probs'],
            "hurst_exp": ind['hurst_exp'], "entropy_ratio": ind['entropy_ratio'],
            "dist_vwap": ind['dist_vwap'], "vwap": ind['vwap'],
            "kalman_trend": ind['kalman_trend'], "kalman_uncertainty": ind['kalman_uncertainty'],
            "ich_bull": ind['ich_bull'], "ich_bear": ind['ich_bear'],
            "supertrend_bull": ind['supertrend_bull'],
            "cmf": ind['cmf'], "price_zscore": ind['price_zscore'],
            "dist_e20": ind['dist_e20'], "dist_e50": ind['dist_e50'],
            "will_r14": ind['will_r14'], "momentum_score": ind['momentum_score'],
            "autocorr": ind['autocorr'], "trend_slope": ind['trend_slope'],
            "trend_stability": ind['trend_stability'], "vol_percentile": ind['vol_percentile'],
            "vol_r": ind['vol_r'], "stoch_k": ind['stoch_k'],
            "bb_pos": ind['bb_pos'], "poc": ind['poc'], "dist_poc": ind['dist_poc'],
            # adx/bb_width were missing here entirely -- the autotrader loop's
            # ADX sizing, _detect_chop, and _detect_market_mode all read THIS
            # trimmed dict (not the full one), so without these two keys they
            # always fell back to their .get() defaults: adx_scale pinned at
            # 0.4 (worst tier), is_chop could never reach its 0.5 threshold
            # (max achievable score was 0.35), and market mode always read
            # 'chop' even in a strong trend. Verified against live BTC data.
            "adx": ind.get('adx', 20), "bb_width": ind.get('bb_width', 0.03),
            "rsi_div_bull": ind.get('rsi_div_bull', False), "rsi_div_bear": ind.get('rsi_div_bear', False),
        },
        "ind_snapshot": json.dumps(ind),
        "ml": ml_result,
        "pqs": pqs,
        "rsi_divergence": {
            "bullish": ind.get('rsi_div_bull', False),
            "bearish": ind.get('rsi_div_bear', False),
        },
        "sentiment": sentiment_data,
        "macro_context": macro_context,
        "correlation": correlation_data,
        "cluster": cluster_data,
        "smc": smc_data,
        "orderbook": orderbook_data,
        "whale_activity": whale_data,
        "options_flow": options_data,
        "smart_money": smart_money_data,
        "monte_carlo": mc,
        # V5: New intelligence data
        "funding_oi": funding_oi_data,
        "liquidations": liquidation_data,
        "order_flow": order_flow_data,
        "volume_profile": vp_data,
        "vp_signal": vp_signal,
        "tick_structure": tick_data,
        "disagreement": disagreement,
        "pre_event": pre_event_adj if pre_event_adj.get('active') else None,
        "rl_trust": rl.get_report(),
        "regime_strategy": regime_name,
        "similarity": {
            "count": len(similar),
            "win_rate": sum(1 for s in similar if (s.get('fwd_4h') or 0) > 0) / len(similar) * 100 if similar else 0,
            "avg_fwd_4h": sum(s.get('fwd_4h') or 0 for s in similar) / len(similar) if similar else 0,
        },
        "bayesian_conf": bayes_conf,
        "raw_ai_conf": raw_ai_conf,
        "db_sentiment": db_sentiment,
        "candles": candles[-100:],
        "recent_prices": recent_prices,
        "logs": logs,
        "duration_ms": total_ms,
        "features_applied": features_applied,
        "features_skipped": features_skipped,
    }

    if version >= 3:
        response['mtf'] = {k: bool(v) for k, v in mtf_data.items() if k.endswith(('_bull', '_bear'))}      # the trend check is a voter

    # Calibration (E3)
    try:
        cal = await calibrate_confidence(response['confidence'], req.asset, req.horizon, rated_preds)
        response['calibration'] = cal
        slog(f"✓ Calibration: raw={cal['raw']} calibrated={cal['calibrated']} ({cal['reliability']})")
    except Exception:
        response['calibration'] = None

    # A6: Record session prediction (skip for compare-mode shadow runs)
    if not getattr(req, 'shadow', False):
        if req.asset not in _session_predictions:
            _session_predictions[req.asset] = []
        _session_predictions[req.asset].append({
            'ts': int(time.time()),
            'direction': response['decision'],
            'confidence': response['confidence'],
        })
        _session_predictions[req.asset] = _session_predictions[req.asset][-10:]

        # Send Telegram notification (non-blocking)
        asyncio.create_task(send_prediction(response, req.asset, req.horizon))

    return response


@app.get("/history")
async def get_history(asset: str = None, limit: int = 200):
    preds = await get_predictions(asset, limit)
    return {"predictions": preds, "total": len(preds)}


@app.post("/ml/sync-and-retrain")
async def sync_and_retrain(req: SavePredRequest):
    """Receive all predictions from frontend, save them, backfill indicators, retrain.
    Does everything in one shot — no separate button clicks needed.
    """
    import aiosqlite
    predictions = req.prediction  # actually a list sent as the 'prediction' field
    if isinstance(predictions, dict):
        predictions = [predictions]

    # Step 1: Save all predictions
    saved = 0
    for p in predictions:
        try:
            await save_prediction(p)
            saved += 1
        except Exception:
            pass

    # Step 2: Backfill missing indicators
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT id, asset, saved_at FROM predictions "
            "WHERE ind_snapshot IS NULL OR ind_snapshot = '' OR ind_snapshot = 'null'"
        )
        missing = [dict(r) for r in await cur.fetchall()]

    backfilled = 0
    for p in missing:
        try:
            a = p['asset']
            ts = int(float(p.get('saved_at', 0))) // 1000
            if not ts:
                continue
            candles = await fetch_candles_before(a, ts, '1h', 300)
            candles = [c for c in candles if c.get('time', 0) <= ts]
            if len(candles) < 60:
                continue
            ind = compute_indicators(candles[-300:])
            if not ind:
                continue
            async with aiosqlite.connect(DB_PATH) as db:
                await db.execute("UPDATE predictions SET ind_snapshot=? WHERE id=?",
                                 (json.dumps(ind), p['id']))
                await db.commit()
            backfilled += 1
        except Exception:
            pass

    # Step 3: Retrain
    try:
        preds = await get_predictions(limit=2000)
        model = await train_ensemble(preds)
        if not model or model.get('ok') is False:
            error = model.get('error', 'Training failed') if model else 'No result'
            return {"ok": False, "reason": error, "saved": saved, "backfilled": backfilled}
        _ml_cache['all'] = model
        cv = model.get('cv_accuracy', {})
        avg_cv = (cv.get('xgb', 0) + cv.get('rf', 0)) / 2 if cv else 0
        return {
            "ok": True, "saved": saved, "backfilled": backfilled,
            "samples": model.get('n_train', 0), "accuracy": round(avg_cv, 1),
        }
    except Exception as e:
        return {"ok": False, "reason": str(e), "saved": saved, "backfilled": backfilled}


@app.post("/history/save")
async def save_history(req: SavePredRequest):
    await save_prediction(req.prediction)
    return {"ok": True}


@app.get("/predictions/export")
async def export_predictions(asset: str = None):
    """Export all predictions as formatted text log."""
    from datetime import datetime

    def _ts(ms):
        try:
            return datetime.utcfromtimestamp(float(ms) / 1000).strftime('%Y-%m-%d %H:%M:%S UTC')
        except Exception:
            return 'N/A'

    def _f(v):
        try:
            return float(v)
        except Exception:
            return 0

    try:
        preds = await get_predictions(asset, limit=5000)
        preds.sort(key=lambda p: p.get('saved_at') or 0)

        lines = ["=" * 80, "ULTRAMAX PREDICTION EXPORT",
                 f"Total predictions: {len(preds)}",
                 f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
                 "=" * 80]

        for i, p in enumerate(preds, 1):
            entry = _f(p.get('entry_price'))
            target = _f(p.get('target_price') or p.get('predicted_price'))
            outcome = _f(p.get('outcome_price'))
            conf = _f(p.get('confidence'))
            decision = p.get('decision') or '?'
            orig = p.get('original_decision') or ''
            feedback = p.get('feedback') or 'pending'

            pct = f"{((outcome - entry) / entry * 100):+.2f}%" if entry and outcome else 'N/A'

            lines.append("")
            lines.append("-" * 80)
            lines.append(f"#{i}  {p.get('asset','?')} | {decision} | {p.get('horizon','?')}H")
            lines.append("-" * 80)
            lines.append(f"  Predicted at:     {_ts(p.get('saved_at'))}")
            lines.append(f"  Outcome at:       {_ts(p.get('outcome_at'))}")
            lines.append(f"  Model:            {p.get('agent_model') or 'N/A'}")
            lines.append(f"  Decision:         {decision}" + (f"  (original: {orig})" if orig and orig != decision else ""))
            lines.append(f"  Confidence:       {conf}%")
            lines.append(f"  Entry price:      ${entry:,.4f}" if entry else "  Entry price:      N/A")
            lines.append(f"  Predicted target: ${target:,.4f}" if target else "  Predicted target: N/A")
            lines.append(f"  Bull target:      ${_f(p.get('target_bull')):,.4f}" if p.get('target_bull') else "  Bull target:      N/A")
            lines.append(f"  Bear target:      ${_f(p.get('target_bear')):,.4f}" if p.get('target_bear') else "  Bear target:      N/A")
            lines.append(f"  Actual at expiry: ${outcome:,.4f}" if outcome else "  Actual at expiry: N/A")
            lines.append(f"  Price change:     {pct}")
            lines.append(f"  Prob up/down:     {p.get('prob_up','N/A')} / {p.get('prob_down','N/A')}")
            lines.append(f"  Outcome:          {str(feedback).upper()}")
            lines.append(f"  Target hit:       {p.get('target_hit', 'N/A')}")
            lines.append(f"  Gate reason:      {p.get('gate_reason') or 'none'}")
            lines.append(f"  ML score:         {p.get('ml_score', 'N/A')}")
            lines.append(f"  Quant verdict:    {p.get('quant_verdict') or 'N/A'}")
            lines.append(f"  News verdict:     {p.get('news_verdict') or 'N/A'}")
            lines.append(f"  Primary reason:   {p.get('primary_reason') or 'N/A'}")

            insight = p.get('insight')
            if insight:
                lines.append(f"  R1 Reasoning:")
                for ln in str(insight).split('\n'):
                    lines.append(f"    {ln.strip()}")

            note = p.get('feedback_note')
            if note:
                lines.append(f"  Feedback note:    {note}")

            ind_snap = p.get('ind_snapshot')
            if ind_snap:
                try:
                    ind = json.loads(ind_snap) if isinstance(ind_snap, str) else ind_snap
                    lines.append(f"  --- Indicators ---")
                    lines.append(f"  RSI14={ind.get('rsi14')}  StochK={ind.get('stoch_k')}  MACD={ind.get('macd_hist')}")
                    lines.append(f"  BB={ind.get('bb_pos')}  ATR={ind.get('atr')}  VolR={ind.get('vol_r')}")
                    lines.append(f"  Trend={ind.get('trend_slope')}  Hurst={ind.get('hurst_exp')}  Entropy={ind.get('entropy_ratio')}")
                    lines.append(f"  Regime={ind.get('regime')}  VWAP={ind.get('dist_vwap')}  CMF={ind.get('cmf')}")
                except Exception:
                    lines.append(f"  Indicators: (unparseable)")
            else:
                lines.append(f"  Indicators:       MISSING")

        lines.extend(["", "=" * 80, "END OF EXPORT", "=" * 80])
        return PlainTextResponse("\n".join(lines), headers={
            "Content-Disposition": "attachment; filename=ultramax_predictions_export.txt"
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return PlainTextResponse(f"Export error: {str(e)}", status_code=500)


@app.post("/ml/retrain")
async def ml_retrain():
    """Retrain ML ensemble on rated prediction history."""
    try:
        preds = await get_predictions(limit=2000)
        model = await train_ensemble(preds)
        if not model:
            return {"ok": False, "reason": "No result from train_ensemble"}
        if model.get('ok') is False:
            return {"ok": False, "reason": model.get('error', 'Training failed')}
        _ml_cache['all'] = model
        cv = model.get('cv_accuracy', {})
        avg_cv = (cv.get('xgb', 0) + cv.get('rf', 0)) / 2 if cv else 0
        return {
            "ok": True,
            "samples": model.get('n_train', 0),
            "accuracy": round(avg_cv, 1),
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"ok": False, "reason": str(e)}


@app.post("/ml/backfill")
async def ml_backfill():
    """Reconstruct ind_snapshot for existing predictions by re-fetching historical
    candles at each prediction's saved_at timestamp and recomputing indicators.
    """
    try:
        import aiosqlite

        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT id, asset, saved_at, horizon FROM predictions "
                "WHERE ind_snapshot IS NULL OR ind_snapshot = '' OR ind_snapshot = 'null' "
                "ORDER BY saved_at DESC"
            )
            rows = [dict(r) for r in await cur.fetchall()]

        total = len(rows)
        if total == 0:
            return {"ok": True, "total": 0, "success": 0, "failed": 0, "errors": ["All predictions already have indicator data"]}

        success = 0
        failed = 0
        errors = []

        for p in rows:
            try:
                a = p['asset']
                saved_at_ms = p.get('saved_at', 0)
                if not saved_at_ms:
                    failed += 1
                    continue
                saved_at_sec = int(float(saved_at_ms)) // 1000

                candles = await fetch_candles_before(a, saved_at_sec, '1h', 300)
                candles = [c for c in candles if c.get('time', 0) <= saved_at_sec]

                if len(candles) < 60:
                    failed += 1
                    if len(errors) < 15:
                        errors.append(f"{a}: only {len(candles)} candles")
                    continue

                ind = compute_indicators(candles[-300:])
                if not ind:
                    failed += 1
                    if len(errors) < 15:
                        errors.append(f"{a}: indicators returned None")
                    continue

                async with aiosqlite.connect(DB_PATH) as db:
                    await db.execute(
                        "UPDATE predictions SET ind_snapshot=? WHERE id=?",
                        (json.dumps(ind), p['id']),
                    )
                    await db.commit()
                success += 1
            except Exception as e:
                failed += 1
                if len(errors) < 15:
                    errors.append(f"{p.get('asset')}: {str(e)}")

        return {"ok": True, "total": total, "success": success, "failed": failed, "errors": errors}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"ok": False, "reason": str(e)}


@app.get("/history/check-all")
async def check_all_outcomes(asset: str = None):
    """Check outcomes for all expired unresolved predictions."""
    preds = await get_predictions(asset, 500)
    now = int(time.time())
    resolved = []

    for p in preds:
        if p.get('feedback'):
            continue  # already resolved
        expires_at = (p.get('saved_at', 0) // 1000) + (p.get('horizon', 4) * 3600)
        if now < expires_at:
            continue  # not expired yet

        # Fetch outcome price
        try:
            asset_sym = p['asset']
            result = await fetch_current_price(asset_sym)
            price = result['price']

            entry_price = p.get('entry_price', 0)
            orig = p.get('original_decision')
            decision = p.get('decision', 'NO_TRADE')
            pred_price = p.get('predicted_price') or p.get('target_price')
            feedback = _score_prediction(decision, orig, entry_price, price, pred_price)

            moved = (price - entry_price) if entry_price else 0  # FIX: was undefined -> NameError killed every resolve
            target_hit = None
            if p.get('target_price') and entry_price:
                tp = (p['target_price'] - entry_price) / entry_price * 100
                ap = moved / entry_price * 100
                target_hit = (ap >= tp * 0.8) if tp > 0 else (ap <= tp * 0.8)

            note = f"{entry_price:.4f} → {price:.4f} ({(moved/entry_price*100 if entry_price else 0):+.2f}%)"
            await update_prediction_outcome(p['id'], price, now, feedback, target_hit, note)
            resolved.append({'id': p['id'], 'asset': asset_sym, 'feedback': feedback, 'price': price})

        except Exception as e:
            continue

    return {"resolved": len(resolved), "items": resolved}


@app.post("/history/outcome")
async def check_outcome(req: OutcomeRequest):
    """Fetch price at horizon expiry and score prediction."""
    try:
        # Fetch current price
        result = await fetch_current_price(req.asset)
        price = result['price']

        moved = price - req.entry_price
        moved_pct = moved / req.entry_price * 100

        decision = req.decision or 'NO_TRADE'
        orig = req.original_decision
        pred_price = req.predicted_price or req.target_price
        feedback = _score_prediction(decision, orig, req.entry_price, price, pred_price)

        # Check target hit
        target_hit = None
        if req.target_price:
            target_pct = (req.target_price - req.entry_price) / req.entry_price * 100
            actual_pct = moved_pct
            if target_pct > 0:
                target_hit = actual_pct >= target_pct * 0.8
            elif target_pct < 0:
                target_hit = actual_pct <= target_pct * 0.8

        note = f"{req.entry_price:.4f} → {price:.4f} ({moved_pct:+.2f}%)"

        await update_prediction_outcome(
            req.pred_id, price, int(time.time()),
            feedback, target_hit, note
        )

        # A10: Post-mortem Learning — log what indicators said vs what happened
        postmortem = _postmortem_analysis(req, feedback, moved_pct, price)
        if postmortem:
            print(f"[POST-MORTEM] {req.asset} {req.horizon}H: {postmortem}")

        # Track equity curve
        _equity_tracker.record_outcome({
            'feedback': feedback, 'moved_pct': moved_pct,
            'asset': req.asset, 'decision': decision,
            'rated_at': int(time.time()),
        })

        # Trigger ML retrain asynchronously
        asyncio.create_task(_async_retrain(req.asset))

        return {
            "price": price,
            "moved_pct": moved_pct,
            "feedback": feedback,
            "target_hit": target_hit,
            "note": note,
            "postmortem": postmortem,
        }
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/price")
async def get_price(asset: str):
    """Get current price for an asset."""
    try:
        result = await fetch_current_price(asset)
        return {"price": result['price'], "chg": result.get('chg'), "asset": asset}
    except Exception as e:
        print(f"⚠ /price error for {asset}: {e}")
        return {"price": None, "chg": None, "asset": asset, "error": str(e)[:100]}


@app.get("/candles")
async def get_candles(asset: str, interval: str = '1h', limit: int = 100):
    try:
        candles = await fetch_candles(asset, interval, limit)
        return {"candles": candles, "asset": asset}
    except Exception as e:
        print(f"⚠ /candles error for {asset}: {e}")
        return {"candles": [], "asset": asset, "error": str(e)[:100]}


@app.get("/macro")
async def get_macro():
    data = await fetch_macro()
    fg = await fetch_fear_greed()
    data['fear_greed'] = fg
    return data


@app.get("/accuracy")
async def get_accuracy(asset: str = None):
    """Get prediction accuracy statistics."""
    try:
        stats = await get_accuracy_stats(asset)
        return {"stats": stats, "asset": asset}
    except Exception as e:
        return {"stats": [], "error": str(e)}


@app.get("/market_data/{asset}")
async def get_market_data(asset: str):
    """Get comprehensive market data for an asset."""
    try:
        price_result, sentiment_data, correlation_data, macro_ctx = await asyncio.gather(
            fetch_current_price(asset),
            get_sentiment_snapshot(asset),
            get_correlation_summary(asset),
            get_macro_context(asset, 4),
        )
        return {
            "asset": asset,
            "price": price_result.get('price'),
            "sentiment": sentiment_data,
            "correlation": correlation_data,
            "macro": macro_ctx,
        }
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/alerts")
async def get_alerts():
    """Get latest confluence alerts."""
    try:
        data = get_latest_alerts()
        return data
    except Exception as e:
        return {"alerts": [], "count": 0, "error": str(e)}


@app.get("/scanner")
async def run_scanner():
    """Run a full scanner pass on demand and return results."""
    try:
        alerts = await scan_for_alerts()
        return {"alerts": alerts, "count": len(alerts), "ts": int(time.time())}
    except Exception as e:
        return {"alerts": [], "error": str(e)}


class SettingsRequest(BaseModel):
    settings: dict


@app.get("/settings")
async def get_settings():
    """Get current backend settings (which optional keys are configured)."""
    return {
        "fred_configured": is_configured('FRED_API_KEY'),
        "reddit_configured": is_configured('REDDIT_CLIENT_ID'),
        "alpaca_configured": is_configured('ALPACA_KEY'),
        "openai_configured": is_configured('OPENAI_API_KEY'),
        "deepseek_configured": is_configured('DEEPSEEK_API_KEY'),
        "telegram_configured": is_configured('TELEGRAM_BOT_TOKEN'),
    }


@app.post("/settings")
async def save_settings(req: SettingsRequest):
    """Save API key settings from frontend."""
    saved = []
    for key, value in req.settings.items():
        if key in ('FRED_API_KEY', 'REDDIT_CLIENT_ID', 'REDDIT_CLIENT_SECRET',
                    'ALPACA_KEY', 'ALPACA_SECRET', 'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID') and value:
            os.environ[key] = value
            set_setting(key, value)
            saved.append(key)
    return {"ok": True, "saved": saved}


# ─── E1: Backtester Endpoint ───────────────────────────────────────────────

class BacktestRequest(BaseModel):
    asset: str
    horizon: int = 4
    periods: int = 50


@app.post("/backtest")
async def backtest(req: BacktestRequest):
    """E1: Walk-forward backtest over the last N candle periods.

    For each period, compute indicators on the history available at that point,
    derive a simple rule-based directional signal, then compare against
    what actually happened over the next *horizon* candles.
    Returns win rate and per-period stats.
    """
    try:
        iv = '1h' if req.horizon <= 8 else '4h' if req.horizon <= 72 else '1d'
        # Need enough candles: warmup (60) + periods + horizon lookahead
        need = 60 + req.periods + req.horizon
        candles = await fetch_candles(req.asset, iv, min(need + 50, 500))
        if not candles or len(candles) < 60 + req.periods + req.horizon:
            raise HTTPException(400, f"Not enough candle data (got {len(candles) if candles else 0}, need {60 + req.periods + req.horizon})")

        results = []
        wins = 0
        losses = 0
        skipped = 0

        # Walk forward: for each period i, use candles[:end_idx] to compute
        # indicators and candles[end_idx : end_idx + horizon] as the outcome.
        total_candles = len(candles)
        start_offset = total_candles - req.periods - req.horizon

        for i in range(req.periods):
            end_idx = start_offset + i  # last candle available for indicators
            if end_idx < 60:
                skipped += 1
                continue

            hist = candles[:end_idx + 1]
            ind = compute_indicators(hist[-300:])
            if not ind:
                skipped += 1
                continue

            # Simple rule-based signal from indicators
            bull_signals = 0
            bear_signals = 0

            # RSI
            if ind['rsi14'] < 35:
                bull_signals += 1
            elif ind['rsi14'] > 65:
                bear_signals += 1

            # MACD
            if ind['macd_hist'] > 0:
                bull_signals += 1
            else:
                bear_signals += 1

            # EMA alignment
            if ind['ema_align_bull'] >= 3:
                bull_signals += 1
            if ind['ema_align_bear'] >= 3:
                bear_signals += 1

            # Supertrend
            if ind['supertrend_bull']:
                bull_signals += 1
            else:
                bear_signals += 1

            # VWAP
            if ind['dist_vwap'] > 0:
                bull_signals += 1
            else:
                bear_signals += 1

            # CMF
            if ind['cmf'] > 0.05:
                bull_signals += 1
            elif ind['cmf'] < -0.05:
                bear_signals += 1

            # Ichimoku
            if ind['ich_bull']:
                bull_signals += 1
            elif ind['ich_bear']:
                bear_signals += 1

            # Determine signal
            if bull_signals > bear_signals + 1:
                signal = 'BUY'
            elif bear_signals > bull_signals + 1:
                signal = 'SELL'
            else:
                signal = 'NO_TRADE'
                skipped += 1
                continue

            # Outcome: price change over next horizon candles
            outcome_idx = min(end_idx + req.horizon, total_candles - 1)
            entry_price = candles[end_idx]['close']
            outcome_price = candles[outcome_idx]['close']
            moved_pct = (outcome_price - entry_price) / entry_price * 100

            correct = (signal == 'BUY' and moved_pct > 0) or (signal == 'SELL' and moved_pct < 0)
            if correct:
                wins += 1
            else:
                losses += 1

            results.append({
                'period': i + 1,
                'signal': signal,
                'entry': round(entry_price, 6),
                'outcome': round(outcome_price, 6),
                'moved_pct': round(moved_pct, 3),
                'correct': correct,
                'rsi': round(ind['rsi14'], 1),
                'macd_hist': round(ind['macd_hist'], 6),
                'regime': ind['regime'],
            })

        total_trades = wins + losses
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
        avg_move = sum(r['moved_pct'] for r in results) / len(results) if results else 0
        avg_win = sum(r['moved_pct'] for r in results if r['correct']) / wins if wins > 0 else 0
        avg_loss = sum(r['moved_pct'] for r in results if not r['correct']) / losses if losses > 0 else 0

        return {
            'asset': req.asset,
            'horizon': req.horizon,
            'periods': req.periods,
            'interval': iv,
            'total_trades': total_trades,
            'wins': wins,
            'losses': losses,
            'skipped': skipped,
            'win_rate': round(win_rate, 1),
            'avg_move_pct': round(avg_move, 3),
            'avg_win_pct': round(avg_win, 3),
            'avg_loss_pct': round(avg_loss, 3),
            'profit_factor': round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else 0,
            'results': results,
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Backtest failed: {str(e)[:200]}")


# ─── Trading Endpoints (D1-D11) ──────────────────────────────────────────

class TradeOpenRequest(BaseModel):
    asset: str
    direction: str
    price: float
    size_usd: float = 100.0
    stop_loss_pct: float = 2.0
    take_profit_pct: float = 4.0
    trailing_pct: float = 1.5
    confidence: int = 55
    pqs_score: int = 5


@app.post("/trade/open")
async def trade_open(req: TradeOpenRequest):
    engine = get_trading_engine()
    allowed, reason = engine.can_trade(req.confidence, req.pqs_score)
    if not allowed:
        return {"ok": False, "error": reason}
    result = await engine.open_position(
        req.asset, req.direction, req.price, req.size_usd,
        req.stop_loss_pct, req.take_profit_pct, req.trailing_pct
    )
    return result


class TradeCloseRequest(BaseModel):
    position_id: str
    price: float
    reason: str = "manual"


@app.post("/trade/close")
async def trade_close(req: TradeCloseRequest):
    engine = get_trading_engine()
    return await engine.close_position(req.position_id, req.price, req.reason)


@app.get("/trade/positions")
async def trade_positions(status: str = None):
    engine = get_trading_engine()
    return {"positions": engine.get_positions(status), "equity": engine._equity}


@app.get("/trade/heartbeat")
async def trade_heartbeat():
    engine = get_trading_engine()
    return engine.heartbeat()


@app.get("/trade/log")
async def trade_log(limit: int = 50):
    engine = get_trading_engine()
    return {"trades": engine.get_trade_log(limit)}


class PaperModeRequest(BaseModel):
    enabled: bool


@app.post("/trade/paper")
async def trade_paper(req: PaperModeRequest):
    engine = get_trading_engine()
    return engine.set_paper_mode(req.enabled)


class WebhookPayload(BaseModel):
    ticker: str
    action: str
    price: float


@app.post("/trade/webhook")
async def trade_webhook(payload: WebhookPayload):
    engine = get_trading_engine()
    return await engine.handle_webhook(payload.dict())


# ─── Autonomous Trader Control ──────────────────────────────────────────

@app.get("/ai/balance")
async def ai_balance():
    """What DeepSeek says the balance is for the API key this server actually uses.
    Read-only (GET /user/balance), costs no tokens, never returns the key."""
    import httpx
    from config import DEEPSEEK_API_KEY as _dk, DEEPSEEK_CHAT_URL as _url
    if not _dk:
        return {"configured": False}
    base = _url.split("/v1/")[0].split("/chat/")[0]
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(base + "/user/balance", headers={"Authorization": f"Bearer {_dk}"})
        try:
            body = r.json()
        except Exception:
            body = r.text[:300]
        return {"configured": True, "key_ends_with": _dk[-4:], "http": r.status_code, "balance": body}
    except Exception as e:
        return {"configured": True, "error": str(e)[:150]}


@app.get("/keys/health")
async def keys_health():
    """Live-test the LLM API keys with a 1-token call each. Catches invalid keys,
    empty credit, and outages that otherwise fail SILENTLY and leave the bot blind."""
    import httpx as _httpx
    from config import OPENAI_API_KEY, DEEPSEEK_API_KEY, DEEPSEEK_MODEL_FAST

    async def probe(url: str, key: str, model: str) -> dict:
        if not key or len(key) < 10:
            return {'configured': False, 'ok': False, 'detail': 'not set'}
        try:
            async with _httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model, "max_tokens": 1,
                          "messages": [{"role": "user", "content": "ping"}]},
                )
                if resp.status_code == 200:
                    return {'configured': True, 'ok': True, 'detail': 'OK'}
                return {'configured': True, 'ok': False,
                        'detail': f"HTTP {resp.status_code}: {resp.text[:140]}"}
        except Exception as e:
            return {'configured': True, 'ok': False, 'detail': str(e)[:140]}

    ds, oa = await asyncio.gather(
        probe(DEEPSEEK_CHAT_URL, DEEPSEEK_API_KEY or '', DEEPSEEK_MODEL_FAST),
        probe("https://api.openai.com/v1/chat/completions", OPENAI_API_KEY or '', "gpt-4o-mini"),
    )
    return {'deepseek': ds, 'openai': oa, 'any_ok': bool(ds['ok'] or oa['ok'])}


class AutotraderStartRequest(BaseModel):
    assets: list
    interval_minutes: int = 60
    trade_size: float = 0
    starting_equity: float = 10000
    force_trade: bool = True
    use_local: bool = False
    local_url: str = "http://localhost:11434"
    local_model: str = "qwen2.5:7b"
    hard_stop_pct: float = 5.0
    features: Optional[dict] = None
    pipeline_version: int = 3    # 3 = new brain (ungagged judge), 2 = classic
    compare_mode: bool = False   # run both brains, shadow-score the inactive one
    time_decay_hours: float = 7.0
    ai_mode: str = 'efficient'   # efficient (default) | full | off
    picks: bool = True           # V3.5 chooses its US stocks and funds from the whole line (picker.py). False = the old way, one AI analysis per selected stock


@app.post("/autotrader/start")
async def autotrader_start(req: AutotraderStartRequest):
    picks = bool(req.picks) and req.pipeline_version >= 3
    valid_assets = [a for a in req.assets if a in TRADEABLE and not (picks and a in picker.LISTED)]      # the stocks all stand in the line already
    if not valid_assets and not picks:
        return {"ok": False, "error": f"No valid assets. Choose from: {TRADEABLE}"}
    # Supersede any existing loop(s): bump the generation so stale loops self-exit.
    # (The old 1-second wait raced against multi-minute cycles -> twin loops.)
    _autotrader['_run_generation'] += 1
    _autotrader['_loop_running'] = False
    # Clean sentry state for a fresh run — no stale wake budget, headline memory,
    # or price windows carried across a restart.
    _sentry_wake_times.clear()
    _sentry_seen_headlines.clear()
    _news_stop_seen_headlines.clear()
    _news_stop_last_check_warned[0] = False
    _sentry_price_cooldown.clear()
    _sentry_price_hist.clear()
    _seen_8k_ids.clear()
    _autotrader['_wake_signal'] = False
    _autotrader['_wake_count'] = 0
    _autotrader['enabled'] = True
    _autotrader['picks'] = picks
    _autotrader['assets'] = valid_assets
    _autotrader['interval_minutes'] = max(10, req.interval_minutes)
    _autotrader['trade_size'] = max(0, req.trade_size)
    _autotrader['starting_equity'] = max(100, req.starting_equity)
    _autotrader['force_trade'] = req.force_trade
    _autotrader['use_local'] = req.use_local
    _autotrader['local_url'] = req.local_url
    _autotrader['local_model'] = req.local_model
    _autotrader['hard_stop_pct'] = max(1.0, min(10.0, req.hard_stop_pct))
    _autotrader['features'] = req.features
    _autotrader['pipeline_version'] = 3 if req.pipeline_version >= 3 else 2
    _autotrader['ai_mode'] = req.ai_mode if req.ai_mode in ('full', 'efficient', 'off') else 'efficient'
    _autotrader['compare_mode'] = bool(req.compare_mode)
    _autotrader['time_decay_hours'] = max(1.0, min(24.0, req.time_decay_hours))
    # Fresh shadow book every start — same starting equity as the active book
    global _shadow_engine_inst
    _shadow_engine_inst = TradingEngine('v35_shadow')
    _shadow_engine_inst._equity = max(100, req.starting_equity)
    ghost_lab.reset_all(max(100, req.starting_equity))   # fresh Ghost Lab books, same money
    _autotrader['status'] = 'starting'
    engine = get_trading_engine()
    engine._equity = _autotrader['starting_equity']
    # A new run's "Day P&L" should reflect this run, not whatever accumulated
    # across previous stop/start cycles today -- equity already resets here,
    # daily_pnl must too (lifetime_pnl is untouched; that one only clears on
    # a full RESET ALL).
    engine.daily_pnl = 0.0
    engine.daily_trades = 0
    _autotrader['_mtm_peak'] = engine._equity
    _autotrader['_mtm_pause_until'] = 0
    # Orphan cleanup: close any carried-over positions for assets no longer selected
    for _p in _ai_trades(engine):
        if _p.asset not in valid_assets:
            try:
                _r = await fetch_current_price(_p.asset)
                await engine.close_position(_p.id, _r.get('price', 0) or _p.entry_price, 'orphan_cleanup')
                forensic_log.log_event_simple('orphan_cleanup', _p.asset,
                    f"{_p.asset} de-selected on START -- position auto-closed")
            except Exception:
                pass
    save_bot_state()  # checkpoint the fresh run immediately
    asyncio.create_task(_autotrader_loop())
    picker.begin(engine)
    from telegram_bot import send_message
    size_label = f"${_autotrader['trade_size']:.0f}/trade" if _autotrader['trade_size'] > 0 else "Auto (Kelly)"
    asyncio.create_task(send_message(
        f"AUTOTRADER STARTED\n" + ("Picks: up to 5 up and 5 down out of about 480 funds and stocks\n" if picks else '')
        + (f"Assets: {', '.join(valid_assets)}\nTrade size: {size_label}\n" if valid_assets else '') +
        f"Interval: every {_autotrader['interval_minutes']} min\n"
        f"Mode: {'PAPER' if engine.paper_mode else 'LIVE'}\n"
        f"Starting equity: ${engine._equity:,.2f}"
    ))
    return {
        "ok": True, "assets": valid_assets, "picks": picks,
        "interval_minutes": _autotrader['interval_minutes'],
        "trade_size": _autotrader['trade_size'],
        "starting_equity": _autotrader['starting_equity'],
        "mode": "paper" if engine.paper_mode else "live",
        "pipeline_version": _autotrader['pipeline_version'],
        "ai_mode": _autotrader['ai_mode'],
        "compare_mode": _autotrader['compare_mode'],
        "force_trade": _autotrader['force_trade'],
    }


@app.post("/autotrader/stop")
async def autotrader_stop():
    _autotrader['enabled'] = False
    _autotrader['status'] = 'stopped'
    _autotrader['_loop_running'] = False
    save_bot_state()  # remember the stop — no auto-resume after restart
    engine = get_trading_engine()
    open_positions = engine.get_positions('open')
    from telegram_bot import send_message
    asyncio.create_task(send_message(
        f"AUTOTRADER STOPPED\nOpen positions: {len(open_positions)}\n"
        f"Equity: ${engine._equity:,.2f}\nTotal cycles: {_autotrader['total_cycles']}"
    ))
    return {"ok": True, "open_positions": len(open_positions), "equity": engine._equity,
            "total_cycles": _autotrader['total_cycles']}


async def _sell_v35(pos, price: float, why: str) -> dict:
    return await picker.close(_PickHands, pos, price, why) if pos.kind == 'pick' else await get_trading_engine().close_position(pos.id, price, why)


@app.post("/autotrader/cashout")
async def autotrader_cashout():
    return await _cash_out()


async def _cash_out(keep=()) -> dict:
    """V3.5 off and everything sold. keep: ids of trades that may stay a little longer."""
    _autotrader['enabled'] = False
    _autotrader['status'] = 'stopped'
    engine = get_trading_engine()
    closed = []
    total_pnl = 0.0
    for pos in list(engine.positions.values()):
        if pos.status != 'open' or pos.id in keep:
            continue
        try:
            price = await _price_of(pos)
            if price:
                close_result = await _sell_v35(pos, price, 'cashout')
                pnl = close_result.get('pnl', 0)
                total_pnl += pnl
                closed.append({'asset': pos.asset, 'direction': pos.direction,
                               'entry': pos.entry_price, 'exit': price, 'pnl': pnl})
        except Exception:
            continue
    save_bot_state()
    return {"ok": True, "closed": closed, "total_pnl": round(total_pnl, 2),
            "final_equity": round(engine._equity, 2)}


@app.post("/autotrader/cashout-winners")
async def autotrader_cashout_winners():
    """Close only positions currently in profit; leave losers open to recover.
    Does NOT stop the bot — losers keep being managed by the loop."""
    from telegram_bot import send_message
    engine = get_trading_engine()
    closed = []
    held = []
    total_pnl = 0.0
    for pos in list(engine.positions.values()):
        if pos.status != 'open':
            continue
        try:
            price = await _price_of(pos)
            if not price:
                continue
            if pos.direction == 'BUY':
                pnl_pct = (price - pos.entry_price) / pos.entry_price * 100
            else:
                pnl_pct = (pos.entry_price - price) / pos.entry_price * 100
            if pnl_pct > 0:
                close_result = await _sell_v35(pos, price, 'cashout_winners')
                pnl = close_result.get('pnl', 0)
                total_pnl += pnl
                closed.append({'asset': pos.asset, 'direction': pos.direction,
                               'entry': pos.entry_price, 'exit': price, 'pnl': pnl})
            else:
                held.append({'asset': pos.asset, 'direction': pos.direction,
                             'entry': pos.entry_price, 'pnl_pct': round(pnl_pct, 2)})
        except Exception:
            continue
    asyncio.create_task(send_message(
        f"💰 CASHOUT WINNERS: closed {len(closed)} winning positions for "
        f"${total_pnl:+,.2f} | {len(held)} losers held open"
    ))
    return {"ok": True, "closed": closed, "held": held,
            "total_pnl": round(total_pnl, 2),
            "winners_closed": len(closed), "losers_held": len(held),
            "final_equity": round(engine._equity, 2)}


@app.post("/autotrader/cashout-shadow")
async def autotrader_cashout_shadow():
    """Cash out the shadow (inactive-brain) book. Does NOT touch the main bot."""
    sh = get_shadow_engine()
    closed = []
    total_pnl = 0.0
    for pos in list(sh.positions.values()):
        if pos.status != 'open':
            continue
        try:
            r = await fetch_current_price(pos.asset)
            price = r.get('price', 0)
            if price:
                cr = await sh.close_position(pos.id, price, 'shadow_cashout_manual')
                total_pnl += cr.get('pnl', 0)
                closed.append({'asset': pos.asset, 'direction': pos.direction, 'pnl': cr.get('pnl', 0)})
        except Exception:
            continue
    save_bot_state()
    return {"ok": True, "closed": closed, "total_pnl": round(total_pnl, 2),
            "final_equity": round(sh._equity, 2)}


@app.get("/autotrader/status-shadow")
async def autotrader_status_shadow():
    """Status of the COMPARE-mode shadow book — the inactive brain's own ledger.
    Same shape as /autotrader/status so the dashboard can render it directly."""
    sh = get_shadow_engine()
    active_v = _autotrader.get('pipeline_version', 3)
    shadow_v = 2 if active_v >= 3 else 3
    open_positions = sh.get_positions('open')
    trade_log = sh.get_trade_log(20)
    wins = sum(1 for t in trade_log if t.get('pnl', 0) > 0)
    total = len(trade_log)
    now = int(time.time())
    unrealized_total = 0.0
    open_winners = 0
    open_losers = 0
    position_health = []
    for pos_data in open_positions:
        try:
            resp = await fetch_current_price(pos_data['asset'])
            price = resp.get('price', 0)
        except Exception:
            price = 0
        if price and pos_data.get('entry_price'):
            if pos_data['direction'] == 'BUY':
                pnl_pct = (price - pos_data['entry_price']) / pos_data['entry_price'] * 100
            else:
                pnl_pct = (pos_data['entry_price'] - price) / pos_data['entry_price'] * 100
            pnl_usd = pnl_pct / 100 * pos_data.get('size', 0)
            unrealized_total += pnl_usd
            if pnl_pct > 0:
                open_winners += 1
            else:
                open_losers += 1
            position_health.append({
                'asset': pos_data['asset'], 'direction': pos_data['direction'],
                'entry_price': pos_data['entry_price'], 'current_price': round(price, 4),
                'unrealized_pnl_pct': round(pnl_pct, 2), 'unrealized_pnl_usd': round(pnl_usd, 2),
                'if_closed_now': round(pnl_usd, 2),
                'age_minutes': round((now - pos_data.get('entry_time', now)) / 60),
                'sl_distance_pct': 0, 'tp_distance_pct': 0, 'entry_confidence': 0,
                'status': 'winning' if pnl_pct > 0 else ('flat' if pnl_pct == 0 else 'losing'),
            })
    all_recent = trade_log + [{'pnl': h['unrealized_pnl_usd']} for h in position_health]
    true_wins = sum(1 for t in all_recent if t.get('pnl', 0) > 0)
    true_total = len(all_recent)
    return {
        "enabled": _autotrader['enabled'], "status": _autotrader['status'],
        "brain": f"V{shadow_v}", "is_shadow": True,
        "compare_mode": _autotrader.get('compare_mode', False),
        "assets": _autotrader['assets'], "interval_minutes": _autotrader['interval_minutes'],
        "trade_size": _autotrader.get('trade_size', 0),
        "total_cycles": _autotrader['total_cycles'],
        "trades_opened": len(sh.positions),
        "last_cycle": _autotrader['last_cycle'], "seconds_until_next": 0,
        "heartbeat": sh.heartbeat(),
        "open_positions": open_positions, "recent_trades": trade_log,
        "win_rate": round((wins / total * 100) if total > 0 else 0, 1),
        "true_win_rate": round((true_wins / true_total * 100) if true_total > 0 else 0, 1),
        "all_time": sh.all_time_stats([h['unrealized_pnl_usd'] for h in position_health]),
        "mtm_equity": round(sh._equity + unrealized_total, 2),
        "unrealized_pnl": round(unrealized_total, 2),
        "cashout_impact": round(unrealized_total, 2),
        "open_winners": open_winners, "open_losers": open_losers,
        "position_health": position_health,
        "pipeline_version": shadow_v,
        "version_scoreboard": {
            vkey: {
                'decisions': sb['decisions'], 'resolved': sb['resolved'],
                'wins': sb['wins'], 'losses': sb['losses'],
                'win_rate': round(sb['wins'] / sb['resolved'] * 100, 1) if sb['resolved'] else 0,
                'avg_return_pct': round(sb['sum_ret'] / sb['resolved'], 3) if sb['resolved'] else 0,
            } for vkey, sb in _version_scoreboard.items()
        },
        "cycle_log": [], "lessons": {},
        "all_positions": sh.get_positions(),
    }


class AutotraderV2StartRequest(BaseModel):
    assets: list
    interval_minutes: int = 60
    trade_size: float = 0
    starting_equity: float = 10000
    hard_stop_pct: float = 5.0
    time_decay_hours: float = 7.0
    engine_mode: str = 'ai'   # 'bot' (zero-LLM ML ensemble), 'hybrid' (1 LLM call -- decision agent
                              # only, quant+news synthesized free), or 'ai' (real V2 3-agent pipeline)


@app.post("/autotrader/v2/start")
async def autotrader_v2_start(req: AutotraderV2StartRequest):
    """Start the independent V2 dashboard bot -- its own book, its own clock,
    separate from the main V3 bot and from Compare Mode's shadow book."""
    valid_assets = [a for a in req.assets if a in TRADEABLE]
    if not valid_assets:
        return {"ok": False, "error": f"No valid assets. Choose from: {TRADEABLE}"}
    global _v2_engine_inst
    _autotrader_v2['_run_generation'] += 1
    _autotrader_v2['_loop_running'] = False
    _autotrader_v2['enabled'] = True
    _autotrader_v2['assets'] = valid_assets
    _autotrader_v2['interval_minutes'] = max(10, req.interval_minutes)
    _autotrader_v2['trade_size'] = max(0, req.trade_size)
    _autotrader_v2['starting_equity'] = max(100, req.starting_equity)
    _autotrader_v2['hard_stop_pct'] = max(1.0, min(10.0, req.hard_stop_pct))
    _autotrader_v2['time_decay_hours'] = max(1.0, min(24.0, req.time_decay_hours))
    _autotrader_v2['engine_mode'] = req.engine_mode if req.engine_mode in ('bot', 'hybrid') else 'ai'
    _autotrader_v2['status'] = 'starting'
    # Fresh book every start, same as the main bot does on its own start.
    _v2_engine_inst = TradingEngine('botv2')
    _v2_engine_inst._equity = _autotrader_v2['starting_equity']
    save_bot_state()
    asyncio.create_task(_autotrader_v2_loop())
    return {
        "ok": True, "assets": valid_assets,
        "interval_minutes": _autotrader_v2['interval_minutes'],
        "trade_size": _autotrader_v2['trade_size'],
        "starting_equity": _autotrader_v2['starting_equity'],
        "engine_mode": _autotrader_v2['engine_mode'],
    }


@app.post("/autotrader/v2/stop")
async def autotrader_v2_stop():
    _autotrader_v2['enabled'] = False
    _autotrader_v2['status'] = 'stopped'
    _autotrader_v2['_loop_running'] = False
    save_bot_state()
    v2e = get_v2_engine()
    return {"ok": True, "open_positions": len(v2e.get_positions('open')),
            "equity": v2e._equity, "total_cycles": _autotrader_v2['total_cycles']}


@app.post("/autotrader/v2/cashout")
async def autotrader_v2_cashout():
    _autotrader_v2['enabled'] = False
    _autotrader_v2['status'] = 'stopped'
    v2e = get_v2_engine()
    closed = []
    total_pnl = 0.0
    for pos in list(v2e.positions.values()):
        if pos.status != 'open':
            continue
        try:
            result = await fetch_current_price(pos.asset)
            price = result.get('price', 0)
            if price:
                cr = await v2e.close_position(pos.id, price, 'cashout')
                pnl = cr.get('pnl', 0)
                total_pnl += pnl
                closed.append({'asset': pos.asset, 'direction': pos.direction,
                               'entry': pos.entry_price, 'exit': price, 'pnl': pnl})
        except Exception:
            continue
    save_bot_state()
    return {"ok": True, "closed": closed, "total_pnl": round(total_pnl, 2),
            "final_equity": round(v2e._equity, 2)}


@app.post("/autotrader/v2/cashout-winners")
async def autotrader_v2_cashout_winners():
    v2e = get_v2_engine()
    closed = []
    held = []
    total_pnl = 0.0
    for pos in list(v2e.positions.values()):
        if pos.status != 'open':
            continue
        try:
            result = await fetch_current_price(pos.asset)
            price = result.get('price', 0)
            if not price:
                continue
            pnl_pct = ((price - pos.entry_price) / pos.entry_price * 100 if pos.direction == 'BUY'
                       else (pos.entry_price - price) / pos.entry_price * 100)
            if pnl_pct > 0:
                cr = await v2e.close_position(pos.id, price, 'cashout_winners')
                pnl = cr.get('pnl', 0)
                total_pnl += pnl
                closed.append({'asset': pos.asset, 'direction': pos.direction,
                               'entry': pos.entry_price, 'exit': price, 'pnl': pnl})
            else:
                held.append({'asset': pos.asset, 'direction': pos.direction,
                             'entry': pos.entry_price, 'pnl_pct': round(pnl_pct, 2)})
        except Exception:
            continue
    save_bot_state()
    return {"ok": True, "closed": closed, "held": held, "total_pnl": round(total_pnl, 2),
            "winners_closed": len(closed), "losers_held": len(held),
            "final_equity": round(v2e._equity, 2)}


@app.get("/autotrader/v2/status")
async def autotrader_v2_status():
    """Status of the independent V2 dashboard bot. Same response shape as
    /autotrader/status so the frontend can render it with the same code."""
    v2e = get_v2_engine()
    hb = v2e.heartbeat()
    open_positions = v2e.get_positions('open')
    trade_log = v2e.get_trade_log(20)
    wins = sum(1 for t in trade_log if t.get('pnl', 0) > 0)
    total = len(trade_log)
    now = int(time.time())
    last = _autotrader_v2['last_cycle']
    interval_sec = _autotrader_v2['interval_minutes'] * 60
    secs_left = max(0, last + interval_sec - now) if (_autotrader_v2['enabled'] and last > 0) else 0

    unrealized_total = 0.0
    open_winners = 0
    open_losers = 0
    position_health = []
    for pos_data in open_positions:
        try:
            result = await fetch_current_price(pos_data['asset'])
            price = result.get('price', 0)
        except Exception:
            price = 0
        if price and pos_data.get('entry_price'):
            pnl_pct = ((price - pos_data['entry_price']) / pos_data['entry_price'] * 100
                       if pos_data['direction'] == 'BUY'
                       else (pos_data['entry_price'] - price) / pos_data['entry_price'] * 100)
            pnl_usd = pnl_pct / 100 * pos_data.get('size', 0)
            unrealized_total += pnl_usd
            if pnl_pct > 0:
                open_winners += 1
            else:
                open_losers += 1
            sl_dist = abs(price - pos_data.get('stop_loss', price)) / price * 100 if price else 0
            tp_dist = abs(pos_data.get('take_profit', price) - price) / price * 100 if price else 0
            position_health.append({
                'asset': pos_data['asset'], 'direction': pos_data['direction'],
                'entry_price': pos_data['entry_price'], 'current_price': round(price, 4),
                'unrealized_pnl_pct': round(pnl_pct, 2), 'unrealized_pnl_usd': round(pnl_usd, 2),
                'if_closed_now': round(pnl_usd, 2),
                'age_minutes': round((now - pos_data.get('entry_time', now)) / 60),
                'sl_distance_pct': round(sl_dist, 2), 'tp_distance_pct': round(tp_dist, 2),
                'entry_confidence': 0,
                'status': 'winning' if pnl_pct > 0 else ('flat' if pnl_pct == 0 else 'losing'),
            })
    mtm_equity = round(v2e._equity + unrealized_total, 2)
    all_recent = trade_log + [{'pnl': h['unrealized_pnl_usd']} for h in position_health]
    true_wins = sum(1 for t in all_recent if t.get('pnl', 0) > 0)
    true_total = len(all_recent)
    return {
        "enabled": _autotrader_v2['enabled'], "status": _autotrader_v2['status'],
        "engine_mode": _autotrader_v2.get('engine_mode', 'ai'),
        "assets": _autotrader_v2['assets'], "interval_minutes": _autotrader_v2['interval_minutes'],
        "trade_size": _autotrader_v2.get('trade_size', 0),
        "total_cycles": _autotrader_v2['total_cycles'],
        "trades_opened": _autotrader_v2['trades_opened'],
        "last_cycle": last, "seconds_until_next": secs_left,
        "heartbeat": hb, "open_positions": open_positions,
        "recent_trades": trade_log, "win_rate": round((wins / total * 100) if total > 0 else 0, 1),
        "true_win_rate": round((true_wins / true_total * 100) if true_total > 0 else 0, 1),
        "all_time": v2e.all_time_stats([h['unrealized_pnl_usd'] for h in position_health]),
        "mtm_equity": mtm_equity, "unrealized_pnl": round(unrealized_total, 2),
        "cashout_impact": round(unrealized_total, 2),
        "open_winners": open_winners, "open_losers": open_losers,
        "position_health": position_health,
        "cycle_log": _autotrader_v2['cycle_log'][-20:],
        "lessons": {}, "all_positions": v2e.get_positions(),
    }


# ─── AI mode, cost meter, FULL-vs-EFFICIENT comparison ──────────────────────

class AiModeRequest(BaseModel):
    mode: str


@app.post("/frozen/start")
async def frozen_start():
    """Turn the V2 FROZEN box on (it is off by default to save Railway money)."""
    ok = await frozen_box.ensure_running()
    return {"ok": ok, "running": frozen_box.alive(), "why": frozen_box.why_not()}


@app.post("/frozen/stop")
async def frozen_stop():
    """V2's own OFF switch: save its open trades, stop its loops, then turn its box off."""
    out = await _v2_box_stop_loops()
    await frozen_box.stop_process()
    return {"ok": True, "running": frozen_box.alive(), **out}


@app.get("/frozen/status")
async def frozen_status():
    return {"enabled": frozen_box.ENABLED, "running": frozen_box.alive(), "wanted": frozen_box.wanted(), "why": frozen_box.why_not()}


async def _v2_box_stop_loops() -> dict:
    """Save a full copy of V2 FROZEN's status (open trades included), then stop both of its loops."""
    out = {}
    try:
        if frozen_box.alive():
            _r = await frozen_box._client.get('/autotrader/status', timeout=60)
            if _r.status_code == 200:
                _d = {'saved_at': int(time.time()), **_r.json()}
                with open(os.path.join(_STATE_DIR, 'v2_last_status.json'), 'w') as _f:
                    json.dump(_d, _f)
                out['v2_open_trades_saved'] = len(_d.get('open_positions', []))
    except Exception as e:
        out['v2_open_trades_saved'] = f'error {e}'
    for path in ('/autotrader/stop', '/autotrader/v2/stop'):
        try:
            if frozen_box.alive():
                r = await frozen_box._client.post(path, json={}, timeout=30)
                out['v2_frozen' + path.replace('/', '_')] = r.status_code
        except Exception as e:
            out['v2_frozen' + path.replace('/', '_')] = f'error {e}'
    return out


@app.post("/bots/stop-all")
async def stop_all_bots():
    """Stop every bot in one go: V3.5, BOT/HYBRID and both loops of the V2 FROZEN box.
    Open paper positions stay protected by their stops. The AI mode is not changed."""
    out = {}
    try:
        auto.S['on'] = False      # first, so nothing is switched on again
        auto.save()
        claude_bot.stop()
        out['auto'] = out['claude'] = True
    except Exception as e:
        out['auto'] = f'error {e}'
    try:
        out['v35'] = (await autotrader_stop()) is not None
    except Exception as e:
        out['v35'] = f'error {e}'
    try:
        out['botv2'] = (await autotrader_v2_stop()) is not None
    except Exception as e:
        out['botv2'] = f'error {e}'
    try:
        dip_bot.stop()        # no new buys; what it owns is still sold by its rules
        out['dip_bot'] = True
    except Exception as e:
        out['dip_bot'] = f'error {e}'
    try:
        carry_bot.stop()
        out['safe_bot'] = True
    except Exception as e:
        out['safe_bot'] = f'error {e}'
    try:
        coin_bot.stop()       # no new picks; its book runs off within 7 days
        out['coin_bot'] = True
    except Exception as e:
        out['coin_bot'] = f'error {e}'
    try:
        night_bot.stop()      # buys nothing new; the night is sold at the next open, the day bets at 15:50
        out['night_bot'] = True
    except Exception as e:
        out['night_bot'] = f'error {e}'
    try:
        friend.stop()         # buys nothing new; what it holds is sold together with V3.5
        out['friend'] = True
    except Exception as e:
        out['friend'] = f'error {e}'
    out.update(await _v2_box_stop_loops())
    try:
        await frozen_box.stop_process()     # frees ~325 MB of Railway memory; its state stays saved
        out['v2_frozen_box'] = 'turned off'
    except Exception as e:
        out['v2_frozen_box'] = f'error {e}'
    return {"ok": True, "stopped": out}


@app.post("/ai/mode")
async def set_ai_mode(req: AiModeRequest):
    """Switch V3.5's AI setting live: full | efficient | off. Takes effect on the next cycle."""
    if req.mode not in ('full', 'efficient', 'off'):
        raise HTTPException(400, "mode must be full, efficient or off")
    _autotrader['ai_mode'] = req.mode
    save_bot_state()
    return {"ok": True, "ai_mode": req.mode}


@app.get("/ai/cost")
async def ai_cost(day: str = None):
    """Real DeepSeek usage and dollars (read from each reply), by mode / agent / book."""
    out = llm_gate.summary(day)
    out["ai_mode"] = _autotrader.get('ai_mode', 'efficient')
    out["daily_totals"] = llm_gate.totals_all_days()
    # every real HTTP attempt from every box (live + V2 FROZEN), incl. retries and failures
    out["all_requests"] = ai_guard.summary(day)
    return out


@app.post("/ai/brake/clear")
async def ai_brake_clear():
    """Lift the 'no money' brake by hand (after topping up or replacing the key)."""
    ai_guard.clear_brake()
    return {"ok": True, "brakes": ai_guard.brake_status()}


@app.get("/ai/compare")
async def ai_compare():
    """FULL vs EFFICIENT, from the trades each setting actually made. Returns are
    in % per trade after costs, so differently-sized books compare fairly."""
    from edge_report import report
    from config import get_asset_type as _gat
    from trading_engine import ROUND_TRIP_COST_BPS as _COST
    rows = {}
    prices = {}

    async def px(asset):
        if asset not in prices:
            try:
                prices[asset] = (await fetch_current_price(asset)).get('price', 0)
            except Exception:
                prices[asset] = 0
        return prices[asset]

    for book_name, eng in (('main', get_trading_engine()), ('shadow', get_shadow_engine())):
        for t in eng._trade_log:
            mode = t.get('ai_mode') or 'untagged'
            e, x = t.get('entry'), t.get('exit')
            if not e or not x:
                continue
            r = (x - e) / e * 100 * (1 if t.get('direction') == 'BUY' else -1)
            r -= _COST.get(_gat(t.get('asset', '')), 6) / 100.0
            rows.setdefault(mode, {'closed': [], 'open': []})['closed'].append(r)
        for p in [p for p in eng.positions.values() if p.status == 'open']:
            pr = await px(p.asset)
            if pr and p.ai_mode:
                r = (pr - p.entry_price) / p.entry_price * 100 * (1 if p.direction == 'BUY' else -1)
                rows.setdefault(p.ai_mode, {'closed': [], 'open': []})['open'].append(r)
    out = {}
    for mode, d in rows.items():
        c, o = d['closed'], d['open']
        wins = [x for x in c if x > 0]
        losses = [x for x in c if x < 0]
        gw, gl = sum(wins), -sum(losses)
        out[mode] = {
            'closed_trades': len(c), 'open_trades': len(o),
            'closed_win_rate': round(len(wins) / len(c) * 100, 1) if c else None,
            'real_win_rate': round((len(wins) + sum(1 for x in o if x > 0)) / (len(c) + len(o)) * 100, 1) if (c or o) else None,
            'avg_return_pct': round(sum(c) / len(c), 3) if c else None,
            'profit_factor': round(gw / gl, 2) if gl > 0 else None,
            'edge': report(c, o) if c else None,
        }
    return {"by_mode": out, "decision_scoreboard": {k: {kk: vv for kk, vv in v.items() if kk != 'open'}
            for k, v in _version_scoreboard.items() if k.startswith('mode_')},
            "ai_mode": _autotrader.get('ai_mode', 'efficient'), "compare_mode": bool(_autotrader.get('compare_mode'))}


def _backup_spend_text(day: str) -> str:
    """One line for the daily Telegram backup: that day's AI spend."""
    try:
        s = llm_gate.summary(day)
        tot = sum(b.get('usd', 0) for b in s['by_book'].values())
        return f"AI spend {day}: ${tot:.3f}"
    except Exception:
        return ''


@app.get("/storage/status")
async def storage_status():
    """Is data actually surviving? Volume mounted, files written, backup configured."""
    _out = trade_ledger.storage_status({
        'db_path': str(DB_PATH), 'db_bytes': os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0,
        'bot_state_file': _STATE_FILE, 'forensic_jsonl': forensic_log._JSONL,
        'ledger_rows_all_boxes': sum(b['n'] for b in trade_ledger.stats().values()),
        'bot_state_saved_at': _state_save_info.get('ok_at') or None,
        'bot_state_last_error': _state_save_info.get('last_error') or None,
    })
    _out['server_mb'] = frozen_box.server_mb()
    gone = _out['missing_keys'] = missing_keys()
    need, spare = [k for k in gone if k != 'OPENAI_API_KEY'], 'OPENAI_API_KEY' in gone
    if need:
        _out['problems'] = list(_out.get('problems') or []) + [
            "Missing in Railway -> your service -> Variables: " + "; ".join(f"{k} ({KEYS[k]})" for k in need) + "."]
    if spare:
        _out['notes'] = list(_out.get('notes') or []) + [f"OPENAI_API_KEY is not set: {KEYS['OPENAI_API_KEY']}."]
    if _state_save_info.get('last_error'):
        _out['problems'] = list(_out.get('problems') or []) + [
            "The bot's memory could not be saved (" + _state_save_info['last_error'] + "). "
            "A restart now would lose open trades and settings."]
    return _out


@app.get("/ledger/stats")
async def ledger_stats():
    """All-time closed-trade stats per box from the durable ledger (since it started)."""
    return {"boxes": trade_ledger.stats(), "storage_dir": trade_ledger.STORAGE_DIR,
            "volume_mounted": bool(trade_ledger.VOLUME)}


@app.get("/ledger/day/{day}")
async def ledger_day(day: str):
    return {"day": day, "trades": trade_ledger.read_day(day)}


@app.post("/storage/backup-now")
async def storage_backup_now():
    """Send the most recent day that has trades (or today) to Telegram, to prove the backup path works."""
    from telegram_bot import send_document, send_message
    days = sorted(f[:-6] for f in os.listdir(trade_ledger.LEDGER_DIR) if f.endswith('.jsonl')) \
        if os.path.isdir(trade_ledger.LEDGER_DIR) else []
    day = days[-1] if days else trade_ledger._utc_day()
    res = await trade_ledger.send_day(day, send_document, send_message, _backup_spend_text(day))
    return {"day": day, **res}


async def _take_snapshot(reason: str = 'hourly') -> dict:
    """One saved 'screenshot' of every box's numbers (see snapshots.py). Never raises."""
    snap = {'ts': int(time.time()), 'iso': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
            'reason': reason, 'commit': trade_ledger.commit(), 'boxes': {}}
    try:
        snap['boxes']['v35'] = snapshots.box_view(await autotrader_status())
    except Exception as e:
        snap['boxes']['v35'] = {'error': str(e)[:120]}
    try:
        snap['boxes']['botv2'] = snapshots.box_view(await autotrader_v2_status())
    except Exception as e:
        snap['boxes']['botv2'] = {'error': str(e)[:120]}
    try:
        if frozen_box.alive():
            r = await frozen_box._client.get('/autotrader/status', timeout=30)
            snap['boxes']['v2_frozen'] = snapshots.box_view(r.json()) if r.status_code == 200 else {'error': f'HTTP {r.status_code}'}
        else:
            snap['boxes']['v2_frozen'] = {'error': 'frozen box not running'}
    except Exception as e:
        snap['boxes']['v2_frozen'] = {'error': str(e)[:120]}
    try:
        g = await ghost_lab.report_all(get_trading_engine(), fetch_current_price)
        keep = ('label', 'trades', 'win_rate_real', 'avg_return_pct', 'total_return_pct', 'verdict')
        snap['ghost_lab'] = {
            'ghosts': {n: {k: v.get(k) for k in keep} for n, v in (g.get('ghosts') or {}).items()},
            'twins': {n: {k: v.get(k) for k in keep} for n, v in (g.get('twins') or {}).items()},
        }
    except Exception as e:
        snap['ghost_lab'] = {'error': str(e)[:120]}
    try:
        c = llm_gate.summary()
        snap['ai_spend_today'] = {'by_mode': {k: round(v['usd'], 4) for k, v in c['by_mode'].items()},
                                  'by_agent': {k: round(v['usd'], 4) for k, v in c['by_label'].items()},
                                  'calls': sum(v['calls'] for v in c['by_mode'].values())}
    except Exception as e:
        snap['ai_spend_today'] = {'error': str(e)[:120]}
    snapshots.save(snap)
    return snap


def _at_work() -> bool:
    """A bot is on, a trade is open somewhere, or AUTO waits for the market: the server must not fall asleep."""
    bots = [b.S for b in (night_bot, dip_bot, coin_bot, carry_bot, claude_bot)]
    return bool(auto.S['on'] or friend.S['on'] or friend.S['trades'] or _autotrader['enabled'] or _autotrader_v2['enabled'] or frozen_box.alive()
                or any(s['enabled'] or s.get('positions') for s in bots) or night_bot.S['night'] or night_bot.S['day'] or dip_bot.S['park']
                or any(p.status == 'open' for e in (get_trading_engine(), get_v2_engine()) for p in e.positions.values()))


async def _stay_awake(pause: float = 200):
    """Railway's free plan puts a server to sleep after five minutes without outgoing traffic, and nothing wakes it at the opening bell. A bot that keeps
    sending stays awake, its page says so. So while there is work, the app asks an exchange for the time now and then. All off: it may sleep, that is free."""
    import httpx
    while True:
        await asyncio.sleep(pause)
        try:
            if _at_work():
                async with httpx.AsyncClient(timeout=10) as c:
                    await c.get('https://www.okx.com/api/v5/public/time')
        except Exception:
            pass


async def _snapshot_loop():
    """Every SNAPSHOT_MINUTES (default 60), on its own clock, while any bot runs."""
    await asyncio.sleep(120)
    while True:
        try:
            running = bool(_autotrader.get('enabled')) or bool(_autotrader_v2.get('enabled'))
            if not running and frozen_box.alive():
                try:
                    r = await frozen_box._client.get('/autotrader/status', timeout=20)
                    running = bool(r.json().get('enabled')) if r.status_code == 200 else False
                except Exception:
                    pass
            if running:
                await _take_snapshot('hourly')
        except Exception as e:
            print(f"⚠ snapshot loop: {e}")
        await asyncio.sleep(snapshots.EVERY_MIN * 60)


@app.get("/snapshots")
@app.get("/snapshots.html")
async def serve_snapshots():
    fp = os.path.join(frontend_path, 'snapshots.html')
    if os.path.exists(fp):
        return FileResponse(fp)
    raise HTTPException(404, "snapshots.html not found")


@app.get("/snapshots/days")
async def snapshots_days():
    return {"days": snapshots.days(), "every_minutes": snapshots.EVERY_MIN}


@app.get("/snapshots/day/{day}")
async def snapshots_day(day: str):
    return {"day": day, "snapshots": snapshots.read_day(day)}


@app.post("/snapshots/now")
async def snapshots_now():
    snap = await _take_snapshot('manual')
    return {"ok": True, "ts": snap['ts'], "iso": snap['iso']}


@app.get("/home")
@app.get("/home.html")
async def serve_home():
    fp = os.path.join(frontend_path, 'home.html')
    if os.path.exists(fp):
        return FileResponse(fp)
    raise HTTPException(404, "home.html not found")


@app.get("/edge/report")
async def edge_report_endpoint():
    """Is each book's win rate real edge or a lucky sample? Uses the bot's own
    trades: closed P&L plus open positions marked to market, with confidence
    intervals. Verdict is EDGE only when the pessimistic end of expectancy is > 0."""
    from edge_report import report
    out = {}
    for name, eng in (('main', get_trading_engine()), ('shadow', get_shadow_engine()),
                      ('v2_dashboard', get_v2_engine())):
        open_p = []
        for p in [p for p in eng.positions.values() if p.status == 'open']:
            try:
                pr = (await fetch_current_price(p.asset)).get('price', 0)
            except Exception:
                pr = 0
            if pr:
                open_p.append((pr - p.entry_price) / p.entry_price
                              * (1 if p.direction == 'BUY' else -1) * p.size)
        # all-time closed trades from the saved ledger, so restarts and STARTs do not reset the count
        _rows = [r.get('pnl_usd') or 0 for r in trade_ledger.read_all() if r.get('box') == eng.box]
        out[name] = report(_rows or [t.get('pnl', 0) for t in eng._trade_log], open_p)
    out['_main_brain'] = f"V{_autotrader.get('pipeline_version', 3)}"
    return out


# ── SAFE BOT, the Claude exam, and the one-click data download ─────────────

@app.get("/assets")
async def assets_list():
    return {"assets": TRADEABLE, "new": [a for a in TRADEABLE if a not in ALL_ASSETS]}


@app.get("/dip/status")
async def dip_status():
    return dip_bot.status()


@app.post("/dip/start")
async def dip_start():
    dip_bot.start()
    return {"ok": True}


@app.post("/dip/stop")
async def dip_stop():
    dip_bot.stop()
    return {"ok": True}


_dip_look = {'t': 0, 'job': None}


@app.get("/dip/look")
async def dip_look():
    """What the Dip bot sees right now (last market day when the market is shut). Buys nothing. Read at most once in 10 minutes."""
    if not _dip_look['job'] or time.time() - _dip_look['t'] > 600:
        _dip_look.update(t=time.time(), job=asyncio.create_task(dip_bot.scan(trade=False)))
    try:
        return await asyncio.shield(_dip_look['job'])
    except Exception as e:
        _dip_look['job'] = None
        return {"error": str(e)[:200]}


# ── the friend's Alpaca account (friend.py), practice money ──

@app.get("/broker/status")
async def broker_status():
    return friend.status()


@app.post("/broker/start")
async def broker_start():
    return friend.start()


@app.post("/broker/stop")
async def broker_stop():
    return friend.stop(sell_all=True)


@app.get("/friend/{key}")
async def friend_page(key: str):
    if not friend.right(key):
        raise HTTPException(404)
    return FileResponse(os.path.join(frontend_path, 'friend.html'), headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer', 'X-Robots-Tag': 'noindex'})


@app.get("/friend/{key}/data")
async def friend_data(key: str):
    if not friend.right(key):
        raise HTTPException(404)
    return friend.status()


@app.post("/friend/{key}/stop")
async def friend_stop(key: str):
    if not friend.right(key):
        raise HTTPException(404)
    return friend.stop(sell_all=True)


@app.get("/carry/status")
async def carry_status():
    return carry_bot.status()


@app.post("/carry/start")
async def carry_start(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    carry_bot.start(float((body or {}).get('equity') or 0))
    return {"ok": True}


@app.post("/carry/stop")
async def carry_stop():
    carry_bot.stop()      # open pairs are still looked after until their fee drops below zero
    return {"ok": True, "open": len(carry_bot.S['positions'])}


@app.get("/coins/status")
async def coins_status():
    return coin_bot.status()


@app.post("/coins/start")
async def coins_start():
    coin_bot.start()
    return {"ok": True}


@app.post("/coins/stop")
async def coins_stop():
    coin_bot.stop()       # no new picks; the open bets run off within 7 days
    return {"ok": True, "open": len(coin_bot.S['positions'])}


@app.get("/night/status")
async def night_status():
    return night_bot.status()


@app.post("/night/start")
async def night_start():
    night_bot.start()
    return {"ok": True}


@app.post("/night/stop")
async def night_stop():
    night_bot.stop()      # the night is still sold at the next open, the day bets at 15:50
    return {"ok": True, "open": len(night_bot.S['night']) + len(night_bot.S['day'])}


_dry_looks = {}      # name -> (time, job)


async def _dry_look(name: str, read):
    """A look without trading, at most once in 10 minutes."""
    t, job = _dry_looks.get(name, (0, None))
    if not job or time.time() - t > 600:
        job = asyncio.create_task(read())
        _dry_looks[name] = (time.time(), job)
    try:
        return await asyncio.shield(job)
    except Exception as e:
        _dry_looks.pop(name, None)
        return {"error": str(e)[:200]}


@app.get("/night/look")
async def night_look():
    """What the Night & Day bot would buy with the last prices. Buys nothing."""
    return await _dry_look('night', night_bot.look)


@app.get("/picks/status")
async def picks_status():
    return {"on": _picks_on(), **picker.status(get_trading_engine())}


@app.get("/picks/look")
async def picks_look():
    """What V3.5 would pick with the prices of now. Buys nothing and asks no AI."""
    return await _dry_look('picks', picker.dry)


@app.get("/exam")
async def exam_report():
    return {"contestants": exam.report(), "recent": exam.ROWS[-60:], "assets": exam.ASSETS}


@app.get("/votes")
async def votes_report():
    """Who has earned a say in the size of V3.5's bets (votes.py)."""
    return votes.report()


@app.get("/exam/brief")
async def exam_brief():
    return await exam.brief(fetch_candles, fetch_asset_news)


@app.post("/exam/calls")
async def exam_calls(request: Request):
    """Claude's daily calls. The server stamps price and time itself. Set EXAM_KEY in Railway to lock it."""
    key = os.environ.get('EXAM_KEY', '')
    if key and request.headers.get('x-exam-key') != key:
        raise HTTPException(403, 'wrong key')
    if int(request.headers.get('content-length') or 0) > 20000:
        raise HTTPException(413, 'too large')
    body = await request.json()
    if not isinstance(body, dict) or body.get('who') != 'claude' or not isinstance(body.get('calls'), list) \
            or not all(isinstance(c, dict) for c in body['calls']):
        raise HTTPException(400, 'expected {"who":"claude","calls":[...]}')
    return await exam.submit(body['calls'], fetch_current_price, fetch_candles)


# ── AUTO: one switch for the whole trading day, and Claude trading next to V3.5 ──

class _PickHands:
    """What picker.py may do with V3.5's book."""
    engine = staticmethod(get_trading_engine)
    save = staticmethod(save_bot_state)

    @staticmethod
    def on() -> bool:
        return _picks_on() and time.time() >= (_autotrader.get('_mtm_pause_until') or 0)

    @staticmethod
    def ai() -> tuple:
        from config import DEEPSEEK_API_KEY
        return _autotrader.get('ai_mode', 'efficient'), DEEPSEEK_API_KEY or ''

    @staticmethod
    def opened(p, why: dict):
        _autotrader['trades_opened'] += 1
        forensic_log.log_trade_open(p.asset, p.direction, p.entry_price, p.size, p.stop_loss, 0, 0, f"pick_look_{why['look']}", autopsy={'pick': why})

    @staticmethod
    def closed(p, why: str):
        _autotrader['trades_closed'] += 1
        forensic_log.log_trade_close(p.asset, p.direction, p.entry_price, p.exit_price, p.pnl, why, hold_seconds=p.exit_time - p.entry_time, was_correct=p.pnl > 0)

    @staticmethod
    def looked(k: int, sold: list, opened: list, names: int):
        from telegram_bot import send_message
        if sold or opened or picker.S['wait'] or not k:
            say = lambda p: f"{p.asset} ({pick_news.bet(p.asset, picker.side_of(p), picker.about(p.asset))})"
            asyncio.create_task(send_message(f"V3.5 PICKS out of {names} funds and stocks\nNew: {', '.join(map(say, opened)) or 'nothing good enough'}" + (f"\nSwapped out: {', '.join(sold)}" if sold else '') + (f"\nBuys at the next trade: {', '.join(x['asset'] for x in picker.S['wait'])}" if picker.S['wait'] else '')))

    @staticmethod
    def ended(day: dict):
        from telegram_bot import send_message
        if day['trades']:
            asyncio.create_task(send_message(f"V3.5 PICKS, day over: won {day['won']} of {day['trades']}, ${day['usd']:+,.0f} after costs"))


class _Hands:
    """What auto.py may do."""
    @staticmethod
    async def money():
        engine, v35 = get_trading_engine(), 0.0
        for p in [p for p in engine.positions.values() if p.status == 'open']:
            px = await _price_of(p) or p.entry_price
            v35 += p.size * ((px / p.entry_price - 1) * (1 if p.direction == 'BUY' else -1) - (p.fee_bps or _tengine.cost_bps(p.asset)) / 1e4)
        return {'v35': engine._equity + v35, 'claude': claude_bot.worth(), 'night': night_bot.status()['cash_out_now'], 'dip': dip_bot.status()['cash_out_now']}

    @staticmethod
    async def open_day(day):
        for b in (night_bot, dip_bot):
            if not b.S['enabled'] and not b.S['killed']:      # a bot that stopped itself after a big loss waits for Bob
                b.start()
        claude_bot.start(day)
        if not _autotrader['enabled']:
            r = await autotrader_start(AutotraderStartRequest(          # the picks only: coins trade day and night and have their own bot
                assets=[], interval_minutes=30, trade_size=_autotrader['trade_size'] or 10000, starting_equity=get_trading_engine()._equity,
                hard_stop_pct=5, pipeline_version=3, force_trade=True, ai_mode='efficient'))
            if not r.get('ok'):
                raise RuntimeError(r.get('error'))

    @staticmethod
    async def close_day():
        await _cash_out(keep=picker.may_stay(time.time()))       # the picks that still run are sold by picker.py 90 seconds before the close
        claude_bot.stop()
        return await claude_bot.sell_all(fetch_current_price) + sum(p.status == 'open' for p in get_trading_engine().positions.values())

    @staticmethod
    async def switch_off():
        await autotrader_stop()
        claude_bot.stop()


@app.get("/auto/status")
async def auto_status():
    return auto.status()


@app.post("/auto/start")
async def auto_start():
    """Every trading day: start at the open, sell and switch off before the close. STOP ALL ends it."""
    auto.S['on'] = True
    auto.S['opened'] = '' if not _autotrader['enabled'] and not claude_bot.S['enabled'] else auto.S['opened']
    auto.save()
    did = await auto.step(time.time(), _Hands)
    return {"ok": True, "did": did or 'waiting for the market to open', **auto.status()}


@app.get("/rounds")
async def rounds_report():
    """V3.5, half hour by half hour, as if every check closed and reopened the trade (before fees)."""
    return rounds.report()


@app.get("/claude/status")
async def claude_status():
    return claude_bot.status()


@app.get("/claude/brief")
async def claude_brief(ask: str = ''):
    """Without ask: the whole menu, the market, Claude's own trades. With ask=NVDA,KOLD: the details of these names (at most 8)."""
    if not claude_bot.S['enabled']:
        return {"enabled": False, "say": "Switched off or market closed. Do nothing."}
    now, menu, market, problem = {}, [], {}, ''
    want = [a for a in dict.fromkeys(re.findall(r'[A-Z0-9.^=-]{1,12}', ask.upper())) if a][:8]
    try:
        now = await claude_menu.prices()
        if not want:
            menu, market = claude_menu.lines(now, tuple(claude_bot.S['positions'])), await claude_menu.market()
    except Exception as e:
        problem = f'the menu could not be read: {str(e)[:100] or type(e).__name__}'
    can = _claude_assets()
    unknown = [a for a in want if a not in can]
    show = [a for a in want if a in can] if want else list(claude_bot.S['positions'])
    if not menu and not want:
        show = list(dict.fromkeys([*show, *([*_autotrader['assets'], *picker.names_for_claude()] if _picks_on() else _autotrader['assets'])]))[:16]      # no menu: V3.5's names, as before
    if not menu and not show:
        return {"enabled": True, "assets": [], "say": "No prices of today yet. Nothing to trade now. Do nothing.", "problem": problem or claude_menu.T['error'] or None}
    out = await claude_bot.brief(await exam.brief(fetch_candles, _claude_news, show) if show else {'assets': []}, fetch_candles, claude_menu.terms)
    for r in out['assets']:
        if r['asset'] in now or r['asset'] in picker.S['what']:
            x = pick_news.about(r['asset'], now[r['asset']]['name']) if r['asset'] in now else picker.about(r['asset'])
            fund = pick_news.fund_text(r['asset'], x['x'])
            r['what'] = f"{fund} on {x['what']}: it {'falls' if x['x'] < 0 else 'rises'} when {x['what']} rises" if fund else x['what']
    if unknown:
        out['not_on_the_menu'] = unknown
    if menu:
        out.update(market=market, menu=menu, how_to_read_the_menu='One line for each thing, the most unusual move first. Moves are those of the thing itself in %, not of its 2x or 3x fund. After the | the tickers: "SOXS -3x" rises three times as much as chip makers fall. '
                   'Quiet things are not listed, but every fund or stock V3.5 may trade can be asked for and traded.',
                   how_more='GET /claude/brief?ask=NVDA,KOLD (up to 8 tickers) gives news, 15-minute prices, costs, the stop and the biggest size. Look at the details before you open a trade.')
    out['problem'] = problem or claude_menu.T['error'] or None
    return out


def _claude_assets() -> list:
    """What Claude may trade: everything on its menu (the same names V3.5 chooses from), V3.5's coins, and V3.5's own best names when the menu could not be read."""
    return list(dict.fromkeys([*_autotrader['assets'], *(claude_menu.T['names'] if claude_menu.T['day'] == picker.day_of(time.time()) else []), *(picker.names_for_claude() if _picks_on() else [])]))


async def _claude_price(asset: str) -> dict:
    """The price of now. Funds and stocks from the menu: read the same way as V3.5's picks, with the age of the price in seconds."""
    x = (await picker.live([asset])).get(asset) if asset in picker.S['what'] or claude_menu.knows(asset) else None
    return {'price': x['price'], 'age': x['age']} if x else await fetch_current_price(asset)


async def _claude_news(asset, name, kind):
    """News about the thing a fund follows, not about the fund."""
    if asset in picker.S['what']:
        return await pick_news.headlines(asset, picker.about(asset), 8)
    if claude_menu.knows(asset):
        q = claude_menu.T['now'].get(asset) or {}
        return await pick_news.headlines(asset, pick_news.about(asset, q.get('name', '')), 8)
    return await fetch_asset_news(asset, name, kind)


@app.post("/claude/trade")
async def claude_trade(request: Request):
    key = os.environ.get('EXAM_KEY', '')
    if key and request.headers.get('x-exam-key') != key:
        raise HTTPException(403, 'wrong key')
    if int(request.headers.get('content-length') or 0) > 20000:
        raise HTTPException(413, 'too large')
    body = await request.json()
    if not isinstance(body, dict) or not isinstance(body.get('orders'), list) or not all(isinstance(c, dict) for c in body['orders']):
        raise HTTPException(400, 'expected {"note":"...","orders":[...]}')
    try:
        await claude_menu.ready()
    except Exception as e:
        print(f'CLAUDE MENU: {e}')
    return await claude_bot.trade(body['orders'], _claude_assets(), _claude_price, body.get('note', ''), claude_menu.terms)


@app.get("/export/summary.txt")
async def export_summary():
    return PlainTextResponse(await asyncio.to_thread(export_pack.summary_text))


_export_lock = asyncio.Lock()


@app.get("/export/all.zip")
async def export_all():
    from starlette.background import BackgroundTask
    async with _export_lock:       # one at a time: it reads the whole history
        path = await asyncio.to_thread(export_pack.build_zip)
    return FileResponse(path, media_type='application/zip', background=BackgroundTask(os.unlink, path),
                        filename=f"ultramax_data_{time.strftime('%Y-%m-%d')}.zip")


@app.get("/v2/last")
async def v2_last():
    """What V2 FROZEN looked like the moment it was last stopped (open trades included)."""
    try:
        return json.load(open(os.path.join(_STATE_DIR, 'v2_last_status.json')))
    except FileNotFoundError:
        return {}


@app.get("/ghosts")
async def ghosts_report():
    """GHOST LAB (read-only): V3.5's real book next to 3 free side-books that
    reuse the same AI decisions with one stricter rule each. % per trade."""
    out = await ghost_lab.report_all(get_trading_engine(), fetch_current_price)
    out['running'] = bool(_autotrader.get('enabled')) and int(_autotrader.get('pipeline_version', 3) or 3) >= 3
    return out


@app.get("/autotrader/status")
async def autotrader_status():
    engine = get_trading_engine()
    hb = engine.heartbeat()
    open_positions = engine.get_positions('open')
    trade_log = engine.get_trade_log(20)
    wins = sum(1 for t in trade_log if t.get('pnl', 0) > 0)
    total = len(trade_log)
    win_rate = (wins / total * 100) if total > 0 else 0
    now = int(time.time())
    last = _autotrader['last_cycle']
    interval_sec = _autotrader['interval_minutes'] * 60
    if _autotrader['enabled'] and last > 0:
        next_at = last + interval_sec
        secs_left = max(0, next_at - now)
    else:
        secs_left = 0

    # ── Mark-to-market: compute unrealized P&L for every open position
    unrealized_total = 0.0
    open_winners = 0
    open_losers = 0
    position_health = []
    for pos_data in open_positions:
        try:
            price = await _price_of(engine.positions[pos_data['id']])
        except Exception:
            price = 0
        if price and pos_data.get('entry_price'):
            if pos_data['direction'] == 'BUY':
                pnl_pct = (price - pos_data['entry_price']) / pos_data['entry_price'] * 100
            else:
                pnl_pct = (pos_data['entry_price'] - price) / pos_data['entry_price'] * 100
            pnl_usd = pnl_pct / 100 * pos_data.get('size', 0)
            unrealized_total += pnl_usd
            if pnl_pct > 0:
                open_winners += 1
            else:
                open_losers += 1
            age_min = round((now - pos_data.get('entry_time', now)) / 60)
            sl_dist = abs(price - pos_data.get('stop_loss', price)) / price * 100 if price else 0
            tp_dist = abs(pos_data.get('take_profit', price) - price) / price * 100 if price else 0
            position_health.append({
                'asset': pos_data['asset'],
                'direction': pos_data['direction'],
                'entry_price': pos_data['entry_price'],
                'current_price': round(price, 4),
                'unrealized_pnl_pct': round(pnl_pct, 2),
                'unrealized_pnl_usd': round(pnl_usd, 2),
                'if_closed_now': round(pnl_usd, 2),
                'age_minutes': age_min,
                'sl_distance_pct': round(sl_dist, 2),
                'tp_distance_pct': round(tp_dist, 2),
                'entry_confidence': pos_data.get('entry_confidence', 0),
                'status': 'winning' if pnl_pct > 0 else ('flat' if pnl_pct == 0 else 'losing'),
            })

    mtm_equity = round(engine._equity + unrealized_total, 2)
    all_recent = trade_log + [{'pnl': h['unrealized_pnl_usd']} for h in position_health]
    true_wins = sum(1 for t in all_recent if t.get('pnl', 0) > 0)
    true_total = len(all_recent)
    true_win_rate = round((true_wins / true_total * 100) if true_total > 0 else 0, 1)
    cashout_impact = round(unrealized_total, 2)

    return {
        "enabled": _autotrader['enabled'], "status": _autotrader['status'],
        "picks_on": _picks_on(), "picks": picker.status(engine),
        "assets": _autotrader['assets'], "interval_minutes": _autotrader['interval_minutes'],
        "trade_size": _autotrader.get('trade_size', 0),
        "total_cycles": _autotrader['total_cycles'],
        "trades_opened": _autotrader['trades_opened'],
        "last_cycle": last,
        "seconds_until_next": secs_left,
        "heartbeat": hb, "open_positions": open_positions,
        "recent_trades": trade_log, "win_rate": round(win_rate, 1),
        "true_win_rate": true_win_rate,
        "all_time": engine.all_time_stats([h['unrealized_pnl_usd'] for h in position_health]),
        "mtm_equity": mtm_equity,
        "unrealized_pnl": round(unrealized_total, 2),
        "cashout_impact": cashout_impact,
        "open_winners": open_winners,
        "open_losers": open_losers,
        "position_health": position_health,
        "pipeline_version": _autotrader.get('pipeline_version', 3),
        "ai_mode": _autotrader.get('ai_mode', 'efficient'),
        "compare_mode": _autotrader.get('compare_mode', False),
        "version_scoreboard": {
            vkey: {
                'decisions': sb['decisions'], 'resolved': sb['resolved'],
                'wins': sb['wins'], 'losses': sb['losses'],
                'win_rate': round(sb['wins'] / sb['resolved'] * 100, 1) if sb['resolved'] else 0,
                'avg_return_pct': round(sb['sum_ret'] / sb['resolved'], 3) if sb['resolved'] else 0,
            } for vkey, sb in _version_scoreboard.items()
        },
        "cycle_log": _autotrader['cycle_log'][-20:],
        "lessons": {asset: lessons[-5:] for asset, lessons in _trade_lessons.items()},
        "votes": votes.report(),
        "sentry": {
            "enabled": _autotrader.get('sentry_enabled', True),
            "wakes_this_interval": _autotrader.get('_wake_count', 0),
            "last_wake_reason": _autotrader.get('_wake_reason', ''),
            "watching": len(_ai_trades(engine)),
        },
        "force_trade": _autotrader.get('force_trade', True),
        "all_positions": engine.get_positions(),
        "self_correction": {asset: {
            'wins': a['wins'], 'losses': a['losses'], 'total': a['total'],
            'win_rate': round(a['wins'] / a['total'] * 100, 1) if a['total'] > 0 else 0,
            'streak': a['streak'], 'size_factor': _get_asset_size_factor(asset),
        } for asset, a in _asset_accuracy.items()},
    }


# ─── Forensic Log Endpoints ─────────────────────────────────────────────

@app.get("/forensic/stats")
async def forensic_stats():
    return forensic_log.stats()


@app.get("/forensic/log")
async def forensic_log_get(limit: int = 200, asset: str = None, type: str = None):
    events = forensic_log.get_events(limit=limit, asset_filter=asset, type_filter=type)
    return {"events": events, "count": len(events)}


@app.get("/forensic/export")
async def forensic_export(asset: str = None):
    text = forensic_log.export_text(asset_filter=asset)
    return PlainTextResponse(content=text, media_type="text/plain")


@app.get("/forensic/export.json")
async def forensic_export_json(asset: str = None):
    events = forensic_log.get_events(limit=5000, asset_filter=asset)
    return {
        "generated": int(time.time()),
        "total_events": len(events),
        "events": events,
    }


@app.post("/forensic/clear")
async def forensic_clear():
    forensic_log.clear()
    return {"ok": True}


@app.post("/autotrader/reset")
async def autotrader_reset():
    """Full factory reset — wipes all state back to zero."""
    global _trade_lessons, _asset_accuracy, _session_predictions, _ml_cache, _gate_stats

    _autotrader['enabled'] = False
    _autotrader['status'] = 'stopped'
    _autotrader['_loop_running'] = False
    _autotrader['last_cycle'] = 0
    _autotrader['total_cycles'] = 0
    _autotrader['trades_opened'] = 0
    _autotrader['trades_closed'] = 0
    _autotrader['cycle_log'] = []

    engine = get_trading_engine()
    engine.positions.clear()
    engine.daily_pnl = 0.0
    engine.daily_trades = 0
    engine.lifetime_pnl = 0.0
    engine._equity = _autotrader.get('starting_equity', 10000)
    engine._trade_log.clear()
    picker.reset()

    _trade_lessons.clear()
    _asset_accuracy.clear()
    _session_predictions.clear()
    _ml_cache.clear()
    _gate_stats['trades'] = 0
    _gate_stats['wins'] = 0

    _equity_tracker._curve.clear()

    forensic_log.clear()

    # Wipe the crash-proof memory and the shadow book too
    global _shadow_engine_inst
    _shadow_engine_inst = TradingEngine('v35_shadow')
    _shadow_engine_inst._equity = _autotrader.get('starting_equity', 10000)
    ghost_lab.reset_all(_autotrader.get('starting_equity', 10000))
    for sb in _version_scoreboard.values():
        sb.update({'decisions': 0, 'resolved': 0, 'wins': 0, 'losses': 0, 'sum_ret': 0.0, 'open': {}})
    clear_bot_state()

    return {"ok": True, "message": "Full reset complete — all history, trades, and AI learning wiped"}


# ─── Portfolio Scanner ───────────────────────────────────────────────────

@app.get("/portfolio/scan")
async def portfolio_scan():
    try:
        return await scan_portfolio()
    except Exception as e:
        return {"assets": [], "error": str(e)}


# ─── Equity Tracker ─────────────────────────────────────────────────────

@app.get("/equity")
async def get_equity():
    return {
        "curve": _equity_tracker.get_curve(),
        "stats": _equity_tracker.get_stats(),
    }


# ─── Calibration ────────────────────────────────────────────────────────

@app.get("/calibrate")
async def get_calibration(asset: str = 'BTC', horizon: int = 4):
    preds = await get_predictions(asset, 500)
    cal = await calibrate_confidence(50, asset, horizon, preds)
    return cal


# ─── WebSocket ──────────────────────────────────────────────────────────

from fastapi import WebSocket as WSType


@app.websocket("/ws")
async def ws_endpoint(websocket: WSType):
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "pong", "ts": int(time.time())})
    except Exception:
        ws_manager.disconnect(websocket)


@app.get("/db/status")
async def db_status():
    """Database statistics."""
    import aiosqlite
    async with aiosqlite.connect(DB_PATH) as db:
        stats = {}
        tables = ['price_data', 'news_sentiment', 'articles', 'predictions',
                  'sentiment_snapshots', 'macro_events', 'accuracy_stats', 'pattern_memory', 'clusters']
        for table in tables:
            try:
                cursor = await db.execute(f"SELECT COUNT(*) FROM {table}")
                row = await cursor.fetchone()
                stats[table] = row[0]
            except Exception:
                stats[table] = 0
        # Latest data per asset
        cursor = await db.execute(
            "SELECT asset, MAX(ts) as latest, COUNT(*) as cnt FROM price_data GROUP BY asset"
        )
        assets = await cursor.fetchall()
        stats['assets'] = [{'asset': r[0], 'latest': r[1], 'hours': r[2]} for r in assets]
    return stats


# ─── V5: Periodic Model Retrain Check ──────────────────────────────────────

async def _periodic_retrain_check():
    """Check every 6 hours if any models need retraining."""
    await asyncio.sleep(60)  # wait for startup
    first = True
    while True:
        try:
            # (This used to call a function that does not exist, so it crashed every time and the
            # models were only refreshed by a restart.) Startup trains stale models itself, so the
            # first pass is skipped; after that anything older than 7 days is retrained.
            if not first:
                await _ensure_ml_models_fresh()
            first = False
            # Decay RL trust scores toward neutral
            get_rl_lite().decay_unused()
        except Exception as e:
            print(f"[V5] Retrain check error: {e}")
        await asyncio.sleep(6 * 3600)  # every 6 hours


# ─── V5: New Intelligence Endpoints ────────────────────────────────────────

@app.get("/v5/funding-oi/{asset}")
async def v5_funding_oi(asset: str):
    return await get_funding_oi_combined(asset)


@app.get("/v5/liquidations/{asset}")
async def v5_liquidations(asset: str):
    from indicators import compute_indicators
    candles = await fetch_candles(asset, '1h', 50)
    price = candles[-1]['close'] if candles else 0
    return await get_liquidation_intel(asset, price)


@app.get("/v5/order-flow/{asset}")
async def v5_order_flow(asset: str):
    return await get_order_flow(asset)


@app.get("/v5/volume-profile/{asset}")
async def v5_volume_profile(asset: str):
    candles = await fetch_candles(asset, '1h', 200)
    if not candles:
        return {"available": False}
    vp = compute_volume_profile(candles)
    signal = volume_profile_signal(vp, candles[-1]['close']) if vp.get('available') else {}
    return {"profile": vp, "signal": signal}


@app.get("/v5/tick-structure/{asset}")
async def v5_tick_structure(asset: str):
    return get_tick_engine().get_micro_structure(asset)


@app.get("/v5/rl-report")
async def v5_rl_report():
    return get_rl_lite().get_report()


@app.get("/v5/execution-report")
async def v5_execution_report():
    return get_execution_optimizer().get_report()


@app.post("/ml/train-historical")
async def ml_train_historical(assets: str = None, horizon_bars: int = 1):
    """Train per-asset ML models on real 2-year hourly history (Yahoo) + our own
    rated trades. Pass ?assets=BTC,ETH to limit; omit for all. Runs inline."""
    from ml_trainer import train_all
    subset = [a.strip() for a in assets.split(',')] if assets else None
    results = await train_all(subset, horizon_bars=horizon_bars)
    ok = [r for r in results if r.get('ok')]
    return {
        "trained": len(ok), "total": len(results),
        "avg_cv_accuracy": round(sum(r['cv_accuracy'] for r in ok) / len(ok), 1) if ok else None,
        "results": results,
    }


@app.get("/calibration")
async def calibration_curve(asset: str = None, min_per_bucket: int = 5):
    """The single most important honesty check in the whole system: when the
    judge says 55% confidence, does that trade actually win ~55% of the time?
    If this curve is flat/wrong, the confidence number is decoration and every
    downstream decision (sizing, conviction gates) rests on
    sand. Buckets every rated prediction by confidence decile and reports the
    REAL win rate in each bucket, plus isotonic-regression-ready raw pairs."""
    preds = await get_predictions(asset, 2000)
    rated = [p for p in preds if p.get('feedback') in ('correct', 'wrong') and p.get('confidence') is not None]
    if len(rated) < 10:
        return {"available": False, "reason": f"need 10+ rated predictions, have {len(rated)}"}

    buckets = {}
    for p in rated:
        conf = p['confidence']
        bucket = min(95, max(45, int(conf // 5) * 5))  # 5-point buckets, 45-95
        b = buckets.setdefault(bucket, {'n': 0, 'wins': 0})
        b['n'] += 1
        if p['feedback'] == 'correct':
            b['wins'] += 1

    curve = []
    total_abs_gap = 0.0
    n_meaningful = 0
    for bucket in sorted(buckets):
        b = buckets[bucket]
        if b['n'] < min_per_bucket:
            continue
        actual = b['wins'] / b['n'] * 100
        gap = actual - bucket  # positive = underconfident, negative = overconfident
        curve.append({
            "confidence_bucket": bucket, "n": b['n'],
            "actual_win_rate": round(actual, 1), "gap": round(gap, 1),
        })
        total_abs_gap += abs(gap) * b['n']
        n_meaningful += b['n']

    mean_abs_gap = round(total_abs_gap / n_meaningful, 1) if n_meaningful else None
    verdict = "not enough data yet"
    if mean_abs_gap is not None:
        if mean_abs_gap <= 5:
            verdict = "well-calibrated -- confidence numbers are trustworthy"
        elif mean_abs_gap <= 12:
            verdict = "moderately miscalibrated -- consider isotonic recalibration"
        else:
            verdict = "POORLY CALIBRATED -- confidence is close to decoration; fix before trusting sizing off it"

    return {
        "available": True,
        "asset": asset or "all assets",
        "n_rated": len(rated),
        "curve": curve,
        "mean_absolute_calibration_gap": mean_abs_gap,
        "verdict": verdict,
        "note": "gap = actual_win_rate - confidence_bucket. Positive means the system is "
                "UNDERconfident in that bucket (real edge exceeds stated); negative means "
                "OVERconfident (stated confidence exceeds real edge -- the dangerous direction).",
    }


@app.get("/ml/status")
async def ml_status():
    """Report every per-asset model's real out-of-sample accuracy + provenance."""
    import gzip, pickle
    from ml_engine import _asset_model_path
    out = []
    for asset in ALL_ASSETS:
        p = _asset_model_path(asset)
        if not p.exists():
            out.append({"asset": asset, "trained": False}); continue
        try:
            with gzip.open(p, 'rb') as f:
                md = pickle.load(f)
            age_days = round((time.time() - md.get('trained_at', 0)) / 86400, 1)
            out.append({
                "asset": asset, "trained": True,
                "cv_accuracy": md.get('cv_accuracy'),
                "n_train": md.get('n_train'),
                "n_historical": md.get('n_historical'),
                "n_our_data": md.get('n_our_data'),
                "up_rate": round(md.get('up_rate', 0.5) * 100, 1),
                "age_days": age_days,
                "top_features": [t[0] for t in (md.get('top_features') or [])][:4],
                "source": md.get('source'),
            })
        except Exception as e:
            out.append({"asset": asset, "trained": True, "error": str(e)[:80]})
    trained = [o for o in out if o.get('cv_accuracy') is not None]
    return {
        "models": out,
        "count": len(trained),
        "avg_cv_accuracy": round(sum(o['cv_accuracy'] for o in trained) / len(trained), 1) if trained else None,
        "note": "cv_accuracy is REAL out-of-sample (TimeSeriesSplit). ~50% means indicators alone have ~no directional edge; the model is a weak tiebreaker, not the source of profit.",
    }


@app.get("/v5/walkforward/{asset}")
async def v5_walkforward(asset: str, horizon: int = 4):
    tester = get_walkforward_tester()
    preds = await get_predictions(asset, 500)
    if len(preds) < 30:
        return {"available": False, "reason": "Need 30+ predictions for walk-forward"}
    result = tester.run(preds, asset, horizon)
    return result


@app.get("/v5/feature-importance/{asset}")
async def v5_feature_importance(asset: str):
    pruner = get_feature_pruner()
    preds = await get_predictions(asset, 500)
    if len(preds) < 50:
        return {"available": False, "reason": "Need 50+ predictions with indicators"}
    return pruner.analyze(preds)


@app.get("/v5/regime-strategy")
async def v5_regime_strategy(asset: str = 'BTC'):
    candles = await fetch_candles(asset, '1h', 100)
    if not candles:
        return {"available": False}
    ind = compute_indicators(candles)
    if not ind:
        return {"available": False}
    hmm_probs = ind.get('hmm_probs', {})
    regime = get_regime_from_hmm(hmm_probs)
    adjustments = apply_regime_adjustments(regime, {
        'confidence': 60, 'position_size_pct': 100,
        'stop_loss_pct': 2.0, 'take_profit_pct': 4.0,
    })
    return {
        "regime": regime,
        "hmm_probs": hmm_probs,
        "adjustments": adjustments,
    }


@app.get("/v5/disagreement")
async def v5_disagreement():
    """Show current model disagreement analysis for last prediction."""
    return {"info": "Disagreement computed per-prediction. Check prediction response 'disagreement' field."}


@app.get("/v5/intelligence-summary/{asset}")
async def v5_intelligence_summary(asset: str):
    """One-shot summary of all V5 intelligence for an asset."""
    is_crypto = asset in BINANCE_SYMBOLS
    results = {}
    try:
        if is_crypto:
            funding_oi, liq, of = await asyncio.gather(
                get_funding_oi_combined(asset),
                get_liquidation_intel(asset, 0),
                get_order_flow(asset),
            )
            results['funding_oi'] = funding_oi
            results['liquidations'] = liq
            results['order_flow'] = of
        results['tick'] = get_tick_engine().get_micro_structure(asset)
        results['rl'] = get_rl_lite().get_report()
        results['execution'] = get_execution_optimizer().get_report()
    except Exception as e:
        results['error'] = str(e)
    return results
