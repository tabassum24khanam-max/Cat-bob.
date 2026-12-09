"""
ULTRAMAX Quant Agent — LLM-based quantitative analysis
Pure math extracted to indicators.py; ML extracted to ml_engine.py
"""
import json
import asyncio
import httpx
import re
from typing import Optional, Dict, Any
from indicators import compute_indicators, monte_carlo, kalman_filter, hmm_regime
from ml_engine import bayesian_confidence
from config import DEEPSEEK_MODEL_FAST, DEEPSEEK_CHAT_URL
from prompt_layout import CACHE_FIRST


async def run_quant_agent(asset: str, ind: dict, sim: dict, horizon: int,
                           quant_prompt: str, api_key: str, ds_key: str = '') -> dict:
    """Call DeepSeek V4 (primary) or GPT-4o-mini (fallback) with full quant context."""
    _fail = {"direction": "NO_TRADE", "prob_up": 50, "prob_down": 50,
             "confidence": 40, "reasoning": "No API key — add OpenAI or DeepSeek in KEYS"}

    # Primary: DeepSeek V4
    if ds_key and len(ds_key) >= 10:
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    DEEPSEEK_CHAT_URL,
                    headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                    json={
                        "model": DEEPSEEK_MODEL_FAST,
                        # The V3 prompt (build_quant_prompt_v3) explicitly demands a
                        # 4-step written reasoning process (own view -> evidence ->
                        # contrast -> verdict) BEFORE the JSON. 600 was the same
                        # truncation bug already found and fixed in news_agent.py
                        # (500->1500) -- the narrative alone can exceed 600 tokens,
                        # cutting the response off mid-JSON, so json.loads() throws,
                        # gets silently swallowed below, and the quant agent goes
                        # dark for the entire run with no trace of why.
                        "max_tokens": 1500,
                        "messages": [
                            {"role": "system", "content": "You are an expert quantitative trading analyst. Respond ONLY with valid JSON."},
                            {"role": "user", "content": quant_prompt}
                        ]
                    }
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data['choices'][0]['message']['content']
                    m = re.search(r'\{[\s\S]*\}', text)
                    if m:
                        result = json.loads(m.group())
                        result['_quant_model'] = 'deepseek-v4'
                        return result
                    print(f"⚠ Quant agent (DeepSeek): no JSON found in response for {asset}. Preview: {text[:150]}")
                else:
                    print(f"⚠ Quant agent (DeepSeek) HTTP {resp.status_code} for {asset}: {resp.text[:150]}")
        except Exception as e:
            # Was a bare `pass` -- every DeepSeek failure (including the truncation
            # bug above) was completely invisible. Now it's diagnosable from logs.
            print(f"⚠ Quant agent (DeepSeek) failed for {asset}, falling back to OpenAI: {str(e)[:200]}")

    # Fallback: OpenAI GPT-4o-mini
    if not api_key or len(api_key) < 10:
        return _fail
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "max_tokens": 1500,
                    "messages": [{"role": "user", "content": quant_prompt}]
                }
            )
            resp.raise_for_status()
            data = resp.json()
            text = data['choices'][0]['message']['content']
            m = re.search(r'\{[\s\S]*\}', text)
            if m:
                result = json.loads(m.group())
                result['_quant_model'] = 'gpt-4o-mini'
                return result
            print(f"⚠ Quant agent (OpenAI): no JSON found in response for {asset}. Preview: {text[:150]}")
            return {"direction": "NO_TRADE", "prob_up": 50, "prob_down": 50, "confidence": 40, "reasoning": "Parse error"}
    except Exception as e:
        print(f"⚠ Quant agent (OpenAI) failed for {asset}: {str(e)[:200]}")
        return {"direction": "NO_TRADE", "prob_up": 50, "prob_down": 50,
                "confidence": 40, "reasoning": f"Quant agent error: {str(e)[:100]}"}


def build_quant_prompt(asset: str, ind: dict, sim: dict, horizon: int,
                        hist_stats: dict = None, pattern_mem: dict = None,
                        cluster_data: dict = None, correlation_data: dict = None,
                        bot_mode: bool = False) -> str:
    mc = sim if sim else {}

    # Cluster context
    cluster_ctx = ""
    if cluster_data and cluster_data.get('available'):
        cluster_ctx = f"""
CLUSTER ANALYSIS:
Current cluster: #{cluster_data['cluster_id']} ({cluster_data['n_members']} historical members)
Cluster avg 4h return: {cluster_data.get('avg_fwd_4h', 0):.2f}%
Cluster 4h win rate: {cluster_data.get('win_rate_4h', 50):.0f}%
Distance to centroid: {cluster_data.get('distance', 0):.4f}
"""

    # Correlation context
    corr_ctx = ""
    if correlation_data and correlation_data.get('available'):
        corr_ctx = f"""
CROSS-ASSET CORRELATIONS:
BTC: {correlation_data.get('btc_corr', 0):.2f} | SPY: {correlation_data.get('spy_corr', 0):.2f} | Gold: {correlation_data.get('gold_corr', 0):.2f}
{correlation_data.get('risk_note', '')}
"""
        if correlation_data.get('lead_lag'):
            ll = correlation_data['lead_lag'][0]
            corr_ctx += f"Lead/lag: {ll['leader']} leads {ll['follower']} by {ll['lag_hours']}h (r={ll['correlation']:.2f})\n"

    # V4: allow HOLD/NO_TRADE when market is pure noise — don't force bad trades
    entropy = ind.get('entropy_ratio', 0.5)
    hurst = ind.get('hurst_exp', 0.5)
    pure_noise = entropy > 0.87 and 0.45 <= hurst <= 0.55
    role_header = (
        """You are a position-management trader running an autonomous bot. Your job is to protect capital first, grow it second.
Each cycle you must evaluate: is there a real edge RIGHT NOW, or is the market too noisy to trade?

PRIMARY RULE: Capital preservation > profit chasing. A "no trade" when uncertain is always better than a coin-flip.
TRADING RULE: Only output BUY or SELL when at least 3 of these 5 conditions are met:
  1. CMF agrees with direction (CMF > 0.05 for BUY, CMF < -0.05 for SELL)
  2. OBV slope agrees with direction
  3. MACD histogram agrees
  4. Price is on the correct side of VWAP
  5. At least 2/4 EMAs align with direction

If fewer than 3 conditions are met, output NO_TRADE.
If entropy > 0.87 AND Hurst is between 0.45-0.55 (random walk), output NO_TRADE — pure noise.
Respond ONLY with valid JSON."""
        if bot_mode else
        "You are a quantitative trading analyst. Respond ONLY with valid JSON. Only output NO_TRADE if indicators are genuinely contradictory."
    )
    horizon_label = "NOW (position-maintenance check)" if bot_mode else f"{horizon}h"
    return f"""{role_header}

ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon_label}

MARKET REGIME: {ind['regime']} (HMM: TREND={ind['hmm_probs'].get('TRENDING',0):.0%} RANGE={ind['hmm_probs'].get('RANGING',0):.0%} VOL={ind['hmm_probs'].get('VOLATILE',0):.0%})
KALMAN TREND: {ind['kalman_trend']:+.3f}% | Uncertainty: {ind['kalman_uncertainty']:.4f} {'⚠ HIGH' if ind['kalman_uncertainty'] > 0.1 else '✓ clean'}

CORE INDICATORS:
RSI(14): {ind['rsi14']:.1f} {'OVERBOUGHT' if ind['rsi14'] > ind['rsi_overbought'] else 'OVERSOLD' if ind['rsi14'] < ind['rsi_oversold'] else 'neutral'}
MACD Histogram: {ind['macd_hist']:+.4f} {'BULLISH' if ind['macd_hist'] > 0 else 'BEARISH'}
EMA Stack: {ind['ema_align_bull']}/4 bull | {ind['ema_align_bear']}/4 bear
Stochastic K: {ind['stoch_k']:.1f} | D: {ind.get('stoch_d', 0):.1f} | Williams %R(14): {ind['will_r14']:.1f}
BB Position: {ind['bb_pos']:.2f} | Width: {ind['bb_width']:.4f} {'COMPRESSION' if ind.get('compression') else ''}

ADVANCED:
CMF: {ind['cmf']:+.3f} {'(money IN)' if ind['cmf'] > 0.1 else '(money OUT)' if ind['cmf'] < -0.1 else ''}
OBV Slope: {'RISING' if ind['obv_slope'] > 0 else 'FALLING'}
Ichimoku: {'ABOVE cloud' if ind['ich_bull'] else 'BELOW cloud' if ind['ich_bear'] else 'INSIDE cloud'}
Supertrend: {'BULL' if ind['supertrend_bull'] else 'BEAR'}
Z-Score: {ind['price_zscore']:+.2f} {'EXTREME' if abs(ind['price_zscore']) > 2 else ''}
Hurst: {ind['hurst_exp']:.3f} {'(trending)' if ind['hurst_exp'] > 0.55 else '(mean-reverting)' if ind['hurst_exp'] < 0.45 else '(random walk)'}
Entropy: {ind['entropy_ratio']:.3f} {'(predictable)' if ind['entropy_ratio'] < 0.4 else '(noisy)'}
Autocorr: {ind['autocorr']:+.3f} {'(momentum)' if ind['autocorr'] > 0.1 else '(mean-rev)' if ind['autocorr'] < -0.1 else ''}
VWAP dist: {ind['dist_vwap']:+.2f}% {'ABOVE' if ind['dist_vwap'] > 0 else 'BELOW'}
POC dist: {ind['dist_poc']:+.2f}%
Pivots: R2={ind.get('pivot_r2', 0):.4f} R1={ind['pivot_r1']:.4f} P={ind['pivot_p']:.4f} S1={ind['pivot_s1']:.4f} S2={ind.get('pivot_s2', 0):.4f}

RSI DIVERGENCE:
{'BULLISH divergence detected (price lower low, RSI higher low) — reversal signal' if ind.get('rsi_div_bull') else ''}{'BEARISH divergence detected (price higher high, RSI lower high) — reversal signal' if ind.get('rsi_div_bear') else ''}{'None' if not ind.get('rsi_div_bull') and not ind.get('rsi_div_bear') else ''}

CANDLE PATTERNS:
{'ENGULFING(' + ('bull' if ind.get('engulfing', 0) > 0 else 'bear') + ')' if ind.get('engulfing') else ''} {'DOJI' if ind.get('doji') else ''} {'HAMMER' if ind.get('hammer') else ''} {'SHOOTING_STAR' if ind.get('shooting_star') else ''} {'MORNING_STAR' if ind.get('morning_star') else ''} {'EVENING_STAR' if ind.get('evening_star') else ''} {'THREE_WHITE_SOLDIERS' if ind.get('three_white_soldiers') else ''} {'THREE_BLACK_CROWS' if ind.get('three_black_crows') else ''}

MONTE CARLO (1000 paths):
Median target: {mc.get('median', ind['cur']):.4f}
Bull (80th pct): {mc.get('bull', ind['cur']):.4f}
Bear (20th pct): {mc.get('bear', ind['cur']):.4f}
Prob up: {mc.get('prob_up', 0.5)*100:.0f}%
{cluster_ctx}{corr_ctx}
{f"HISTORICAL STATS (last {hist_stats['n']} trades): Win rate {hist_stats['win_rate']:.0f}% | Avg return {hist_stats['avg_return']:.2f}%" if hist_stats else ""}
{f"PATTERN MEMORY: {pattern_mem}" if pattern_mem else ""}

RULES:
- prob_up + prob_down MUST sum to exactly 100.
- Hurst > 0.55: use momentum signals. Hurst < 0.45: use RSI extremes.
- High entropy (>0.87) + Hurst 0.45-0.55: output NO_TRADE — market is pure noise.
- {"V4 BOT MODE: Prioritize capital protection. Only trade when you have 3/5 confluence. NO_TRADE is valid and often correct." if bot_mode else "Pick BUY or SELL based on weight of evidence. NO_TRADE if genuinely contradictory."}
- Candle patterns add confirmation only — never trade on pattern alone.
- DOJI alone = NO signal. Compression alone = wait for breakout, NO_TRADE.

DEVIL'S ADVOCATE: Before finalizing, consider the strongest argument AGAINST your chosen direction. State this counter-argument in your reasoning. For example, if you lean BUY, what is the single most compelling reason it could drop? Include this in "counter_argument".

Respond ONLY with this JSON:
{{"direction":"<BUY|SELL|NO_TRADE>","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<0-100>,"reasoning":"<2 sentences: regime + primary signal>","counter_argument":"<1 sentence: strongest argument against your direction>","stop_loss_pct":<recommended %>,"mtf_alignment":"<aligned|counter-trend|neutral>","key_levels":{{"support1":<price>,"resistance1":<price>}}}}"""


def build_quant_prompt_v3(asset: str, ind: dict, sim: dict, horizon: int,
                           cluster_data: dict = None, correlation_data: dict = None,
                           bot_mode: bool = False, news_brief: str = '',
                           hist_stats: dict = None) -> str:
    """V3 pipeline: analyst-first prompt. The model forms its own view, then
    weighs categorized evidence. In bot mode it must always pick a direction."""
    mc = sim if sim else {}

    cluster_ctx = ""
    if cluster_data and cluster_data.get('available'):
        cluster_ctx = (f"Cluster family #{cluster_data['cluster_id']}: {cluster_data['n_members']} similar past moments, "
                       f"avg 4h move {cluster_data.get('avg_fwd_4h', 0):+.2f}%, {cluster_data.get('win_rate_4h', 50):.0f}% went up.")
    corr_ctx = ""
    if correlation_data and correlation_data.get('available'):
        corr_ctx = (f"Correlations — BTC: {correlation_data.get('btc_corr', 0):.2f} | SPY: {correlation_data.get('spy_corr', 0):.2f} "
                    f"| Gold: {correlation_data.get('gold_corr', 0):.2f}. {correlation_data.get('risk_note', '')}")

    if bot_mode:
        verdict_rule = """STEP 4 — VERDICT. The desk trades every cycle: you MUST choose BUY or SELL — NO_TRADE is not available to you.
Your honesty lives in the confidence number: 85 = strong conviction, 55 = barely leaning. NEVER inflate a weak call."""
        dir_schema = "<BUY|SELL>"
    else:
        verdict_rule = """STEP 4 — VERDICT. Choose BUY or SELL on the weight of evidence. NO_TRADE only if the evidence is genuinely contradictory.
Your honesty lives in the confidence number: 85 = strong conviction, 55 = barely leaning. NEVER inflate a weak call."""
        dir_schema = "<BUY|SELL|NO_TRADE>"

    horizon_label = "the next trading interval" if bot_mode else f"{horizon}h"

    candle_bits = " ".join(x for x in [
        ('ENGULFING(' + ('bull' if ind.get('engulfing', 0) > 0 else 'bear') + ')') if ind.get('engulfing') else '',
        'DOJI' if ind.get('doji') else '', 'HAMMER' if ind.get('hammer') else '',
        'SHOOTING_STAR' if ind.get('shooting_star') else '', 'MORNING_STAR' if ind.get('morning_star') else '',
        'EVENING_STAR' if ind.get('evening_star') else '',
        'THREE_WHITE_SOLDIERS' if ind.get('three_white_soldiers') else '',
        'THREE_BLACK_CROWS' if ind.get('three_black_crows') else ''] if x) or 'none'
    divergence = ('BULLISH RSI divergence (reversal signal)' if ind.get('rsi_div_bull')
                  else 'BEARISH RSI divergence (reversal signal)' if ind.get('rsi_div_bear') else 'none')

    if CACHE_FIRST:
        # Fixed text first, changing data last (see prompt_layout.py). Same facts, same instructions.
        hist_line = (f"YOUR TRACK RECORD (last {hist_stats['n']} trades): win rate {hist_stats['win_rate']:.0f}%, avg return {hist_stats['avg_return']:.2f}%" if hist_stats else "")
        return f"""You are the Chief Market Analyst of an autonomous trading desk. You are paid for YOUR judgment — not for reading numbers aloud; a clerk could recite this data. Your job is to understand it.

The asset, price, horizon and all market data are in the MARKET DATA section at the end of this message. Work in this order:

STEP 1 — YOUR OWN VIEW FIRST. Before studying the details, form your own honest read of the asset right now from the market picture (regime, HMM probabilities and Kalman trend, given first in MARKET DATA). State your initial lean in one sentence at the start of "reasoning".

STEP 2 — THE EVIDENCE, organized by category in MARKET DATA (TREND, MOMENTUM, VOLUME/FLOW, VOLATILITY, STRUCTURE, SIMULATION, HISTORY, and what the intelligence desk sees).

STEP 3 — CONTRAST. Where does the evidence AGREE with your Step-1 view? Where does it FIGHT you? If the evidence changes your mind, change it — and say exactly why in "reasoning".

{verdict_rule}

Also give: your single strongest reason, the strongest argument AGAINST you, a recommended stop-loss %, and key levels.

Respond ONLY with this JSON:
{{"direction":"{dir_schema}","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<0-100>,"reasoning":"<2-3 sentences: initial view, what the evidence did to it, final call>","counter_argument":"<1 sentence: strongest argument against your direction>","stop_loss_pct":<recommended %>,"mtf_alignment":"<aligned|counter-trend|neutral>","key_levels":{{"support1":<price>,"resistance1":<price>}}}}

=== MARKET DATA ===
ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon_label}
MARKET PICTURE (for Step 1): regime is {ind['regime']} (HMM: TREND={ind['hmm_probs'].get('TRENDING',0):.0%} RANGE={ind['hmm_probs'].get('RANGING',0):.0%} VOL={ind['hmm_probs'].get('VOLATILE',0):.0%}), Kalman trend {ind['kalman_trend']:+.3f}%.
TREND: EMA stack {ind['ema_align_bull']}/4 bull vs {ind['ema_align_bear']}/4 bear | Supertrend {'BULL' if ind['supertrend_bull'] else 'BEAR'} | Ichimoku {'ABOVE cloud' if ind['ich_bull'] else 'BELOW cloud' if ind['ich_bear'] else 'INSIDE cloud'} | Hurst {ind['hurst_exp']:.3f} ({'trending' if ind['hurst_exp'] > 0.55 else 'mean-reverting' if ind['hurst_exp'] < 0.45 else 'random walk'})
MOMENTUM: RSI(14) {ind['rsi14']:.1f} | MACD hist {ind['macd_hist']:+.4f} | Stoch K {ind['stoch_k']:.1f} | Williams %R {ind['will_r14']:.1f} | Autocorr {ind['autocorr']:+.3f} | Divergence: {divergence}
VOLUME/FLOW: CMF {ind['cmf']:+.3f} ({'money IN' if ind['cmf'] > 0.1 else 'money OUT' if ind['cmf'] < -0.1 else 'neutral'}) | OBV slope {'RISING' if ind['obv_slope'] > 0 else 'FALLING'}
VOLATILITY: BB position {ind['bb_pos']:.2f}, width {ind['bb_width']:.4f}{' COMPRESSION' if ind.get('compression') else ''} | Entropy {ind['entropy_ratio']:.3f} ({'predictable' if ind['entropy_ratio'] < 0.4 else 'noisy' if ind['entropy_ratio'] > 0.87 else 'normal'}) | Z-score {ind['price_zscore']:+.2f}
STRUCTURE: VWAP dist {ind['dist_vwap']:+.2f}% | POC dist {ind['dist_poc']:+.2f}% | Pivots R1 {ind['pivot_r1']:.4f} / P {ind['pivot_p']:.4f} / S1 {ind['pivot_s1']:.4f} | Candles: {candle_bits}
SIMULATION: Monte Carlo 1000 paths — median {mc.get('median', ind['cur']):.4f}, prob up {mc.get('prob_up', 0.5)*100:.0f}%
HISTORY: {cluster_ctx or 'no cluster data'} {corr_ctx}
{hist_line}
WHAT THE INTELLIGENCE DESK SEES (raw, pre-analysis): {news_brief or 'no news brief available'}

Now give your answer: the JSON only, following Steps 1-4 above."""

    return f"""You are the Chief Market Analyst of an autonomous trading desk. You are paid for YOUR judgment — not for reading numbers aloud; a clerk could recite this data. Your job is to understand it.

ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon_label}

STEP 1 — YOUR OWN VIEW FIRST. Before studying the details below, form your own honest read of {asset} right now from the market picture: regime is {ind['regime']} (HMM: TREND={ind['hmm_probs'].get('TRENDING',0):.0%} RANGE={ind['hmm_probs'].get('RANGING',0):.0%} VOL={ind['hmm_probs'].get('VOLATILE',0):.0%}), Kalman trend {ind['kalman_trend']:+.3f}%. State your initial lean in one sentence at the start of "reasoning".

STEP 2 — THE EVIDENCE, organized by category:
TREND: EMA stack {ind['ema_align_bull']}/4 bull vs {ind['ema_align_bear']}/4 bear | Supertrend {'BULL' if ind['supertrend_bull'] else 'BEAR'} | Ichimoku {'ABOVE cloud' if ind['ich_bull'] else 'BELOW cloud' if ind['ich_bear'] else 'INSIDE cloud'} | Hurst {ind['hurst_exp']:.3f} ({'trending' if ind['hurst_exp'] > 0.55 else 'mean-reverting' if ind['hurst_exp'] < 0.45 else 'random walk'})
MOMENTUM: RSI(14) {ind['rsi14']:.1f} | MACD hist {ind['macd_hist']:+.4f} | Stoch K {ind['stoch_k']:.1f} | Williams %R {ind['will_r14']:.1f} | Autocorr {ind['autocorr']:+.3f} | Divergence: {divergence}
VOLUME/FLOW: CMF {ind['cmf']:+.3f} ({'money IN' if ind['cmf'] > 0.1 else 'money OUT' if ind['cmf'] < -0.1 else 'neutral'}) | OBV slope {'RISING' if ind['obv_slope'] > 0 else 'FALLING'}
VOLATILITY: BB position {ind['bb_pos']:.2f}, width {ind['bb_width']:.4f}{' COMPRESSION' if ind.get('compression') else ''} | Entropy {ind['entropy_ratio']:.3f} ({'predictable' if ind['entropy_ratio'] < 0.4 else 'noisy' if ind['entropy_ratio'] > 0.87 else 'normal'}) | Z-score {ind['price_zscore']:+.2f}
STRUCTURE: VWAP dist {ind['dist_vwap']:+.2f}% | POC dist {ind['dist_poc']:+.2f}% | Pivots R1 {ind['pivot_r1']:.4f} / P {ind['pivot_p']:.4f} / S1 {ind['pivot_s1']:.4f} | Candles: {candle_bits}
SIMULATION: Monte Carlo 1000 paths — median {mc.get('median', ind['cur']):.4f}, prob up {mc.get('prob_up', 0.5)*100:.0f}%
HISTORY: {cluster_ctx or 'no cluster data'} {corr_ctx}
{f"YOUR TRACK RECORD (last {hist_stats['n']} trades): win rate {hist_stats['win_rate']:.0f}%, avg return {hist_stats['avg_return']:.2f}%" if hist_stats else ""}
WHAT THE INTELLIGENCE DESK SEES (raw, pre-analysis): {news_brief or 'no news brief available'}

STEP 3 — CONTRAST. Where does the evidence AGREE with your Step-1 view? Where does it FIGHT you? If the evidence changes your mind, change it — and say exactly why in "reasoning".

{verdict_rule}

Also give: your single strongest reason, the strongest argument AGAINST you, a recommended stop-loss %, and key levels.

Respond ONLY with this JSON:
{{"direction":"{dir_schema}","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<0-100>,"reasoning":"<2-3 sentences: initial view, what the evidence did to it, final call>","counter_argument":"<1 sentence: strongest argument against your direction>","stop_loss_pct":<recommended %>,"mtf_alignment":"<aligned|counter-trend|neutral>","key_levels":{{"support1":<price>,"resistance1":<price>}}}}"""
