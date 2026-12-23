"""
ULTRAMAX Decision Agent — DeepSeek R1
Resolves conflict between Quant and News with historical evidence
"""
import asyncio
import httpx
import json
import re
import traceback
from typing import Dict, Any, Optional

from config import DEEPSEEK_MODEL_FAST, DEEPSEEK_MODEL_REASONER, DEEPSEEK_CHAT_URL
from prompt_layout import CACHE_FIRST

# Track R1 failures for logging
_last_r1_error = None


async def run_decision_agent(
    asset: str,
    ind: dict,
    horizon: int,
    quant: dict,
    news: dict,
    mtf_data: dict,
    mc: dict,
    similarity_results: list,
    ds_key: str,
    api_key: str,
    use_r1: bool = True,
    ml_result: dict = None,
    use_local: bool = False,
    local_url: str = "http://localhost:11434",
    local_model: str = "qwen2.5:7b",
    recent_trades_ctx: str = "",
    risk_evidence: list = None,
    bot_mode: bool = False,
    version: int = 2,
    framing: str = 'neutral',
) -> dict:
    """Call R1, V4, GPT-4o, or LOCAL model (via Ollama) for final decision."""
    # an AI answer with a missing or odd field must never cost the whole decision (it did: the trade was skipped)
    news = {**(news or {})}
    try:
        news['sentiment_score'] = int(float(news.get('sentiment_score') or 0))
    except (TypeError, ValueError):
        news['sentiment_score'] = 0
    news['sentiment'], news['market_regime'] = news.get('sentiment') or 'neutral', news.get('market_regime') or 'unknown'

    max_pct = mc.get('max_pct', 3 if horizon <= 4 else 8 if horizon <= 24 else 15)
    price_min = ind['cur'] * (1 - max_pct / 100)
    price_max = ind['cur'] * (1 + max_pct / 100)

    # Build daily trend context
    daily_ctx = ""
    if mtf_data:
        daily_bull = mtf_data.get('daily_bull', False)
        daily_bear = mtf_data.get('daily_bear', False)
        daily_ctx = f"""
DAILY TREND CONTEXT:
Daily MACD: {'POSITIVE (bullish)' if mtf_data.get('daily_macd_hist', 0) > 0 else 'NEGATIVE (bearish)'}
Daily EMA20 dist: {mtf_data.get('daily_dist_e20', 0):+.2f}%
Daily direction: {'BULL' if daily_bull else 'BEAR' if daily_bear else 'NEUTRAL'}
{'⚠ COUNTER-TREND: Quant wants ' + quant['direction'] + ' but daily is ' + ('BULL' if daily_bull else 'BEAR') + ' — reduce confidence 15pts' if (daily_bull and quant['direction'] == 'SELL') or (daily_bear and quant['direction'] == 'BUY') else '✓ ALIGNED: quant matches daily trend'}"""

    # Build similarity context
    sim_ctx = ""
    if similarity_results and len(similarity_results) >= 10:
        sim_wins = sum(1 for s in similarity_results if
                       (quant['direction'] == 'BUY' and (s.get('fwd_4h') or 0) > 0) or
                       (quant['direction'] == 'SELL' and (s.get('fwd_4h') or 0) < 0))
        sim_win_rate = sim_wins / len(similarity_results) * 100
        avg_fwd = sum(s.get('fwd_4h') or 0 for s in similarity_results) / len(similarity_results)
        sim_ctx = f"""
HISTORICAL SIMILARITY ({len(similarity_results)} similar periods found):
Win rate for {quant['direction']} in similar conditions: {sim_win_rate:.0f}%
Average 4H forward return in similar conditions: {avg_fwd:+.2f}%
Strongest match similarity: {similarity_results[0]['similarity']:.3f}
Note: This is ACTUAL historical evidence — weight it heavily."""

    # Build ML context
    ml_ctx = ""
    if ml_result and ml_result.get('available'):
        ml_score = ml_result.get('score', 50)
        ml_dir = 'BUY' if ml_score > 55 else 'SELL' if ml_score < 45 else 'NEUTRAL'
        ml_agreement = ml_result.get('agreement', False)
        ml_n = ml_result.get('n_train', 0)
        ml_ctx = f"""
⚡ ML ENSEMBLE PREDICTION (HIGHEST PRIORITY — trained on {ml_n:,} real market samples, 70% historical accuracy):
Direction: {ml_dir} | Probability up: {ml_score:.1f}%
XGBoost: {ml_result.get('xgb_score', 50):.1f}% | Random Forest: {ml_result.get('rf_score', 50):.1f}% | Gradient Boosting: {ml_result.get('gb_score', 50):.1f}%
All models agree: {'YES' if ml_agreement else 'NO'}
⚠ CRITICAL: This ML model has 70% accuracy on historical data vs ~33% for LLM agents. STRONGLY favor the ML direction unless there is overwhelming contradictory evidence (e.g., breaking regulatory news, flash crash).
"""

    prompt = f"""You are DeepSeek R1, the final decision agent for ULTRAMAX trading AI.

YOUR PRIMARY JOB: Follow the ML model's prediction. The ML model is trained on {ml_result.get('n_train', 0) if ml_result else 0:,} real market data points and has 70% validated accuracy on both bullish and bearish markets. Your role is to ADD news context — not to override the ML direction.

ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon}h
VALID PRICE RANGE: {price_min:.4f} to {price_max:.4f} (max {max_pct}% move)
{ml_ctx}
QUANT AGENT VERDICT:
Direction: {quant['direction']} | Confidence: {quant['confidence']}%
Prob up: {quant['prob_up']}% | Prob down: {quant['prob_down']}%
Reasoning: {quant.get('reasoning', 'N/A')}
MACD: {'BULL' if ind['macd_hist'] > 0 else 'BEAR'} | RSI: {ind['rsi14']:.1f} | Hurst: {ind['hurst_exp']:.3f}
Ichimoku: {'ABOVE cloud' if ind['ich_bull'] else 'BELOW cloud' if ind['ich_bear'] else 'INSIDE cloud'}
CMF: {ind['cmf']:+.3f} | Z-Score: {ind['price_zscore']:+.2f} | Entropy: {ind['entropy_ratio']:.3f}
VWAP dist: {ind['dist_vwap']:+.2f}% | Autocorr: {ind['autocorr']:+.3f}
{daily_ctx}

NEWS AGENT VERDICT:
Sentiment: {news['sentiment']} ({news['sentiment_score']:+d}/100)
Market regime: {news['market_regime']}
Key catalysts: {', '.join(news.get('key_catalysts', ['none'])[:3])}
Reasoning: {news.get('reasoning', 'N/A')}
Macro warning: {news.get('macro_warning') or 'none'}
{f"AGENT CONFLICT: Quant says {quant['direction']} but news says {'bearish' if quant['direction'] == 'BUY' else 'bullish'}. Resolve this conflict using the historical evidence below." if (quant['direction'] == 'BUY' and news['sentiment'] == 'bearish') or (quant['direction'] == 'SELL' and news['sentiment'] == 'bullish') else ''}

MONTE CARLO (1000 simulations):
Median: {mc['median']:.4f} | Bull(80th): {mc['bull']:.4f} | Bear(20th): {mc['bear']:.4f}
Probability up: {mc['prob_up']*100:.0f}%
{sim_ctx}
{recent_trades_ctx}

DECISION RULES:
1. ML ENSEMBLE IS THE PRIMARY SIGNAL. Output the SAME direction as ML unless you have specific breaking news that contradicts it.
2. If ML says BUY with >55%, your decision MUST be BUY. If ML says SELL with <45%, your decision MUST be SELL. You may only adjust confidence, not direction.
3. Confidence should START at the ML probability score, then adjust ±10 max based on news context.
4. Do NOT output NO_TRADE unless ML itself is neutral (45-55%) AND there is genuine signal conflict with breaking news.
5. prob_up + prob_down MUST equal 100.
6. Price targets MUST be within {price_min:.4f} to {price_max:.4f}. Set price_target ABOVE current price for BUY, BELOW for SELL.
7. Use ATR ({ind['atr']:.4f}) for realistic targets.

Respond with ONLY this JSON:
{{"decision":"<BUY|SELL|NO_TRADE>","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<final 0-100>,"agent_agreement":"<agree|partial|conflict>","price_target":<realistic target>,"price_target_bull":<optimistic>,"price_target_bear":<pessimistic>,"predicted_path":[<5 prices zigzag to target>],"volatility":"<low|moderate|high>","insight":"<3-4 sentences: what quant found + what news found + historical evidence + final reasoning>","primary_reason":"<one clear sentence: the single most decisive factor>"}}"""

    # ── V3 pipeline: the judge with real authority ─────────────────────────
    if version >= 3:
        ml_witness = "STATISTICAL MODEL: not available this cycle."
        if ml_result and ml_result.get('available'):
            ml_score = ml_result.get('score', 50)
            ml_dir = 'BUY' if ml_score > 55 else 'SELL' if ml_score < 45 else 'NEUTRAL'
            _cv = ml_result.get('cv_accuracy')
            _acc_txt = ("its accuracy is not measured this cycle, so treat it as a weak tiebreaker at most" if _cv is None else
                        f"its REAL out-of-sample accuracy is {_cv:.0f}% — "
                        + ("barely better than a coin flip, so treat it as a weak tiebreaker at most" if _cv < 53 else "a genuine but modest edge"))
            ml_witness = (f"STATISTICAL MODEL (one witness among several — pattern-matcher trained on "
                          f"{ml_result.get('n_train', 0):,} real historical market samples. {_acc_txt}. "
                          f"Weigh it, never obey it): leans {ml_dir} | prob up {ml_score:.1f}% | "
                          f"XGB {ml_result.get('xgb_score', 50):.1f}% / RF {ml_result.get('rf_score', 50):.1f}% | "
                          f"models agree: {'YES' if ml_result.get('agreement') else 'NO'}")

        risk_notes = "\n".join(f"  - {e}" for e in (risk_evidence or [])) or "  - nothing unusual flagged"
        catalyst_flag = news.get('catalyst_override', False)
        daily_line = ""
        if mtf_data:
            daily_line = (f"TIMEFRAMES: Daily {'BULL' if mtf_data.get('daily_bull') else 'BEAR' if mtf_data.get('daily_bear') else 'NEUTRAL'}"
                          f" | 4H {'BULL' if mtf_data.get('h4_bull') else 'BEAR' if mtf_data.get('h4_bear') else 'NEUTRAL'}"
                          f" | 1H {'BULL' if mtf_data.get('h1_bull') else 'BEAR' if mtf_data.get('h1_bear') else 'NEUTRAL'}")

        framing_line = ""
        if framing == 'bull':
            framing_line = ("YOUR ASSIGNED LENS: before ruling, construct the STRONGEST possible BULL case "
                            "from the evidence — steelman it hard. Then rule honestly: if the bull case fails "
                            "even after your best construction, say so and rule against it.\n\n")
        elif framing == 'bear':
            framing_line = ("YOUR ASSIGNED LENS: before ruling, construct the STRONGEST possible BEAR case "
                            "from the evidence — steelman it hard. Then rule honestly: if the bear case fails "
                            "even after your best construction, say so and rule against it.\n\n")

        if bot_mode:
            must_rule = """4. The desk trades every cycle: you MUST output BUY or SELL — NO_TRADE is not available to you.
   Your confidence is where your honesty lives: strong case = high, weak case = low (a forced weak call is a 55, not a costume). NEVER inflate."""
            dir_schema = "<BUY|SELL>"
        else:
            must_rule = """4. Output BUY or SELL on the weight of arguments. NO_TRADE only when the case is genuinely undecidable.
   Your confidence is where your honesty lives. NEVER inflate."""
            dir_schema = "<BUY|SELL|NO_TRADE>"

        prompt = f"""You are the Head of an autonomous trading desk. Two analysts and one statistical model report to you. You make the final call on {asset} and yours is the only name on the trade.

ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon}h
VALID PRICE RANGE: {price_min:.4f} to {price_max:.4f} (max {max_pct}% move) | ATR: {ind['atr']:.4f}

THE REPORTS:
CHIEF MARKET ANALYST (math): {quant['direction']} at {quant['confidence']}% — "{quant.get('reasoning', 'N/A')}"
  His own argument against himself: "{quant.get('counter_argument', 'none given')}"
INTELLIGENCE CHIEF (news): {news['sentiment']} ({news['sentiment_score']:+d}/100), regime {news['market_regime']}
  DOMINANT CATALYST: {news.get('dominant_catalyst', 'none')} | direction {news.get('catalyst_direction', 'none')} | expected move {news.get('expected_move_pct', 0)}% | timing {news.get('time_to_impact', 'none')} | priced in: {news.get('priced_in', 'unknown')}
  Noise discarded: {news.get('noise_discarded', 'n/a')} | CATALYST OVERRIDE FLAGGED: {'YES — ' + str(news.get('reasoning', '')) if catalyst_flag else 'no'}
  Reasoning: "{news.get('reasoning', 'N/A')}"
  HOW TO USE THIS: a fresh, un-priced-in catalyst with a real expected move is the strongest edge you have — the math is only 51% on its own. If the Intelligence Chief found a genuine surprise, lean into it. If it found only noise (catalyst 'none'), do NOT invent conviction from headlines — fall back to the weight of the other evidence.
{ml_witness}
{daily_line}
MONTE CARLO (1000 sims): median {mc['median']:.4f} | prob up {mc['prob_up']*100:.0f}%
{sim_ctx}
{recent_trades_ctx}
RISK OFFICER'S NOTES (facts for your consideration, not orders):
{risk_notes}

{framing_line}RULES OF THE DESK:
1. Weigh ARGUMENTS, not job titles. Anyone in this room can be wrong today.
2. A genuine major catalyst outranks the math. If the Intelligence Chief flagged an override and you agree, rule with the news and say so in "primary_reason".
3. If you overrule an analyst or the model, state why in one sentence inside "insight".
{must_rule}
5. If the analysts conflict, resolve it with evidence (historical record, risk notes) — never by splitting the difference.
6. prob_up + prob_down MUST equal 100. Price targets MUST be within {price_min:.4f} to {price_max:.4f}: ABOVE current price for BUY, BELOW for SELL. Use ATR for realistic targets.

Respond with ONLY this JSON:
{{"decision":"{dir_schema}","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<your honest 0-100>,"agent_agreement":"<agree|partial|conflict>","price_target":<realistic target>,"price_target_bull":<optimistic>,"price_target_bear":<pessimistic>,"predicted_path":[<5 prices zigzag to target>],"volatility":"<low|moderate|high>","insight":"<3-4 sentences: how you weighed the witnesses, any overrule + why, final reasoning>","primary_reason":"<one clear sentence: the single most decisive factor>","flip_trigger":"<1 sentence: what would make you flip this call before the next cycle>"}}"""

        if CACHE_FIRST:
            # Fixed text first, changing data last (see prompt_layout.py). Same facts, same rules.
            # The bull/bear lens (the only thing that differs between the 3 judge calls) goes last,
            # so the three calls share everything before it.
            prompt = f"""You are the Head of an autonomous trading desk. Two analysts and one statistical model report to you. You make the final call on the asset described in the DESK DATA at the end of this message, and yours is the only name on the trade.

HOW TO USE THE INTELLIGENCE CHIEF'S REPORT: a fresh, un-priced-in catalyst with a real expected move is the strongest edge you have — the math is only 51% on its own. If the Intelligence Chief found a genuine surprise, lean into it. If it found only noise (catalyst 'none'), do NOT invent conviction from headlines — fall back to the weight of the other evidence.

RULES OF THE DESK:
1. Weigh ARGUMENTS, not job titles. Anyone in this room can be wrong today.
2. A genuine major catalyst outranks the math. If the Intelligence Chief flagged an override and you agree, rule with the news and say so in "primary_reason".
3. If you overrule an analyst or the model, state why in one sentence inside "insight".
{must_rule}
5. If the analysts conflict, resolve it with evidence (historical record, risk notes) — never by splitting the difference.
6. prob_up + prob_down MUST equal 100. Price targets MUST be within the VALID PRICE RANGE given in the DESK DATA: ABOVE current price for BUY, BELOW for SELL. Use ATR for realistic targets.

Respond with ONLY this JSON:
{{"decision":"{dir_schema}","prob_up":<0-100>,"prob_down":<0-100>,"confidence":<your honest 0-100>,"agent_agreement":"<agree|partial|conflict>","price_target":<realistic target>,"price_target_bull":<optimistic>,"price_target_bear":<pessimistic>,"predicted_path":[<5 prices zigzag to target>],"volatility":"<low|moderate|high>","insight":"<3-4 sentences: how you weighed the witnesses, any overrule + why, final reasoning>","primary_reason":"<one clear sentence: the single most decisive factor>","flip_trigger":"<1 sentence: what would make you flip this call before the next cycle>"}}

=== DESK DATA ===
ASSET: {asset} | PRICE: {ind['cur']:.4f} | HORIZON: {horizon}h
VALID PRICE RANGE: {price_min:.4f} to {price_max:.4f} (max {max_pct}% move) | ATR: {ind['atr']:.4f}

THE REPORTS:
CHIEF MARKET ANALYST (math): {quant['direction']} at {quant['confidence']}% — "{quant.get('reasoning', 'N/A')}"
  His own argument against himself: "{quant.get('counter_argument', 'none given')}"
INTELLIGENCE CHIEF (news): {news['sentiment']} ({news['sentiment_score']:+d}/100), regime {news['market_regime']}
  DOMINANT CATALYST: {news.get('dominant_catalyst', 'none')} | direction {news.get('catalyst_direction', 'none')} | expected move {news.get('expected_move_pct', 0)}% | timing {news.get('time_to_impact', 'none')} | priced in: {news.get('priced_in', 'unknown')}
  Noise discarded: {news.get('noise_discarded', 'n/a')} | CATALYST OVERRIDE FLAGGED: {'YES — ' + str(news.get('reasoning', '')) if catalyst_flag else 'no'}
  Reasoning: "{news.get('reasoning', 'N/A')}"
{ml_witness}
{daily_line}
MONTE CARLO (1000 sims): median {mc['median']:.4f} | prob up {mc['prob_up']*100:.0f}%
{sim_ctx}
{recent_trades_ctx}
RISK OFFICER'S NOTES (facts for your consideration, not orders):
{risk_notes}

{framing_line}Now give your ruling: the JSON only, following the RULES OF THE DESK above."""

    # Try LOCAL model first if requested (Ollama / LM Studio / any OpenAI-compatible server)
    global _last_r1_error
    if use_local:
        try:
            print(f"Using LOCAL model ({local_model}) at {local_url} for {asset}...")
            async with httpx.AsyncClient(timeout=httpx.Timeout(
                connect=10.0, read=300.0, write=10.0, pool=10.0
            )) as client:
                resp = await client.post(
                    f"{local_url}/v1/chat/completions",
                    headers={"Content-Type": "application/json"},
                    json={
                        "model": local_model,
                        "max_tokens": 3000,
                        "temperature": 0.3,
                        "messages": [
                            {"role": "system", "content": "You are an expert trading AI. Respond ONLY with valid JSON. No markdown, no explanation, just the JSON object."},
                            {"role": "user", "content": prompt}
                        ]
                    }
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data['choices'][0]['message'].get('content', '')
                    result = _extract_json(text)
                    if result:
                        result['_model'] = f'local-{local_model}'
                        print(f"LOCAL success for {asset}: {result.get('decision')} {result.get('confidence')}%")
                        return result
                    else:
                        print(f"LOCAL: no valid JSON in response. Preview: {text[:200]}")
                else:
                    print(f"LOCAL HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.ConnectError:
            print(f"LOCAL model not running at {local_url} — is Ollama started?")
        except Exception as e:
            print(f"LOCAL model failed: {e}")
        print("LOCAL failed, falling back to cloud models...")

    # Try R1 with retry — R1 is the primary decision maker
    if use_r1 and ds_key:
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                print(f"R1 attempt {attempt}/{max_retries} for {asset}...")
                async with httpx.AsyncClient(timeout=httpx.Timeout(
                    connect=30.0, read=600.0, write=30.0, pool=30.0
                )) as client:
                    resp = await client.post(
                        DEEPSEEK_CHAT_URL,
                        headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                        json={
                            "model": DEEPSEEK_MODEL_REASONER,
                            "max_tokens": 8000,
                            "stream": False,
                            "messages": [
                                {"role": "user", "content": prompt}
                            ]
                        }
                    )

                    # No money / bad key / blocked by ai_guard: retrying can't help, stop now
                    if resp.status_code in (401, 402) or resp.headers.get('x-ai-guard'):
                        _last_r1_error = f"R1 HTTP {resp.status_code} (no balance / bad key / AI brake)"
                        print(f"R1 stopped: HTTP {resp.status_code}, not retrying")
                        break

                    # Handle rate limiting with backoff
                    if resp.status_code == 429:
                        wait = min(30, 5 * attempt)
                        print(f"R1 rate limited, waiting {wait}s before retry...")
                        await asyncio.sleep(wait)
                        continue

                    if resp.status_code == 503 or resp.status_code == 502:
                        wait = 10 * attempt
                        print(f"R1 server error {resp.status_code}, waiting {wait}s before retry...")
                        await asyncio.sleep(wait)
                        continue

                    resp.raise_for_status()
                    data = resp.json()
                    msg = data['choices'][0]['message']

                    # R1 returns answer in 'content', reasoning chain in 'reasoning_content'
                    # Try content first (final answer), then reasoning_content
                    text = msg.get('content', '') or ''
                    reasoning = msg.get('reasoning_content', '') or ''

                    # Extract JSON from content first
                    result = _extract_json(text)
                    if not result and reasoning:
                        # Sometimes R1 puts the JSON inside reasoning_content
                        result = _extract_json(reasoning)

                    if result:
                        result['_model'] = 'deepseek-r1'
                        _last_r1_error = None
                        print(f"R1 success on attempt {attempt}: {result.get('decision')} {result.get('confidence')}%")
                        return result
                    else:
                        # R1 responded but no valid JSON found
                        preview = (text or reasoning)[:200]
                        print(f"R1 attempt {attempt}: no JSON found in response. Preview: {preview}")
                        _last_r1_error = f"No JSON in R1 response (attempt {attempt})"
                        if attempt < max_retries:
                            await asyncio.sleep(3)
                            continue

            except httpx.ReadTimeout:
                _last_r1_error = f"R1 read timeout on attempt {attempt}"
                print(f"R1 timeout attempt {attempt}/{max_retries}")
                if attempt < max_retries:
                    await asyncio.sleep(5)
                    continue
            except Exception as e:
                _last_r1_error = f"R1 error attempt {attempt}: {str(e)[:100]}"
                print(f"R1 failed attempt {attempt}/{max_retries}: {e}")
                traceback.print_exc()
                if attempt < max_retries:
                    await asyncio.sleep(5 * attempt)
                    continue

        print(f"R1 exhausted all {max_retries} retries. Last error: {_last_r1_error}. Falling back.")

    # DeepSeek V4 (fast mode) — used when R1 is off or R1 failed
    if ds_key:
        try:
            print(f"Using DeepSeek V4 (fast) for {asset}...")
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)) as client:
                resp = await client.post(
                    DEEPSEEK_CHAT_URL,
                    headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                    json={
                        "model": DEEPSEEK_MODEL_FAST,
                        "max_tokens": 3000,
                        "messages": [
                            {"role": "system", "content": "You are an expert trading AI. Respond ONLY with valid JSON."},
                            {"role": "user", "content": prompt}
                        ]
                    }
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data['choices'][0]['message'].get('content', '')
                    result = _extract_json(text)
                    if result:
                        result['_model'] = 'deepseek-v4'
                        print(f"V4 success for {asset}: {result.get('decision')} {result.get('confidence')}%")
                        return result
                else:
                    print(f"V4 HTTP {resp.status_code}")
        except Exception as e:
            print(f"V4 failed: {e}")

    # Last fallback: GPT-4o
    print(f"⚠ Using GPT-4o fallback for {asset}")
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o",
                    "max_tokens": 2000,
                    "messages": [
                        {"role": "system", "content": "You are an expert trading AI. Respond ONLY with valid JSON."},
                        {"role": "user", "content": prompt}
                    ]
                }
            )
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content']
            result = _extract_json(text)
            if result:
                result['_model'] = 'gpt-4o'
                result['_r1_error'] = _last_r1_error or 'R1 not attempted'
                return result
    except Exception as e:
        print(f"GPT-4o also failed: {e}")

    return {
        "decision": "NO_TRADE",
        "prob_up": 50, "prob_down": 50, "confidence": 0,
        "agent_agreement": "conflict",
        "price_target": None, "price_target_bull": None, "price_target_bear": None,
        "predicted_path": [],
        "volatility": "high",
        "insight": f"All agents failed — R1: {_last_r1_error or 'no key'}, GPT-4o: also failed",
        "primary_reason": "API error",
        "_model": "error"
    }


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON object from text, handling markdown code blocks and think tags."""
    if not text:
        return None
    # Strip think tags
    text = re.sub(r'<think>[\s\S]*?</think>', '', text, flags=re.IGNORECASE).strip()
    # Strip markdown code blocks
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    # Try direct parse first
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    # Find JSON object in text
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except (json.JSONDecodeError, ValueError):
            pass
    return None
