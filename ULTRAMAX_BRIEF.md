# ULTRAMAX — full system briefing (paste this into any AI)

You are helping the owner of ULTRAMAX, a self-built AI trading bot. Read all of this before answering.
The owner wants short, direct answers, no lectures, and real tests before anything is called "done".

---

## 1. What it is
- An automated, multi-agent AI trading bot for crypto, US stocks and macro assets.
- It is **paper trading only** (fake money). Real money must never be switched on without the owner's explicit instruction.
- The owner's goal: a **real win rate of 80–90%** that holds up, then move to real money.
- Assets: crypto BTC ETH SOL BNB XRP DOGE · stocks AAPL TSLA NVDA MSFT GOOGL SPY · macro GC=F (gold), CL=F (oil), SI=F (silver), XOM, LMT, RTX.
- Each cycle (every 30 min / 1h / 2h, the owner picks) it analyzes each selected asset, decides BUY / SELL / NO_TRADE, opens or manages paper positions, and logs every step of its reasoning.

## 2. Hosting and stack
- **Code:** GitHub repo, Python backend + plain HTML/JS frontend (no framework). About 21,000 lines; `backend/main.py` alone is about 5,750 lines.
- **Server:** Railway, built from a Dockerfile (Python 3.11-slim), run with uvicorn + FastAPI (about 80 endpoints). Railway auto-deploys whenever the `main` branch changes. Work happens on a feature branch, then it is merged into `main`.
- **Storage:** SQLite (aiosqlite) for predictions/outcomes. A Railway `/data` volume holds bot memory (`bot_state.json`, saved every cycle and auto-resumed after a restart), trained ML models, and the forensic log (`forensic_events.jsonl`).
- **Cloudflare Worker:** a small proxy for Yahoo Finance, macro data and news aggregation.
- **Telegram:** trade alerts and cycle summaries.
- **Main Python libraries:** fastapi, httpx/aiohttp, numpy, scipy, pandas, scikit-learn, xgboost, yfinance, fredapi, praw (Reddit), pytrends, feedparser, beautifulsoup4.

## 3. The AI models it uses
- **Main brain: DeepSeek**, through its OpenAI-compatible API.
  - Fast model `deepseek-v4-flash` (V3/V3.5 agents).
  - Reasoner `deepseek-v4-pro` (the older V2.4 classic path).
- **Fallback: OpenAI gpt-4o-mini.** Its account currently has no credit (HTTP 429), so in practice there is no working backup if DeepSeek fails.
- **Local option:** any Ollama model (default qwen2.5:7b). It works but is much weaker; results were poor.
- **Free/cheap testing switch (new):** env vars `DEEPSEEK_CHAT_URL`, `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL_FAST` can point every agent at any OpenAI-compatible provider (Groq, OpenRouter, Gemini, Ollama). Unset means DeepSeek as normal.
- **Non-LLM models (all in-house, free):**
  - **ML ensemble:** XGBoost + Random Forest, isotonic-calibrated, with time-series cross-validation, trained on real price history.
  - **Meta-model:** predicts whether a trade will work.
  - **Regime detection:** an HMM labels the market trending / ranging / volatile, and stops and sizes change per regime.
  - **Pattern clustering:** win rate of similar past setups.
  - **Bayesian confidence calibration.**
  - **Trust scores for each voter:** a small learning layer.
  - **Smart-money concepts and volume profile.**
  - **Order flow and order book.**
  - **Correlation and portfolio checks.**

## 4. The versions ("boxes")
| Page | What it is |
|---|---|
| `/bot` — **V3.5** | The live version. All new experiments go here. |
| `/v2o/bot` — **V2 FROZEN ORIGINAL** | A physical, untouched copy of the original V3 code (git commit 622fdd2, Aug 1), the version that posted the 80%+ results. It runs as its own process with its own paper money. Only 4 files differ (relocation patches, about 24 lines); `frozen_v2/verify_frozen.py` proves it. Never edit it. |
| `/bot2` — **BOT / HYBRID** | A separate, independent bot with its own paper money. Engine choices: **BOT** (ML only, $0), **HYBRID** (1 AI call, the decision agent, about 1¢/cycle), **AI** (3 AI calls on the old V2.4 classic pipeline, about 10¢/cycle). |
| V2.4 CLASSIC | The pre-V3 pipeline, still selectable on `/bot`. It is an archive. |
| Compare mode | On `/bot`: runs V3.5 and V2.4 classic together (about 2× API cost). To compare **V2 FROZEN vs V3.5**, leave compare mode off and press START on both dashboards. |

## 5. How one cycle works (V3 / V3.5)
1. **Pre-check.** A free chop check: if the asset is flat-lining and there is no open position, skip the AI (0 tokens). Markets that are closed cost 0 tokens.
2. **Gather data in parallel.** Candles + about 40 indicators (ADX, ATR, Bollinger width, Ichimoku, VWAP, Hurst, etc.), multi-timeframe, Monte Carlo price paths, funding rate, open interest, long/short ratio, liquidations, order book depth, taker flow, macro, news, sentiment, smart money, earnings / SEC filings.
3. **Quant agent** ("Chief Market Analyst", LLM): reads the numbers, gives direction, confidence, stop level and a counter-argument.
4. **News agent** (LLM): reads headlines and market data, names the dominant catalyst.
5. **Judge / decision agent** (LLM), run **3 times** with bull, bear and neutral framings. The 3 votes decide direction, and confidence comes from how much they agree.
6. **Evidence adjustment.** ML ensemble, pattern clusters and Bayesian calibration nudge confidence by at most ±15 points. They don't average it down.
7. **Gates and sizing.** Conviction gate (when "Force Trade" is off), a quorum cut if an agent died, ATR-based stop of 1–3%, take-profit at 3× the stop, and size from confidence and setup-quality score.
8. **Open the paper trade.** Log the full "autopsy": what each agent got, thought and decided, and why.
9. **Position monitor every 30 s** (free, no AI): stop loss, take profit, trailing stop, break-even ratchet.
10. **Sentry.** Breaking news or price shocks can wake the bot early (max 2 early wakes per interval).

## 6. Risk and exit rules
- **Costs:** every close deducts trading costs: crypto 12 bps, stocks 5 bps, macro 6 bps round trip.
- **Stops:** stop 1–3% (ATR-based), take-profit 3× the stop, trailing stop 0.8–2.5%.
- **Break-even stop:** once a trade was up +0.3%. In **V3.5** it sits just above entry so the fees are covered and it closes as a small win, not a loss.
- **Losers:** a time-decaying stop tightens as a red trade ages. Max hold for losers is 7 h.
- **Thesis flip:** close a red trade if the AI now says the opposite direction at 60%+ confidence.
- **Winners** are held for the trailing stop (V3 "hold-long").
- **Hard limits:** hard stop 5%, daily loss limit 5%, max 10 positions, min confidence 55.
- **V3.5 only — mark-to-market breaker:** if equity *including open positions* falls 8% below its peak, close everything and stand aside for 12 h.

## 7. Measurement on the dashboard (V3.5)
- **Win rates:**
  - "Surface" (closed only) win rate vs **real** win rate, which counts open trades at their current price. A strategy that holds losers open can show 100% closed while losing money.
- **ALL-TIME line:** real and closed win rate, W/L/flat, profit factor, expectancy $/trade, average win vs average loss. It survives restarts.
- **EDGE CHECK line:** win rate with its 95% range, the **break-even win rate** (from average win/loss), and a verdict:
  - **TOO FEW TRADES** (<30)
  - **EDGE** (expected profit stays positive even in the pessimistic case)
  - **NEGATIVE**
  - **UNPROVEN**
- **Forensic log:** every event is saved to disk (JSONL). The export includes a per-cycle dashboard snapshot so screenshots and exports can be matched number for number.

## 8. Performance so far (as reported by the owner, plus our tests)
- **Owner-reported:**
  - Before the fixes, the success rate kept "capping out around 65%".
  - Displayed confidence was always low.
  - The original V3 reached **87% real win rate (100% surface/closed)** at its best and has never gone below about 45%.
  - Sample sizes are small, so this is not yet proven edge. That is what EDGE CHECK is for.
- **Backtest (about 2 years of hourly data, after costs).** The bot's old fallback rule (5-indicator vote when the AI gave no direction) lost on 5 of 5 assets vs buy-and-hold, so V3.5 now stays flat instead:

  | Asset | Fallback rule | Buy-and-hold |
  |---|---|---|
  | SPY | −28.6% | +22.5% |
  | NVDA | −30.9% | +16.5% |
  | BTC | −88.3% (24.5% hit rate) | −51.0% |
  | ETH | −92.2% | −59.5% |
  | SOL | −84.3% | −68.5% |

- **Exit test:** a "no stop-loss, small take-profit" design gets 97–100% win rate but 48–69% drawdowns on open positions. High win rate alone can hide big losses. The 8% breaker cut the BTC test loss from −392% to −64%.
- **Research context:**
  - Published studies find LLM trading agents mostly ride the market (beta) rather than beat it.
  - Results swing about 5 points from randomness alone.
  - Top open-source bots claim 87–97% win rates, usually by holding losers or averaging down.

## 9. What changed in December (V3.5 vs the frozen V2)
1. **Data feeds revived.** Binance blocks the server (HTTP 451), so funding, open interest, long/short, liquidations and order book now come from OKX / Coinbase / Kraken with failover. Live feeds went from 11 to 15; 2 are still dead.
2. **Thresholds now use percentiles of each asset's own history** instead of fixed numbers.
3. **The "65% ceiling" in confidence is removed.**
   - Judge confidence now comes from agreement between the 3 framings, where a split lowers it.
   - Numeric voters now nudge confidence (±15) instead of averaging it toward 50.
4. **A funding-rate unit bug is fixed.** It had been taking 8 points off almost every crypto BUY.
5. **V3.5 stays flat when the judge has no direction,** instead of using the losing fallback rule.
6. **Win rate has one definition everywhere,** plus the ALL-TIME stats, durable forensic log, dashboard snapshots, EDGE CHECK, mark-to-market breaker and fee-aware break-even.
7. **The free-AI provider switch** (`DEEPSEEK_CHAT_URL`).
8. **The frozen V2 box**, and clearer dashboard labels.

## 10. Known problems / limits
- **No backup AI.** OpenAI has no credit, so if DeepSeek runs dry the bot has no AI at all.
- **Running costs.** The owner is very cost-sensitive. Running V2 + V3.5 together costs about 2× DeepSeek credit, and the frozen box always uses some extra server memory (turn it off with `FROZEN_BOX=0`).
- **The frozen V2 box is hard-wired to DeepSeek** and ignores the free-provider switch, on purpose.
- **No proven edge yet.** None of the win rates has 30+ trades through EDGE CHECK.
- **Untested since the December changes.** V3.5 hasn't been compared head-to-head with V2 FROZEN.
- **Housekeeping:** `backend/data/forensic_events.jsonl` is tracked in git by mistake.

## 11. Planned next (in order)
1. **Test two exit changes in the backtester, then ship only if profit per trade stays positive:**
   - take half the profit at a closer target;
   - set the break-even trigger from the asset's normal movement (ATR) instead of a fixed 0.3%.
2. **Stability check:** re-run each decision 3–5 times with small input changes; trade only if the answer holds 4 of 5 times.
3. **"Setups like this won 14 of 17" card:** find the most similar past trades in the log.
4. **Trade-filtering model** trained on the bot's own trade log, run in shadow mode first.
5. **Tamper-proof track record:** a chain of fingerprints per decision (`/verify` and `/proof` pages), so a high win rate can be proven, not just claimed.
6. **Per-market-type win rate,** with auto-off in market types where the bot loses money.

## 12. Key files
`backend/main.py` (pipeline, loops, endpoints) · `backend/agents/` (quant, news, decision agents, ML classifier) · `backend/trading_engine.py` (paper positions, exits, stats) · `backend/exchange_feed.py` (OKX/Coinbase/Kraken data) · `backend/ml_engine.py` / `ml_trainer.py` / `meta_model.py` · `backend/forensic_log.py` · `backend/edge_report.py` · `backend/backtest.py` / `backtest_exits.py` · `backend/frozen_box.py` (runs the frozen V2) · `frozen_v2/` (untouched original) · `frontend/bot.html` (V3.5), `frontend/bot_v2.html` (BOT/HYBRID) · `MASTER_PLAN.md`, `BUILD_NEXT.md`, `FREE_BRAIN.md`.

## 13. Rules for whoever works on this
- **Paper trading only.**
- **Never edit `frozen_v2/`.**
- **Verify with real tests,** and report failures honestly.
- **Keep answers short.**
- **Don't promise win rates; measure them.**
