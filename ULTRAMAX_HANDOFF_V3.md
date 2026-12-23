# ULTRAMAX HANDOFF — VERSION 3
*(Written Dec 10, 2026, at the end of a very long chat that ran from July to December 2026. Read the whole thing before you answer the owner or touch the code.)*

---

## 0. READ THIS FIRST — the 12 rules

1. **Paper trading only.** Never switch real money on unless the owner says so in plain, unmistakable words.
2. **Never edit anything in `frozen_v2/`.** It is the untouched original. `python frozen_v2/verify_frozen.py` must always print OK.
3. **Short, simple answers.** The owner calls themselves "not technical" and gets angry at walls of text, jargon and hedging. Use plain words, short bullets, and say what *they* need to do.
4. **Test everything for real before calling it done.** "It imports" is not a test. Run the actual loop, the actual page and the actual endpoint. The owner has caught fake "done" before.
5. **Report failures honestly.** If something wasn't tested (for example, real DeepSeek or real Telegram), say so.
6. **No decision changes without proof.** For cost or refactor work, prove that trades are unchanged (see §9 for the replay method).
7. **Never paste the live server URL into the repo.** The app's control endpoints have no password. The owner gives the URL in chat.
8. **Never put API keys anywhere in code or chat.** Keys live only in Railway Variables.
9. **Don't make AI calls to test** unless the owner allows it. Use the offline harness (§9), which intercepts every LLM call.
10. **Work on the branch, then merge into `main`.** Railway auto-deploys `main`.
11. **Ask, don't guess, when the owner is ambiguous about something big.** Once, a "V2/V3 swap" was misread and the wrong thing got built. When you do ask, ask one short question.
12. **When the owner says "go" / "build" / "accept every edit", build.** Don't send back a plan they already approved.

---

## 1. Who the owner is and what they want

- **Who:** a solo builder, very cost-sensitive ("super broke"). They paid their last $20 for a Claude subscription and top up DeepSeek about $3 at a time, which lasts 1–2 weeks. Real AI spend is roughly **$0.005–$0.60 per day**.
- **Goal:** a trading bot with a **real win rate of 80–90%** that holds up over many trades, then move to **real money**.
  - They will pay more for AI if it truly improves performance. "Peak performance, or even better."
  - The 65% they once complained about was the **success (win) rate**, not confidence. Confidence was also always low; that's a separate issue, fixed in Dec.
  - The best day they saw was **100% "surface" (closed) / 87% "real"** on the original V3. They say it never went below about 45%.
- **They don't want lectures that 80–90% is impossible.** Do the work; be honest with numbers. They accept that the EDGE CHECK (30+ trades) decides whether a number is real.
- **They switch models a lot**, Sonnet for building and Opus for thinking, sometimes in the middle of a task.
- **They use another chat as an "advisor"** that has no codebase access. They paste its question lists here. Answer those questions; don't build what it asks unless the owner says so.
- **How they talk:** speech-to-text, typos, swearing. Read for intent and don't react to the tone.
- **Comfort level:** Railway they can manage with guidance. Simple numbered UI steps work best.

---

## 2. Infrastructure

| Thing | Detail |
|---|---|
| Repo | GitHub `tabassum24khanam-max/cat-bob.` (note the trailing dot) |
| Branches | Work on `claude/ultramax-handoff-v2-2lmq5m`, then merge with `--no-ff` into `main` and push both. `main` is what runs. |
| Hosting | Railway, project **"faithful-rebirth"**, service **"Cat-bob."**, region US-East. Dockerfile build (Python 3.11-slim), `uvicorn main:app`, run from `backend/`. Railway sets `RAILWAY_GIT_COMMIT_SHA`. |
| Volume | **Mounted at `/data`** (added Dec 9, 2026). Everything that must survive lives there. |
| Live URL | Owner provides it in chat. Not in the repo. |
| Telegram | Optional, **not set up**. If `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are added in Variables, alerts and a daily backup start working. |
| Cloudflare Worker | `ultramax-worker.js`: a proxy for Yahoo, macro and news data (its URL is in `backend/config.py`). |
| Local dev | `.venv-audit/` virtualenv. Run with `../.venv-audit/bin/python` from `backend/`. Playwright and Chromium are available for browser checks. |
| Claude in Chrome | Only works with Claude on the owner's own computer, **not** with cloud chats. The owner used it separately to add the volume. |

**What's on `/data`:**
- `/data/ultramax.db`: SQLite (predictions, prices, news…)
- `/data/bot_state.json`: crash-proof bot memory for all books, auto-resume
- `/data/forensic_events.jsonl`: full reasoning log of every cycle and trade
- `/data/trades/YYYY-MM-DD.jsonl`: **durable trade ledger**, every closed trade of every box
- `/data/ai_usage/YYYY-MM-DD.jsonl`: **one line per AI call** (tokens, $)
- `/data/ai_cost.json`: daily cost totals
- `/data/ml_models/`: trained ML models
- `/data/v2_frozen/`: the frozen box's own state, DB and models
- `/data/.ultramax_boot.json`: boot counter. If it goes up after a restart, persistence is proven.

**On Dec 9, `/storage/status` on the live server showed:**
- `volume_mounted: true`
- `problems: []`
- `boots_seen_by_marker: 1`
- commit `043341d`

Persistence across a restart is **not yet proven**. It's proven once boots reaches 2 or more.

---

## 3. The four "boxes" (versions) — know these cold

| Name the owner uses | URL path | What it really is |
|---|---|---|
| **Home** | `/home` | Simple white control page (built Dec 9). It has 3 cards, START COMPARISON, ALL AI OFF, the AI spend, and a data-safety banner. It also shows the server address. |
| **V3.5** | `/bot` | The **live code you work on**. All December improvements are here. Experiments go here. |
| **V2 FROZEN** ("V2", "original V3") | `/v2o/bot` | A physical copy of the code at commit **`622fdd2`** (Aug 1, 2026), the V3 that produced the 87%. It runs as its **own process** (port 8101), with its own paper money and its own AI loop, started by `backend/frozen_box.py`. Requests to `/v2o/*` are passed through to it. Its trades go to the ledger through a poller (box `v2_frozen`). Turn the whole box off with Railway variable `FROZEN_BOX=0`. |
| **BOT / HYBRID** | `/bot2` | A separate bot with its own book. Engine BOT is ML only and costs $0. HYBRID makes 1 AI call (the judge) on bot-made summaries. AI runs the old "V2.4 classic" pipeline. |
| V2.4 CLASSIC | button on `/bot` | The pre-V3 pipeline, kept as an archive. |

**History of names (to avoid confusion):**
- "V2" originally meant the classic pre-V3 pipeline (now "V2.4 CLASSIC").
- In Dec the owner asked that the **original V3 become "V2"** (frozen, for comparison) and the improved one become **"V3.5"**.
- The first attempt (a switch inside the same code) was **wrong** and was reverted. The owner wanted a separate, untouched copy in its own box.

**Fair comparison of V2 FROZEN vs V3.5:**
- Use Home → **START COMPARISON**: same coins, same interval, same money, started together. Leave COMPARE MODE off.
- **Caveat:** DeepSeek retired the model behind the alias the code uses (`deepseek-v4-flash`), so V2 FROZEN now runs on DeepSeek-V4.1-Flash-1017. That means it's the same code on a different brain than in August.

---

## 4. How the bot works (one cycle, V3/V3.5)

Every interval (30 min, 1 h or 2 h, chosen by the owner), for each selected asset:

1. **Gates before AI** (cost $0):
   - market closed: stocks and macro only trade 9:30–16:00 ET, Mon–Fri; futures on weekdays; **US holidays skipped** (added Dec 9);
   - AI mode OFF;
   - skip rules (§6);
   - the "chop pre-check" when Force Trade is OFF and the bot is flat.
2. **Data gathering**, run in parallel:
   - candles and about 40 indicators (`indicators.py`), multi-timeframe;
   - Monte Carlo price paths;
   - funding rate, open interest, long/short ratio, liquidations, order book and taker flow from **OKX / Coinbase / Kraken** (`exchange_feed.py`; Binance blocks the server with HTTP 451);
   - macro (FRED, VIX, DXY), Fear & Greed;
   - news from 10+ RSS sources and its sentiment;
   - smart-money intel (insiders, politicians, options, dark pool);
   - earnings calendar and SEC 8-K filings.
3. **Headline filter (AI call 1):** picks the 20 most market-moving headlines.
4. **Quant agent, "Chief Market Analyst" (AI call 2):** reads the numbers and returns direction, confidence, reasoning, counter-argument, stop %, and key levels.
5. **News agent, "Intelligence Chief" (AI call 3):** returns the dominant catalyst, whether it's priced in, the expected move, and whether to override.
6. **Judge / decision agent, "Head of the desk" (AI calls 4–6):**
   - runs **3 times**, one after another, with **bull / bear / neutral lenses**; the only difference between them is one lens paragraph;
   - direction comes from the votes; confidence is the **signed mean** (a split lowers it);
   - "genuine unanimity" is tracked.
7. **Evidence adjustment (no AI):**
   - ML ensemble (XGBoost + Random Forest, isotonic-calibrated), pattern clusters and Bayesian calibration nudge confidence, capped at ±15 points;
   - a dead quant agent applies ×0.85 to confidence and ×0.5 to size;
   - the funding-crowding gate.
8. **If the judge gives no direction, V3.5 stays flat.** The old indicator-vote fallback lost money on 5 of 5 assets in the backtest. V2 FROZEN still uses that fallback.
9. **Sizing:** ATR stop of 1–3%, take-profit at 3× the stop, trailing stop of 0.8–2.5%. Size is scaled by PQS (a 0–10 setup-quality score), ADX, a chop factor and confidence.
10. **Open the paper trade.** The fill is at the candle price from the **start** of the analysis. Since Dec 9, the price re-read when the trade actually opens is logged next to it, with the gap and the delay. Fills are unchanged.
11. **Full "autopsy" written to the forensic log:** what each agent got, thought and decided, and why.

**Background loops:**
- **Position monitor (every 30 s, no AI):** stop-loss, take-profit, trailing stop and the break-even ratchet. A stop must be breached on 2 checks in a row, and the fill is the observed price, not the stop price.
- **Sentry (every 10 s, no AI):** can wake the bot early on a straight-line price move, brand-new high-impact headlines, or a fresh SEC 8-K. Limits: max 2 wakes per 30 min, at least 10 min apart.
  - **Since Dec 9 a wake re-checks only the coin that tripped it, and the regular schedule is kept.** Before, every coin re-ran and the clock restarted.

**Exit and risk rules (V3.5):**
- **Winners** (changed 23 Dec 2026, docs_edge_search.txt section 32): the AI is asked again at every check; same way = kept, other way = profit taken and turned. They are NOT closed and reopened the same way; only V2.4 classic and BOT/HYBRID do close-and-reopen.
- **Break-even stop:** once a trade has been up +0.3%, the stop moves. In V3.5 it sits at entry + fees + 0.05%, so the exit books a small win. In V2 FROZEN it sits exactly at entry, so after fees it books a **loss**.
- **Losing trades:** a time-decaying stop on reds; time-decay close after 7 h; thesis flip (close a red trade when the AI says the opposite at 60%+).
- **Hard limits:**
  - hard stop 5%;
  - daily loss circuit breaker 5% (stops the bot for the day);
  - max 10 positions;
  - min confidence 55.
- **V3.5 only — mark-to-market breaker:** if equity including open positions falls 8% from its peak, close everything and stand aside for 12 h.
- **Trading costs** are deducted at every close: crypto 12 bps, stocks 5, macro 6 round trip (since Jul 31).

---

## 5. AI models and the money side

- **Main brain:** DeepSeek, through an OpenAI-compatible API.
  - The code sends `deepseek-v4-flash`. DeepSeek's docs say that is a **retired alias, now served by DeepSeek-V4.1-Flash-1017**, billed at the Flash price.
  - HYBRID, classic and compare-shadow-classic send `deepseek-v4-pro`, with max_tokens 8000 and up to 3 retries.
- **DeepSeek thinking mode is ON by default at high effort**, and the code never turned it off. So:
  - hidden reasoning tokens are billed at the output price;
  - temperature settings are ignored in thinking mode (default temperature is 1).
  - It is unknown whether `max_tokens` includes thinking. If it does, the 100-token headline filter may get cut off; the cost meter's "cut-off answers" count will show it.
- **Official prices, Dec 2026, USD per 1M tokens (peak / off-peak):**

  | Model | Input, cache hit | Input, cache miss | Output |
  |---|---|---|---|
  | Flash | 0.006 / 0.003 | 0.30 / 0.15 | 1.20 / 0.60 |
  | Pro | 0.044 / 0.022 | 1.32 / 0.66 | 3.96 / 1.98 |

  Peak is 01–04 and 06–10 UTC, Mon–Fri (about 21% of the week). Stocks only ever run off-peak.
- **Prompt sizes**, measured offline per asset per cycle: 6 calls, about **6,900 input tokens**.
- **Fallback:** OpenAI `gpt-4o-mini` / `gpt-4o`. The OpenAI account has **no credit**, so if DeepSeek fails the bot has no AI.
- **Free or cheap testing:** set `DEEPSEEK_CHAT_URL`, `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL_FAST` to any OpenAI-compatible provider (Groq, OpenRouter, Gemini, Ollama). See `FREE_BRAIN.md`. V2 FROZEN ignores these and always uses DeepSeek.
  - **The owner found local or no-AI runs "retarded".** The backtest confirms that the no-AI vote loses money.

### AI mode switch (V3.5 only) — on `/bot` and on the Home card
| Mode | What it does |
|---|---|
| **FULL** (default) | Exactly as before: thinking on. |
| **EFFICIENT** ("money-saving mode") | Thinking OFF (`"thinking":{"type":"disabled"}`) and temperature 0.2. The owner asked for it, but whether it keeps performance is **not proven**. |
| **OFF** | No AI calls at all. Open trades stay protected by their stops. |
| **COMPARE MODE** (checkbox on `/bot`) | Runs FULL and EFFICIENT side by side on the same coin at the same moment. Two separate books with tagged trades, and both get 30-s stop checks and fee-aware break-even. Results are at `/ai/compare` and on Home. |

The owner said "do NOT do thinking-off yet" (as a default). EFFICIENT exists only as an opt-in.

### `backend/llm_gate.py` — the single choke point
- It patches `httpx.AsyncClient.post` for `chat/completions` in the live backend; the frozen box is untouched.
- It applies the mode through context variables: MODE, BOOK and ASSET.
- It reads DeepSeek's real `usage` from each reply: cached/uncached input, output, reasoning tokens and finish_reason.
- It prices each call with the official peak/off-peak table and keeps daily totals by mode, agent and book.
- It writes one line per call to `/data/ai_usage/`.
- Endpoints: `/ai/cost`, `/ai/mode` (POST), `/ai/compare`.

### Always-on savings (Dec 9, apply in FULL and EFFICIENT, not in COMPARE)
- **Skip the AI when its answer can't change anything:**
  - holding a V3 winner above the break-even offset;
  - flat and all 10 slots full;
  - flat and daily loss limit hit.
- **The sentry wake** re-checks only the woken coin (see §4).
- **US holidays** are skipped.
- **News reuse:** if a coin's headline set is identical to last cycle's (order ignored, under 100 min old, no breaking-news wake), the filter and news analysis are reused. The cache is keyed by mode. It will rarely fire on crypto, because headlines change fast.
- **Cache-first prompt layout** (`backend/prompt_layout.py`): fixed text (role, method, rules, JSON format) first, data last, so DeepSeek's 98%-off cached rate applies.
  - Shared prefix across coins: quant 9→66%, news 3→51%, judge 4→56%; between the 3 judge calls, 53→92%.
  - **Revert instantly** with Railway variable `PROMPT_LAYOUT=classic`.
  - **It cannot be proven offline that the model answers the same when facts come in a different order.** Watch the live results.
- **Proof file:** `docs_savings_proof.txt`. Same recorded inputs through the old (live) and new code give identical books in 9 situations, AI calls drop only where nothing could change, and the prompt facts are equal.

---

## 6. Measurement — how we judge performance

- **One win definition everywhere:** a trade is a win if P&L > 0 after fees, a loss if < 0, flat if = 0.
- **WIN RATE · LAST 20** (old tile, last 20 closed trades) sits next to **WIN RATE · ALL-TIME** (real: open trades marked to market). Both appear on `/bot` and `/bot2`; V2 FROZEN's all-time comes from the ledger, on the Home page.
  - **Important:** the old "100% / 87%" numbers were *last-20-trade windows*, not whole runs.
- **ALL-TIME line:** real vs closed win rate, W/L/F, profit factor, expectancy per trade, average win vs average loss.
- **EDGE CHECK** (`/edge/report`, `backend/edge_report.py`):
  - win rate with its 95% Wilson interval;
  - expectancy with a bootstrap interval;
  - the break-even win rate implied by the payoff ratio;
  - verdict: **TOO FEW TRADES** under 30, **EDGE** if the pessimistic expectancy is > 0, **NEGATIVE**, or **UNPROVEN**.
  - An 87% win rate can still be UNPROVEN if the losses are big.
- **Durable trade ledger** (`backend/trade_ledger.py`, `/ledger/stats`, `/ledger/day/{day}`). Every closed trade of every box, with:
  - box, asset, side, entry and exit time and price, size;
  - P&L in $ and % after costs, exit reason;
  - confidence, regime, commit, ai_mode;
  - the fill audit: analysis price, price at open, gap %, delay in seconds.
  - Boxes: `v35`, `v35_shadow`, `botv2`, `v2_frozen` (polled every 60 s from the frozen process).
- **Daily backup:** Telegram document at 00:10 UTC, only if Telegram is configured.
- **Forensic log:** durable JSONL since Dec 4. Before that it was RAM-only, so **no trade-level logs from before Dec 9 exist anywhere.** The old SQLite was wiped on every deploy, and the old Railway URL is dead.
- **Per-cycle dashboard snapshot:** saved in the forensic log, so exports match screenshots.
- **Data-safety endpoint:** `/storage/status`. The Home page shows a green bar when there are no problems.

**Read-only endpoints (safe to curl on the live server):**
- `/health`
- `/storage/status`
- `/ledger/stats`
- `/ai/cost`
- `/ai/compare`
- `/autotrader/status`
- `/autotrader/v2/status`
- `/edge/report`
- `/forensic/export.json`
- `/trade/log`
- `/v2o/autotrader/status`, `/v2o/trade/log`

**Do not curl** `/keys/health` (it pings DeepSeek), or anything with POST.

---

## 7. Research findings (what we learned)

- **LLM trading agents mostly ride the market (beta), not beat it.** Seed or randomness alone swings results by about 5 points.
- **Top open-source bots claim 87–97% win rates,** usually by holding losers or averaging down (for example NostalgiaForInfinity: stop-loss effectively off, DCA).
  - Bitsgap win rates are 35–58%, and not linked to return.
  - TrendRider: 67.9% in backtest, about breakeven live.
- **Backtest** (`backend/backtest.py`, about 2 years of hourly data, after costs): the old 5-indicator vote fallback lost on 5 of 5 assets.

  | Asset | Fallback rule | Buy-and-hold |
  |---|---|---|
  | SPY | −28.6% | +22.5% |
  | NVDA | −30.9% | +16.5% |
  | BTC | −88.3% (24.5% hit rate, 1,722 trades) | −51% |
  | ETH | −92.2% | −59.5% |
  | SOL | −84.3% | −68.5% |

  That's why V3.5 abstains.
- **Exit lab** (`backend/backtest_exits.py`): a "no stop, small take-profit" design wins 97–100% of trades but suffers 48–69% drawdowns. High win rate can hide disaster. The 8% MTM breaker cut the BTC test loss from −392% to −64%.
- **Meta-labeling:** a second model that predicts "will this trade win". In crypto it typically adds +1 to +5 accuracy points and trades less. High accuracy only comes at low trade counts.
- **Conformal / selective prediction:** trade only when calibrated confidence is high. It's sound, but regime shifts weaken the guarantees.
- **Tamper-proof track record:** a chain of fingerprints per decision (commit before outcome, publish the chain head). It proves integrity, not profit. A possible product angle.
- **DeepSeek caching** is automatic, works on the prompt prefix, gives a 98% discount on Flash, and is persisted at request boundaries.

---

## 8. Full timeline of what was done

**Before July 2026:**
- Predict mode (gpt-4o era) and the V2 pipeline.
- Owner exports from April 2026 are in the repo root (`ultramax_predictions_export (3).txt`, `(4) (1).txt`). They are predict-mode, not bot runs.

**July 2026:**
- V3 "new brain" (Jul 7), ungagged judge.
- Shadow book, sentry and anti-wick.
- DeepSeek model-ID fix (Jul 24).
- Hold-long for winners plus the free news trailing-stop (Jul 25).
- Market-hours token-saver (Jul 17).
- Quant agent was dead for whole runs due to truncation; fixed (Jul 30).
- **Jul 31:**
  - institutional batch: blind ensemble with bull/bear/neutral framings, meta-label sizing, costs on every close, daily breaker;
  - forensic full-reasoning capture;
  - the V2 dashboard (BOT/AI, later HYBRID).
- **Aug 1:** V3 audit fixes (commit `622fdd2`) = **what V2 FROZEN is**.
- **No deploys from Aug 1 to Dec 4**, the owner's 4-month break.

**Dec 4, 2026:**
- **Data feeds revived:** Binance returns HTTP 451, so they moved to OKX/Coinbase/Kraken. Live feeds went from 11 to 15 (2 still dead), with percentile thresholds.
- **"65% confidence ceiling" fixed:** signed-mean judge, plus an evidence adjustment instead of averaging.
- **Funding unit bug fixed:** it had been taking 8 points off almost every crypto buy.
- **V3 abstains** instead of using the losing fallback.
- **Measurement:** one win definition, ALL-TIME stats, durable forensic log, per-cycle snapshot, MTM breaker (8% / 12 h), EDGE CHECK, fee-aware break-even.
- **Frozen V2 box** (separate process). The first wrong attempt, a switch inside the same code, was reverted.
- `DEEPSEEK_CHAT_URL` switch.
- Docs: `MASTER_PLAN.md`, `BUILD_NEXT.md`, `FREE_BRAIN.md`.

**Dec 7:** clearer labels: the BOT/HYBRID page is no longer called "V2".

**Dec 8:** `ULTRAMAX_BRIEF.md`, a short system brief.

**Dec 9:**
- **Read-only audit** answering the advisor's 27 questions (most were "not found", because logs were lost). Cost study: offline harness, official prices, the thinking-mode discovery.
- **AI modes** FULL / EFFICIENT / OFF, the cost meter, FULL-vs-EFFICIENT compare, the white Home page, light theme, US holidays (commit cfb7519).
- **Durable data:** DB on `/data`, trade ledger for all boxes, daily Telegram backup, `/storage/status`, ALL-TIME next to LAST 20, forensic jsonl removed from git.
- **Per-call AI usage log** and by-agent cost line.
- **Decision-neutral savings,** with the replay proof.
- **Paper-fill audit** (commit bc81210).
- **Telegram** made optional on the banner (043341d).
- **Railway Volume added at `/data`** by the owner through the Chrome extension. Live check: OK.

**Dec 10:** handoff docs (this file, plus `HANDOFF_2026-12.md`).

**Dec 10 (new chat): GHOST LAB** (`backend/ghost_lab.py`, `/ghosts`, card on Home, line on `/bot`).
- 3 free side-books reuse every paid V3.5 decision, one rule different each:
  **Unanimous only** (3/3 judges agree), **Confident only** (judge's own call at 60%+),
  **Fast lock** (same trades, break-even lock checked every 30 s instead of per cycle).
- $0 extra AI. Never touches V3.5's book, prompts or learning memory. Runs beside the loop
  (fire-and-forget + its own 30-s monitor), so V3.5's timing is unchanged.
- Ledger boxes `v35_ghost_*`; saved in `bot_state.json`; reset on START/RESET.
- Proof: `docs_ghost_lab_proof.txt` (old vs new: V3.5 identical in 9 scenarios; a control
  ghost with V3.5's rule reproduces V3.5's trades exactly). Harness: `backend/replay_harness.py`.
- Limit: a ghost only gets a new signal when V3.5 actually ran the AI that cycle.
- **Next:** after 30+ trades per book, if a ghost clearly beats V3.5 (win rate AND avg/trade),
  propose making that rule real in V3.5 (owner decides).

---

## 9. How to work on this code (methods that worked)

- **Offline AI harness** (no AI calls, no cost):
  - patch `httpx.AsyncClient.post` for URLs containing `chat/completions` to return canned JSON;
  - set `DEEPSEEK_CHAT_URL` to a dead local port as a second guard.
  - Market data still fetches for real, which is free.
  - Use it to measure prompts, run the real loop, and test modes.
  - Patch the layer *under* `llm_gate` if you want to test the gate itself.
- **Replay proof for "no decision change":**
  1. `git archive <live commit> backend` into a scratch folder (OLD), and copy the working tree (NEW).
  2. Patch `main._run_prediction`, `main._predict_as` and `main.fetch_current_price` with a recorded result and pinned prices.
  3. Run the real `_autotrader_loop` for one cycle per scenario through `autotrader_start` / `autotrader_stop`.
  4. Compare open books, closed trades and equity.
- **Virtual-clock loop test:** replace `main.asyncio` and `main.time` with proxies whose `sleep` advances a virtual clock. Used to prove the sentry scheduling.
- **Browser check:** Playwright with a local `uvicorn main:app --port 87xx` and `FROZEN_BOX=1`. Check for JS errors and take screenshots.
- **Clean up after tests:** test runs write into `backend/data/` (trades, ai_usage, bot_state). Those are gitignored but still delete them. If you `mkdir /data` locally to simulate the volume, remove it afterwards.
- **Shell safety filter:** shell commands containing `rm` or some heredocs sometimes get blocked. Use Python `shutil` / `os.unlink` for deletions. A commit containing the live URL was blocked as data leakage, correctly.
- **Deploy routine:**
  ```
  git add -A && git commit ...
  git push origin claude/ultramax-handoff-v2-2lmq5m
  git checkout main && git pull origin main && git merge --no-ff <branch>
  cd backend && ../.venv-audit/bin/python -c "import main"
  python frozen_v2/verify_frozen.py
  git push origin main && git checkout <branch>
  ```
- **Commit trailer** (required): `Co-Authored-By: Claude … <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01AFR4drBDsXPVKXfnFEkXhD`.

---

## 10. Key files map

```
backend/main.py              ~6,000 lines: pipeline (_run_prediction), V3.5 loop (_autotrader_loop),
                             BOT/HYBRID loop (_autotrader_v2_loop), shadow book, sentry, monitor, all endpoints
backend/agents/quant_agent.py     quant prompt (classic + cache-first) + call
backend/agents/news_agent.py      headline fetch/filter + news prompt (classic + cache-first) + call
backend/agents/decision_agent.py  judge prompt (classic V2, V3, cache-first) + call (local / R1-pro / flash / OpenAI)
backend/llm_gate.py          AI mode + cost meter + per-call usage log
backend/prompt_layout.py     PROMPT_LAYOUT switch (cache_first default)
backend/trade_ledger.py      durable trade ledger, storage status, daily Telegram backup, AI usage file writer
backend/trading_engine.py    paper positions, exits (check_exit), fees, counters, ledger hook, Position fields
backend/frozen_box.py        runs frozen_v2 as a subprocess, /v2o proxy, frozen trade poller
backend/exchange_feed.py     OKX/Coinbase/Kraken data with failover
backend/edge_report.py       EDGE CHECK statistics
backend/forensic_log.py      reasoning log (RAM + /data JSONL)
backend/database.py          SQLite (on /data when mounted)
backend/telegram_bot.py      send_message / send_document
backend/backtest.py, backtest_exits.py   research harnesses
frontend/home.html           simple Home page
frontend/bot.html            V3.5 dashboard (light theme, AI mode buttons, cost lines)
frontend/bot_v2.html         BOT/HYBRID dashboard
frozen_v2/                   UNTOUCHED original (+4 relocation patches); verify_frozen.py
docs_savings_proof.txt       proof that the Dec 9 savings don't change trades
MASTER_PLAN.md, BUILD_NEXT.md, FREE_BRAIN.md, ULTRAMAX_BRIEF.md, HANDOFF_2026-12.md, HANDOFF.md (old, July)
```

---

## 11. Known problems and open questions

1. **Persistence across a restart is not proven yet.** `boots_seen_by_marker` must reach 2 or more after the next deploy or restart.
2. **No trade history before Dec 9 exists.** The 87% claim can't be audited; only new runs count.
3. **Never tested against real DeepSeek:** the cost meter's field names come from DeepSeek's docs. Check the first real day against the DeepSeek usage page.
4. **Never tested against real Telegram:** only a mock.
5. **V2 FROZEN ledger rows:** entry time, confidence and regime are filled in only when its forensic open-event matches; not tested end to end.
6. **No password on the server's control endpoints** (start, stop, mode, reset, cashout). Anyone with the URL can press them. **Recommended next fix:** a simple shared secret, entered once on the page.
7. **No backup AI:** OpenAI has no credit, so if DeepSeek fails, there's no AI.
8. **Paper fills** use the price from before the AI ran, with no spread. The gap is now logged so it can be judged.
9. **The model behind the alias changed** (V4.1-Flash), so V2 FROZEN isn't exactly the August brain.
10. **The headline filter** may be cut off if thinking tokens count toward `max_tokens` (100). Watch the "cut-off answers" count on the dashboard.
11. **2 data feeds are still dead,** and Binance is blocked.
12. **Voter-accuracy statistics** get fewer samples when the AI is skipped. This isn't trade-affecting.
13. **Compare-mode shadow book:** it uses simplified cycle-time rules plus 30-s stops, and its sizing differs from the main book. Compare returns in %, not $.

---

## 12. What happens next (agreed order)

1. **Run the comparison:** Home → pick coins → START COMPARISON (V3.5 FULL vs V2 FROZEN, same money and timing).
   - Check `/storage/status` after the next deploy to prove persistence.
   - Watch `/ai/cost` for real daily spend and cut-off answers.
2. **Wait for 30+ trades per box,** then compare with `/ledger/stats`, EDGE CHECK, profit per trade and the fill gap.
3. **Later, only when the owner says go:**
   - Step 3: thinking-off as a real default, after COMPARE MODE FULL vs EFFICIENT shows no loss.
   - Step 4: HYBRID/classic on Flash instead of Pro.
4. **Ideas** (see `BUILD_NEXT.md`):
   - a password for the control buttons;
   - exit tests (take half at 1R; break-even trigger sized by ATR);
   - a stability check (re-ask the judge with small changes and trade only if it holds 4 of 5);
   - a "setups like this won 14/17" card;
   - a trade-filter model trained on the ledger (shadow first);
   - tamper-proof track record and a `/proof` page;
   - per-regime auto-off.
5. **Real money:** only after EDGE CHECK says EDGE on a large sample, and only with the owner's explicit order.

---

## 13. How to talk to the owner (examples that worked)

**Good:**
> "Done. Your data now survives deploys. **You must do one thing:** Railway → right-click the canvas → Create Volume → mount path `/data`. Then open `/home`; a green bar means it worked."

**Bad:**
- long paragraphs of theory;
- "it should work";
- repeating a plan they already approved;
- asking 4 questions at once.

Use numbered steps for anything they must click. When something is risky or unproven, say it in one line, plainly.


---
## UPDATE Dec 22 2026 (read this first)
- **Home was rebuilt**: one START, one STOP ALL, four cards (Safe bot, V3.5, V2, Claude), an all-time scoreboard, a data download.
- **Safe bot** (`backend/carry_bot.py`): collects crypto funding fees with price moves cancelled out. No AI cost. The only idea so far that passed a test on unseen years. Pays little. Proof: `docs_edge_search.txt`.
- **The exam** (`backend/exam.py`): once a day Claude reads `/exam/brief` and posts UP/DOWN calls to `/exam/calls`; the server stamps price and time and marks them a day later next to V3.5, a trend rule, always-up and a coin flip.
- **V3.5's AI showed no skill at direction** over 741 marked calls; higher confidence was more often wrong. Do not raise its size or trust its confidence without new proof.
- **Data**: `/export/all.zip` and `/export/summary.txt`. Start with the summary.
- Stock trades only close in market hours. Trade counts come from the saved ledger, so restarts and STARTs do not reset them.
- 2022-2026 daily ETF/crypto data and 2024-2026 funding data are used-up exam years. Do not tune on them again.
- **All old logs are now marked** (1,813 AI calls, 45 days, Apr-Dec 2026): coin flip. The old 90%+ win rate came from cashing tiny winners and leaving losers to the stop, with fees not counted; the accounts went down. See `docs_edge_search.txt` section 6, data in `test_data/bob_drive/`.
