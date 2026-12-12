# ULTRAMAX — Feature List (for video / presentation)

**One line:** ULTRAMAX is an AI trading desk that runs on its own. A team of AI "analysts" studies the market, argues with each other, and a "judge" makes the final call. It practices with fake money (paper trading) while it proves itself.

> Honest framing for the video: it is **paper trading only**. No real money is used. Win-rate targets (80–90%) are goals being tested, not proven results.

---

## 1. The AI trading desk (the "brain")
- **Quant analyst** – reads price math: trend, momentum, volatility, Monte Carlo simulations.
- **News analyst** – reads headlines, filters noise, scores sentiment and market mood.
- **ML model** – a trained machine-learning "witness" that adds a third opinion.
- **Judge with 3 framings** – the final decision is made three times: one arguing the bull case, one the bear case, one neutral. When all three agree, that is a rare, high-confidence signal.
- **Risk officer** – checks position size, daily loss, drawdown and stops before any trade.
- Every decision comes with a written reason: why it traded, what would change its mind.

## 2. What it trades
- Crypto and stocks, including BTC, SPY, NVDA and XOM (oil), all chosen by the user.
- Knows market hours, weekends and US holidays, so it does not waste AI calls when markets are closed.
- Uses live prices from several sources (OKX, Coinbase, Kraken and others), so it keeps working if one source goes down.

## 3. Three versions side by side
- **V3.5 (live brain)** – the newest version.
- **V2 FROZEN** – a locked, untouched copy of the older version that scored about 80%, kept as a fair benchmark.
- **BOT / HYBRID** – a cheap mode that uses the machine-learning model with little or no AI.
- **3-way comparison** – run them at the same time on the same market and see which one actually wins.

## 4. Choose how much AI to pay for
- **FULL** – the AI thinks as deeply as it can.
- **EFFICIENT** – thinking turned off and cheaper prompts, about 3 times cheaper.
- **OFF** – no AI requests leave the server at all.
- Switch live from the dashboard, with a **"FULL vs EFFICIENT twin test"** to prove cheaper does not mean worse.

## 5. Safety and money protection
- **Paper trading only**, with a fake account.
- **Stop-loss, take-profit, trailing stops, break-even lock** on every trade.
- **Daily loss circuit breaker** that halts the bot if it loses too much in a day.
- **STOP ALL BOTS** – one button stops every bot.
- **Daily AI spend cap** that counts every request from every box.
- **AI brake** – if DeepSeek says "no balance" or the key is bad, all AI requests stop automatically and a Telegram alert is sent.
- **Fee-aware exits** – trades are not closed for a "profit" that fees would turn into a loss.
- Server keys are protected: public endpoints can no longer burn the owner's AI credit.

## 6. Dashboards (clean white theme, mobile friendly)
- **Home** – three cards (V3.5, BOT/HYBRID, V2 FROZEN), start/stop buttons, win rate for the last 20 trades and all-time, AI cost today, storage status.
- **Bot pages** – open trades, closed trades, equity curve, per-agent cost, AI mode buttons.
- **Snapshots** – an automatic screenshot-style record of every box each hour.
- **Ghost Lab** – extra "ghost" paper books that test alternative rules for free, with no extra AI cost.

## 7. Memory and proof
- **Trade ledger** – every trade saved forever on a permanent disk, not lost on restart.
- **Forensic log** – the AI's full reasoning for each decision, kept for later review.
- **Daily backup** to Telegram.
- **Cost meter** – real dollars per day, per agent, per mode, read from DeepSeek's own usage numbers.
- **Replay proofs** – the cost savings were tested to confirm they do not change any trading decision.

## 8. Extras
- Telegram alerts for trades, stops and warnings.
- **Sentry** – a cheap always-on watcher that wakes the bot early when something big happens, with a strict limit on early wakes.
- Edge check and backtests that show whether a strategy beat luck.
- Runs on Railway with automatic deploys.

---

## Suggested video outline
1. **Hook:** "I built an AI trading desk that argues with itself before every trade."
2. **The team:** quant, news, ML, then the judge's bull / bear / neutral vote.
3. **Show the dashboard:** a live trade with its written reasoning.
4. **The test:** V2 FROZEN vs V3.5 vs EFFICIENT, side by side.
5. **The honest part:** paper money only, and the safety brakes (stop-all, spend cap, AI brake).
6. **Close:** the goal is a real, proven win rate before any real money, and nothing goes live until it earns it.

## Do not say in the video
- Do not promise returns or a win rate. Say "testing toward 80–90%".
- Do not show the server address or API keys on screen.
