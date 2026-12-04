# BUILD NEXT — "Proof-of-Edge" trader

The pitch: every trading bot claims 80%+, and nobody can verify it. ULTRAMAX
becomes the bot whose win rate is (a) raised by refusing low-odds trades and
(b) **cryptographically provable**, so no one has to take the number on trust.

## 1. Meta-labeler that learns from our own autopsies (raises win rate)
- V3 still picks the direction. A second model answers one question:
  "will THIS trade win?" It is trained on our forensic log, using every closed
  trade's features (judge votes, agreement, funding pctl, OI, L/S pctl, ADX,
  bb_width, volatility, hour, regime) with the outcome as the label.
- Labels come from a triple barrier: TP, SL or time-out, using the bot's real
  exits.
- Trade only when the calibrated P(win) clears the breakeven win rate from
  EDGE CHECK plus a margin. Fewer trades, a higher hit rate.
- Retrain nightly with purged walk-forward validation (no look-ahead).
- Evidence: crypto tests report +1 to +5 points of accuracy hourly/daily and
  more at high thresholds, but always with fewer trades. Expect gains in the
  80s only at low trade counts.

## 2. Calibrated abstention (the honest path to 80-90%)
- Calibrate the meta-labeler (isotonic) and track coverage vs hit rate live.
- Dashboard slider: "trade only top X% most-confident setups". It shows the
  live win rate, trade count and expectancy for each X.
- Conformal guarantees weaken when the regime shifts, so re-calibrate on a
  rolling window and watch drift.

## 3. Tamper-evident track record (the stand-out feature)
- Hash-chain every decision at decision time (commit before outcome):
  sha256(prev_hash + canonical JSON). Canonical JSON means sorted keys and
  fixed number formatting.
- Log every decision, including SKIPs, so cherry-picking is visible.
- Publish the chain head daily (OpenTimestamps / public gist). Add a
  `/verify` endpoint and page so anyone can recompute it.
- This proves integrity, not profit. EDGE CHECK supplies the profit side.

## 4. Regime gate
- Classify the regime (trend / chop / high-vol) from ADX, bb_width and
  realized vol. Track the win rate per regime from the log, and auto-disable
  trading in regimes whose expectancy CI is below 0.

## Build order (each is small, testable, paper-only)
1. Hash-chained forensic log + `/verify` endpoint.
2. Dataset builder from forensic JSONL, then a meta-labeler (sklearn GBM +
   isotonic) with a walk-forward report.
3. Meta gate in the V3 loop (shadow mode first: log what it WOULD skip).
4. Coverage-vs-winrate panel + per-regime stats on the dashboard.
5. Flip the meta gate live only once shadow results show a higher win rate
   AND expectancy that stays positive.

## Sources
- https://dev.to/nydartrading/meta-labeling-filtering-bad-trades-before-they-happen-2jbn
- https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/
- https://ar5iv.labs.arxiv.org/html/2110.14914 (trading via selective classification)
- https://arxiv.org/pdf/2607.24875 (FinAbstain: calibrated selective financial forecasting)
- https://dev.to/ezath/how-we-made-our-trading-signal-track-record-tamper-evident-with-a-sha-256-hash-chain-1f00
- https://github.com/BausBank/vtr-core (commit-before-outcome, anchored journal)
