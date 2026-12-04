# ULTRAMAX — MASTER PLAN TO REAL MONEY
**Written 2026-12-04, after a 4-month gap. Based on measurement, not opinion.**

---

## 0. READ THIS FIRST — the one-paragraph version

In 3 months of building, this system was never once measured. There was no
backtester. `walkforward.py` looks like one but isn't: it replays trades the bot
already made, needs 30+ already-rated live trades to say anything at all, trains
nothing, and charges no fees. So the only evidence ULTRAMAX has ever produced
about itself is a handful of live paper runs — and published research shows a
handful of runs cannot distinguish skill from random seed noise in systems like
this. Meanwhile 5 of its ~17 data feeds had been silently dead for months, and
its confidence number was mathematically incapable of exceeding ~65%, which
disabled the two features built on top of it. All three are now fixed
and, for the first time, the mechanical core has been measured over 2 years of
real history on 5 assets, after costs.

**The headline result: the bot's own fallback trading rule — what it trades
every single time the judge abstains — loses money on all 5 assets, by 16 to 51
percentage points versus simply holding. Its hit rate on BTC is 24.5% across
1,722 trades. Nothing in the tested set clears the statistical bar on any
asset.** Buy-and-hold is the best or tied-best strategy on 4 of 5.

That is the reason not to fund this account this week. It is also the most
useful thing this project has learned in 3 months, and it took 10 minutes once
the scoreboard existed.

---

## 1. WHERE WE ACTUALLY STAND

### 1.1 What was broken (found and fixed today)

**(a) Five data feeds were permanently dead — for months.**
Every crypto microstructure feed was hardwired to Binance. Binance returns
`HTTP 451 Service unavailable from a restricted location` from this host and
from Railway's. Verified today against both `api.binance.com` and
`fapi.binance.com`.

The failure was silent by construction: each module caught the error and
returned `{'available': False}`, which is indistinguishable from "the market is
quiet right now." Dead the whole time:

| feed | what it was supposed to give |
|---|---|
| `orderbook.py` | bid/ask imbalance, liquidity walls |
| `funding_oi.py` | funding rate, open interest, long/short positioning |
| `liquidations.py` | liquidation cascades |
| `order_flow.py` | depth + taker aggression (CVD) |
| `tick_engine.py` | live tick CVD (Binance websocket — never connected once) |

`order_flow` was the worst: it reported `available: True` while **both** of its
sub-analyses were `available: False`. The dashboard showed order flow working
while it carried zero information.

Fixed via a new `backend/exchange_feed.py` — one adapter over OKX (primary),
Coinbase and Kraken, with per-venue health tracking and failover. Verified live
today: OKX serves candles, order books, funding, open interest, trades, taker
volume, long/short ratio and liquidations. (Bybit is also blocked here — 403
CloudFront.) Every response now carries `source`; every failure carries
`reason`. A dead integration can never again look like a quiet market.

Feed audit: **was 11 live / 6 broken → now 15 live / 2 dead.** The two
remaining need accumulated DB history and an Etherscan API key respectively.

**(b) Two calibration bugs found while wiring that up.**

1. *Absolute thresholds don't transfer between venues.* The Binance-tuned rule
   `crowded_long = ratio > 2.5` fires on **79% of all hours** when fed OKX's
   long/short statistic (measured over 720 hourly points: min 1.51, median 2.86,
   max 4.29). A signal that is on 79% of the time is not a signal. Crowding and
   funding extremeness are now percentile-of-own-trailing-window — scale-free,
   and a better measure regardless of venue.
2. *A percent-vs-fraction unit mismatch.* `fetch_onchain` stores funding as a
   **percent** (`rate × 100`), but the FUNDING RATE EXTREME gate compared it
   against `0.0008` — the **fraction** form of 0.08%. So it fired whenever
   funding exceeded 0.0008 *percent*, i.e. on essentially every crypto BUY,
   since perp funding is normally slightly positive. A standing −8 confidence
   penalty on crypto longs. (This one only bit V2, which makes it mildly funny:
   the "simple" version that kept winning was being handicapped the whole time.)

Also: `fetch_onchain` called `.json()` without checking `status_code`, so a 451
error body parsed fine and funding silently became `0.0` — a geo-block
rendering as "funding is exactly neutral."

Also: the data-layer `asyncio.gather` had no `return_exceptions`, so one raising
feed killed the entire prediction for that asset. Now contained per-feed.

**(c) The ~65% confidence ceiling was real, and it was two stacked bugs.**

*Layer 1 — the judge ensemble averaged confidence across its three adversarial
framings*, which destroys the only thing adversarial framing exists to measure:

```
unanimous   BUY 72 / BUY  70 / BUY 68  -> avg 70
total split BUY 92 / SELL 40 / BUY 78  -> avg 70
```

Identical number, opposite meaning. A weak-but-unanimous read (55/52/54 → 54)
scored *below* a total disagreement. The number every downstream rule gates on
was uncorrelated with whether the machine agreed with itself.

*Layer 2 — the final blend averaged the judge's confidence against the ML score,
cluster win-rate and Bayesian confidence at 50/25/15/10.* That is a category
error. ML score and cluster win-rate are **directional probabilities**: 52 means
"52% chance up," i.e. almost no information. Averaging a near-50 probability
into a conviction estimate can only drag it toward 50. Measured with realistic
voter values:

```
judge  60%  -> final 56%
judge  80%  -> final 66%
judge 100%  -> final 76%   <- unreachable hard ceiling
```

That is exactly the "capping out at 65%" symptom. And it silently disabled both
features tuned to a 60 threshold: the Force-Trade **conviction gate** and the
**thesis-flip exit**. Turning Force Trade OFF would have blocked nearly every
trade for reasons that had nothing to do with conviction — which is probably
why that experiment never looked sensible.

Both fixed. The judge now uses a **signed mean** (agreeing framings add, opposing
framings subtract), and the numeric voters act as **evidence adjustments**
(±15 max) rather than being averaged in. A voter sitting at exactly 50 now
contributes exactly nothing, which is correct. Unanimous 80% now yields 80%
instead of 65%.

> **Tuning warning:** `CONVICTION_FLOOR = 60` now means something very different.
> A 2-of-3 split lands near 40%. With Force Trade OFF, only near-unanimous calls
> will trade. That's arguably the intent — but the threshold must be set by the
> backtest, not guessed.

### 1.2 What the research says about the whole approach

This is the uncomfortable part, and it should change the plan.

A look-ahead-free benchmark of LLM trading agents (arXiv [2611.19530], 91 runs,
six models, three market regimes) found:

- **No significant alpha in any run.** Largest |t| across all runs was 1.79.
  Median **78%** of returns was explained by plain market and style exposure.
- Agents scored a percentile rank of **54** against random same-sector stocks
  on the same day — 50 means no skill.
- **A simple trend-following rule beat every LLM agent tested**: +19.0% in 2026
  vs +12.1% for SPY, while no model averaged above +8.1%.
- **The news didn't help.** "The agents bought the stocks with the most positive
  news, yet in ablations they earned as much without their headlines." News
  score correlated **0.004** with next-5-day excess return. Removing headlines
  changed returns by −0.3 points (CI −3.4 to +2.7).
- **Seed noise swamps model differences.** Two runs of the same model differing
  *only* in random seed finished **5.2 percentage points apart** on average —
  more than half the 8.7-point gap between best and worst model.
- Where LLMs *did* measurably help: **following explicit risk rules.** A "30%
  cash in risk-off" instruction cut max drawdown by **9.4 points in all six**
  tested pairs. The paper's conclusion: *"The agents are still useful, but as
  executors of a builder's rules rather than as a source of edge."*

**What this means for us, concretely:**

1. **The V2-vs-V3 conclusion from this summer was not supported.** Across a
   handful of runs, a 5.2-point seed spread is larger than almost any real
   difference. "Simple is beating sophisticated" may have been true, false, or
   noise — the sample couldn't tell us, and I should have said so at the time
   rather than theorizing about why V2 won.
2. **The 3-agent LLM pipeline is the least likely part of this system to
   produce alpha** — and it is the most expensive part (~10¢/cycle vs $0).
3. **The LLM's defensible job is risk and execution discipline**, not direction.
   That is a redesign, not a tuning pass.

### 1.3 How ULTRAMAX compares to the field

| project | stars | what it's genuinely good at | what we can steal |
|---|---|---|---|
| **Freqtrade** | ~56k | Most complete crypto bot: strategy API, backtest, hyperopt, dry-run, web UI, FreqAI | Dry-run→live discipline; hyperopt with walk-forward; backtest-first culture |
| **NautilusTrader** | ~31k | Rust core, event-driven, same code path backtest↔live | Event-driven architecture; identical backtest/live code path |
| **QuantConnect LEAN** | most-starred engine | Institutional-grade engine, multi-asset | Separation of engine from strategy |
| **Jesse** | ~9k | Research-first, clean strategy API, strong backtester | Backtest ergonomics |
| **Microsoft Qlib** | — | ML pipeline for quant: Alpha158 features, walk-forward, model zoo | Proper ML pipeline + purged validation |
| **FinRL** | — | RL for trading; explicit train/validate/test with rolling windows | Rolling-window retraining discipline |
| **Hummingbot** | — | Market making / liquidity provision | A different, genuinely edge-bearing niche |

**The structural lesson, and it stings:** every serious framework ships a
backtester *first* and treats the strategy as the user's problem. ULTRAMAX built
the trading loop, 3 LLM agents, 40 features, a sentry, meta-labeling, a forensic
logger and three dashboards — and never built the backtester. That inversion is
the root cause of everything above: without measurement, a dead feed, a capped
confidence scale and a losing core rule can all persist indefinitely because
nothing contradicts them.

**What ULTRAMAX genuinely has that they don't:** real multi-agent LLM reasoning
with adversarial framings, news/catalyst integration, per-trade forensic autopsy
logging, meta-labeling, and a dual-pipeline A/B harness. Those are real
engineering. The problem is that the evidence says the first two are the parts
least likely to pay, and the autopsy logging — genuinely excellent — has been
documenting the behavior of a core that was never validated.

---

## 2. THE FIRST REAL MEASUREMENT

New file: `backend/backtest.py`. Walk-forward over 2 years of real hourly
history, with three rules that separate a real backtest from a flattering one:

1. Indicators at decision bar *i* use `candles[..i]` inclusive and nothing later.
2. Orders fill at bar **i+1's open**, never bar i's close.
3. Real costs on every change in position (12bps round trip crypto, 5bps stocks
   — the same `ROUND_TRIP_COST_BPS` the live engine charges).

It also derives the annualization factor from the **actual timestamps** rather
than the interval label. (My first version assumed 24/7 bars and reported SPY at
a 135% CAGR on a 36% two-year return, inflating its Sharpe by 2.3×. Fixed —
noting it here because that is precisely the class of flattering-metric bug this
whole document is about.)

And it reports a **selection-bias bar**: testing N strategies on one history
inflates the best observed Sharpe, so the winner must clear roughly
`sqrt(2·ln N)` before it means anything.

### 2.1 Why the ML ensemble is deliberately NOT in the backtest

The per-asset models in `data/ml_*.pkl.gz` were trained by `ml_trainer` on
~2 years of Yahoo hourly history — **the same period the backtest covers.**
Scoring them here would be pure in-sample leakage and would produce a
flattering, meaningless number. Validating the ML layer requires retraining
inside each walk-forward fold on that fold's past only. That is real work, it is
in the plan below, and it must not be faked by reusing the existing artifacts.

This is worth saying plainly: **every accuracy figure the ML layer has ever
reported about itself is contaminated**, because the model was fit on the window
it was scored on.

### 2.2 Results — 5 assets, ~2 years hourly, after costs

**SPY** (1.82y, 5bps)
```
STRATEGY                        RET%   CAGR%  SHARPE  MAXDD%  TRADES   HIT%   EXP%
supertrend_adx                  36.5    18.7    1.15    16.5      54   55.6   92.2
buy_hold                        22.5    11.8    0.74    20.2       1  100.0  100.0
trend_long_only                 -2.1    -1.2   -0.08    10.9     149   32.2   52.8
rsi_meanrev                     -5.0    -2.8   -0.53    12.7     105   48.6   12.8
trend_ma                       -21.8   -12.6   -0.79    27.1     282   30.5   84.9
bot_consensus                  -28.6   -16.9   -1.01    32.1     285   26.7  100.0
bot_consensus_chopfilter       -31.8   -19.0   -1.36    34.7     291   37.5   61.5
```

**BTC** (1.96y, 12bps)
```
buy_hold                       -51.0   -30.4   -0.58    59.3       1    0.0  100.0
supertrend_adx                 -70.9   -46.7   -1.24    73.9     379   43.8   87.3
bot_consensus_chopfilter       -80.0   -56.0   -1.85    84.3    1536   28.9   66.4
bot_consensus                  -88.3   -66.5   -2.20    90.4    1722   24.5  100.0
trend_long_only                -70.8   -46.5   -2.22    72.5     851   20.7   41.6
rsi_meanrev                    -46.0   -26.9   -2.64    47.5     462   45.0    6.2
trend_ma                       -92.0   -72.3   -2.87    93.7    1775   20.4   84.5
```

**ETH** (1.96y, 12bps)
```
buy_hold                       -59.5   -36.8   -0.37    69.5       1    0.0  100.0
supertrend_adx                 -74.2   -49.8   -0.78    80.1     350   43.7   88.1
bot_consensus                  -92.2   -72.6   -1.63    92.6    1734   26.9  100.0
trend_ma                       -95.6   -79.5   -2.30    96.2    1853   20.1   84.1
```

**SOL** (1.96y, 12bps)
```
buy_hold                       -68.5   -44.4   -0.39    78.8       1    0.0  100.0
supertrend_adx                 -69.5   -45.4   -0.46    77.2     355   45.9   89.2
bot_consensus                  -84.3   -61.0   -0.86    90.6    1640   29.0  100.0
trend_ma                       -93.5   -75.2   -1.64    96.2    1759   23.1   85.3
```

**NVDA** (1.82y, 5bps)
```
buy_hold                        16.5     8.7    0.41    47.0       1  100.0  100.0
supertrend_adx                  13.2     7.0    0.38    46.3      51   54.9   93.3
bot_consensus                  -30.9   -18.4   -0.13    49.2     294   31.6  100.0
trend_ma                       -19.4   -11.2    0.00    44.1     279   27.6   85.0
```

### 2.3 What these numbers actually say

**(1) `bot_consensus` loses badly on all 5 assets. This is not noise.**

| asset | bot_consensus | buy & hold | gap |
|---|---|---|---|
| SPY | −28.6% | +22.5% | −51 pts |
| NVDA | −30.9% | +16.5% | −47 pts |
| BTC | −88.3% | −51.0% | −37 pts |
| ETH | −92.2% | −59.5% | −33 pts |
| SOL | −84.3% | −68.5% | −16 pts |

5 for 5, across equities and crypto, with Sharpe from −0.13 to −2.20. **This is
the rule the bot falls back on every time the judge abstains.** Its hit rate on
BTC is **24.5%** over 1,722 trades — that is not a coin flip, it is
systematically wrong, and at 1,722 trades the costs alone compound the damage.
The mechanism is obvious in hindsight: a 5-signal trend vote at 100% exposure in
a choppy market buys every bounce and sells every dip, paying 12bps each time.

**(2) The chop filter does not rescue it.** −80.0% vs −88.3% on BTC, and *worse*
on SPY (−31.8% vs −28.6%). It cuts exposure but not the losing behaviour.

**(3) I was wrong about `supertrend_adx` an hour ago, and the harness caught it.**
On SPY alone it looked like a genuine edge: +36.5% vs +22.5%, better Sharpe,
smaller drawdown. It **failed to replicate on every other asset** — it loses to
buy-and-hold on BTC (−70.9% vs −51.0%), ETH (−74.2% vs −59.5%), NVDA (+13.2% vs
+16.5%) and ties on SOL. That one SPY win was almost certainly the luckiest of 7
strategies on one history — exactly what the selection-bias bar predicted when
it flagged 1.15 as *below* the ~1.97 threshold. **This is the single best
argument for why the gates in §4 exist:** without multi-asset replication I
would have written "trend following is our edge" into this plan, and it isn't.

**(4) Trend-following did NOT transfer here.** The published benchmark found a
simple trend rule beat every LLM agent, and that remains true of *this* system
too — but in absolute terms `trend_ma` is the **worst** strategy tested on
crypto (−92% BTC, −95.6% ETH). Trend following needs sustained directional moves;
2025-26 crypto delivered a grinding, whipsawing bear market. Hourly trend
following in that regime is a cost-generating machine.

**(5) Buy-and-hold is the best or statistically-tied-best strategy on 4 of 5
assets.** Nothing in the tested set clears the selection-bias bar on any asset.

**The honest bottom line: there is currently no validated edge anywhere in the
mechanical core.** Not in the bot's consensus rule, not in trend, not in mean
reversion. The core is not a slightly-underperforming edge that needs tuning —
it is negative, consistently, across asset classes.

That is a hard thing to read after 3 months. But it is *exactly* the information
needed, it took 10 minutes to produce once the harness existed, and it is far
cheaper to learn now than after funding the account.

**One important caveat in the other direction:** 2025-26 crypto was a severe bear
market (BTC −51%, ETH −60%, SOL −69% just holding). A long-biased system cannot
look good here, and these results say nothing about whether these rules work in a
bull regime. That is *why* Gate 1 requires two independent periods: to separate
"this rule is broken" from "this rule needs a regime it didn't get."

---

## 3. KEEP / KILL / BUILD

Decided by what the evidence supports, not by what was expensive to build.
Sunk cost is not a reason to keep a feature that cannot be shown to pay.

### 3.1 KILL (or demote to display-only)

| thing | why |
|---|---|
| **`bot_consensus` as a trading rule** | Measured −28.6% / Sharpe −1.01 on SPY. It is the fallback the bot actually trades. It must stop placing trades. When the judge abstains, the correct action is **flat**, not a coin-flip dressed as a consensus. |
| **The chop filter as a sizing input** | Measured worse than no filter. Keep computing it for the log; stop letting it gate trades until a backtest says otherwise. |
| **Force Trade = ON as a default** | "Trade every interval no matter what" has no defensible basis. Trading on no edge pays costs to acquire random exposure. |
| **The news agent as a direction source** | Published ablations: agents earned the same *without* headlines; news score correlated 0.004 with forward excess return. Keep news for **risk** (tighten stops / stand down on genuine shocks), not for picking direction. |
| **3× judge ensemble at 3 LLM calls/cycle for direction** | Most expensive component, least evidence of alpha. See 3.3 for its replacement role. |
| **`walkforward.py`** | Misleading name, trains nothing, no costs. Superseded by `backtest.py`. Delete or rename to `live_accuracy_report.py` so nobody mistakes it for validation again. |

### 3.2 KEEP — these are genuinely good and should be the foundation

- **The forensic autopsy log.** Best-engineered part of the system. It is how
  every bug in this document got found. Keep expanding it.
- **`exchange_feed.py`** (new). Venue abstraction with failover and honest
  `source`/`reason` on every response. This is the CCXT-style layer the serious
  frameworks all have.
- **The revived microstructure feeds.** Funding, OI, liquidations, order-book
  imbalance, taker flow, percentile-based crowding. These are *real* data with a
  plausible edge mechanism, and the bot has never once traded with them working.
  Right now, live: BTC long/short at the **98th percentile** (crowded long) into
  a **$34.4M long-liquidation cascade** with Fear & Greed at **6**. Whether
  that is tradeable is exactly what the backtest must now answer.
- **Round-trip cost accounting.** Already correct. Most retail bots lie to
  themselves here.
- **Meta-labeling (`meta_model.py`).** The right idea (size by P(the system is
  right), not by the system's own confidence). It just needs honest,
  non-contaminated inputs to train on.
- **The dual-pipeline A/B harness.** Good infrastructure — it just needs enough
  runs to beat seed noise before its verdicts mean anything.

### 3.3 BUILD — in this order

**B1. Finish the measurement layer (days, not weeks).**
- Run `backtest.py` across all 18 assets × multiple periods.
- Add the microstructure strategies: funding-percentile mean reversion,
  liquidation-cascade reversal, OI-divergence, crowding fade. These are the
  signals we just un-broke and the ones with a real mechanism behind them.
- Add **purged K-fold with embargo** for any ML validation (prevents the
  label-overlap leakage that `TimeSeriesSplit` still permits).
- Retrain ML **inside each fold** on that fold's past only. Report the honest
  number, and expect it to be far below whatever the current artifacts claim.

**B2. Rebuild the LLM's role: from oracle to risk officer.**
This is the single highest-leverage change, and it is what the evidence
actually supports. The published result worth copying: a "30% cash in risk-off"
rule cut max drawdown by 9.4 points in *all six* tested pairs, while no prompt
variant measurably changed returns. LLMs reliably **follow rules**; they do not
reliably **find edge**.

New division of labour:
- **Direction and sizing:** mechanical, backtested signals only. No LLM.
- **LLM job 1 — veto/de-risk:** read genuine breaking news and SEC filings and
  answer one narrow question: *is there a specific event that makes the
  mechanical signal unsafe right now?* It can reduce size or force flat. It
  cannot create or flip a position.
- **LLM job 2 — explain:** write the autopsy for every trade. Already works.
- Cost drops from ~10¢/cycle to ~1¢ (the HYBRID mode already built is close to
  the right shape — it just has the LLM in the wrong seat).

**B3. Make the conviction scale mean something.**
With the ceiling gone, re-derive every threshold (`CONVICTION_FLOOR`,
thesis-flip, meta-label buckets) from the backtest's **calibration curve** —
bucket predictions by stated confidence, compare to realised hit rate. If 70%
confidence doesn't win ~70% of the time, the number is decoration and must not
gate money.

**B4. Execution realism before any real capital.**
- Replace mid-price fills with a spread + slippage model from real order-book
  depth (we now have live L2 — use it).
- Model partial fills for sizes that walk the book.
- Reconcile every paper fill against what the live venue would have given.

**B5. Find one real edge — and accept that we do not have one yet.**

§2.3 is unambiguous: none of the 7 tested rules clears the bar on any asset.
So B5 is genuinely research, and it should be framed that way rather than as
"tune the existing thing." Candidates, re-ranked by what the measurement
actually supports:

1. **Crypto perp positioning extremes — now the strongest candidate.** Funding
   percentile + crowding percentile + liquidation cascades + OI divergence.
   Untested, because these feeds were dead until today. It has the best prior
   of anything left: a real mechanism (forced liquidation flows are not
   opinions), low turnover by nature (extremes are rare, so costs stay small —
   and costs are what killed every high-turnover rule above), and it is the one
   place we have a genuine data advantage now. Live right now as a worked
   example: BTC long/short at the **98th percentile** into a **$34.4M
   long-liquidation cascade** with Fear & Greed at **6**. Backtest this first.
2. **Lower-frequency trend (daily, not hourly).** Hourly trend-following died
   of turnover: 1,775 trades at 12bps. The same idea on daily bars with ~50
   trades/yr is a different strategy with a different cost profile. Cheap to
   test — change one argument.
3. **Regime-conditional selection.** Buy-and-hold won in a bear market because
   it did nothing 100% of the time. A rule that simply stands flat in
   high-entropy/low-ADX regimes and holds in clean trends may beat both. The
   chop detector failed as a *sizing* input; it has not been tested as a
   *regime gate* on a strategy that is otherwise flat.
4. **Cross-sectional momentum across the 18-asset universe.** Evidence is
   mixed and regime-dependent: academic work reports Sharpe ~0.5–2 for crypto
   trend factors, but recent out-of-sample checks find cross-sectional momentum
   degraded sharply post-2023 as dispersion collapsed, and time-series momentum
   beat cross-sectional. Treat as a longer research project.

**If none of these clears Gate 1, the correct answer is that this system does
not get real money, and that is a legitimate outcome of doing the work.**

---

## 4. THE GATES TO REAL MONEY

Hard, pre-committed, falsifiable. Written down *before* the results, so they
can't be quietly relaxed later to let a favourite strategy through. If a gate
fails, the answer is "not yet" — not "let's lower the gate."

### GATE 1 — a measured edge exists
- [ ] One strategy beats **buy-and-hold** on Sharpe **and** max drawdown,
      after costs, on ≥ 10 of the 18 assets.
- [ ] It holds across **two independent periods** (e.g. 2024-25 and 2025-26),
      not just the full window.
- [ ] Its Sharpe clears the **selection-bias bar** for the number of strategies
      tested (`sqrt(2·ln N)`), not just 0.
- [ ] Walk-forward, out-of-sample. No parameter chosen by looking at the test
      period.

### GATE 2 — the edge survives realism
- [ ] Spread + slippage from real L2 depth, not mid-price fills.
- [ ] Still profitable at **2× the modelled cost** (if a 2× cost assumption
      kills it, it was a cost-model artefact, not an edge).
- [ ] Max drawdown within a pre-stated tolerance you'd actually sit through.
      Write the number down now, in dollars, before you see the equity curve.

### GATE 3 — confidence is calibrated
- [ ] Calibration curve built from ≥ 200 rated predictions.
- [ ] Stated confidence tracks realised hit rate within ±10 points per decile.
- [ ] If not: confidence is display-only and must not size positions.

### GATE 4 — paper trading matches the backtest
- [ ] ≥ **50 logged paper trades** (not 5 runs — 50 trades), timestamps and
      fill prices recorded.
- [ ] Paper Sharpe/hit-rate/drawdown within a stated tolerance of backtest.
      **A divergence here means the backtest is wrong** — fix the backtest, do
      not shrug and proceed.
- [ ] Reconcile paper fills against real venue prices at those timestamps.

### GATE 5 — the machine is operationally safe
- [ ] Kill switch **tested**, not assumed. Trigger it on purpose and confirm
      every position closes and the loop stops.
- [ ] Daily loss limit tested by simulation (the daily-P&L reset bug from the
      August audit is exactly why this must be *tested*, not trusted).
- [ ] Survives a Railway restart mid-position without losing or duplicating state.
- [ ] Every data feed reports `source`; a dead feed is loud, never silent.
- [ ] API keys scoped **trade-only, withdrawals disabled, IP-whitelisted**.

### GATE 6 — staged capital, with a stop
- [ ] Start at the venue's **minimum order size**. Not 1% of capital — the
      minimum. The goal is fill-reconciliation, not profit.
- [ ] ≥ 20 clean live trades at minimum size, reconciled against paper.
- [ ] Then 10% → 25% → 50% → 100% of target, each stage gated on the previous
      stage matching expectations.
- [ ] Risk ≤ **1% of capital per trade**; keep risk-of-ruin < 1%.
- [ ] A pre-committed **shutdown threshold**: if live drawdown exceeds X%, stop,
      go back to paper, no renegotiation. Write X down now.

**Honest estimate: Gates 1–3 are weeks of work, not months — the hard part
(the harness) now exists. Gates 4–6 are calendar time that cannot be
compressed, because 50 trades take as long as they take.**

---

## 5. STRAIGHT ANSWER ON THE REAL-MONEY QUESTION

You said people build a bot in a week and fund it. True. **Most of them lose
the money**, and the ones who don't usually can't tell you why they won, which
means they can't tell when it stops working. That is not a model to copy.

But the frustration is legitimate and the diagnosis is not "you were too
careful." It's the opposite: **three months of building without a single
measurement is not caution, it's flying blind.** A careful version of this
project would have written `backtest.py` in week one and known within days that
`bot_consensus` loses 28% — before 40 features were layered on top of it.

So: the delay wasn't the paper trading. The delay was building features instead
of building the scoreboard.

**What I will not do:** flip this to live trading. Not because of a policy —
because the measured core currently loses money, 5 feeds were dead until today,
and the confidence number that gates every decision was broken until today.
Funding that this week would be the expensive version of the same mistake.

**What changed today that makes real money actually reachable:** you now have a
scoreboard. You can get a yes/no on any strategy in minutes instead of guessing
across noisy live runs. That is the thing that was missing, and it was missing
for three months.

---

## 6. THE PLAN, SEQUENCED

**Week 1 — measure everything (mostly automated now)**
1. `backtest.py` across all 18 assets, 2 periods, all strategies.
2. Add the 4 microstructure strategies (funding/crowding/liquidation/OI).
3. Purged K-fold + in-fold ML retraining. Get the honest ML number.
4. Produce the calibration curve from existing rated predictions.
5. **Deliverable: a one-page table — every strategy × every asset × Sharpe,
   drawdown, after costs.** Decide what survives.

**Week 2 — cut and rebuild around what survived**
6. Disable `bot_consensus` as a trading rule; abstain → flat.
7. Demote the LLM to risk-officer/veto (B2). Mechanical direction only.
8. Re-derive every threshold from the calibration curve (B3).
9. Spread/slippage model from live L2 depth (B4).

**Week 3-4 — harden and paper properly**
10. Test the kill switch, the loss limit, restart-mid-position.
11. Start the 50-trade paper run on the surviving strategy only.
12. Reconcile fills continuously; any divergence fixes the backtest.

**Week 5+ — staged live, if and only if gates 1-5 passed**
13. Minimum order size, 20 reconciled trades.
14. Scale 10% → 25% → 50% → 100% on evidence.

**Broker note:** the engine already has an Alpaca path (`_alpaca_order`) for
stocks; the Binance path is a stub *and* Binance is geo-blocked here, so for
crypto the live venue should be **OKX or Coinbase** — the same venues now
serving our data, which also makes fill reconciliation honest. That integration
does not exist yet and is a Gate-6 prerequisite.

---

## 7. THE FOUR THINGS THAT MATTER MOST

1. **`bot_consensus` must stop trading — today.** It is live right now, it runs
   whenever the judge abstains, and it loses on 5/5 assets (−88% BTC, −92% ETH,
   −84% SOL, −31% NVDA, −29% SPY), hit rate 24.5% over 1,722 BTC trades.
   Highest-value single change in this document. When the judge abstains the
   correct action is **flat**, not a coin-flip dressed as a consensus.
2. **Accept that no validated edge exists yet, then go find one.** The core is
   not a near-miss needing tuning; it is negative across asset classes. Best
   remaining candidate: crypto perp positioning extremes — untested until today
   because those feeds were dead, with a real mechanism (forced liquidation
   flows) and naturally low turnover. Turnover is what killed everything else.
3. **The LLM goes in the risk seat, not the driver's seat.** Most expensive
   component, no evidence of alpha, but genuinely reliable at *following* risk
   rules — which cut max drawdown 9.4 points in all six tested pairs in the
   published benchmark.
4. **Nothing gets funded until it clears a written gate.** The §4 gates were
   written before the results so they cannot be negotiated down later. The
   `supertrend_adx` story proves they work: it looked like a real edge on SPY
   (+36.5% vs +22.5%, better Sharpe, smaller drawdown) and evaporated on every
   other asset. Without multi-asset replication I would have written it into
   this plan as our edge — and been wrong.

---

## 8. FILES CHANGED / ADDED TODAY

| file | what |
|---|---|
| `backend/exchange_feed.py` | **NEW.** Multi-venue adapter (OKX/Coinbase/Kraken) with health tracking, failover, percentile helpers. Replaces dead Binance. |
| `backend/backtest.py` | **NEW.** The real walk-forward backtester. `python backtest.py BTC,ETH,SOL 1h 2y` |
| `backend/orderbook.py` | Rewired to exchange_feed. Was dead. |
| `backend/funding_oi.py` | Rewired + percentile-based crowding/extremeness. Was dead. |
| `backend/liquidations.py` | Rewired to exchange_feed. Was dead. |
| `backend/order_flow.py` | Rewired; now reports available=False when both halves are dead instead of claiming success. |
| `backend/tick_engine.py` | Added `get_micro_structure_async` with honest REST fallback (labelled degraded, 24h window). |
| `backend/data_fetcher.py` | `fetch_onchain` rewired; no longer renders a geo-block as "funding is 0.0". |
| `backend/main.py` | Fixed the confidence ceiling (both layers), the funding-gate unit bug, and made the data gather non-fatal per feed. |

Commits: `025fd95` (data feeds), `c5f14c3` (confidence ceiling), `f648700`
(backtest harness).

**To reproduce the headline result yourself:**
```bash
cd backend && python backtest.py BTC,ETH,SOL,SPY,NVDA 1h 2y
```
