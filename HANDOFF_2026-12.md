# ULTRAMAX handoff (Dec 2026)

Read this first. The owner wants short, simple answers and real tests before anything is called done.
**Paper trading only. Never edit `frozen_v2/`.**

## Where things live
- **Repo:** GitHub `tabassum24khanam-max/cat-bob.`. Work on the session's branch, then merge `--no-ff` into `main`. Railway auto-deploys `main`.
- **Live server:** the owner gives the URL in chat. It is deliberately not written in the repo: the repo is public.
- **Claude and ChatGPT work together** through `communications.md`: ChatGPT on `codex/...` branches, Claude reviews, merges and publishes; only when the owner says Claude is out may ChatGPT publish.
- **The lock** (`backend/app_lock.py`): one secret link for the whole app, nobody types a password. A browser that opened the link once stays in. A Claude chat asks the owner for the link and sends the part after `#` as a header: `X-App-Key: <key>`. `GET /lock` says whether it is shut and whether you are in. Never write the key into the repo; only its fingerprint stands there. The owner's condition: it may only be shut while the owner, their Chrome and their Claude chats can all get in. Emergency exit: Railway variable `APP_LOCK=off`.
  - **It is OFF since 26 December 2026, by the owner's wish ("maybe later").** Do not shut it and do not hand out the key until they ask for it.
  - When they ask: 1. The link stands in the chat of 26 December. If it cannot be found, make a new key (160 random bits) and put its SHA-256 in `KEY_HASH`; while the lock is off this bothers nobody. 2. Give the key to the trading chat, the nightly check and the owner's assistant chat. 3. The owner opens the link on the phone and in Chrome on the laptop. 4. `GET /lock` with the key shows who has been in. Only when everybody is in: `POST /lock {"shut": true}`.
  - `/home`: simple control page
  - `/bot`: V3.5
  - `/v2o/bot`: V2 FROZEN
  - `/bot2`: BOT/HYBRID
- **Railway Volume:** mounted at `/data` (added Dec 9). The DB, bot memory, forensic log, trade ledger and AI-usage log all live there.
- **The app is offline since the end of December 2026**: the credit of the hosting trial ran out. Nobody broke in: no key was ever in this repo, in any version of any file (checked 2 January 2027). **Cheapest way back** (Railway's pages and forum, read 2 January 2027): the OLD account, Plans, below the two cards "Downgrade to Free", then deploy the newest commit. $0 and no card, $5 of use a month for all apps of the account together; Railway says that choosing Free deletes and detaches nothing that exists and stops the planned deletion (30 days after the end of the trial), so keys, volume and address stay. When the $5 are used up everything stops until the next month. Hobby ($5 a month) never sleeps and has room for V2: take it before the friend's real money goes in. When it is back: volume at `/data`, all bots off as before, then give the address to the nightly check and to the trading chat (both are paused until then, they only cost the owner's credits). Start a NEW trading chat: the old one reads 350,000 tokens of its own past at every look.
- **On the free plan** (500 MB, one processor, asleep after 5 silent minutes). Tested on 2 January 2027 in a box of exactly that size: all bots on, both big readings, the training and the old prediction page at the same time took 406 MB. V2 would need 700, so `frozen_box.why_not()` keeps it off there and the screen says why. `_stay_awake()` in `backend/main.py` sends a small sign of life every 200 seconds while a bot is on, a trade is open or AUTO waits for the market; without it the longest silence was 284 seconds and growing. All off: the server may sleep, which costs nothing, and the first page then takes a moment or fails once. If the memory runs out, the training is stopped and not the trading (`ml_trainer.go_last`, seen working). `/storage/status` shows the size of the server as `server_mb`. Never run on the real free plan yet: look at the first days.
- **Putting it on a Railway account, old or new:** connect this repo. Railway reads `.env.example` and offers the four names, the owner pastes the values there and nowhere else. Add a volume with mount path `/data` by hand (no file can do that), then make the address. Home and the log name every key that is missing (`KEYS` in `backend/config.py`, test `research/test_keys.py`); the app starts without them, because the free bots need none and open trades must be looked after. `.env` and every `.env.something` stay out of git. Real values never go into code, notes or chats. If a key ever leaks: make a new one at the company and delete the old one.
- **What the app needs (measured 1 January 2027, all bots on):** 110 to 140 MB of memory, before that 300 to 400; about 240 once somebody has asked for a prediction, until the next restart (Railway bills $10 per GB a month, $5 are in the plan). The old per-asset models (Predict page, V2) are trained after a start and then weekly in a process of their own with the lowest priority (`ml_trainer.py`, about 18 minutes), not inside the app any more: there they made the big reading of 2,776 names take 65 seconds instead of 31, just after every restart. They and pandas, yfinance, sklearn, xgboost are loaded only when somebody asks for a prediction. Keep it that way: no heavy import at the top of a file, no long work inside the app's process, and whatever loads or waits for seconds goes through `asyncio.to_thread`.
  - Check health with `GET /storage/status`. After a restart, `boots_seen_by_marker` should go up.
- **Read-only endpoints (safe to curl):**
  - `/storage/status`
  - `/ledger/stats`
  - `/ai/cost`
  - `/ai/compare`
  - `/autotrader/status`
  - `/edge/report`
  - `/forensic/export.json`
  - Avoid `/keys/health`, which pings DeepSeek.

## The boxes
| Box | What it is |
|---|---|
| V3.5 (`/bot`, home page) | `backend/picker.py` chooses what goes up and what goes down: about 400 funds and stocks in one line every half hour from 10:00 to 13:30 New York, up to 5 bets on the top and up to 5 against the bottom, all out at 15:50, only those that ran our way by more than half of a usual day stay until 15:58:30 (section 37). No AI in the choice. `backend/pick_news.py` asks DeepSeek one question about all picks: it can stop one on a hard fact, its opinion counts only after it has earned voting power (`backend/votes.py`, `/votes`). Status `/picks/status`; `/picks/look` shows what it would pick now (buys nothing, asks no AI). STOP = no new picks, open ones are still sold at 15:50. Coins are extra and only when chosen in Settings: they still go through the old AI pipeline (judge, analyst, news desk). Ledger: box `v35`, `kind: pick`; own line `v35_picks` in `/ledger/stats`. Results: section 34 |
| Claude (home page) | `backend/claude_bot.py` and `backend/claude_menu.py`: a scheduled Claude chat looks at everything V3.5 may pick (about 400 names, one line for each thing they follow) every half hour and trades with its own $100,000 of paper money. GET `/claude/brief` (menu), `/claude/brief?ask=NVDA,KOLD` (details), POST `/claude/trade` (with `size_pct`), status `/claude/status`. Sections 31 and 35 |
| AUTO (home page) | `backend/auto.py`: starts V3.5 (picks only) and Claude at the US open, sells everything and switches them off 5 minutes before the close (picks that still run: 90 seconds before), every trading day until STOP ALL. Status `/auto/status` |
| Dip bot (home page) | `backend/dip_bot.py`: buys dips when the market is scared, owns SPY when it is calm. No AI, no AI cost. Results: `docs_edge_search.txt` sections 11 and 15 |
| Night & Day bot (home page) | `backend/night_bot.py`: buys the best 40 stocks at 15:50 New York and sells them at the next open; from 10:00 to 15:50 it bets on the 5 best and against the 5 worst funds. A saved model (`night_model.npz`) puts the names in a line; at night the best 40 are taken after what buying and selling each name really costs (`night_cost.json`, section 38). No AI. Status `/night/status`, `/night/look` shows what it would buy (reads for about a minute, buys nothing). After STOP it still sells what it owns on time. Results: sections 25-29, 38 |
| Coin bot (home page) | `backend/coin_bot.py`: once a day buys the best fifth of all OKX coin futures and bets against the worst fifth; the market cancels out. No AI. Status `/coins/status`. STOP lets the book run off within 7 days. Results: sections 20-23 |
| Safe bot (home page) | `backend/carry_bot.py`: crypto funding fee with price moves cancelled out, every OKX coin that trades enough. No AI. Section 23 |
| V2 FROZEN (`/v2o/bot`) | Exact copy of the original V3 (commit 622fdd2), separate process + book. `python frozen_v2/verify_frozen.py` proves it is untouched. Its trades reach the ledger via a poller in `backend/frozen_box.py`. |
| BOT/HYBRID (`/bot2`) | Separate bot: BOT (no AI), HYBRID (1 AI call), AI (classic pipeline) |

## AI and cost
- **Model:** DeepSeek via the `deepseek-v4-flash` alias. DeepSeek says it's retired and now served by V4.1-Flash-1017, with **thinking ON by default**. HYBRID/classic use `deepseek-v4-pro`.
- **AI mode switch on V3.5** (on the Home page and `/bot`):
  - FULL: as before, thinking on. This is the default.
  - EFFICIENT: thinking off, temperature 0.2.
  - OFF: no AI calls.
  - COMPARE MODE: runs FULL vs EFFICIENT side by side, with separate books, tagged trades and `/ai/compare`.
- **`backend/llm_gate.py`:** the single choke point for all LLM calls. It applies the mode, reads DeepSeek's real usage, and prices it (official peak/off-peak table). It logs every call to `/data/ai_usage/`.
- **Always-on savings (proven decision-neutral, see `docs_savings_proof.txt`):**
  - Skip the AI when its answer can't matter (holding a winner, all slots full, daily limit).
  - A sentry wake re-runs only the woken coin and keeps the schedule.
  - US holidays are skipped.
  - News analysis is reused when the headline set is identical.
  - Cache-first prompt layout. Revert with Railway variable `PROMPT_LAYOUT=classic`; the reorder can't be proven neutral offline.
- **Free/cheap testing:** `DEEPSEEK_CHAT_URL` / `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL_FAST` can point at any OpenAI-compatible provider (see `FREE_BRAIN.md`).
- **Owner's real spend:** about $0.005–$0.60/day. They will pay more if performance needs it.

## Measurement
- **Durable trade ledger** (`backend/trade_ledger.py`): every closed trade of every box goes to `/data/trades/YYYY-MM-DD.jsonl`.
  - Fields: box, asset, side, times, prices, P&L after costs, exit reason, confidence, regime, commit, ai_mode, fill-audit.
- **Dashboards** show WIN RATE · LAST 20 next to WIN RATE · ALL-TIME. EDGE CHECK needs 30+ trades for a verdict.
- **Paper-fill audit:** fills still happen at the analysis price (the candle price at the start of the analysis). The price re-read when the trade opens, the gap and the delay are logged.
- **Telegram:** not set up (optional). If set, a daily trade file is sent at 00:10 UTC.

## Tests (all offline, no AI calls)
- `research/test_picker.py [day] [switches] [trouble] [broken] [waiting] [twins] [claude]`: V3.5's picks. 20 real days of the research must give the same picks, then whole made-up trading days through `main.py`. The parts can run side by side.
- `research/test_free_plan.py`: a working bot keeps the server awake, and V2 can not knock over the app on a small server.
- `research/test_keys.py`: the names of the keys are on GitHub, the values never, and the app says which one is missing.
- `research/test_v35_offline.py`: the old AI pipeline of V3.5 (coins) with a fake AI and fake prices.
- `research/test_votes.py`: voting power rules and a luck simulation.
- `research/test_news.py`: the news desk on made-up feeds.
- `research/test_auto.py`: AUTO (open, close, half days, restarts) and Claude's own account.
- `research/test_night.py`: Night & Day bot on a made-up market: the clock, prices, money, splits, halts, STOP, restart, half days, daily loss limit.
- `research/night_model/`: how its model was made. The day part learned everything to 22 December 2026 (jan1.py, exp.py); once a year is enough, next in January 2028.
- `research/test_coin.py`: Coin bot rules, money, fees, jump stop, STOP, restart.
- `research/coin_replay.py <market.pkl>`: replays the live Coin bot code on saved exchange history.
- `research/test_core.py`, `test_stale_memory.py`, `test_close_survives_restart.py`, `test_dip.py <folder with old prices>`.
- `research/test_home_buttons.js`: clicks the home page on a local server.
- `research/test_friend.py`: the connector (`backend/friend.py`), offline against a made-up Alpaca. `storm 1 1000` runs a thousand days full of failures and crashes (about 15 s per 100). It copies V3.5's picks into the Alpaca account of the owner's friend, practice money by default. Real money needs `FRIEND_REAL_MONEY=yes`, the keys of the real account and START again, and never uses more than `REAL_CAP` ($50); raising it is the owner's decision only. Keys: Railway variables `FRIEND_ALPACA_KEY`, `FRIEND_ALPACA_SECRET`. It starts only while the app lock is shut. The friend's page is `/friend/<view key>`. The older `_alpaca_order` in `trading_engine.py` never closes a trade: do not use it.
- `research/test_lock.py`: the lock, every address of the app asked with and without the key. `research/test_lock_browser.js`: the same with real browsers on a local server with a made-up key.
- `python frozen_v2/verify_frozen.py` must print OK.

## Known facts / history
- **Nothing was deployed between Aug 1 and Dec 4,** so the owner's "87% real / 100% closed" run ran on the V2 FROZEN code. Those dashboard numbers were last-20-trade windows. No trade-level logs from before Dec 9 survive.
- **V2 FROZEN counts a break-even exit as a LOSS** (fees). V3.5 makes it a small win (fee-aware).
- **Backtest:** the old indicator-vote fallback lost on 5/5 assets, so V3.5 abstains instead.

## Next steps
1. The four free bots (Night & Day, Dip, Coin, Safe) start with START on the home page and stay off until the owner presses it. After about 30 trading days compare each one with its test numbers in `docs_edge_search.txt` (sections 15, 22, 23, 27, 28).
2. The Night & Day names list (`night_names.json`) is from December 2026. New names are added by themselves every day from Yahoo's screens; make the list new once a year. Train the model again once a year.
   **Every three months** (next in April 2027): `python research/night_cost.py` (20 seconds, free official data), then `research/test_night.py`, commit, publish. After a year without it most of its gain is gone.
3. V3.5's old way (the AI asked about four fixed names) was right in 49.6% of 1,785 calls. Since 23 December 2026 it picks from the line (section 34). Expect about 51% of single picks to win: judge the ten together, day by day, never single picks. After 30 trading days compare with section 34.
   V2 has shown no edge and costs AI money.
4. Ideas still alive: round 94 (the average first half hour of the last 60 days, +1.5 of the +2bp asked: look again when the brain learns in January 2028), round 101 (readers of a company's Wikipedia page, plan written, data too slow to load here). The judge (round 77) is dead since round 88.
5. `docs_daily_log.md`: what every trading day showed, newest first. Research plans with their pass marks: `research/PREREG52-64.txt`, `65-79`, `80`, `81-89`, `90-99` (also 100 to 104).
