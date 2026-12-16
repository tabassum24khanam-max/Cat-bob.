ULTRAMAX paper test, 2026-12-16 (UTC) - saved data. PAPER MONEY ONLY. No API keys or secrets are in here.

snapshots/   hourly snapshots of every box (V3.5, BOT/HYBRID, V2 FROZEN) for 2026-12-16 and 2026-12-11 (open trades, equity, win rates, recent trades)
ledger/      permanent trade ledger, both days (2026-12-11, 2026-12-16): every trade of every book (v35, v35_shadow, twin ghosts, other ghosts, v2_frozen)
status/      V3.5 status (incl. all positions, cycle log, lessons), BOT/HYBRID status, shadow status, edge report, predictions export (text)
ghosts/      Ghost Lab report (twin_full vs twin_efficient and the other ghost rules)
forensic/    V3.5's reasoning log: forensic_export.txt = the full text export (every cycle, decision, reason, trade, sentry wake); events_*.json = same events by type
ai_cost/     cost meter per day (by mode, by agent, by book) + the all-requests counter (every real request, per box and per hour), balance
storage/     server storage state
reports/     my hourly screenshots (.png) and Excel reports (.xlsx), plus ultramax_FINAL_20261216.* (final)
MANIFEST.txt which pulls succeeded (HTTP code and size)

NOT SAVED (could not get):
- V2 FROZEN's own reasoning log and its own state files: the box is switched off (as asked) and turning it on was not done without Bob's OK. Its closed trades are in the ledger and its hourly state is in the snapshots.
- Raw per-request AI log files (/data/ai_usage/*.jsonl on the Railway volume): the app has no download for them. They stay on the volume. The cost meter and all-requests counter in ai_cost/ hold the totals.
- AI prompts and AI replies: the app does not store them. Reasoning is kept only as the decisions' written reasons in the forensic log.
- trade_open events as JSON (server error on that one query); they are inside forensic_export.txt.

NOTE (git copy): the .png screenshots are NOT in this branch because the app screenshots show the live server address. They are in the zip Bob received.
