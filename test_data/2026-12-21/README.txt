ULTRAMAX paper test data saved Dec 21, 2026 (about 22:00 UTC), right after STOP ALL BOTS. PAPER MONEY ONLY.
No keys, passwords or the server address are in these files.

ledger/     every closed trade of every book, per day (Dec 11, 16-21) + totals. This is the permanent record
            (145 rows: v35 25, v2_frozen 10, v4 ghost 1, other ghosts and twin books, v35_shadow 16).
status/     V3.5 status at stop time (4 open trades, all positions, cycle log), shadow book, BOT/HYBRID, edge check, trade log
ghosts/     Ghost Lab report (unanimous, confident, fastlock, v4) at stop time
ai_cost/    cost meter per day (Dec 9, 11, 16-20 + today) incl. the all-requests counter, and the FULL/EFFICIENT compare
forensic/   V3.5 reasoning log: forensic_export.txt = full text export (cycles, decisions, reasons, sentry wakes)
            events_*.json = same events by type
storage/    server storage state

NOT SAVED (could not get):
- Railway's own console logs: I have no access to Railway from here. Bob can export them from Railway -> service -> Logs.
- The forensic log from before Dec 20: the live memory only held 45 events since the last restart (Dec 16-18 is in branch
  data/paper-test-2026-12-16). The full file /data/forensic_events.jsonl and /data/bot_state.json are on the Railway volume;
  the app has no download for them.
- trade_open events as JSON: the server returns an error for them (the number-type bug, fixed on branch ccr-23f0fe9e-rggcx3 but not
  deployed). They are inside forensic_export.txt.
- V2 FROZEN's own log and state: the box is switched off (STOP ALL BOTS). Its closed trades are in the ledger.
- Raw per-request AI log (/data/ai_usage/*.jsonl): stays on the volume.
