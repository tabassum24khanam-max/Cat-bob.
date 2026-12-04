# frozen_v2 — the original V3, kept untouched

A physical copy of the code at commit `622fdd2` (Aug 1) — the V3 that was posting the 80%+ results.
**Do not edit anything in this folder.** All experiments go in `backend/` (V3.5).

- Runs as its own process (own port, own saved state, own paper book, own AI loop), started by
  `backend/frozen_box.py`. Reached at `/v2o/bot` (V2 dashboard: `/v2o/bot2`).
- Only relocation patches differ from the original (state dir, API base path, nav links, title).
  Check any time: `python frozen_v2/verify_frozen.py`.
- Switch it off with env `FROZEN_BOX=0`. Telegram is disabled for this box so alerts aren't doubled.
- Costs: it runs its own AI calls, so two boxes running = about 2x API spend.
