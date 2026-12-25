# ULTRAMAX daily log (newest first)

## 25 December 2026 (market closed: thinking session, docs_edge_search.txt section 35)

Nothing traded, all bots off. Fifteen ideas for better picks tested on 2009-2018 with the pass mark written first (research/PREREG65-79.txt), one taken: no two bets that undo each other.
Replay of the live code on days the brain never saw: April to 24 December 2026 +5.2% (worst drop 9.0%, 50.4% of picks won), of that October to 24 December -4.8% exactly as live. Weaker than the 17 test years, so expect less than +19% a year.
Built: the rule above; Claude sees all 400 names, asks for details and says how big a trade is; its trades count on /votes; two price bugs of Night & Day fixed.

**Look at next**
- V3.5: `twins` in the last look shows which name was left out because it would undo another pick.
- Claude: does it use the whole menu, and are its bigger trades better than its small ones (`my_record` in its brief)?
- First idea to look at again when there are fresh months to judge on: a second model that leaves out picks it expects to lose (round 77-2, missed its pass mark by a hair).

## 24 December 2026 (half day, first entry: covers 23 and 24 December, paper money, after costs)

| Bot | 23 Dec | 24 Dec |
|---|---|---|
| V3.5 picks | 10 trades, 6 won, +$2,713 (44% of the money used) | 10 trades, 6 won, +$2,214 (25% used) |
| Claude | 1 trade, 1 won, +$110 | 1 trade, 0 won, -$120 |
| Night & Day, night | bought 40 | 40 sold, 17 won, booked -$128 (really about -$69, see bug) |
| Night & Day, day | not on yet | 10 trades, 7 won, +$117 |
| Dip | bought SPY | no sale, +$746 open since the start |
| Coin | not on yet | no sale, +$54 since the start |
| Safe | not on yet | no sale, -$8 since the start |

V3.5's old way closed its last 2 trades on 23 December: 1 won, +$1.

**Health.** AUTO opened and closed both days, left_open 0. Picks on 24 Dec: looks at 10:00 and 10:30, 372 names in the line, 10 of 10 places filled, out at 12:50. Claude looked 6 times,
every half hour from 10:05. AI cost $0.0008. No last_error in any bot. V3.5's exits were compared with Yahoo's minute prices: fine.

**V3.5.** Two days are luck until proven otherwise. The money came from the down-bets (+$4,791), the up-bets made +$137. On 24 Dec about $1,600 came in the last 20 minutes, when chip stocks fell.
It held SNXX and SNDQ short together: opposite funds on the same company (+$1,455 and -$1,637), so two places that mostly cancel out.
The order of the places cannot be read from the ledger, so first places against last places was not judged. The AI stopped nothing.

**Claude against V3.5.** 24 Dec: Claude bet on SOXL up, V3.5 on SOXL down, V3.5 was right. 23 Dec: both against SQQQ, both won.

**BUG found and fixed (live since 25 December): wrong selling prices at the open.** At 9:31 Yahoo's bar of today still carried YESTERDAY'S open for 13 of the 40 night names (up to 12% wrong), and for 13 more an opening
price that was corrected a little later. Booked -$116.47 before costs, really -$61.84. The wrong $55 stays in the bot's saved balance and ledger. Fix in `backend/night_bot.py`: the night is booked at 9:45, still at the
official open; a name whose open equals yesterday's is asked again every minute until 10:31. The same check stands before the picks are made, because two facts of the model use today's open.

**Trading rules.** No change: the last one was on 23 December (V3.5's picks), so the next is allowed after five trading days. Two days of trades prove nothing.

**Look at next**
- Does every night name get today's real open now?
- Done on 25 December: Claude's finished trades are counted on /votes; the day half of Night & Day waits for a real trade (at most a minute); V3.5 never holds two bets that undo each other (tested, section 35).
- The news check still has 0 calls on /votes: it only gives an opinion when the news is fresh and clear, and it has not done that yet.
