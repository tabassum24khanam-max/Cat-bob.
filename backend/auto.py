"""
AUTO: one switch for the whole trading day, so nobody has to sit at the screen.

  market opens             V3.5 and Claude start, the Night & Day bot and the Dip bot are on
  5 minutes before close   V3.5 and Claude sell everything and are switched off, the day's result is written down. Picks of V3.5 that still run our way
                           are sold 90 seconds before the close (picker.py)
  night, weekend, holiday  nothing is traded. The Night & Day bot and the Dip bot stay on but sleep: they only work at their own times in the
                           trading day, and stopping the Dip bot every night would sell its waiting SPY for nothing.
Repeats every trading day until STOP ALL. Coin bot and Safe bot are left alone: coins trade day and night (START and STOP ALL are theirs).
A bot switched off by hand during the day stays off until the next open.
"""
import asyncio
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import trade_ledger
from us_calendar import closes_at

NY, OPEN, BEFORE = ZoneInfo('America/New_York'), 9 * 60 + 30, 5
FILE = os.path.join(trade_ledger.STORAGE_DIR, 'auto.json')
S = {'on': False, 'opened': '', 'closed': '', 'begin': {}, 'days': [], 'last_error': ''}
_lock = asyncio.Lock()


def load():
    try:
        S.update(json.load(open(FILE)))
    except FileNotFoundError:
        pass
    except Exception as e:
        os.replace(FILE, FILE + f'.broken_{int(time.time())}')
        S['last_error'] = f'could not read saved state: {e}'


def save():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + '.tmp', 'w') as f:
        json.dump(S, f)
    os.replace(FILE + '.tmp', FILE)


async def step(now: float, hands) -> str:
    """hands: open_day(day), close_day() -> trades still open, switch_off(), money() -> {bot: dollars}. Returns what it did."""
    async with _lock:
        if not S['on']:
            return ''
        d = datetime.fromtimestamp(now, NY)
        day, minute = d.strftime('%Y-%m-%d'), d.hour * 60 + d.minute
        shut = closes_at(day)
        if S['opened'] and S['closed'] != S['opened'] and (S['opened'] != day or minute >= shut):
            await hands.switch_off()                     # the server slept through the end of the day: no selling in a shut market, the next open takes over
            S['closed'] = S['opened']; save()
            return 'late'
        if shut is None or minute < OPEN or minute >= shut:
            return ''
        if minute < shut - BEFORE:
            if S['opened'] == day:
                return ''
            S['begin'] = await hands.money()
            await hands.open_day(day)
            S['opened'], S['last_error'] = day, ''; save()
            return 'open'
        if S['opened'] != day:
            return ''
        if S['closed'] == day:
            return ''
        left = await hands.close_day()                   # again every half minute until the close: a price that failed or a late trade is caught
        end = await hands.money()
        row = {'day': day, **{k: round(v - S['begin'].get(k, v), 2) for k, v in end.items()}, 'left_open': left}
        S['days'] = ([x for x in S['days'] if x['day'] != day] + [row])[-60:]
        S['closed'] = '' if left else day; save()
        return 'close'


def next_moment(now: float):
    """(unix time, 'open' or 'close') of what comes next."""
    d = datetime.fromtimestamp(now, NY)
    for k in range(12):
        x = datetime.fromordinal(d.toordinal() + k).replace(tzinfo=NY)
        shut = closes_at(x.strftime('%Y-%m-%d'))
        for what, m in (('open', OPEN), ('close', (shut or 0) - BEFORE)):
            t = x.replace(hour=m // 60, minute=m % 60).timestamp() if shut else 0
            if t > now:
                return int(t), what
    return None, None


def status() -> dict:
    t, what = next_moment(time.time())
    return {'on': S['on'], 'next': t, 'next_what': what, 'running_today': bool(S['on'] and S['opened'] and S['closed'] != S['opened']), 'days': S['days'][-10:], 'last_error': S['last_error'] or None}


async def loop(hands):
    load()
    await asyncio.sleep(45)                              # after the bots have read back their memory
    while True:
        try:
            await step(time.time(), hands)
        except Exception as e:
            S['last_error'] = f'{type(e).__name__}: {str(e)[:120]}'
            print(f'auto: {S["last_error"]}')
        await asyncio.sleep(30)
