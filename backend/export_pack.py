"""One download with everything, in pieces an AI can really read (the old single 50 MB text file could not be)."""
import csv
import io
import json
import os
import tempfile
import time
import zipfile

import carry_bot
import coin_bot
import dip_bot
import exam
import forensic_log
import night_bot
import trade_ledger
import votes

PART = 700_000      # characters per text file


def summary_text() -> str:
    t = lambda s: time.strftime('%Y-%m-%d %H:%M', time.gmtime(s)) if s else '?'
    L = [f'ULTRAMAX SUMMARY, {t(time.time())} UTC. PAPER MONEY ONLY.', '',
         'ALL CLOSED TRADES BY BOT (after costs)',
         'bot | trades | win % | avg win % | avg loss % | avg per trade % | profit factor | first | last']
    for k, b in sorted(trade_ledger.stats().items()):
        L.append(f"{k} | {b['n']} | {b['win_rate']} | {b['avg_win_pct']} | {b['avg_loss_pct']} | {b['avg_return_pct']} | {b['profit_factor']} | {t(b['first'])} | {t(b['last'])}")
    L += ['', 'EXAM (1-day calls, marked by the real market)', 'who | calls | marked | right % | avg per call %']
    L += [f"{v['label']} | {v['calls']} | {v['marked']} | {v['right_pct']} | {v['avg_pct']}" for v in exam.report().values()]
    L += ['', 'VOTING POWER IN V3.5 (calls marked one day later)', 'voter | marked calls | days | right % | avg per call % | power']
    L += [f"{v['name']} | {v['calls']} | {v['days']} | {v['right_pct']} | {v['avg_pct']} | {v['power']}" for v in votes.report()['voters']]
    L += ['', 'DIP BOT', json.dumps(dip_bot.status()), '', 'SAFE BOT', json.dumps(carry_bot.status()), '', 'COIN BOT', json.dumps(coin_bot.status()), '', 'NIGHT & DAY BOT', json.dumps(night_bot.status()), '', 'LAST 60 CLOSED TRADES OF THE MAIN BOTS']
    rows = [r for r in trade_ledger.read_all() if r.get('box') in ('v35', 'v2_frozen', 'carry', 'botv2', 'dip', 'coins', 'night', 'day', 'claude')]
    for r in sorted(rows, key=lambda r: r.get('exit_time') or 0)[-60:]:
        L.append(f"{t(r.get('exit_time'))} {r.get('box')} {r.get('asset')} {r.get('side')} in {r.get('entry_price')} out {r.get('exit_price')} {r.get('pnl_pct_net')}% {r.get('exit_reason')}")
    return '\n'.join(L) + '\n'


def _csv(rows) -> str:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    f = io.StringIO(); w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return f.getvalue()


def build_zip() -> str:
    """Streams the big log line by line, so a large history does not fill the server's memory."""
    fd, path = tempfile.mkstemp(suffix='.zip'); os.close(fd)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.txt', summary_text())
        z.writestr('trades.csv', _csv(trade_ledger.read_all()))
        z.writestr('exam.csv', _csv(exam.ROWS))
        buf, size, n = [], 0, 1

        def flush():
            nonlocal buf, size, n
            if buf:
                z.writestr(f'reasoning/part_{n:03d}.txt', '\n'.join(buf)); n += 1; buf, size = [], 0
        for src in (forensic_log._JSONL + '.old', forensic_log._JSONL):
            if not os.path.exists(src):
                continue
            for line in open(src, errors='replace'):
                try:
                    ev = json.loads(line)
                    txt = f"[{ev['ts_iso']}] {ev['type'].upper()} ({ev['asset']})\n" + '\n'.join(forensic_log._render_event(ev)) + '\n'
                except Exception:
                    continue
                buf.append(txt); size += len(txt)
                if size > PART:
                    flush()
        flush()
        z.writestr('README.txt', 'Give summary.txt to any AI first. trades.csv opens in Excel.\n'
                                 f'reasoning/ has every bot decision with its reasons, in {n - 1} small parts, oldest first.\n')
    return path
