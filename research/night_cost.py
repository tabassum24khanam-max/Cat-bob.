"""What buying and selling a stock or fund REALLY costs, name by name, for the night part of the Night & Day bot.   python research/night_cost.py [2026-11]

Every market maker and every large broker must publish once a month what its customers' market orders really paid against the middle price (SEC Rule 605, "effective spread").
This reads the newest month of six of them, takes the orders of $1,000 to $50,000, and writes backend/night_cost.json: {name: hundredths of a percent, in and out together}.
The files of a month come out at the end of the next one. A list three months old works as well as a new one, after a year most of the gain is gone (round 96): run it every three months.
Only the standard library, about two minutes, about 130 MB to load."""
import csv, io, json, os, sys, urllib.request, zipfile
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'backend', 'night_cost.json')
FIRMS = {'mlco': 'MLCO', 'hrtf': 'HRTF', 'etmm': 'ETMM', 'hood': 'HOOD', 'mssb': 'MSSB', 'gtsm': 'GTSM'}         # Merrill Lynch, HRT, a large market maker, Robinhood, Morgan Stanley, GTS
SIZES = {'1000', '5000', '10000', '20000', '50000'}                                                              # order size in dollars, the lower end of each step
FEWEST = 1000                                                                                                    # shares behind a number, or it does not count


def load(firm: str, month: str) -> bytes:
    url = f'https://public.s3.com/rule605/{firm}/{FIRMS[firm]}{month.replace("-", "")}.zip'
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=300) as r:
        return r.read()


def add(raw: bytes, paid: dict):
    """One file into {name: [shares, shares x cost]}."""
    num = lambda x: float(x) if x else 0.0
    z = zipfile.ZipFile(io.BytesIO(raw))
    for r in csv.DictReader(io.TextIOWrapper(z.open(z.infolist()[0]), 'utf-8', 'replace'), delimiter='|', quoting=csv.QUOTE_NONE):
        kind = r['OrderType'] or ''
        if kind[:1] != 'M' or kind[:2] == 'ML' or r['LotSizeFlag'] != 'ROUND' or r['OrderSize'] not in SIZES or not r['AvgEffctvSprdPct']:
            continue                                     # market orders only
        shares, cost = num(r['CvrdOrderExctdQty']) + num(r['CvrdOrderExctdAwayQty']), float(r['AvgEffctvSprdPct']) * 1e4
        if shares > 0 and num(r['ExctdOrderMidPtAvg']) > 0 and abs(cost) < 1000:
            p = paid.setdefault(r['Symbol'].strip().replace(' ', '-').replace('.', '-'), [0.0, 0.0])             # BRK B -> BRK-B, as Yahoo writes it
            p[0] += shares
            p[1] += shares * cost


def make(month: str) -> dict:
    paid, used = {}, []
    for firm in FIRMS:
        try:
            add(load(firm, month), paid)
            used.append(firm)
        except Exception as e:
            print(f'{firm} {month}: {e}')
    if len(used) < 3:
        raise SystemExit(f'only {len(used)} files for {month}: not written')
    return {'month': month, 'firms': used, 'bp': {a: round(min(200.0, max(1.0, c / n)), 1) for a, (n, c) in sorted(paid.items()) if n >= FEWEST}}


if __name__ == '__main__':
    last = date.today().replace(day=1) - timedelta(days=1)
    months = sys.argv[1:] or [last.strftime('%Y-%m'), (last.replace(day=1) - timedelta(days=1)).strftime('%Y-%m')]    # last month, or the one before if it is not out yet
    for m in months:
        try:
            d = make(m)
            break
        except SystemExit as e:
            print(e)
    else:
        sys.exit('nothing written')
    names = json.load(open(os.path.join(HERE, '..', 'backend', 'night_names.json')))
    have = [d['bp'][a] for a in names if a in d['bp']]
    print(f"{d['month']}: {len(d['bp'])} names from {len(d['firms'])} files, {len(have)} of our {len(names)}, middle {sorted(have)[len(have) // 2]} (hundredths of a percent)")
    if len(have) < .9 * len(names):
        sys.exit('too few of our names: not written')
    with open(OUT, 'w') as f:
        json.dump(d, f, separators=(',', ':'))
