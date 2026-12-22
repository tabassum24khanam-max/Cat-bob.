import pandas as pd,numpy as np,json,collections
D=pd.read_csv('/tmp/claude-0/s/391231946240/scratchpad/graded2.csv',dtype={'mon':str,'day':str}); g=np.random.default_rng(0); CR={'BTC','ETH','SOL','BNB','XRP','DOGE'}
def show(n,x):
    o=[]
    for h in(1,4,24):
        z=x.dropna(subset=[f'm{h}']); r=z.sg*z[f'm{h}']
        if len(r)<15: continue
        dm=r.groupby(z.day).mean().values; bs=[g.choice(dm,len(dm)).mean() for _ in range(2000)]
        o.append(f"{h}h {100*(r>0).mean():.0f}% {r.mean():+.2f}% day-range[{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
    print(f"{n:16s} n={len(x):4d} days={x.day.nunique():2d} sell={100*(x.d=='SELL').mean():.0f}% | "+' | '.join(o))
show('ALL',D); [show('month '+m,x) for m,x in D.groupby('mon')]; [show(d,x) for d,x in D.groupby('d')]; show('crypto',D[D.a.isin(CR)]); show('stocks etc',D[~D.a.isin(CR)])
for a,b in((1,50),(50,55),(55,60),(60,65),(65,75),(75,101)): show(f'conf {a}-{b-1}',D[(D.k>=a)&(D.k<b)])
for h in(1,4,24):
    z=D.dropna(subset=[f'm{h}']); real=(z.sg*z[f'm{h}']).mean(); sh=[(z.groupby(['a','mon']).sg.transform(lambda s:g.permutation(s.values))*z[f'm{h}']).mean() for _ in range(400)]
    print(f'{h}h: real {real:+.3f}  own calls shuffled inside asset+month {np.mean(sh):+.3f}  luck chance {np.mean(np.array(sh)>=real):.2f}  always-BUY {z[f"m{h}"].mean():+.3f} ({100*(z[f"m{h}"]>0).mean():.0f}% right)')
F=json.load(open('/tmp/claude-0/s/391231946240/scratchpad/flips.json')); print(len(F),F[5]); 
