import sys,os,io,contextlib,pickle,numpy as np,pandas as pd
import lib
U="AAPL MSFT GOOGL INTC CSCO ORCL CRM QCOM AMZN HD NKE MCD WMT COST PG KO JPM BAC GS V UNH JNJ PFE LLY CAT BA GE UPS LMT RTX XOM CVX SLB LIN FCX NEM NEE DUK AMT PLD T VZ DIS CMCSA".split()
P=[('2005-01-01','2021-01-01'),('2021-01-01','2027-01-01')]
def one(d,s,lo,hi,rnd=None):
    up=d.c>d.s200; E=up&(d.r2<5)
    if rnd is not None: E=up&(rnd.random(len(d))<max(E.sum()/max(up.sum(),1),.001))
    return lib.trades(s,d,E&(d.index>=lo)&(d.index<hi),d.c>d.s5,99,1,False,10)
if sys.argv[1]=='get':
    with contextlib.redirect_stdout(io.StringIO()): import get
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(4) as x: r=list(x.map(get.get,U))
    print(len(r),'asked; missing:',[s for s in U if not os.path.exists(f'd/{s}.csv')])
elif sys.argv[1]=='run':
    k=int(sys.argv[2]); o={}
    for s in [s for s in U if os.path.exists(f'd/{s}.csv')][k::4]:
        lib.RT[s]=.0010; d=lib.load(s,None)
        for i,(lo,hi) in enumerate(P):
            o[s,i,-1]=one(d,s,lo,hi)
            for g in range(10): o[s,i,g]=one(d,s,lo,hi,np.random.default_rng(1000*g+U.index(s)))
    pickle.dump(o,open(f'g4_{k}.pkl','wb'))
else:
    o={}; [o.update(pickle.load(open(f'g4_{k}.pkl','rb'))) for k in range(4)]
    for i in (0,1):
        t=pd.concat([v for (s,p,g),v in o.items() if p==i and g==-1]); q=lib.stat(t.ret); m=t.groupby(t.t0.dt.to_period('M')).ret.mean()
        R=[pd.concat([v for (s,p,g),v in o.items() if p==i and g==j]).ret for j in range(10)]
        print(P[i][0][:4],{a:float(b) for a,b in q.items()},'t_month',round(m.mean()/m.std()*len(m)**.5,2),'worst',round(t.ret.min()*100,1))
        rm=[x.mean()*100 for x in R]; print('  random: per trade %.2f..%.2f  win %.0f%%'%(min(rm),max(rm),100*np.mean([(x>0).mean() for x in R])),'BEATS ALL' if t.ret.mean()*100>max(rm) else 'NO')
        print('  stocks in profit',int((t.groupby('s').ret.mean()>0).sum()),'of',t.s.nunique()); print(' ',(t.groupby(t.t0.dt.year).ret.mean()*100).round(2).to_dict())
