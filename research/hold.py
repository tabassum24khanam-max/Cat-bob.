from lib import *; import sys
D={s:load(s,None) for s in EQ+MA+CR}; I=['SPY','QQQ','DIA','IWM','MDY']; H=HOLD
def allt(U,f): return pd.concat([f(s,D[s]) for s in U])
def cl(b): return {k:float(v) for k,v in b.items()}
f1=lambda s,d:trades(s,d,(d.r2<10)&(d.c>d.s200),d.c>d.s5,3.,1,maxd=10)
f3=lambda s,d:trades(s,d,(d.c>d.hi50)&(d.c>d.s200),d.c<0,5.,1,trail=True)
f4=lambda s,d:trades(s,d,d.c>d.s100,d.c<d.s100,4.,1,trail=True)
def cut(x): return x[x.t0>=H]
if __name__=='__main__':
    if sys.argv[1]=='main':
        x=pd.concat([cut(allt(I,f1)).assign(sys='dip'),cut(allt(EQ+MA,f3)).assign(sys='trend'),cut(allt(CR,f4)).assign(sys='crypto')])
        e,t=port(x,D,start=H,cap=.15,maxpos=10); print('HOLDOUT',cl(pstat(e,t))); print({k:stat(g.ret) for k,g in t.groupby('sys')}); print('yearly',{y:round(float(g.iloc[-1]/g.iloc[0]-1)*100,1) for y,g in e.groupby(e.index.year)})
        b=D['SPY'][H:].c; print('SPY hold',cl(pstat(b/b.iloc[0]))); b=D['BTC-USD'][H:].c; print('BTC hold',cl(pstat(b/b.iloc[0])))
        r=e.pct_change().dropna(); g=np.random.default_rng(1); m=[]
        for _ in range(3000):
            ix=np.concatenate([np.arange(a,a+20) for a in g.integers(0,len(r)-20,len(r)//20)]); q=r.values[ix]; m.append(q.mean()/q.std()*(len(r)/((r.index[-1]-r.index[0]).days/365.25))**.5)
        print('Sharpe 90% range (block bootstrap)',np.percentile(m,[5,50,95]).round(2),'chance>0',np.mean(np.array(m)>0).round(3))
        e.to_csv('hold_eq.csv'); t.to_csv('hold_tr.csv')
    else:
        R=[]
        for sd in range(int(sys.argv[2]),int(sys.argv[2])+5):
            g=np.random.default_rng(sd); q=lambda s,d:trades(s,d,g.random(len(d))<.02,d.c<0,5.,1,trail=True)
            q1=lambda s,d:trades(s,d,g.random(len(d))<.06,d.c>d.s5,3.,1,maxd=10); q4=lambda s,d:trades(s,d,g.random(len(d))<.03,d.c<0,4.,1,trail=True)
            e,t=port(pd.concat([cut(allt(I,q1)),cut(allt(EQ+MA,q)),cut(allt(CR,q4))]),D,start=H,cap=.15,maxpos=10); p=pstat(e,t); R.append((p['cagr'],p['sharpe'],p['dd'],p['pf$']))
        print('random entries, same exits+sizing (cagr,sharpe,dd,pf):',[tuple(map(float,z)) for z in R])
