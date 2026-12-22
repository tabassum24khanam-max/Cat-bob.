import pandas as pd,numpy as np,glob,os
HOLD='2022-01-01'
EQ="SPY QQQ IWM DIA MDY EFA EEM EWJ EWG EWU EWZ FXI INDA XLK XLF XLE XLV XLI XLP XLY XLU XLB XLRE SMH IBB XBI KRE XHB XOP GDX VNQ".split()
MA="TLT IEF LQD HYG TIP GLD SLV USO DBC UUP".split()
CR=["BTC-USD","ETH-USD"]
RT={**{s:.0006 for s in EQ+MA},**{s:.0030 for s in CR}}
def load(s,end=HOLD):
    d=pd.read_csv(f'd/{s}.csv',parse_dates=['t']).set_index('t'); d=d[d.index<end] if end else d
    c=d.c; pc=c.shift(); tr=pd.concat([d.h-d.l,(d.h-pc).abs(),(d.l-pc).abs()],axis=1).max(axis=1)
    d['atr']=tr.ewm(alpha=1/14,adjust=False).mean()
    for n in(5,10,50,100,200): d[f's{n}']=c.rolling(n).mean()
    x=c.diff(); u=x.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); w=(-x.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); d['r2']=100*u/(u+w+1e-12)
    d['hi50']=d.h.rolling(50).max().shift(); return d
def trades(s,d,entry,exit_,k,side=1,trail=False,maxd=9999):
    """signal at close i -> fill OPEN i+1. stop k*ATR checked intraday from the fill bar on; gap = fill at open. exit signal at close -> next open."""
    o,h,l,c,a=[d[x].values for x in('o','h','l','c','atr')]; E=np.asarray(entry,bool); X=np.asarray(exit_,bool); R=RT[s]; out=[]; i=200; n=len(c); T=d.index
    while i<n-1:
        if not E[i]: i+=1; continue
        j=i+1; ent=o[j]; st=ent-side*k*a[i]; best=ent; px=None; e=j
        while e<n:
            if side*(o[e]-st)<=0 and e>j: px=o[e]; why='stop'; break
            if side*((l[e] if side>0 else h[e])-st)<=0: px=st; why='stop'; break
            if trail: best=max(best*side,c[e]*side)*side; st=max(st*side,(best-side*k*a[e])*side)*side
            if (X[e] or e-j+1>=maxd) and e+1<n: e+=1; px=o[e]; why='rule'; break
            e+=1
        if px is None: e=n-1; px=c[-1]; why='end'
        out.append((s,j,e,T[j],T[e],side,ent,px,side*(px/ent-1)-R,k*a[i]/ent,why,d.r2.values[i])); i=e
    return pd.DataFrame(out,columns='s j e t0 t1 side ent px ret risk why r2'.split())
def stat(r):
    r=np.asarray(r); w=r[r>0]; l=r[r<=0]; 
    if len(r)<5: return dict(n=len(r))
    return dict(n=len(r),win=round(len(w)/len(r)*100,1),avgW=round(w.mean()*100,2),avgL=round(l.mean()*100,2),net=round(r.mean()*100,3),pf=round(w.sum()/max(1e-9,-l.sum()),2),t=round(r.mean()/r.std()*len(r)**.5,2))
def port(tr,D,risk=.01,cap=.2,maxpos=5,gross=1.0,start=None,end=None):
    """daily mark-to-market book. size = min(risk/stop distance, cap) of equity, no leverage. returns daily equity, taken trades"""
    tr=tr.sort_values(['t0','r2']); cal=sorted(set().union(*[set(D[s].index) for s in tr.s.unique()])); cal=[t for t in cal if (not start or t>=pd.Timestamp(start)) and (not end or t<pd.Timestamp(end))]
    by={t:g for t,g in tr.groupby('t0')}; C={s:D[s].c.to_dict() for s in tr.s.unique()}; cash=1.;op=[];eq=[];tk=[];last={}
    for t in cal:
        E0=eq[-1] if eq else 1.
        for p in [p for p in op if p['t1']==t and p['t1']>p['t0']]:
            cash+=p['n']*p['ret']; op.remove(p); tk.append(p)
        for r in (by[t].to_dict('records') if t in by else []):
            if len(op)>=maxpos or any(p['s']==r['s'] for p in op): continue
            n=min(risk/max(r['risk'],1e-4),cap)*E0
            if sum(p['n'] for p in op)+n>gross*E0: continue
            p=dict(r,n=n,pnl=n*r['ret']/E0); 
            if r['t1']==t: cash+=n*r['ret']; tk.append(p)
            else: op.append(p)
        m=cash
        for p in op:
            px=C[p['s']].get(t,last.get(p['s'])); last[p['s']]=px
            if px: m+=p['n']*(p['side']*(px/p['ent']-1)-RT[p['s']]/2)
        eq.append(m)
    e=pd.Series(eq,index=pd.DatetimeIndex(cal)); return e,pd.DataFrame(tk)
def pstat(e,tk=None):
    r=e.pct_change().dropna(); y=(e.index[-1]-e.index[0]).days/365.25; ann=len(r)/y; b=dict(cagr=round((e.iloc[-1]**(1/y)-1)*100,1),sharpe=round(r.mean()/r.std()*ann**.5,2),dd=round((1-e/e.cummax()).max()*100,1))
    if tk is not None and len(tk): b.update(stat(tk.ret)); g=tk.pnl; b['pf$']=round(g[g>0].sum()/max(1e-9,-g[g<=0].sum()),2)
    return b
