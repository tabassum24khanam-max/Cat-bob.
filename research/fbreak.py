from frun import *; import sys
a,b='2020-01-01','2024-01-01'; f=lambda o:{k:float(v) for k,v in o.items()}
print('dev strict timing ',f(run(.1,0,a,b)[0])); print('dev costs x2      ',f(run(.1,0,a,b,cost=.008)[0]))
import copy; D0={k:v.copy() for k,v in D.items()}
for c in D: D[c]['f0']=D[c].f
# fee-only vs price-gap-only: where does the money come from?
for nm,g in(('fees only',lambda d:d.assign(so=100.,po=100.)),('no fees, price gap only',None)):
    if g:
        for c in D: D[c]=g(D0[c])
        print('dev',nm,f(run(.1,0,a,b)[0]))
for c in D: D[c]=D0[c]
r=run(.1,0,a,b)[1]; print('dev by year',{y:round(float((1+g).prod()-1)*100,1) for y,g in r.groupby(r.index.year)}, 'worst day %',round(float(r.min())*100,2))
g=np.random.default_rng(0); z=[]
for c in D: D[c]=D0[c].copy(); D[c]['so']=D0[c].so; D[c]['po']=D0[c].so.shift(0)*(D0[c].po/D0[c].so).sample(frac=1,random_state=0).values
print('gap scrambled (sanity: must hurt)',f(run(.1,0,a,b)[0]))
for c in D: D[c]=D0[c]
if len(sys.argv)>1:
    a,b='2024-01-01','2026-12-01'; o,r,t=run(.1,0,a,b); print('\nHOLDOUT 2024-01..2026-11',f(o)); print('by year',{y:round(float((1+g).prod()-1)*100,1) for y,g in r.groupby(r.index.year)},'worst day %',round(float(r.min())*100,2)); print('costs x2',f(run(.1,0,a,b,cost=.008)[0]))
    print('by coin',{c:(len(g),round(g.ret.sum()*100,1)) for c,g in t.groupby('c')}); print('last 180 days: trades',(t.t>'2026-06-01').sum(),'return %',round(float((1+r['2026-06-01':]).prod()-1)*100,2)); print({c:round(float(d.f[-30:].mean()*36500),1) for c,d in D.items()},'<- current funding %/yr')
