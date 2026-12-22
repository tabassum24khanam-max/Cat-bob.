from lib import *
D={s:load(s) for s in EQ+MA+CR}; S='2005-01-01'
def allt(U,f): 
    x=pd.concat([f(s,D[s]) for s in U]); return x[x.t0>=S]
V={}
for th in(5,10,15):
  for k in(2.,3.): V[f'H1 dip-buy rsi2<{th} stop{k:.0f}atr']=allt(EQ,lambda s,d:trades(s,d,(d.r2<th)&(d.c>d.s200),d.c>d.s5,k,1,maxd=10))
for th in(90,95): V[f'H2 short-rip rsi2>{th} stop3']=allt(EQ,lambda s,d:trades(s,d,(d.r2>th)&(d.c<d.s200),d.c<d.s5,3.,-1,maxd=10))
for k in(3.,5.): V[f'H3 trend brk50 trail{k:.0f}']=allt(EQ+MA,lambda s,d:trades(s,d,(d.c>d.hi50)&(d.c>d.s200),d.c<0,k,1,trail=True))
for n in(50,100): V[f'H4 crypto trend sma{n}']=allt(CR,lambda s,d:trades(s,d,d.c>d[f's{n}'],d.c<d[f's{n}'],4.,1,trail=True))
print('DEV ONLY (<2022). costs in. variations:',len(V)+3)
for k,x in V.items():
    kw=dict(cap=.2,maxpos=5) if 'H3' not in k and 'H4' not in k else dict(cap=.2 if 'H3' in k else .3,maxpos=8)
    e,t=port(x,D,start=S,**kw); print(f'{k:34s}',pstat(e,t))
# H5 monthly rotation top3 by 6/12m momentum, abs filter ; H6 overnight SPY
U=[s for s in EQ+MA if s not in('INDA','XLRE')]; P=pd.DataFrame({s:D[s].c for s in U}); O=pd.DataFrame({s:D[s].o for s in U}); 
for lb in(126,252):
    mom=P/P.shift(lb)-1; me=[g.index[-1] for _,g in P.groupby(P.index.to_period('M'))]; R=[];ix=[]
    for a,b in zip(me[:-1],me[1:]):
        if a<pd.Timestamp(S): continue
        i=P.index.get_loc(a)+1; j=min(P.index.get_loc(b)+1,len(P)-1); m=mom.loc[a].dropna(); m=m[m>0].nlargest(3); R.append(sum((O[s].iloc[j]/O[s].iloc[i]-1-.0006)/3 for s in m.index)); ix.append(b)
    e=(1+pd.Series(R,index=pd.DatetimeIndex(ix))).cumprod(); print(f'H5 rotation lb{lb}',pstat(e),stat(R))
d=D['SPY'][S:]; r=(d.o/d.c.shift()-1).dropna()-.0003; print('H6 overnight SPY 3bps RT',stat(r))
b=D['SPY'][S:].c; print('SPY hold',pstat(b/b.iloc[0]))
