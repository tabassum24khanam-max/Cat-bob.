# the live design in one place: night 40 full model, day 5/5 funds, each sized to a 10% yearly swing by the higher of (today's picks over 60 days, the book's own last 20)
import sys; from live import *; import pickle,lightgbm as lgb,zoneinfo; from nightfacts import *
T=.10
def size(s,v): r=s.rolling(20,min_periods=10).std().shift(1)*252**.5; u=pd.concat([v.reindex(s.index),r],axis=1).max(axis=1); return (T/u).clip(upper=1.).fillna(.3)
def put(n,x,kn,kx,out):
    ds=pd.Series(sorted(set(n.index)|set(x.index))); nx=dict(zip(ds[:-1],ds[1:])); a=n*kn; b=x*kx; a=pd.Series(a.values,index=[nx.get(d,d) for d in a.index]).groupby(level=0).sum(); z=pd.concat([a,b],axis=1).fillna(0); z.columns=['night','day']; z['all']=z.night+z.day; z.to_pickle(S+f'day/final_{out}.pkl'); print('money used: night',f'{kn.mean():.0%}','day',f'{kx.mean():.0%}'); return z
if __name__=='__main__':
    for a,b in((2009,2014),(2015,2026)):
        q,t,n,vn=night_part('n2',a,b); g,tt,x,vx=day_part(a,b); z=put(n,x,size(n,vn),size(x,vx),a); [show(z[c],f'{a}-{b} {c}') for c in z]
        print('   days up',f'{(z["all"]>0).mean():.1%}','weeks',f'{((1+z["all"]).groupby(z.index.to_period("W")).prod()>1).mean():.1%}','quarters',f'{((1+z["all"]).groupby(z.index.to_period("Q")).prod()>1).mean():.1%}','single trades won: night',f'{100*(t.yo>.0007).mean():.1f}%','day',f'{100*((tt.s*tt.y-tt.pc)>0).mean():.1f}%')
    # April - December 2026 from Yahoo
    R=pickle.load(open(S+'yd/bars.pkl','rb')); NY=zoneinfo.ZoneInfo('America/New_York'); N={};Dm={}
    q=pd.read_parquet(S+'yd/fnight.parquet'); t=q[q.groupby('d').p.rank(ascending=False,method='first')<=40]; t=t[~t['last']]; g=pd.read_parquet(S+'yd/fday60m.parquet'); X=pd.concat([g.groupby('d')[c].rank(pct=True) for c in DAY]+[g[c] for c in DRAW],axis=1).values.astype(np.float32); g['p']=lgb.Booster(model_file=S+'day/dl/m.7.2026.txt').predict(X); g=g[g.kind=='ETF'].copy(); g['pc']=.0004+.01/g.O1; s=g[g.dn>-.095]
    u=g[g.groupby('d').p.rank(ascending=False,method='first')<=5]; w=s[s.groupby('d').p.rank(method='first')<=5]; tt=pd.concat([u.assign(s=1.),w.assign(s=-1.)])
    for a in set(t.ticker)|set(tt.ticker):
        r=R[a]; k=r['indicators']['quote'][0]; d=pd.to_datetime([dt.datetime.fromtimestamp(v,NY).date() for v in r['timestamp']]); o=pd.Series(k['open'],d,dtype=float); c=pd.Series(k['close'],d,dtype=float); N[a]=(o/c.shift(1)-1); Dm[a]=(c/o-1).shift(1)
    Hn=pd.DataFrame({k:v[~v.index.duplicated()] for k,v in N.items()}).sort_index(); Hd=pd.DataFrame({k:v[~v.index.duplicated()] for k,v in Dm.items()}).sort_index(); n=(t.yt.fillna(0)-.0007).groupby(t.d).mean(); x=(tt.s*tt.y-tt.pc).groupby(tt.d).mean(); x=x[x.index<'2026-12-23']; A=pd.Timestamp('2026-04-01'); kn,kx=size(n,picks_vol(t,Hn,'')),size(x,picks_vol(tt,Hd,'',sign='s')); n,kn=n[n.index>=A],kn[kn.index>=A]; x,kx=x[x.index>=A],kx[kx.index>=A]
    z=put(n,x,kn,kx,'f'); [show(z[c],f'Apr-Dec 2026 (new days) {c}') for c in z]; print('   by month',' '.join(f'{m}:{100*v:+.1f}%' for m,v in z['all'].groupby(z.index.month).sum().items()))
