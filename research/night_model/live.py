# the live design: night 40 (bought 15:51, sold at the official open), day = funds 5 up 5 down (10:00-15:50). two ways to size: realised swing of the book, or what today's picks did together on the last 60 nights/days
import sys; import rep2,drep2; from rep2 import *; from single import ETF
def picks_vol(t,H,val,look=60,sign=None):
    """yearly swing of today's picks held together over the last `look` days. H: wide table day x ticker of past moves known at the decision."""
    idx={x:i for i,x in enumerate(H.index)}; M=H.values; col={c:i for i,c in enumerate(H.columns)}; out={}
    for d,g in t.groupby('d'):
        i=idx[d]; c=[col[a] for a in g.ticker]; m=M[max(0,i-look+1):i+1][:,c]; s=np.ones(len(c)) if sign is None else g[sign].values; m=np.where(np.isfinite(m),m,0)*s; out[d]=m.mean(1).std(ddof=1)*252**.5
    return pd.Series(out)
def night_part(D,a,b,N=40):
    q=load(D,[7],a,b); P=pl.scan_parquet(S+'day/panel.parquet').select('ticker','d','p1551').filter((pl.col('d')>=dt.date(a,1,1))&(pl.col('d')<=dt.date(b,12,31))).collect().to_pandas(); P['d']=pd.to_datetime(P.d); q=q.merge(P,on=['ticker','d'],how='left'); q['yo']=(1+q.yt)*q.cl/q.p1551.fillna(q.cl)-1; q.loc[(q.yo-q.yt).abs()>.2,'yo']=q.yt
    t=q[q.groupby('d').p.rank(ascending=False,method='first')<=N]; n=(t.yo-.0007).groupby(t.d).mean()
    A=pl.scan_parquet(S+'day/night2.parquet').select('ticker','d','ln').filter((pl.col('d')>=dt.date(a-1,9,1))&(pl.col('d')<=dt.date(b,12,31))&pl.col('ticker').is_in(list(t.ticker.unique()))).collect().to_pandas(); A['d']=pd.to_datetime(A.d); H=A.pivot_table(index='d',columns='ticker',values='ln').sort_index(); return q,t,n,picks_vol(t,H,'ln')
def day_part(a,b,K=5,extra=0.):
    q=drep2.dload('dl',[7],a,b); q=q[q.ticker.isin(ETF)].copy(); q['pc']=.0004+.01/q.O1+extra; n=q.groupby('d').p.transform('size'); s=q[q.dn>-.095]; u=q[(q.groupby('d').p.rank(ascending=False,method='first')<=K)&(n>=2*K)]; w=s[s.groupby('d').p.rank(method='first')<=K]; w=w[w.d.isin(u.d)]; t=pd.concat([u.assign(s=1.),w.assign(s=-1.)]); x=(t.s*t.y-t.pc).groupby(t.d).mean()
    A=pl.scan_parquet(S+'day/day2.parquet').select('ticker','d','y1').filter((pl.col('d')>=dt.date(a-1,9,1))&(pl.col('d')<=dt.date(b,12,31))&pl.col('ticker').is_in(list(t.ticker.unique()))).collect().to_pandas(); A['d']=pd.to_datetime(A.d); H=A.pivot_table(index='d',columns='ticker',values='y1').sort_index(); return q,t,x,picks_vol(t,H,'y1',sign='s')
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2]); D=sys.argv[3]; q,t,n,vn=night_part(D,a,b); g,tt,x,vx=day_part(a,b); T=.12
    f=lambda s,v,T: s*(T/v).clip(upper=1.).reindex(s.index).fillna(.3)
    show(n,'night 40, full money'); show(tame(n,T),'night, realised swing 20 nights'); show(f(n,vn,T),'night, swing of the picks 60 nights'); print('   real swing after sizing, by year:',(f(n,vn,T).groupby(n.index.year).std()*252**.5*100).round(0).astype(int).tolist(),'against',(tame(n,T).groupby(n.index.year).std()*252**.5*100).round(0).astype(int).tolist())
    show(x,'day funds 5/5, full money'); show(tame(x,T),'day, realised swing 20 days'); show(f(x,vx,T),'day, swing of the picks 60 days'); print('   real swing after sizing, by year:',(f(x,vx,T).groupby(x.index.year).std()*252**.5*100).round(0).astype(int).tolist(),'against',(tame(x,T).groupby(x.index.year).std()*252**.5*100).round(0).astype(int).tolist())
    ds=pd.Series(sorted(set(n.index)|set(x.index))); nx=dict(zip(ds[:-1],ds[1:])); sh=lambda s: pd.Series(s.values,index=[nx.get(d,d) for d in s.index]).groupby(level=0).sum(); C=lambda u,v: pd.concat([sh(u),v],axis=1).fillna(0).sum(axis=1)
    show(C(tame(n,T),tame(x,T)),'NIGHT + DAY, realised'); show(C(f(n,vn,T),f(x,vx,T)),'NIGHT + DAY, swing of the picks'); z=C(f(n,vn,T),f(x,vx,T)); print('money used on average: night',f'{(T/vn).clip(upper=1).mean():.0%}','day',f'{(T/vx).clip(upper=1).mean():.0%}','| days up',f'{(z>0).mean():.1%}','weeks up',f'{((1+z).groupby(z.index.to_period("W")).prod()>1).mean():.1%}','quarters up',f'{((1+z).groupby(z.index.to_period("Q")).prod()>1).mean():.1%}')
    z.to_pickle(S+f'day/live_{D}_{a}.pkl'); 
