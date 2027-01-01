# round 96a: the night half chosen by forecast minus what each name really costs (SEC Rule 605, two months old), against the forecast alone. The whole Night & Day account with the live bet sizes.
# needs the tables of the research (S/day, S/r605/cost.parquet: ticker, y, m, bp = what market orders really paid in and out together, sh = shares behind it). Plan and results: research/PREREG90-99.txt
import sys; sys.path.insert(0,'/tmp/claude-0/s/391231946240/scratchpad/day'); sys.path.insert(0,'/home/user/Cat-bob./research/night_model'); import warnings; warnings.filterwarnings('ignore')
from live import *; import pickle
from final import size,put,T as AIMT
C=pl.read_parquet(S+'r605/cost.parquet').filter(pl.col('sh')>=1000).with_columns(k=pl.col('y')*12+pl.col('m'),bp=pl.col('bp').clip(1,200)/1e4).select('ticker','k','bp').to_pandas()
def nights(a,b):
    q=load('n2',[7],a,b); q=q[q.groupby('d').p.rank(ascending=False,method='first')<=400]
    P=pl.scan_parquet(S+'day/panel.parquet').select('ticker','d','p1551').filter((pl.col('d')>=dt.date(a,1,1))&(pl.col('d')<=dt.date(b,12,31))).collect().to_pandas(); P['d']=pd.to_datetime(P.d); q=q.merge(P,on=['ticker','d'],how='left'); q['yo']=(1+q.yt)*q.cl/q.p1551.fillna(q.cl)-1; q.loc[(q.yo-q.yt).abs()>.2,'yo']=q.yt
    q['k']=q.d.dt.year*12+q.d.dt.month; q=q.merge(C.rename(columns={'bp':'true'}),on=['ticker','k'],how='left').merge(C.assign(k=C.k+2).rename(columns={'bp':'known'}),on=['ticker','k'],how='left'); q['old']=.0003+.01/q.cl; q['true']=q.true.fillna(q.old); q['known']=q.known.fillna(q.old); q['f']=q.p-q.known
    out={}
    sel={c:q[q.groupby('d')[c].rank(ascending=False,method='first')<=40] for c in('p','f')}; names=list(set(sel['p'].ticker)|set(sel['f'].ticker))
    A=pl.scan_parquet(S+'day/night2.parquet').select('ticker','d','ln').filter((pl.col('d')>=dt.date(a-1,9,1))&(pl.col('d')<=dt.date(b,12,31))&pl.col('ticker').is_in(names)).collect().to_pandas(); A['d']=pd.to_datetime(A.d); H=A.pivot_table(index='d',columns='ticker',values='ln').sort_index()
    for c,t in sel.items(): out[c]=(t,picks_vol(t,H,'ln'))
    return out
if __name__=='__main__':
    Z={}
    for a,b in((2009,2014),(2015,2026)):
        N=nights(a,b); g,tt,x,vx=day_part(a,b)
        for c,l in(('p','by forecast (live)'),('f','minus real cost')):
            t,v=N[c]
            for how in('real','7bp'):
                n=(t.yo-(t.true if how=='real' else .0007)).groupby(t.d).mean(); z=put(n,x,size(n,v),size(x,vx),f'tmp_{c}_{how}_{a}'); show(z['night'],f'{a} night {l}, {how}'); show(z['all'],f'{a} NIGHT+DAY {l}, {how}'); Z[a,c,how]=z
    pickle.dump(Z,open('r96a4.pkl','wb'))
