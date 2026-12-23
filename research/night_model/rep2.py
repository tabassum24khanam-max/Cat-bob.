# report on the corrected table. usage: rep2.py dir seeds from to
import sys; from acct import *
def load(D,seeds,a,b):
    q=pl.read_parquet(S+'day/night2.parquet',columns=['ticker','d','yt','y31','g5','cl','adv0','sw','sn','n60','nsp','days','nodd','late','y']).filter((pl.col('d')>=dt.date(a,1,1))&(pl.col('d')<=dt.date(b,12,31)))
    q=q.with_columns(p=pl.Series(np.concatenate([np.mean([np.load(f'{S}day/{D}/p.{s}.{Y}.npy') for s in seeds],axis=0) for Y in range(a,b+1)]))); q=q.with_columns(gone=pl.col('yt').is_null()).with_columns(yt=pl.when(pl.col('gone')).then(pl.when(pl.col('g5')<-.25).then(-1.).otherwise(0.)).otherwise('yt'))
    q=q.with_columns(y31=pl.coalesce('y31','yt')).to_pandas(); q['d']=pd.to_datetime(q.d); return q[q.d<'2026-03-31']
if __name__=='__main__':
    D,sd,a,b=sys.argv[1],[int(v) for v in sys.argv[2].split(',')],int(sys.argv[3]),int(sys.argv[4]); q=load(D,sd,a,b); print(len(q),'gone',int(q.gone.sum()),'gone and fell',int((q.yt==-1).sum()))
    r=q.groupby('d').p.rank(ascending=False,method='first'); t=q[r<=20]; z=t[t.gone|(t.nodd==1)]; print('vanished or odd nights among the picks',len(z)); print(z.sort_values('yt').head(14)[['ticker','d','cl','yt','nsp','days']].to_string(index=False)); print('late openings among the picks',int((t.late&~t.gone).sum()),f'{1e4*t[t.late&~t.gone].yt.mean():+.0f}bp')
    show(night(q,20,y='yt',cost=.0007),'top 20, 7bp'); show(night(q,20,y='yt'),'top 20, 3bp + 1 cent'); show(night(q,20,y='y31',cost=.0007),'top 20 15:51-9:31, 7bp'); x=night(q,20,y='yt',cost=.0007); show(x[x<x.quantile(.99)],'top 20 without the best 1% of nights')
    show(night(q,40,y='yt'),'top 40, 3bp + 1 cent'); show(night(q,20,y='yt',w='iv'),'top 20, less money in wild names'); show(night(q,40,y='yt',w='iv'),'top 40, less money in wild names'); show(tame(night(q,20,y='yt')),'top 20, swing target 15%'); show(tame(night(q,40,y='yt',w='iv')),'top 40 iv, swing target 15%'); show(night(q,20,col='n60',y='yt'),'plain 60-day habit')
