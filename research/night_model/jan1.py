# the January lesson for the day brain. usage: jan1.py LAST_DAY OUT   (Yahoo rows from 1 April up to LAST_DAY are added to the minute data)
import os,sys; os.environ['POLARS_MAX_THREADS']='2'
import polars as pl,numpy as np,lightgbm as lgb,time,datetime as dt
S=os.environ['LAB']+'/'; last=dt.date.fromisoformat(sys.argv[1]); out=sys.argv[2]; TH=int(os.environ.get('TH','4'))
par=dict(objective='regression',learning_rate=.03,num_leaves=31,min_data_in_leaf=3000,feature_fraction=.5,bagging_fraction=.5,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=TH,max_bin=127)
DF=['dn','n5','n20','n60','d5','d20','d60','y1','g5','g20','g60','g250','sw','sd','vr','hh','z','px','la','ln','m30']; DR=['sw','sd','d60','ln','m30','wd']; C=list(dict.fromkeys(['ticker','d','y']+DF+DR))
cast=lambda q:q.select([pl.col('ticker').cast(pl.Utf8),pl.col('d').cast(pl.Date)]+[pl.col(c).cast(pl.Float64) for c in C[2:]])
a=cast(pl.read_parquet(S+'day/day2.parquet',columns=C)); end=a['d'].max(); half=dt.date(2026,9,29)
b=cast(pl.read_parquet(S+'yd/fday60m.parquet',columns=C)).filter((pl.col('d')>end)&(pl.col('d')<half)&(pl.col('d')<=last)); c=cast(pl.read_parquet(S+'yd/fday30m.parquet',columns=C)).filter((pl.col('d')>=half)&(pl.col('d')<=last))
q=pl.concat([a,b,c]).filter(pl.col('y').is_finite()); print('rows: minute data',len(a),'Yahoo hour bars',len(b),'Yahoo half-hour bars',len(c),'last day',q['d'].max(),flush=True)
q=q.with_columns([((pl.col(k).fill_nan(None).rank()/pl.len()).over('d')).cast(pl.Float32).alias('r_'+k) for k in DF]).with_columns(t=(pl.col('y').clip(-.1,.1)-pl.col('y').clip(-.1,.1).mean().over('d')).cast(pl.Float32))
X=q.select(['r_'+k for k in DF]+DR).cast(pl.Float32).to_numpy(); t=q['t'].to_numpy(); del q,a,b,c
for s in(7,8,9):
    f=f'{out}.{s}.txt'
    if os.path.exists(f): continue
    t0=time.time(); lgb.train({**par,'seed':s},lgb.Dataset(X,t),300).save_model(f); print(s,f'{time.time()-t0:.0f}s',flush=True)
print('done',flush=True)
