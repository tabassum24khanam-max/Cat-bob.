import polars as pl,numpy as np,pandas as pd,lightgbm as lgb,sys,time,os,datetime as dt
S=os.environ.get('LAB','lab/'); a,b=int(sys.argv[1]),int(sys.argv[2]); SEEDS=[int(v) for v in sys.argv[3].split(',')]; D=S+'day/n2/'; os.makedirs(D,exist_ok=True)
FX=['n5','n20','n60','n120','d5','d20','d60','g5','g20','g60','g250','sw','sn','vr','hh','z','px','la','ln','tod','lh']; R=['sw','sn','n60','tod','ln','wd']
q=pl.read_parquet(S+'day/night2.parquet',columns=list(dict.fromkeys(['ticker','d','yt','g5']+FX+R))).filter(pl.col('d')<dt.date(b+1,1,1))
q=q.with_columns(yt=pl.when(pl.col('yt').is_null()).then(pl.when(pl.col('g5')<-.25).then(-1.).otherwise(0.)).otherwise('yt'))
q=q.with_columns([((pl.col(c).rank()/pl.len()).over('d')).cast(pl.Float32).alias('r_'+c) for c in FX]).with_columns(t=(pl.col('yt').clip(-.1,.1)-pl.col('yt').clip(-.1,.1).mean().over('d')).cast(pl.Float32))
X=q.select(['r_'+c for c in FX]+R).cast(pl.Float32).to_numpy(); y=q['t'].to_numpy(); yr=q['d'].dt.year().to_numpy(); del q
par=dict(objective='regression',learning_rate=.03,num_leaves=31,min_data_in_leaf=3000,feature_fraction=.5,bagging_fraction=.5,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=4,max_bin=127)
for s in SEEDS:
    for Y in range(a,b+1):
        f=f'{D}p.{s}.{Y}.npy'
        if os.path.exists(f): continue
        t0=time.time(); tr=yr<Y; te=yr==Y; m=lgb.train({**par,'seed':s},lgb.Dataset(X[tr],y[tr]),300); m.save_model(f'{D}m.{s}.{Y}.txt'); np.save(f+'.t.npy',m.predict(X[te],num_threads=4).astype(np.float32)); os.rename(f+'.t.npy',f); print(s,Y,f'{time.time()-t0:.0f}s',flush=True)
print('done')
