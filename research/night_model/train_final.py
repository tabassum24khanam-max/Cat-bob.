# final models for the live bot: everything up to March 2026, three seeds each
import polars as pl,numpy as np,lightgbm as lgb,time,os
S=os.environ.get('LAB','lab/'); par=dict(objective='regression',learning_rate=.03,num_leaves=31,min_data_in_leaf=3000,feature_fraction=.5,bagging_fraction=.5,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=4,max_bin=127)
NF=['n5','n20','n60','n120','d5','d20','d60','g5','g20','g60','g250','sw','sn','vr','hh','z','px','la','ln','tod','lh']; NR=['sw','sn','n60','tod','ln','wd']
DF=['dn','n5','n20','n60','d5','d20','d60','y1','g5','g20','g60','g250','sw','sd','vr','hh','z','px','la','ln','m30']; DR=['sw','sd','d60','ln','m30','wd']
def rk(q,F): return q.with_columns([((pl.col(c).rank()/pl.len()).over('d')).cast(pl.Float32).alias('r_'+c) for c in F])
for name,f,F,R,y in(('night','night2',NF,NR,'yt'),('day','day2',DF,DR,'y')):
    if all(os.path.exists(f'{S}nb/{name}.{s}.txt') for s in(7,8,9)): continue
    q=pl.read_parquet(S+f'day/{f}.parquet',columns=list(dict.fromkeys(['ticker','d',y,'g5']+F+R)))
    if name=='night': q=q.with_columns(yt=pl.when(pl.col('yt').is_null()).then(pl.when(pl.col('g5')<-.25).then(-1.).otherwise(0.)).otherwise('yt')).filter(pl.col('d')<q['d'].max())
    q=rk(q,F).with_columns(t=(pl.col(y).clip(-.1,.1)-pl.col(y).clip(-.1,.1).mean().over('d')).cast(pl.Float32)); X=q.select(['r_'+c for c in F]+R).cast(pl.Float32).to_numpy(); t=q['t'].to_numpy(); del q; ds=lgb.Dataset(X,t,params=par,free_raw_data=True)
    print(name,X.shape,'missing per fact',{n:round(float(np.isnan(X[:,i]).mean()),5) for i,n in enumerate(['r_'+c for c in F]+R) if np.isnan(X[:,i]).any()},flush=True)
    for s in(7,8,9):
        t0=time.time(); m=lgb.train({**par,'seed':s},lgb.Dataset(X,t),300); m.save_model(f'{S}nb/{name}.{s}.txt'); print(name,s,f'{time.time()-t0:.0f}s',flush=True)
    del X,t
print('done')
