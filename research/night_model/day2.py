# full table for the daytime model: decided on the last price before 10:00, bought at the first price after 10:00, out at 15:50 (y) or at the close (yc). Nothing dropped.
import polars as pl,numpy as np,glob,os,gc
S=os.environ.get('LAB','lab/'); ALL=[]; f32=pl.Float32; o=lambda e: e.over('life')
F=[f for f in sorted(glob.glob(S+'om/f/*.parquet')) if '2003-01'<=os.path.basename(f)[:7]<='2026-03']
for part in range(5):
    P=pl.col('ticker').hash(3)%5==part
    x=pl.scan_parquet(S+'day/panel.parquet').filter(P).select(['ticker','d','life','op','c5','c15','O1','V0','cl','hi','lo','p1550','dvol','spl','r','gap','odd','vol','f']).collect()
    v=pl.concat([pl.scan_parquet(f).filter(P).select(['ticker','d','C0','O2']).collect() for f in F]).unique(['ticker','d']); x=x.join(v,on=['ticker','d'],how='left'); del v; gc.collect(); bad=(pl.col('gap')>7)|pl.col('odd')
    x=x.sort('life','d').with_columns(nig=(pl.col('r')*pl.col('spl')-1),day=pl.col('cl')/pl.col('op')-1).with_columns(nig=pl.when(bad|(pl.col('nig')>3)).then(None).otherwise('nig'),day=pl.when(pl.col('day').abs()>.8).then(None).otherwise('day'),ac=pl.col('cl')*pl.col('f'),a10=pl.col('C0')*pl.col('f'))
    x=x.with_columns(adv0=o(pl.col('dvol').rolling_mean(20,min_samples=15).shift(1)),y1=o(pl.col('day').shift(1)).cast(f32),
      *[o(pl.col('nig').rolling_mean(n,min_samples=int(n*.8))).cast(f32).alias(f'n{n}') for n in(5,20,60)],*[o(pl.col('day').rolling_mean(n,min_samples=int(n*.8)).shift(1)).cast(f32).alias(f'd{n}') for n in(5,20,60)],
      *[(o(pl.col('ac').shift(1))/o(pl.col('ac').shift(n+1))-1).cast(f32).alias(f'g{n}') for n in(5,20,60,250)],sw=o((pl.col('ac')/o(pl.col('ac').shift(1))-1).rolling_std(20,min_samples=15).shift(1)).cast(f32),sd=o(pl.col('day').rolling_std(60,min_samples=48).shift(1)).cast(f32),
      vr=(pl.col('V0')/o(pl.col('vol').rolling_mean(20,min_samples=15).shift(1))*o(pl.col('f').rolling_mean(20,min_samples=15).shift(1))/pl.col('f')).cast(f32),hh=(pl.col('a10')/o((pl.col('hi')*pl.col('f')).rolling_max(250,min_samples=60).shift(1))).cast(f32),
      m5=(pl.col('c5')/pl.col('op')-1).cast(f32),m15=(pl.col('c15')/pl.col('op')-1).cast(f32),m30=(pl.col('C0')/pl.col('op')-1).cast(f32),dn=(pl.col('a10')/o(pl.col('ac').shift(1))-1).cast(f32),ln=pl.col('nig').cast(f32),y=(pl.coalesce('p1550','cl')/pl.col('O1')-1).clip(-.99,5),yc=(pl.col('cl')/pl.col('O1')-1).clip(-.99,5),ylate=(pl.col('cl')/pl.col('O2')-1).clip(-.99,5))
    q=x.filter((pl.col('adv0')>=5e7)&(pl.col('C0')>=5)&pl.col('n60').is_finite()&pl.col('y').is_finite()).with_columns(z=pl.col('d60')/pl.col('sd'),px=pl.col('C0').log(),la=pl.col('adv0').log(),wd=pl.col('d').dt.weekday())
    K=['ticker','d','y','yc','ylate','O1','adv0','dn','n5','n20','n60','d5','d20','d60','y1','g5','g20','g60','g250','sw','sd','vr','hh','z','px','la','wd','ln','m5','m15','m30']; ALL.append(q.select(K).with_columns([pl.col(c).cast(f32) for c in K[2:] if c!='wd'])); del x,q; gc.collect()
q=pl.concat(ALL).sort('d','ticker'); q.write_parquet(S+'day/day2.parquet',compression='zstd'); print(len(q),q['d'].min(),q['d'].max(),'moves over 80%:',q.filter(pl.col('y')>.8).height,'under -80%',q.filter(pl.col('y')<-.8).height)
