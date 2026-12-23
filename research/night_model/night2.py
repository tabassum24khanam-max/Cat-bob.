# full table: every stock-evening, with the TRUE next morning (late openings, crashes and vanished stocks included). yt = next first price against tonight's close
import polars as pl,numpy as np,glob,os,gc,sys
S=os.environ.get('LAB','lab/'); ALL=[]; f32=pl.Float32; o=lambda e: e.over('life'); tk=lambda e: e.shift(-1).over('ticker')
F=[f for f in sorted(glob.glob(S+'om/f/*.parquet')) if '2003-01'<=os.path.basename(f)[:7]<='2026-03']
for part in range(5):
    P=pl.col('ticker').hash(3)%5==part
    x=pl.scan_parquet(S+'day/panel.parquet').filter(P).select(['ticker','d','life','op','c1','c5','cl','hi','lo','p1550','p1551','O12','dvol','spl','r','gap','odd','vol','f']).collect()
    v=pl.concat([pl.scan_parquet(f).filter(P).select(['ticker','d','V12','O0','O1','O2','O3','O4','O5']).collect() for f in F]).unique(['ticker','d']); x=x.join(v,on=['ticker','d'],how='left'); del v; gc.collect()
    bad=(pl.col('gap')>7)|pl.col('odd')
    x=x.sort('ticker','d').with_columns(fo=pl.coalesce('op','O0','O1','O2','O3','O4','O5','cl'))
    x=x.with_columns(days=(tk(pl.col('d'))-pl.col('d')).dt.total_days(),nfo=tk(pl.col('fo')),nc1=tk(pl.col('c1')),ndv=tk(pl.col('dvol')),nsp=tk(pl.col('spl')),nodd=tk(pl.col('odd')),late=tk(pl.col('op')).is_null())
    x=x.sort('life','d').with_columns(nig=(pl.col('r')*pl.col('spl')-1),day=pl.col('cl')/pl.col('op')-1,p50=pl.coalesce('p1550','p1551','cl')).with_columns(nig=pl.when(bad|(pl.col('nig')>3)).then(None).otherwise('nig'),day=pl.when(pl.col('day').abs()>.8).then(None).otherwise('day'),tod=pl.col('p50')/pl.col('op')-1,lh=pl.col('p50')/pl.coalesce('O12','p50')-1,v1530=pl.col('vol')-pl.col('V12').fill_null(0),ac=pl.col('cl')*pl.col('f'),a50=pl.col('p50')*pl.col('f'))
    x=x.with_columns(adv0=o(pl.col('dvol').rolling_mean(20,min_samples=15).shift(1)),
      *[o(pl.col('nig').rolling_mean(n,min_samples=int(n*.8))).cast(f32).alias(f'n{n}') for n in(5,20,60,120)],*[o(pl.col('day').rolling_mean(n,min_samples=int(n*.8)).shift(1)).cast(f32).alias(f'd{n}') for n in(5,20,60)],
      *[(pl.col('a50')/o(pl.col('ac').shift(n))-1).cast(f32).alias(f'g{n}') for n in(5,20,60,250)],sw=o((pl.col('ac')/o(pl.col('ac').shift(1))-1).rolling_std(20,min_samples=15).shift(1)).cast(f32),sn=o(pl.col('nig').rolling_std(60,min_samples=48)).cast(f32),
      vr=(pl.col('v1530')/o(pl.col('v1530').rolling_mean(20,min_samples=15).shift(1))*o(pl.col('f').rolling_mean(20,min_samples=15).shift(1))/pl.col('f')).cast(f32),hh=(pl.col('a50')/o((pl.col('hi')*pl.col('f')).rolling_max(250,min_samples=60).shift(1))).cast(f32))
    x=x.with_columns(y=o(pl.col('nig').shift(-1)),yt=pl.when((pl.col('days')<=7)&(pl.col('nfo')*pl.col('nsp')/pl.col('cl')).is_between(.05,4)).then(pl.col('nfo')*pl.col('nsp')/pl.col('cl')-1),y31=pl.when((pl.col('days')<=7)&(pl.col('nfo')*pl.col('nsp')/pl.col('cl')).is_between(.05,4)).then(pl.coalesce('nc1','nfo')*pl.col('nsp')/pl.coalesce('p1551','cl')-1))
    q=x.filter((pl.col('adv0')>=5e7)&(pl.col('p50')>=5)&pl.col('n60').is_finite()).with_columns(z=pl.col('n60')/pl.col('sn'),px=pl.col('p50').log(),la=pl.col('adv0').log(),wd=pl.col('d').dt.weekday(),ln=pl.col('nig'))
    K=['ticker','d','y','yt','y31','nsp','days','cl','adv0','n5','n20','n60','n120','d5','d20','d60','g5','g20','g60','g250','sw','sn','vr','hh','z','px','la','wd','ln','tod','lh','nodd','late']
    ALL.append(q.select(K).with_columns([pl.col(c).cast(f32) for c in K[2:27]+K[28:31]])); del x,q; gc.collect()
q=pl.concat(ALL).sort('d','ticker'); q.write_parquet(S+'day/night2.parquet',compression='zstd'); print(len(q),'without old y',q.filter(pl.col('y').is_null()|~pl.col('y').is_finite()).height,'still without true y',q.filter(pl.col('yt').is_null()).height); u=q.filter((pl.col('y').is_null()|~pl.col('y').is_finite())&pl.col('yt').is_not_null()); print('found again: mean',u['yt'].mean(),'late openings mean',u.filter(~pl.col('nodd').fill_null(False))['yt'].mean(),'n',u.filter(~pl.col('nodd').fill_null(False)).height)
