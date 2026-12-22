import pandas as pd,numpy as np,glob,zipfile,io,sys
C="BTC ETH SOL BNB XRP DOGE ADA LINK AVAX LTC".split()
def rd(p):
    z=zipfile.ZipFile(p); b=z.read(z.namelist()[0]).decode(); return pd.read_csv(io.StringIO(b),header=None,skiprows=0 if b[0].isdigit() else 1)
def day(ts): ts=ts.astype('int64'); ts=np.where(ts>1e14,ts//1000,ts); return pd.to_datetime(ts,unit='ms').normalize()
def coin(c):
    F=pd.concat([rd(p) for p in sorted(glob.glob(f'b/F-{c}USDT-*'))]); f=pd.Series(F.iloc[:,-1].astype(float).values,index=day(F.iloc[:,0].astype('int64')-60000)).groupby(level=0).sum()
    g=lambda k:(lambda K:pd.DataFrame({'o':K.iloc[:,1].astype(float).values,'c':K.iloc[:,4].astype(float).values},index=day(K.iloc[:,0])))(pd.concat([rd(p) for p in sorted(glob.glob(f'b/{k}-{c}USDT-*'))]))
    s,p=g('S'),g('P'); d=pd.concat([s.o.rename('so'),p.o.rename('po'),f.rename('f')],axis=1).dropna(); return d[~d.index.duplicated()]
if __name__=='__main__':
    import pickle; D={c:coin(c) for c in C}; pickle.dump(D,open('fund.pkl','wb')); [print(c,len(d),d.index[0].date(),d.index[-1].date()) for c,d in D.items()]
