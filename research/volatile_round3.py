import sys,numpy as np,pandas as pd,lib
# ROKU was in the plan but its price file could not be downloaded
U="TSLA NVDA AMD PLTR COIN MSTR SMCI HOOD MARA RIOT SOFI RIVN LCID NIO GME AMC PLUG SNAP CVNA UPST AFRM PTON BYND SPCE SHOP NFLX META MU ENPH".split()
for s in U: lib.RT[s]=.0020
def run(kind,a,b,D,lo,hi,rnd=None):
    o=[]
    for s,d in D.items():
        up=(d.c>d.s200); 
        if kind=='DIP': E=up&(d.r2<a); X=d.c>d.s5; k,tr,mx=b,False,10
        else: E=up&(d.c>d.h.rolling(a).max().shift()); X=pd.Series(False,index=d.index); k,tr,mx=3,True,9999
        if rnd is not None: E=up&(rnd.random(len(d))<max(E.sum()/max(up.sum(),1),.001))
        E=E&(d.index>=lo)&(d.index<hi)
        if len(d)>220: o.append(lib.trades(s,d,E,X,k,1,tr,mx))
    t=pd.concat(o); return t
def rep(n,t):
    q=lib.stat(t.ret); m=t.groupby(t.t0.dt.to_period('M')).ret.mean(); q['t_month']=round(m.mean()/m.std()*len(m)**.5,2); q['worst%']=round(t.ret.min()*100,1); print(n,q)
V=[('DIP',10,99),('DIP',5,99),('DIP',10,4),('DIP',5,4),('MOVE',50,0),('MOVE',20,0)]
if __name__=='__main__':
    if sys.argv[1]=='dev': end='2021-01-01'; lo,hi='2005-01-01',end; D={s:lib.load(s,end) for s in U}; D={s:d for s,d in D.items() if len(d)>220}; print(len(D),'stocks'); L=[V[int(sys.argv[2])]]
    else: lo,hi='2021-01-01','2027-01-01'; D={s:lib.load(s,None) for s in U}; L=[V[int(sys.argv[2])]]
    for v in L:
        t=run(*v,D,lo,hi); rep(str(v),t); g=[run(*v,D,lo,hi,np.random.default_rng(i)).ret for i in range(3)]
        print('    random days: net',[round(x.mean()*100,2) for x in g],'win',[round((x>0).mean()*100) for x in g])
        if sys.argv[1]!='dev': print(t.groupby(t.t0.dt.year).ret.agg(['count','mean',lambda x:(x>0).mean()]).round(3)); print(t.groupby('s').ret.agg(['count','mean']).round(3).T.to_string())
