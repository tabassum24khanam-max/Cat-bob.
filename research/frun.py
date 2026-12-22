import pickle,pandas as pd,numpy as np,sys
D=pickle.load(open('fund.pkl','rb')); COST=.004; CAP=1.5
def run(IN,OUT,a,b,cost=COST):
    R={};T=[]
    for c,d in D.items():
        ann=d.f.rolling(7).mean()*365; pos=np.zeros(len(d)); h=0; A=ann.values
        for i in range(len(d)-1):          # decide with data up to the end of day i, act at the OPEN of day i+1
            if not h and A[i]>IN: h=1
            elif h and A[i]<OUT: h=0
            pos[i+1]=h
        # held from open i to open i+1: spot leg minus perp leg plus that day's funding
        r=(d.so.shift(-1)/d.so-1)-(d.po.shift(-1)/d.po-1)+d.f; r=r.fillna(0).values; p=pos.copy(); m=(d.index>=a)&(d.index<b); p[~m]=0
        en=(p==1)&(np.r_[0,p[:-1]]==0); ex=(p==1)&(np.r_[p[1:],0]==0); x=p*r-en*cost/2-ex*cost/2; R[c]=pd.Series(x,index=d.index)[m]
        k=0
        for i in np.where(en)[0]: j=np.where(ex[i:])[0][0]+i; T.append((c,d.index[i],j-i+1,x[i:j+1].sum()))
    r=pd.DataFrame(R).fillna(0).sum(axis=1)/len(D)/CAP; e=(1+r).cumprod(); y=len(r)/365; t=pd.DataFrame(T,columns=['c','t','days','ret']); w=t.ret[t.ret>0]; l=t.ret[t.ret<=0]
    return dict(cagr=round((e.iloc[-1]**(1/y)-1)*100,2),sharpe=round(r.mean()/r.std()*365**.5,2),dd=round((1-e/e.cummax()).max()*100,2),n=len(t),win=round(len(w)/max(1,len(t))*100,1),avgW=round(w.mean()*100,2),avgL=round(l.mean()*100,2),pf=round(w.sum()/max(1e-9,-l.sum()),2),days=round(t.days.mean(),0),inmkt=round((pd.DataFrame(R).fillna(0)!=0).mean().mean()*100)),r,t
if __name__=='__main__':
    a,b=('2020-01-01','2024-01-01')
    for IN in(.05,.10,.20):
        for OUT in(0,.03): print('DEV IN',IN,'OUT',OUT,{k:float(v) for k,v in run(IN,OUT,a,b)[0].items()})
