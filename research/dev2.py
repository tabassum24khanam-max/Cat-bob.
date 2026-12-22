from lib import *; import sys
D={s:load(s) for s in EQ+MA+CR}; S='2005-01-01'; what=sys.argv[1]
def allt(U,f): x=pd.concat([f(s,D[s]) for s in U]); return x[x.t0>=S]
def cl(b): return {k:float(v) for k,v in b.items()}
def tr(k,n=50,U=EQ+MA):
    return allt(U,lambda s,d:trades(s,d,(d.c>d.h.rolling(n).max().shift())&(d.c>d.s200),d.c<0,k,1,trail=True))
if what=='nbr':
    for n in(20,50,100):
        for k in(4.,5.,6.,8.):
            if (n,k)!=(50,5.): e,t=port(tr(k,n),D,start=S,cap=.2,maxpos=8); print('H3 brk',n,'trail',k,cl(pstat(e,t)))
if what=='idx':
    I=['SPY','QQQ','DIA','IWM','MDY']
    for th in(5,10,15):
        x=allt(I,lambda s,d:trades(s,d,(d.r2<th)&(d.c>d.s200),d.c>d.s5,3.,1,maxd=10)); e,t=port(x,D,start=S,cap=.33,maxpos=3); print('H1 index-only rsi2<',th,cl(pstat(e,t)))
        for a,b in(('2005','2010'),('2010','2016'),('2016','2022')): print('   ',a,b,stat(x[(x.t0>=a)&(x.t0<b)].ret))
if what=='rand':
    # same assets, same exits, RANDOM entry days while above/below nothing: is it only 'being long'?
    real=tr(5.); print('real',stat(real.ret)); up=[];an=[]
    for sd in range(12):
        g=np.random.default_rng(sd)
        a=allt(EQ+MA,lambda s,d:trades(s,d,g.random(len(d))<.02,d.c<0,5.,1,trail=True)); an.append(a.ret.mean()*100)
        b=allt(EQ+MA,lambda s,d:trades(s,d,(g.random(len(d))<.02)&(d.c>d.s200).values,d.c<0,5.,1,trail=True)); up.append(b.ret.mean()*100)
    print('random entry any day: net/trade % mean',np.mean(an).round(3),'range',np.min(an).round(2),np.max(an).round(2)); print('random entry only above sma200:',np.mean(up).round(3),np.min(up).round(2),np.max(up).round(2))
    for a,b in(('2005','2010'),('2010','2016'),('2016','2022')): print('  real',a,b,stat(real[(real.t0>=a)&(real.t0<b)].ret))
if what=='combo':
    I=['SPY','QQQ','DIA','IWM','MDY']
    h1=allt(I,lambda s,d:trades(s,d,(d.r2<10)&(d.c>d.s200),d.c>d.s5,3.,1,maxd=10)).assign(sys='dip'); h3=tr(5.).assign(sys='trend'); h4=allt(CR,lambda s,d:trades(s,d,d.c>d.s100,d.c<d.s100,4.,1,trail=True)).assign(sys='crypto')
    for nm,x in(('trend+crypto',[h3,h4]),('trend+dip',[h3,h1]),('all three',[h1,h3,h4])):
        e,t=port(pd.concat(x),D,start=S,cap=.15,maxpos=10); print(nm,cl(pstat(e,t))); print('   by system',{k:stat(g.ret) for k,g in t.groupby('sys')})
        if nm=='all three': print('   yearly %',{y:round((g.iloc[-1]/g.iloc[0]-1)*100,1) for y,g in e.groupby(e.index.year)})
