import sys; from acct import *
def dload(D,seeds,a,b):
    q=pl.read_parquet(S+'day/day2.parquet',columns=['ticker','d','y','yc','ylate','O1','adv0','dn','sw']).filter((pl.col('d')>=dt.date(a,1,1))&(pl.col('d')<=dt.date(b,12,31)))
    q=q.with_columns(p=pl.Series(np.concatenate([np.mean([np.load(f'{S}day/{D}/p.{s}.{Y}.npy') for s in seeds],axis=0) for Y in range(a,b+1)]))).to_pandas(); q['d']=pd.to_datetime(q.d); return q
def book(q,N=20,y='y',cost=.0004,com=.01,extra=0.):
    pc=cost+com/q.O1+extra; r=q.groupby('d').p.rank(ascending=False,method='first'); t=q[r<=N]; s=q[q.dn>-.095]; b=s[s.groupby('d').p.rank(method='first')<=N]; up=((t[y].fillna(0)-pc[t.index])/N).groupby(t.d).sum(); dn=((-b[y].fillna(0)-pc[b.index])/N).groupby(b.d).sum(); return up,dn
if __name__=='__main__':
    D,sd,a,b=sys.argv[1],[int(v) for v in sys.argv[2].split(',')],int(sys.argv[3]),int(sys.argv[4]); q=dload(D,sd,a,b)
    u,d=book(q); show(u,D+' best 20 up'); show(d,'worst 20 down'); show((u+d)/2,'half and half'); u,d=book(q,extra=.0005); show((u+d)/2,'half and half, 0.05% more cost'); u,d=book(q,y='yc'); show((u+d)/2,'half and half, out at the close'); u,d=book(q,y='ylate'); show((u+d)/2,'half and half, bought at 10:30, out at the close'); l=q[q.adv0>=2e8]; u,d=book(l); show((u+d)/2,'only names over $200M a day'); u,d=book(q,10); show((u+d)/2,'10 and 10')
