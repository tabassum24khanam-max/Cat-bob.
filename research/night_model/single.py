import sys; from acct import *; import drep2,re,pickle
src=open(S+'day/kinds.py').read(); OLD=re.search(r"OLD='([^']+)'",src).group(1).split(); R=pickle.load(open(S+'yd/bars.pkl','rb')); ETF={a for a,r in R.items() if r['meta'].get('instrumentType')!='EQUITY'}|set(OLD)
nm={a:(r['meta'].get('longName') or '') for a,r in R.items() if a in ETF}
ONE={a for a,n in nm.items() if re.search(r'Tradr|Defiance Daily Target|GraniteShares \dx|T-Rex|Leverage Shares|YieldMax|Daily [A-Za-z]{2,5} (Bull|Bear) \dX|CRCL|1.5x|KraneShares 2x|Corgi|Themes|REX ',n,re.I) and not re.search('Bitcoin|Ether|Gold|Oil|MSCI|FTSE|S&P',n)}
if __name__=='__main__':
    print(len(ONE),sorted(ONE)[:200])
    def bk(q,K=5,w='eq',extra=0.):
        q=q.copy(); q['pc']=.0004+.01/q.O1+extra; s=q[q.dn>-.095]; n=q.groupby('d').p.transform('size'); u=q[(q.groupby('d').p.rank(ascending=False,method='first')<=K)&(n>=2*K)]; d=s[s.groupby('d').p.rank(method='first')<=K]; d=d[d.d.isin(u.d)]
        if w=='eq': return ((u.y-u.pc).groupby(u.d).mean()+(-d.y-d.pc).groupby(d.d).mean())/2
        f=lambda z,g:(g/z.sw).groupby(z.d).sum()/(1/z.sw).groupby(z.d).sum(); return (f(u,u.y-u.pc)+f(d,-d.y-d.pc))/2
    for a,b in((2009,2014),(2015,2022),(2023,2026)):
        q=drep2.dload('dl',[7],a,b); q=q[q.ticker.isin(ETF)]; print(a,b)
        show(bk(q),' all funds 5 and 5'); show(bk(q[~q.ticker.isin(ONE)]),' no one-company funds'); show(bk(q[~q.ticker.isin(ONE)],w='iv'),' no one-company funds, less money in wild ones'); show(bk(q[~q.ticker.isin(ONE)],10,w='iv'),' the same, 10 and 10')
        if a==2023: show(bk(q[q.ticker.isin(ONE)],3),' only one-company funds, 3 and 3')
