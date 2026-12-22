import json,re,glob,subprocess,time,numpy as np,pandas as pd,collections,os
E=json.load(open('up_events.json')); C=[]
for x in E:
    d=x['data']
    if x['type']=='trade_open': C.append((x['ts']/1000,x['asset'],d['direction'],d.get('entry_price') or d.get('price'),d.get('confidence') or 0,'traded'))
    if x['type']=='shadow_decision' and d.get('direction') in('BUY','SELL'): C.append((x['ts']/1000,x['asset'],d['direction'],d.get('price'),d.get('confidence') or 0,'shadow'))
# December calls only exist as text
seen=set()
import calendar
for f in glob.glob('/root/.claude/uploads/8934e593-0698-5bfb-80bd-148ce0af401b/*.txt')+['/home/user/Cat-bob./test_data/2026-12-21/forensic/forensic_export.txt']:
    for b in open(f,errors='replace').read().split('\n'+'-'*80+'\n['):
        m=re.match(r'(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d)\]  (TRADE_OPEN|SHADOW_DECISION)  \((\S+)\)',b)
        if not m or m[1]<'2026-12': continue
        t=calendar.timegm(time.strptime(m[1],'%Y-%m-%d %H:%M:%S'))
        if m[2]=='TRADE_OPEN': q=re.search(r'OPENED (BUY|SELL) @ \$([\d,.]+)',b); k=re.search(r'Confidence: (\d+)',b); s='traded'
        else: q=re.search(r'says (BUY|SELL)',b); p=re.search(r'price: ([\d.]+)',b); k=re.search(r'says \w+ (\d+)%',b); s='shadow'
        if not q: continue
        pr=float(q[2].replace(',','')) if s=='traded' else float(p[1]); key=(m[1],m[3],s)
        if key not in seen: seen.add(key); C.append((t,m[3],q[1],pr,int(k[1]) if k else 0,s))
A=sorted({c[1] for c in C}); print(len(C),'calls',A,collections.Counter(c[2] for c in C))
Y={'BTC':'BTC-USD','ETH':'ETH-USD','SOL':'SOL-USD','BNB':'BNB-USD','XRP':'XRP-USD','DOGE':'DOGE-USD'}; P={}
for a in A:
    f=f'yh_{a}.json'
    if not os.path.exists(f): subprocess.run(['curl','-s','-m','40','-A','Mozilla/5.0','-o',f,f'https://query1.finance.yahoo.com/v8/finance/chart/{Y.get(a,a)}?range=1y&interval=1h']); time.sleep(.5)
    r=json.load(open(f))['chart']['result'][0]; s=pd.Series(r['indicators']['quote'][0]['close'],index=np.array(r['timestamp'])+3600).dropna(); P[a]=s
R=[]
for t,a,d,p,k,s in C:
    if not p: continue
    ix=P[a].index.values; v=P[a].values; row=dict(t=t,a=a,d=d,k=k,s=s,day=time.strftime('%m-%d',time.gmtime(t)))
    now=np.searchsorted(ix,t,'right')-1; row['chk']=abs(v[now]/p-1) if now>=0 else 9
    for h in(1,4,24): 
        i=np.searchsorted(ix,t+h*3600); row[f'm{h}']=(v[i]/p-1)*100 if i<len(ix) and ix[i]-t<(h+72)*3600 else np.nan
    R.append(row)
R=pd.DataFrame(R); print('price check: median gap to Yahoo %',round(R.chk.median()*100,3),' >3% off:',(R.chk>.03).sum()); R=R[R.chk<.03]; R['sg']=np.where(R.d=='BUY',1,-1); cost=R.a.map(lambda a:.12 if a in Y else .05)
def show(n,g):
    o=[]
    for h in(1,4,24):
        x=(g.sg*g[f'm{h}']).dropna()
        if len(x)<8: continue
        dm=x.groupby(g.day).mean(); o.append(f"{h}h: right {100*(x>0).mean():.0f}% avg {x.mean():+.3f}% (t by day {dm.mean()/(dm.std()/len(dm)**.5+1e-9):+.1f})")
    print(f"{n:26s} n={len(g):4d} sell={100*(g.d=='SELL').mean():.0f}% | "+' | '.join(o))
show('ALL',R); [show(k,g) for k,g in R.groupby('s')]; [show('month '+k,g) for k,g in R.groupby(R.day.str[:2])]; [show('said '+k,g) for k,g in R.groupby('d')]
show('stocks',R[~R.a.isin(Y)]); show('crypto',R[R.a.isin(Y)])
for lo,hi in((0,55),(55,60),(60,65),(65,75),(75,101)): show(f'confidence {lo}-{hi-1}',R[(R.k>=lo)&(R.k<hi)])
for h in(1,4,24): m=R[f'm{h}'].dropna(); print(f'{h}h always-SELL would be right {100*(m<0).mean():.0f}% avg {-m.mean():+.3f}% ; always-BUY right {100*(m>0).mean():.0f}%')
g=np.random.default_rng(0)
for h in(1,4,24):
    # does WHICH moment/asset it says SELL matter? shuffle its calls inside each asset
    x=R.dropna(subset=[f'm{h}']); real=(x.sg*x[f'm{h}']).mean(); z=[(x.groupby('a').sg.transform(lambda s:g.permutation(s.values))*x[f'm{h}']).mean() for _ in range(1000)]; print(f'{h}h real {real:+.3f}% vs its own calls shuffled {np.mean(z):+.3f}% ; luck chance {np.mean(np.array(z)>=real):.2f}')
R.to_csv('graded.csv',index=False)
