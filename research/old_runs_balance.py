import json,time,collections,numpy as np,pandas as pd,bisect
S='/tmp/claude-0/s/391231946240/scratchpad/'; EV={}
for f in('bobdrive/events.json','up_events.json'):
    for e in json.load(open(S+f)): EV[e['id']]=e
E=sorted(EV.values(),key=lambda e:e['ts']); CR={'BTC','ETH','SOL','BNB','XRP','DOGE'}
tf=lambda t:time.strftime('%m-%d %H:%M',time.gmtime(t/1000))
print([ (k,v) for k,v in next(e for e in E if e['type']=='cycle_end')['data'].items()][:14])
# runs: split when cycle number resets
runs=[];cur=None
for e in E:
    if e['type']=='cycle_start':
        n=e['data']['cycle_number']; q=e['data'].get('equity_before')
        if cur is None or n<cur['n'] or n==1: cur=dict(t0=e['ts'],n=n,q0=q,ev=[],eq=[]); runs.append(cur)
        cur['n']=n; cur['q1']=q; cur['t1']=e['ts']; cur['eq'].append(q); cur['size']=e['data'].get('trade_size_usd')
    if cur: cur['ev'].append(e)
tot=collections.Counter()
for r in runs:
    o=[e for e in r['ev'] if e['type']=='trade_open' and e['ts']<=r['t1']]; f=[e for e in r['ev'] if e['type']=='trade_flip' and e['ts']<=r['t1']]
    if len(o)<8: continue
    fp=sum(e['data'].get('closed_pnl') or 0 for e in f); ch=r['q1']-r['q0']; vol=sum(e['data'].get('size_usd') or 0 for e in o); cost=sum((e['data'].get('size_usd') or 0)*(.0012 if e['asset'] in CR else .0005) for e in o)
    print(tf(r['t0']),'->',tf(r['t1']),f"opens {len(o)} AI-closed {len(f)} | AI-closed pnl {fp:+.0f} | account change {ch:+.0f} | so everything else {ch-fp:+.0f} | traded ${vol:,.0f} = {100*ch/max(vol,1):+.3f}% per $ | fair costs {cost:.0f}")
    tot.update(o=len(o),f=len(f),pct_n=0); tot['w']+=1
    tot['chg_pct']+=100*ch/max(vol,1)*len(o)
print(tot, 'avg % per trade weighted',tot['chg_pct']/tot['o'])
print('--- were fees counted in recorded profits?')
sz={}
G=collections.defaultdict(list)
for e in E:
    d=e['data']
    if e['type']=='trade_open': sz[e['asset']]=d.get('size_usd')
    if e['type']=='trade_flip' and sz.get(e['asset']) and d.get('old_entry'):
        s=1 if d['old_direction']=='BUY' else -1; gr=s*(d['flip_at_price']/d['old_entry']-1)*100; G[tf(e['ts'])[:2]].append(gr-(d['closed_pnl'] or 0)/sz[e['asset']]*100)
for m,v in G.items(): print(m,len(v),'median hidden cost %',round(float(np.median(v)),4))
R=[r for r in runs if len([e for e in r['ev'] if e['type']=='trade_open' and e['ts']<=r['t1']])>=8 and tf(r['t0'])[:2]!='04']
A=B=C=0;w=n=0
for r in R:
    o=[e for e in r['ev'] if e['type']=='trade_open' and e['ts']<=r['t1']]; f=[e for e in r['ev'] if e['type']=='trade_flip' and e['ts']<=r['t1']]
    A+=sum(e['data'].get('closed_pnl') or 0 for e in f); B+=r['q1']-r['q0']; n+=len(f); w+=sum((e['data'].get('closed_pnl') or 0)>0 for e in f)
    C+=sum((e['data'].get('size_usd') or 0)*(.0012 if e['asset'] in CR else .0005) for e in o if tf(e['ts'])[:2] in('05','06'))
print('May-July runs',len(R),'AI-closed pnl',round(A),'wins',w,'of',n,'| account change',round(B),'| rest',round(B-A),'| fees never counted May-Jun',round(C))
