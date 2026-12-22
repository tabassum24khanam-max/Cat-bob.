# Marks every BUY/SELL call in all of Bob's logs (Apr-Dec 2026) against Yahoo hourly prices, net of nothing (raw) and by day.
import json,re,glob,subprocess,time,calendar,collections,os,sys
import numpy as np,pandas as pd
S='/tmp/claude-0/s/391231946240/scratchpad/'; R='/root/.claude/projects/-home-user-Cat-bob-/8934e593-0698-5bfb-80bd-148ce0af401b/tool-results/'
EV={}
for f in('bobdrive/events.json','up_events.json'):
    for e in json.load(open(S+f)): EV[e['id']]=e
C=[]; F=[]
for x in EV.values():
    d=x['data']; t=x['ts']/1000
    if x['type']=='trade_open': C.append((t,x['asset'],d['direction'],d.get('entry_price') or d.get('price'),d.get('confidence') or 0,'traded'))
    if x['type']=='shadow_decision' and d.get('direction') in('BUY','SELL'): C.append((t,x['asset'],d['direction'],d.get('price'),d.get('confidence') or 0,'shadow'))
    if x['type'] in('trade_flip','trade_close'): F.append((t,x['asset'],x['type'],d))
num=lambda s: float(s.replace(',',''))
seen={(round(c[0]),c[1]) for c in C}
txt=glob.glob('/root/.claude/uploads/8934e593-0698-5bfb-80bd-148ce0af401b/*.txt')+['/home/user/Cat-bob./test_data/2026-12-21/forensic/forensic_export.txt']+glob.glob(R+'mcp-Google_Drive-blob-*.txt')
for f in txt:
    for b in re.split(r'\n[─-]{80}\n(?=\[20)',open(f,errors='replace').read()):
        m=re.match(r'\[?(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d)\]\s+(TRADE_OPEN|SHADOW_DECISION)\s+\((\S+)\)',b)
        if not m: continue
        t=calendar.timegm(time.strptime(m[1],'%Y-%m-%d %H:%M:%S'))
        if m[2]=='TRADE_OPEN': q=re.search(r'OPENED (BUY|SELL) @ \$([\d,.]+)',b); k=re.search(r'Confidence: (\d+)',b); s='traded'; p=q and num(q[2])
        else: q=re.search(r'says (BUY|SELL)',b); p=re.search(r'price: ([\d.]+)',b); p=p and float(p[1]); k=re.search(r'says \w+ (\d+)%',b); s='shadow'
        if not q or not p or any((t+i,m[3]) in seen for i in(-1,0,1)): continue
        seen.add((t,m[3])); C.append((t,m[3],q[1],p,int(k[1]) if k else 0,s))
A=sorted({c[1] for c in C}); Y={'BTC':'BTC-USD','ETH':'ETH-USD','SOL':'SOL-USD','BNB':'BNB-USD','XRP':'XRP-USD','DOGE':'DOGE-USD'}; P={}
for a in A:
    f=S+f'yh_{a}.json'
    if not os.path.exists(f): subprocess.run(['curl','-s','-m','40','-A','Mozilla/5.0','-o',f,f'https://query1.finance.yahoo.com/v8/finance/chart/{Y.get(a,a)}?range=1y&interval=1h']); time.sleep(.4)
    try: r=json.load(open(f))['chart']['result'][0]; P[a]=pd.Series(r['indicators']['quote'][0]['close'],index=np.array(r['timestamp'])+3600).dropna()
    except Exception as e: print('no prices',a,e)
rows=[]
for t,a,d,p,k,s in C:
    if not p or a not in P: continue
    ix=P[a].index.values; v=P[a].values; now=np.searchsorted(ix,t,'right')-1
    o=dict(t=t,a=a,d=d,k=k,s=s,p=p,day=time.strftime('%m-%d',time.gmtime(t)),chk=abs(v[now]/p-1) if now>=0 else 9)
    for h in(1,4,24):
        i=np.searchsorted(ix,t+h*3600); o[f'm{h}']=(v[i]/p-1)*100 if i<len(ix) and ix[i]-t<(h+72)*3600 else np.nan
    rows.append(o)
D=pd.DataFrame(rows); n0=len(D); D=D[D.chk<.03].sort_values('t'); D['sg']=np.where(D.d=='BUY',1,-1); D['mon']=D.day.str[:2]
D.to_csv(S+'graded2.csv',index=False); json.dump(F,open(S+'flips.json','w'))
print(f'{n0} calls, {n0-len(D)} dropped (price mismatch), {D.day.nunique()} days, {A}')
