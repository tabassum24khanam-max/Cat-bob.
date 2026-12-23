"""offline tests: market gate, honest counts, frozen save fix, carry maths, exam rules, export"""
import sys,os,json,time,asyncio,tempfile,subprocess,zipfile
B=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'backend'); sys.path.insert(0,B); os.chdir(B); tmp=tempfile.mkdtemp()
import trade_ledger as L; L.STORAGE_DIR=tmp; L.LEDGER_DIR=tmp+'/trades'; L.USAGE_DIR=tmp+'/u'
import trading_engine as T, carry_bot as C, exam as X, forensic_log as F, export_pack as E
C.STATE_FILE=tmp+'/c.json'; X.FILE=tmp+'/x.json'; F._JSONL=tmp+'/f.jsonl'
ok=lambda n,c:print(('PASS ' if c else 'FAIL ')+n)
async def main():
    e=T.TradingEngine('v35'); await e.open_position('SPY','BUY',100,1000,stop_loss_pct=1); 
    async def px(a): return {'price':90.}
    T.MARKET_OPEN=lambda a:False
    for _ in range(3): await e.check_all_positions(px)
    ok('stock stop does not fill while market shut',len(e.get_positions('open'))==1)
    T.MARKET_OPEN=lambda a:True
    for _ in range(3): await e.check_all_positions(px)
    ok('stop fills once open',len(e.get_positions('open'))==0); ok('all-time returns from ledger',len(L.returns('v35'))==1 and L.stats()['v35']['avg_loss_pct']<-9)
    # carry: 18%/yr fees for 10 days with price doubling, then negative
    now=time.time(); D=86400; ev=lambda t,r:[(int((t-i*D/3)*1000),r) for i in range(40)]
    C.S.update(enabled=True,equity=100000.); r=.18/365/3
    n=C.step({'BTC':{'spot':100.,'perp':100.,'events':ev(now,r)}},now); p=C.S['positions']['BTC']; size=p['size']; ok('carry opens',n and abs(size-6666.67)<.01)
    C.step({'BTC':{'spot':200.,'perp':200.,'events':ev(now+10*D,r)}},now+10*D); ok('carry collects 30 fees exactly once, price move cancels',abs(p['fees']-30*r*size)<1e-6 and abs(C.value(p)-(30*r*size-size*.002))<1e-6)
    C.step({'BTC':{'spot':200.,'perp':200.,'events':ev(now+10*D,r)}},now+10*D); ok('no double counting',abs(p['fees']-30*r*size)<1e-6)
    C.step({'BTC':{'spot':200.,'perp':200.,'events':ev(now+20*D,-r)}},now+20*D); exp=30*r*size-30*r*size-size*.004
    ok('carry closes when fee <0, pnl exact',not C.S['positions'] and abs(C.S['equity']-100000-exp)<.01 and L.returns('carry')); 
    many={f'K{i}':{'spot':1.,'perp':1.,'events':ev(now,(.10+.01*i)/365/3)} for i in range(20)}; n=C.step(many,now); got=set(C.S['positions'])
    ok('carry: ten best payers only, none under 15% a year',got=={f'K{i}' for i in range(10,20)} and len(n)==10)
    C.step({'NEW':{'spot':1.,'perp':1.,'events':ev(now,.9/365/3)[:9]}},now); ok('carry: full means full','NEW' not in C.S['positions'])
    C.S['positions'].clear(); C.step({'NEW':{'spot':1.,'perp':1.,'events':ev(now,.9/365/3)[:9]}},now); ok('carry: a coin with less than 7 days of fees must wait',not C.S['positions'])
    C.step({'K19':many['K19']},now); e0=C.S['equity']; C.step({},now+2*D); a=len(C.S['positions']); C.step({},now+4*D); ok('carry: a coin taken off the exchange is closed after 3 days',a==1 and not C.S['positions'] and abs(C.S['equity']-e0+C.ROUND_TRIP*e0/15)<1)
    C.S['enabled']=False; ok('stopped carry opens nothing',not C.step({'ETH':{'spot':1.,'perp':1.,'events':ev(now,1.)}},now))
    C.save(); C.S['equity']=1; C.load(); ok('carry memory survives restart',C.S['equity']>9e4)
    P={'v':100.}
    async def fp(a): return {'price':P['v']}
    async def fc(a,i,n): return [{'close':90+j*.1} for j in range(n)]
    X.note_bot('BTC','SELL',60)
    r1=await X.submit([{'asset':'BTC','side':'UP','conf':60,'why':'x','t':5,'entry':1},{'asset':'HACK','side':'UP'},{'asset':'BTC','side':'DOWN'}],fp,fc); ok('exam saves one, refuses junk and repeats',r1['saved']==['BTC'] and len(r1['refused'])==2 and len(X.ROWS)==5 and X.ROWS[0]['entry']==100.)
    ok('second call same day refused',not (await X.submit([{'asset':'BTC','side':'DOWN'}],fp,fc))['saved']); ok('nothing marked early',await X.mark_due(fp)==0)
    for q in X.ROWS: q['due']=0
    P['v']=101.; await X.mark_due(fp); R=X.report(); ok('exam marks: claude right, bot wrong, costs in',R['claude']['avg_pct']==.88 and R['bot']['avg_pct']==-1.12 and R['up']['right_pct']==100)
    X.ROWS=[]; X.load(); ok('exam survives restart',len(X.ROWS)==5)
    for i in range(12000): F.log_event_simple('sentry_news','BTC','x'*600)
    z=E.build_zip(); Z=zipfile.ZipFile(z); parts=[i for i in Z.infolist() if i.filename.startswith('reasoning')]; ok(f'export: {len(parts)} parts, all <1MB, summary+csv',len(parts)>=2 and max(i.file_size for i in parts)<1e6 and b'carry' in Z.read('summary.txt') and b'pnl_pct_net' in Z.read('trades.csv'))
asyncio.run(main())
code="import json,numpy as np;print(json.dumps({'a':np.bool_(True),'b':np.float64(1.5),'c':np.int64(3),'d':np.array([1,2])}))"
r=lambda env:subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env={**os.environ,**env}); a=r({}); b=r({'PYTHONPATH':B+'/frozen_guard'})
ok('V2 save bug reproduced without fix',a.returncode!=0); ok('V2 save works with outside fix',b.stdout.strip().endswith('{"a": true, "b": 1.5, "c": 3, "d": [1, 2]}'))
