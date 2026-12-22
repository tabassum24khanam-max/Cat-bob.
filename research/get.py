import json,sys,time,subprocess,concurrent.futures as cf,os,pandas as pd,numpy as np
ETF="SPY QQQ IWM DIA MDY EFA EEM EWJ EWG EWU EWZ FXI INDA XLK XLF XLE XLV XLI XLP XLY XLU XLB XLRE SMH IBB XBI KRE XHB XOP GDX TLT IEF SHY LQD HYG TIP GLD SLV USO DBC UUP VNQ".split()
CR="BTC-USD ETH-USD".split()
def get(s):
    p=f'd/{s}.csv'
    if os.path.exists(p): return s,'have'
    for k in range(4):
        r=subprocess.run(['curl','-s','-m','40','-A','Mozilla/5.0',f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=0&period2=1797900000&interval=1d&events=div'],capture_output=True,text=True)
        try:
            j=json.loads(r.stdout)['chart']['result'][0]; q=j['indicators']['quote'][0]; a=j['indicators']['adjclose'][0]['adjclose']
            df=pd.DataFrame({'t':pd.to_datetime(np.array(j['timestamp'])+j['meta'].get('gmtoffset',0),unit='s').normalize(),'o':q['open'],'h':q['high'],'l':q['low'],'c':q['close'],'v':q['volume'],'a':a}).dropna().drop_duplicates('t')
            f=df.a/df.c
            for x in 'ohlc': df[x]=df[x]*f
            df.drop(columns='a').to_csv(p,index=False); return s,f'{len(df)} {df.t.iloc[0].date()} {df.t.iloc[-1].date()}'
        except Exception as e: time.sleep(3*(k+1)); err=str(e)[:60]
    return s,'FAIL '+err
with cf.ThreadPoolExecutor(4) as ex:
    for s,m in ex.map(get,ETF+CR): print(s,m)
