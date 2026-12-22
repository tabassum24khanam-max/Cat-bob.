// every button on Home, in a real browser, against a real local server
const {chromium}=require('playwright');(async()=>{const b=await chromium.launch(),p=await b.newPage({viewport:{width:390,height:844}});const er=[];let fails=0;p.on('pageerror',e=>er.push(e.message));p.on('dialog',d=>d.accept());
const T=async s=>(await p.textContent(s)).trim(),ok=(n,c,x='')=>{if(!c)fails++;console.log((c?'PASS ':'FAIL ')+n,x)};const H='http://127.0.0.1:8011',S='/tmp/claude-0/s/391231946240/scratchpad/';const J=u=>p.evaluate(async u=>{const r=await fetch(u);return r.ok?r.json():{code:r.status}},u),msg=re=>p.waitForFunction(r=>new RegExp(r).test(document.getElementById('msg').textContent),re,{timeout:110000});
await p.goto(H+'/home');await p.waitForFunction(()=>document.querySelectorAll('[data-sw]').length==2,null,{timeout:60000});await p.waitForTimeout(1500);
const s0=await J('/autotrader/status');ok('open trades restored',s0.open_positions.length==2,s0.heartbeat.equity);const c=await T('#v35 .cash');ok('cash-out number shown',/after fees/.test(c),c);
const want=s0.heartbeat.equity+s0.unrealized_pnl-(1000*.0012+4000*.0005);ok('cash-out number right',Math.abs(want-(+c.match(/\$([\d,]+)/)[1].replace(/,/g,'')))<3,want.toFixed(2));
await p.screenshot({path:S+'s_off.png',fullPage:true});
await p.click('#start');await msg('started');let a=await J('/autotrader/status');ok('START runs only the Safe bot',(await J('/carry/status')).enabled&&!a.enabled&&(await J('/v2o/autotrader/status')).code==503);
await p.click('[data-sw=v35]');await msg('V3.5 is ON');a=await J('/autotrader/status');ok('V3.5 on, balance and trades kept',a.enabled&&Math.abs(a.heartbeat.equity-s0.heartbeat.equity)<60&&a.open_positions.length>=1,a.heartbeat.equity+' '+a.open_positions.length);
await p.waitForTimeout(1500);await p.click('[data-sw=v2]');await msg('V2 is ON');ok('V2 on',(await J('/v2o/autotrader/status')).enabled);await p.waitForTimeout(2500);await p.screenshot({path:S+'s_on.png',fullPage:true});
await p.click('[data-sw=v2]');await msg('V2 is OFF');ok('V2 off alone, copy saved',(await J('/v2o/autotrader/status')).code==503&&(await J('/v2/last')).saved_at>0&&(await J('/autotrader/status')).enabled);
await p.waitForTimeout(1500);await p.click('[data-sw=v35]');await msg('V3.5 is OFF');ok('V3.5 off alone',!(await J('/autotrader/status')).enabled&&(await J('/carry/status')).enabled);
await p.click('#stop');await msg('Everything is stopped');ok('STOP ALL',!(await J('/carry/status')).enabled&&!(await J('/autotrader/status')).enabled);
await p.click('summary');await p.click('#aiOff');await msg('AI is blocked');ok('Block AI',(await J('/autotrader/status')).ai_mode=='off');
const[d]=await Promise.all([p.waitForEvent('download'),p.click('.dl')]);ok('download',d.suggestedFilename().endsWith('.zip'));
ok('no page errors',!er.length,er.join());ok('fits phone',await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await b.close();process.exit(fails)})().catch(e=>{console.log('FAIL crash',e.message.slice(0,300));process.exit(1)})
