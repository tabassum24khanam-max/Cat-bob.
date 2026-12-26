// The lock in real browsers, on a local server whose key is a made-up one.
// Usage: BASE=http://127.0.0.1:8012 KEY=<test key> node research/test_lock_browser.js [folder for pictures]
const {chromium, devices} = require('playwright'), fs = require('fs'), os = require('os'), path = require('path');
const BASE = process.env.BASE, KEY = process.env.KEY, LINK = `${BASE}/in#${KEY}`, pics = process.argv[2];
let bad = 0; const ok = (name, good, note = '') => { if (!good) bad++; console.log(good ? 'PASS' : 'FAIL', name, good ? '' : note); };
const text = p => p.evaluate(() => document.body.innerText), shot = async (p, n) => pics && p.screenshot({path: `${pics}/${n}.png`});
const home = async p => { await p.waitForURL('**/home', {timeout: 15000}); await p.waitForFunction(() => /V3\.5/.test(document.body.innerText) && !document.getElementById('lock').hidden, null, {timeout: 15000}); };
(async () => {
  const b = await chromium.launch(), dir = fs.mkdtempSync(path.join(os.tmpdir(), 'laptop-'));
  const stranger = await b.newContext(), s = await stranger.newPage();
  await s.goto(BASE + '/home'); await s.waitForTimeout(1500);
  ok('open: a stranger still sees the app, but nothing about the lock', /V3\.5/.test(await text(s)) && !await s.isVisible('#lock'));

  const phone = await b.newContext({...devices['Pixel 7'], permissions: ['clipboard-read', 'clipboard-write']}), p = await phone.newPage(); p.on('dialog', d => d.accept());
  await p.goto(LINK); await home(p); ok('PHONE: one tap on the link and the home page is there', true);
  ok('the key is not left in the address bar', !p.url().includes(KEY)); ok('the phone is told the app is still open', /still open for everybody/.test(await p.innerText('#lock')));
  await p.click('[data-lock=copy]'); await p.waitForTimeout(300); ok('the link can be copied again', await p.evaluate(() => navigator.clipboard.readText()) === LINK); await shot(p, 'phone_open');

  let laptop = await chromium.launchPersistentContext(dir, {userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/140'}), l = await laptop.newPage();
  await l.goto(LINK); await home(l); ok('LAPTOP: the link opened once', true); await laptop.close();

  await p.click('[data-lock=shut]'); await p.waitForFunction(() => /^Locked\./.test(document.getElementById('lock').innerText), null, {timeout: 8000}); ok('the phone shuts the app', true); await shot(p, 'phone_shut');
  await s.waitForFunction(() => document.title === 'Locked', null, {timeout: 25000}); ok('STRANGER: the open page turns into the lock page by itself', !/V3\.5|\$/.test(await text(s))); await shot(s, 'stranger');
  for (const u of ['/', '/home', '/bot', '/bot2', '/v2o/bot', '/export/all.zip', '/docs']) { const r = await s.goto(BASE + u); ok(`STRANGER: ${u} is locked`, r.status() === 401 && await s.title() === 'Locked'); }
  await s.fill('#k', 'hello'); await s.click('button'); await s.waitForFunction(() => /wrong or old/.test(document.body.innerText), null, {timeout: 5000}); ok('STRANGER: a guess does not open', true);

  await p.reload(); await home(p); ok('PHONE: still in after a reload', true);
  laptop = await chromium.launchPersistentContext(dir, {userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/140'}); l = await laptop.newPage();
  await l.goto(BASE + '/home'); await home(l); ok('CLAUDE IN CHROME (the laptop browser, closed and started again): in, without the link', true);
  const l2 = await laptop.newPage(); let r = await l2.goto(BASE + '/bot'); ok('CLAUDE IN CHROME: a new tab with the V3.5 page is in', r.status() === 200 && await l2.title() !== 'Locked');
  const st = await l.evaluate(async () => (await fetch('/carry/stop', {method: 'POST'})).status); ok('CLAUDE IN CHROME: buttons work', st === 200, st);

  const cloud = await b.newContext(), c = await cloud.newPage(); await c.goto(BASE + '/bot'); ok('CLOUD BROWSER of a Claude: locked before the link', await c.title() === 'Locked');
  await c.goto(LINK); await home(c); ok('CLOUD BROWSER: in with the link', true);
  const box = await (await b.newContext()).newPage(); await box.goto(BASE + '/bot'); await box.fill('#k', LINK); await box.click('button'); await box.waitForFunction(() => document.title !== 'Locked', null, {timeout: 8000}); ok('a new device can paste the link, and lands on the page it wanted', new URL(box.url()).pathname === '/bot');
  const head = await b.newContext({extraHTTPHeaders: {'x-app-key': KEY}}), h = await head.newPage(); r = await h.goto(BASE + '/home'); ok('CLAUDE CHAT with the header: in', r.status() === 200 && !(await h.isVisible('#lock')));

  await p.click('[data-lock=open]'); await p.waitForFunction(() => /still open/.test(document.getElementById('lock').innerText), null, {timeout: 8000}); r = await s.goto(BASE + '/home'); ok('the phone takes the lock off again', r.status() === 200);
  await laptop.close(); await b.close(); console.log(bad ? `${bad} FAIL` : 'ALL OK'); process.exit(bad ? 1 : 0);
})().catch(e => { console.log('FAIL crashed:', e.message.slice(0, 600)); process.exit(1); });
