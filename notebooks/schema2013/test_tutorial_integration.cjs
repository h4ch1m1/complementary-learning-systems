/* Integration checks for the user's tutorial, independent of the earlier result explorer. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const root=path.resolve(__dirname,'../..'),out=path.join(root,'outputs/schema2013/tutorial_integration');
const url=pathToFileURL(path.join(root,'website/schema_consistent_learning.html')).href;
(async()=>{
 fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[],checks=[];
  page.on('pageerror',e=>errors.push(e.message));
  const slider=async(id,value)=>page.locator('#'+id).evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},String(value));
  const route=async hash=>{await page.evaluate(h=>location.hash=h,hash);await page.waitForTimeout(120);};
  await page.goto(url+'#introduction');await page.waitForTimeout(200);
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator('.paper-chapter').count(),4);
  assert.equal(await page.locator('.view-section.active').getAttribute('id'),'introduction');
  assert.equal(await page.evaluate(()=>tseState.playing),false);
  for(const s of ['0','1','2'])await page.click(`[data-stage="${s}"]`);
  await page.click('#tse-play-btn');await page.waitForTimeout(200);assert.ok(await page.evaluate(()=>tseState.phase>0));
  await page.click('#tse-play-btn');await page.click('#tse-reset-btn');
  await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:path.join(out,'introduction-desktop.png'),fullPage:true});
  await page.click('#goto-model-btn');await page.waitForTimeout(150);
  assert.equal(new URL(page.url()).hash,'#model');
  assert.equal(await page.evaluate(()=>MODEL_DATA.output_units.length),36);
  assert.ok(await page.locator('#probe-attr-grid > *').count()>0);
  await page.locator('#probe-item-btns button').nth(7).click();
  await page.locator('#probe-rel-btns button').nth(2).click();
  assert.ok((await page.textContent('#probe-readout')).toLowerCase().includes('salmon'));
  for(const animal of ['trout','cardinal','penguin'])for(const mode of ['focused','interleaved']){
   await page.click(`[data-s1-item="${animal}"]`);await page.click(`[data-s1-mode="${mode}"]`);await slider('s1-epoch-slider',30);
   assert.ok((await page.textContent('#s1-epoch-label')).includes('30'));
  }
  await slider('s1-lr-slider',.15);await page.click('#s1-reset-btn');
  await page.click('#s1-play-btn');await page.waitForTimeout(200);assert.ok(await page.evaluate(()=>s1State.epoch>20));
  await page.click('#s1-play-btn');
  await page.click('#px-sfx-btn');await page.click('#px-mode-npa');await page.click('#dpad-right');
  await page.click('#px-auto-btn');await page.waitForTimeout(550);await page.click('#px-reset-btn');
  await page.click('#px-mode-nm');await page.click('#px-push-can');await page.click('#px-reset-btn');
  const options=await page.locator('#s2-view-select option').evaluateAll(es=>es.map(e=>e.value));
  for(const value of options){await page.selectOption('#s2-view-select',value);assert.ok((await page.textContent('#s2-readout')).length>20);}
  for(const [id,value] of [['s3-gamma-slider',1.7],['s3-c-slider',5],['s3-eps-slider',.15],['s3-epoch-slider',130]])await slider(id,value);
  assert.equal(await page.locator('#s3-heatmaps > *').count(),5);
  await page.click('#s3-reset-btn');
  assert.equal(await page.inputValue('#s3-gamma-slider'),'1.7');
  assert.equal(await page.evaluate(()=>s3State.gamma),1.7);
  assert.equal(await page.textContent('#s3-gamma-val'),'1.7');
  const competitive=await page.evaluate(()=>({
    bounded:s3Cache.W_hist.every(W=>W.every(row=>Array.from(row).every(v=>Number.isFinite(v)&&v>=0&&v<=1))),
    endSums:s3Cache.W_hist[199].map(row=>Array.from(row).reduce((a,b)=>a+b,0)),
    finite:[...s3Cache.dw,...s3Cache.rowAct,...s3Cache.colAct].every(Number.isFinite)
  }));
  assert.ok(competitive.bounded&&competitive.finite);
  assert.ok(competitive.endSums.every(s=>s>1&&s<=5),'x-target learning increases incoming weight sums beyond the old normalized value');
  await page.click('#s3-play-btn');await page.waitForTimeout(180);
  await route('introduction');assert.equal(await page.evaluate(()=>s3State.playing),false);
  for(const [hash,id] of [['learning','model'],['representations','model'],['plasticity','model'],['freezing','model'],['competitive','model'],['intro','introduction'],['sec-3','model'],['intro-tse','introduction']]){
   await route(hash);assert.equal(await page.locator('.view-section.active').getAttribute('id'),id);
  }
  await route('model');await page.goBack();await page.waitForTimeout(120);assert.equal(await page.locator('.view-section.active').getAttribute('id'),'introduction');
  await page.goForward();await page.waitForTimeout(120);assert.equal(await page.locator('.view-section.active').getAttribute('id'),'model');
  await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:path.join(out,'model-desktop.png'),fullPage:true});
  await page.screenshot({path:path.join(out,'model-desktop-viewport.png')});
  const links=await page.locator('a[href]').evaluateAll(es=>[...new Set(es.map(e=>e.href).filter(h=>h.startsWith('file:')))]);
  for(const href of links){assert.ok(fs.existsSync(require('node:url').fileURLToPath(new URL(href))),href);}
  for(const width of [390,768,1024]){
   await page.setViewportSize({width,height:844});
   for(const hash of ['introduction','model']){await route(hash);assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`overflow ${width} ${hash}: `+JSON.stringify(await page.locator('body *').evaluateAll(es=>es.filter(e=>e.getBoundingClientRect().right>innerWidth+1).slice(0,12).map(e=>({tag:e.tagName,id:e.id,cls:e.className,right:e.getBoundingClientRect().right})))));}
  }
  await page.setViewportSize({width:390,height:844});await route('introduction');
  await page.click('.navigation-toggle');await page.click('#nav-model');await page.waitForTimeout(150);
  assert.equal(await page.locator('.navigation-toggle').getAttribute('aria-expanded'),'false');
  await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:path.join(out,'model-mobile.png'),fullPage:true});
  await page.screenshot({path:path.join(out,'model-mobile-viewport.png')});
  await page.goto(url+'#sec-4');await page.waitForTimeout(200);assert.equal(await page.locator('.view-section.active').getAttribute('id'),'model');
  assert.deepEqual(errors,[]);
  checks.push('Four-chapter navigation, two views, deep links, legacy hashes and browser history','Tse animation, 36-output architecture probe, six Sim 1 conditions, sliders/play/reset','Both game modes, all Sim 2 / freezing views, Sim 3 controls and pause on navigation','Sim 3 reset gamma=1.7, finite trajectories, weights in [0,1] and unnormalized incoming sums','Local resource links, notebook downloads, file:// loading, 390/768/1024 responsive layouts');
  fs.writeFileSync(path.join(out,'validation.json'),JSON.stringify({status:'pass',checks,browser_errors:errors,local_links:links.length},null,2));
  console.log(JSON.stringify({status:'pass',checks}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
