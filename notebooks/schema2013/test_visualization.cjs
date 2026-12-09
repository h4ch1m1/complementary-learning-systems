/* Browser integration checks. Run against a local static server; no remote writes. */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const output = path.join(root, 'outputs/schema2013/full_v2/preview');
const base = process.env.SCHEMA_BASE_URL || 'http://127.0.0.1:8765';
(async () => {
  fs.mkdirSync(output, {recursive:true});
  const browser = await chromium.launch({headless:true,
    ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {})});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1080},deviceScaleFactor:1});
    const errors=[], failed=[], checks=[];
    page.on('pageerror', e=>errors.push(e.message));
    page.on('response', r=>{if(r.status()>=400)failed.push(`${r.status()} ${r.url()}`);});
    await page.goto(base+'/website/schema_reproduction.html');
    await page.waitForFunction(()=>window.schema2013Data && document.querySelector('#comp-change path'));
    const route=async id=>{
      await page.locator(`[data-chapter="${id}"]`).click();
      await page.waitForFunction(id=>!document.getElementById(id).hidden,id);
      assert.equal(await page.locator('.book-section:visible').count(),1);
    };
    const slider=async(id,value)=>page.locator('#'+id).evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},String(value));
    const validSVG=async()=>assert.deepEqual(await page.locator('.schema-chart').evaluateAll(charts=>charts.flatMap(s=>[...s.querySelectorAll('path,circle,rect,line')].filter(n=>[...n.attributes].some(a=>/NaN|undefined|Infinity/.test(a.value))).map(()=>s.id))),[]);
    const screenshot=async name=>{await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:path.join(output,name),fullPage:true});};
    await screenshot('chapter-introduction.png');
    await route('learning');
    for(const mode of ['focused','interleaved'])for(const epoch of [0,20,100]){
      await page.selectOption('#pair-mode',mode);await slider('pair-epoch',epoch);
      for(const item of ['trout','penguin']){
        const expected=await page.evaluate(({item,mode,epoch})=>window.schema2013Data.sim1.seed0.branches[item+'_'+mode].new_can_crit[epoch][3].toFixed(2),{item,mode,epoch});
        assert.ok((await page.textContent('#pair-'+item)).includes(expected));
      }
    }
    await page.selectOption('#pair-mode','focused');await slider('pair-epoch',20);
    assert.equal(await page.locator('#pair-mode').evaluate(e=>{const s=getComputedStyle(e);return e.clientHeight-parseFloat(s.paddingTop)-parseFloat(s.paddingBottom)>=parseFloat(s.fontSize);}),true,'select text fits inside pencil border');
    await screenshot('paired-learning-redesign.png');
    await page.locator('#learning-results > summary').click();
    for(const mode of ['focused','interleaved'])for(const summary of ['mean','seed0'])for(const metric of ['critical_sum','critical_unit_mean','relation_relevant_mean']){
      await page.selectOption('#learn-mode',mode);await page.selectOption('#learn-summary',summary);await page.selectOption('#learn-metric',metric);await slider('learn-epoch',37);
      const expected=await page.evaluate(({mode,summary,metric})=>window.schema2013Data.sim1.curves[metric]['consistent_'+mode+'_new'][summary][37].toFixed(4),{mode,summary,metric});
      assert.ok((await page.textContent('#learn-readout')).includes('consistent '+expected));await validSVG();
    }
    await page.selectOption('#learn-summary','mean');await page.selectOption('#learn-mode','focused');await page.selectOption('#learn-metric','critical_sum');await slider('learn-epoch',20);
    await screenshot('learning-explorer.png');
    await page.locator('#learn-epoch').focus();await page.keyboard.press('ArrowRight');assert.equal(await page.inputValue('#learn-epoch'),'21');
    await page.click('[data-play="learn-epoch"]');await page.waitForTimeout(420);await page.click('[data-play="learn-epoch"]');assert.ok(+await page.inputValue('#learn-epoch')>21);
    await page.click('[data-reset="learn-epoch"]');assert.equal(await page.inputValue('#learn-epoch'),'0');
    const [download]=await Promise.all([page.waitForEvent('download'),page.click('[data-download="learn-new,learn-old"]')]);assert.ok(download.suggestedFilename().endsWith('.svg'));
    checks.push('12 learning combinations; data readouts, keyboard, play/pause/reset, SVG download');
    checks.push('paired trout/penguin snapshot predictions in 6 schedule/epoch combinations');
    await route('representations');
    for(const item of ['trout','cardinal','penguin'])for(const mode of ['focused','interleaved']){
      await page.selectOption('#rep-item',item);await page.selectOption('#rep-mode',mode);await slider('rep-epoch',100);assert.equal(await page.locator('#rep-strip i').count(),8);await validSVG();
      assert.equal(await page.locator('#rep-matrix i').count(),72);
    }
    await page.selectOption('#rep-item','penguin');await slider('rep-epoch',20);await screenshot('representation-explorer.png');
    checks.push('6 representation branches, 8-unit strips and finite PCA/output plots');
    await route('plasticity');
    await slider('push-index',4);await validSVG();
    assert.ok((await page.textContent('#push-readout')).includes('“can”'));
    await screenshot('update-directions-redesign.png');
    await page.locator('#plasticity-results > summary').click();
    for(const exp of ['fig6','fig7'])for(const den of ['output','output_540']){await page.selectOption('#plastic-experiment',exp);await page.selectOption('#plastic-denominator',den);await validSVG();}
    for(const scope of ['incl_bias','item_only']){await page.selectOption('#ei-scope',scope);assert.ok((await page.textContent('#ei-readout')).includes(scope==='item_only'?'0.457':'0.316'));}
    await page.locator('.schema-extra summary').click();await page.selectOption('#step-item','penguin');await slider('step-index',10);assert.ok((await page.textContent('#step-readout')).includes('Additional deterministic replay'));await validSVG();
    checks.push('4 plasticity combinations, both EI definitions and teaching replay');
    await route('freezing');
    await page.selectOption('#freeze-item','penguin');await slider('freeze-epoch',55);
    assert.ok((await page.locator('#freeze-seeds span').nth(5).getAttribute('class')).includes('correct'));
    await slider('freeze-epoch',100);assert.ok((await page.locator('#freeze-seeds span').nth(5).getAttribute('class')).includes('relapsed'));
    await page.selectOption('#freeze-item','zxyyz');await page.selectOption('#freeze-criterion','sustained');await slider('freeze-epoch',14);
    assert.ok(!(await page.locator('#freeze-seeds span').nth(31).getAttribute('class')).includes('correct'));
    await slider('freeze-epoch',26);assert.ok((await page.locator('#freeze-seeds span').nth(31).getAttribute('class')).includes('correct'));
    for(const item of ['trout','cardinal','penguin','xyzzx','yzxxy','zxyyz'])for(const s of ['mean','seed0']){await page.selectOption('#freeze-item',item);await page.selectOption('#freeze-summary',s);await slider('freeze-epoch',100);await validSVG();}
    checks.push('12 freezing combinations, 56-output criterion and summary table');
    await route('competitive');
    await page.locator('#competitive-results > summary').click();
    for(const rule of ['normalized','pdptool'])for(const timing of ['start','end'])for(const probe of ['probe','max']){
      await page.selectOption('#comp-rule',rule);await page.selectOption('#comp-timing',timing);await page.selectOption('#comp-probe',probe);await slider('comp-epoch',130);
      assert.equal(await page.locator('#comp-fields i').count(),125);assert.equal(await page.locator('#comp-rmse tbody tr').count(),3);await validSVG();
      const expected=await page.evaluate(({rule,timing})=>window.schema2013Data.sim3[rule+'_'+timing].dw_mean[130].toFixed(4),{rule,timing});assert.ok((await page.textContent('#comp-readout')).includes(expected));
    }
    await page.selectOption('#comp-probe','probe');await screenshot('competitive-explorer.png');
    await slider('comp-epoch',100);assert.equal(await page.textContent('#comp-phase'),'Learning rows');await slider('comp-epoch',101);assert.equal(await page.textContent('#comp-phase'),'Learning columns');
    checks.push('8 competitive conventions/probes, 125 weights, RMSE rows and 100/101 phase boundary');
    await page.locator('#competitive-results > summary').click();await slider('comp-epoch',100);
    for(const family of ['row','column'])for(const position of ['0','1','2','3','4']){
      await page.selectOption('#comp-input-family',family);await page.selectOption('#comp-input-position',{value:position});
      const expected=await page.evaluate(({family,position})=>{const i=(family==='row'?0:5)+Number(position),d=window.schema2013Data.sim3.pdptool_end;return d.seed0_probe_winner[100][i]+1;},{family,position});
      const readout=await page.textContent('#comp-test-readout');
      assert.ok(readout.includes(`unit ${expected} wins`),`${family} ${position}: expected unit ${expected}; ${readout}; errors=${errors.join('; ')}`);assert.equal(await page.locator('#comp-fields .winner').count(),1);
      assert.equal(await page.locator('#comp-input i.active').count(),5);
    }
    await page.selectOption('#comp-input-family','row');await page.selectOption('#comp-input-position','0');
    await screenshot('competitive-probe-redesign.png');
    checks.push('10 learning-off input probes, exact saved winners, seed relapse and sustained criteria');
    const hrefs=await page.locator('a[href]').evaluateAll(a=>[...new Set(a.map(x=>x.href).filter(h=>h.startsWith(location.origin)&&!h.includes('#')))]);
    for(const href of hrefs){const r=await page.request.get(href);assert.equal(r.status(),200,href);}
    await page.setViewportSize({width:390,height:844});
    for(const id of ['introduction','learning','representations','plasticity','freezing','competitive']){
      await page.evaluate(id=>location.hash=id,id);await page.waitForFunction(id=>!document.getElementById(id).hidden,id);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true,`mobile overflow: ${id}`);
    }
    await screenshot('mobile-competitive.png');
    await page.click('.navigation-toggle');await page.locator('[data-chapter="learning"]').click();assert.equal(await page.locator('.navigation-toggle').getAttribute('aria-expanded'),'false');
    await page.locator('#learning-results > summary').click();await screenshot('mobile-paired-learning-redesign.png');
    checks.push('local document links, six mobile routes, mobile chapter menu and no horizontal overflow');
    // Local-file use is supported because data is a script, not a fetch request.
    await page.goto(require('node:url').pathToFileURL(path.join(root,'website/schema_reproduction.html')).href+'#learning');
    await page.waitForFunction(()=>!document.getElementById('learning').hidden&&document.querySelector('#learn-new path'));
    checks.push('file:// loading with local scripts and deep link');
    assert.deepEqual(errors,[]);assert.deepEqual(failed,[]);
    const report={status:'pass',checks,browser_errors:errors,failed_responses:failed,local_links_checked:hrefs.length,screenshots:fs.readdirSync(output).filter(n=>n.endsWith('.png'))};
    fs.writeFileSync(path.join(output,'visualization_validation.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
