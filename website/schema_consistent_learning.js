/* Replay verified model outputs; no fitting or training takes place in the browser. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const D = window.schema2013Data;
  if (!D) { $('schema-load-error').hidden = false; return; }
  const BLUE = '#3675a8', ORANGE = '#d18538', GREEN = '#5b9b83', PURPLE = '#87719e', INK = '#323232';
  const colors = [BLUE, ORANGE, PURPLE];
  const shade = v => `rgb(${Math.round(238-184*v)},${Math.round(241-124*v)},${Math.round(243-75*v)})`;
  const NS = 'http://www.w3.org/2000/svg';
  const fmt = (v, digits = 3) => Number(v).toFixed(digits);
  const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function node(tag, attrs = {}, text) {
    const n = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function add(svg, tag, attrs, text) { const n = node(tag, attrs, text); svg.append(n); return n; }
  function setup(id, title, width = 500, height = 300) {
    const svg = $(id); svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    add(svg, 'title', {}, title); return svg;
  }
  function text(svg, x, y, value, attrs = {}) {
    return add(svg, 'text', {x, y, fill:'#666', 'font-size':12, ...attrs}, value);
  }
  const path = points => points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ');
  function table(id, headings, rows) {
    $(id).innerHTML = `<table><thead><tr>${headings.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map((v,i)=>i?`<td>${esc(v)}</td>`:`<th scope="row">${esc(v)}</th>`).join('')}</tr>`).join('')}</tbody></table>`;
  }
  function lineChart(id, {series, maxX=100, yMax=1, cursor, paper=[], switchAt, label='Error'}) {
    const svg = setup(id, `${label}. ${series.map(s=>s.name).join(' and ')} across ${maxX} epochs.`);
    const L=58, R=482, T=28, B=252;
    const X=v=>L+v/maxX*(R-L), Y=v=>B-Math.max(0,Math.min(yMax,v))/yMax*(B-T);
    for(let i=0;i<=4;i++) {
      const v=yMax*i/4, y=Y(v);
      add(svg,'line',{x1:L,x2:R,y1:y,y2:y,stroke:'#e9eef0'});
      text(svg,L-8,y+4,fmt(v,yMax<.1?3:yMax<2?2:1),{'text-anchor':'end'});
    }
    for(let i=0;i<=4;i++)text(svg,X(maxX*i/4),B+20,maxX*i/4,{'text-anchor':'middle'});
    text(svg,L,T-12,label,{'font-size':11,fill:INK});text(svg,(L+R)/2,294,'Epoch',{'text-anchor':'middle'});
    add(svg,'path',{d:`M${L},${T}V${B}H${R}`,fill:'none',stroke:'#b9c9ce'});
    if(switchAt!==undefined) {
      add(svg,'line',{x1:X(switchAt),x2:X(switchAt),y1:T,y2:B,stroke:'#84959d','stroke-dasharray':'4 4'});
      text(svg,X(switchAt)+5,T+13,'rows → columns',{'font-size':10});
    }
    series.forEach(s=>{
      const points=s.values.map((v,i)=>[X(i),v===null?null:Y(v)]).filter(p=>p[1]!==null);
      if(s.sd) {
        const hi=s.values.map((v,i)=>[X(i),v===null?null:Y(v+s.sd[i])]).filter(p=>p[1]!==null);
        const lo=s.values.map((v,i)=>[X(i),v===null?null:Y(v-s.sd[i])]).filter(p=>p[1]!==null).reverse();
        add(svg,'path',{d:path(hi.concat(lo))+' Z',fill:s.color,opacity:.12});
      }
      add(svg,'path',{d:path(points),fill:'none',stroke:s.color,'stroke-width':2.3,'stroke-dasharray':s.dashed?'6 4':'none'});
    });
    paper.forEach(s=>s.x.forEach((v,i)=>{
      const circle=add(svg,'circle',{cx:X(v),cy:Y(s.y[i]),r:3.5,fill:'white',stroke:s.color,'stroke-width':1.5});
      circle.append(node('title',{},`Paper reading at epoch ${v}: ${s.y[i]}`));
    }));
    if(cursor!==undefined) {
      add(svg,'line',{x1:X(cursor),x2:X(cursor),y1:T,y2:B,stroke:INK,'stroke-width':1,'stroke-dasharray':'2 3',opacity:.6});
      series.forEach(s=>{if(s.values[cursor]!==null)add(svg,'circle',{cx:X(cursor),cy:Y(s.values[cursor]),r:4.2,fill:s.color,stroke:'white','stroke-width':1.5});});
    }
  }
  function barChart(id, rows, {label='Mean squared change × 10⁻³', max}={}) {
    const svg=setup(id,label,500,285),L=60,R=480,T=30,B=231;
    const ymax=max||Math.max(...rows.map(r=>Math.max(r.mean+(r.sd||0),r.paper||0)))*1.28||1;
    const Y=v=>B-Math.max(0,v)/ymax*(B-T), X=i=>L+(i+.5)*(R-L)/rows.length;
    text(svg,L,15,label,{'font-size':11,fill:INK});
    for(let j=0;j<=4;j++) {
      const v=ymax*j/4,y=Y(v);add(svg,'line',{x1:L,x2:R,y1:y,y2:y,stroke:'#e9eef0'});
      text(svg,L-8,y+4,fmt(v,ymax<.1?3:2),{'text-anchor':'end'});
    }
    rows.forEach((r,i)=>{
      const x=X(i),w=Math.min(65,(R-L)/rows.length*.45),y=Y(r.mean);
      const bar=add(svg,'rect',{x:x-w/2,y,width:w,height:B-y,fill:r.color||colors[i],opacity:.82,rx:1});
      bar.append(node('title',{},`${r.name}: ${r.mean} ± ${r.sd||0}`));
      if(r.sd){add(svg,'path',{d:`M${x},${Y(r.mean+r.sd)}V${Y(Math.max(0,r.mean-r.sd))} M${x-5},${Y(r.mean+r.sd)}H${x+5} M${x-5},${Y(Math.max(0,r.mean-r.sd))}H${x+5}`,stroke:INK,fill:'none','stroke-width':1.3});}
      if(r.paper!==undefined){const py=Y(r.paper);add(svg,'path',{d:`M${x},${py-5}L${x+5},${py}L${x},${py+5}L${x-5},${py}Z`,fill:'white',stroke:INK,'stroke-width':1.5});}
      if(r.target!==undefined)add(svg,'line',{x1:x-w*.8,x2:x+w*.8,y1:Y(r.target),y2:Y(r.target),stroke:INK,'stroke-width':1.5,'stroke-dasharray':'4 3'});
      text(svg,x,B+23,r.name,{'text-anchor':'middle',fill:INK});
    });
    add(svg,'line',{x1:L,x2:R,y1:B,y2:B,stroke:'#b9c9ce'});
  }
  function projection(id, points, trail, bounds, xLabel, yLabel) {
    const svg=setup(id,`${xLabel} versus ${yLabel}`,500,315),L=55,R=455,T=30,B=260;
    const X=v=>L+(v-bounds[0])/(bounds[1]-bounds[0])*(R-L),Y=v=>B-(v-bounds[2])/(bounds[3]-bounds[2])*(B-T);
    add(svg,'rect',{x:L,y:T,width:R-L,height:B-T,fill:'#fafcfc',stroke:'#e1e9ec'});
    if(bounds[0]<0&&bounds[1]>0)add(svg,'line',{x1:X(0),x2:X(0),y1:T,y2:B,stroke:'#e1e9ec'});
    if(bounds[2]<0&&bounds[3]>0)add(svg,'line',{x1:L,x2:R,y1:Y(0),y2:Y(0),stroke:'#e1e9ec'});
    text(svg,(L+R)/2,302,xLabel,{'text-anchor':'middle','font-size':11});text(svg,L,16,yLabel,{'font-size':11});
    if(trail.length)add(svg,'path',{d:path(trail.map(p=>[X(p[0]),Y(p[1])])),stroke:ORANGE,'stroke-width':1.6,fill:'none',opacity:.7});
    points.forEach((p,i)=>{
      const c=add(svg,'circle',{cx:X(p.x),cy:Y(p.y),r:p.active?7:4,fill:p.color||BLUE,stroke:'white','stroke-width':1.5});
      c.append(node('title',{},`${p.name}: (${fmt(p.x,4)}, ${fmt(p.y,4)})`));
      if(p.name)text(svg,X(p.x)+(p.dx??8),Y(p.y)+(p.dy??(i%2?15:-9)),p.name,{'font-size':11,fill:p.active?ORANGE:INK,'text-anchor':p.anchor||'start','font-weight':p.active?600:400});
    });
  }
  function boundsOf(points, padding=.2) {
    const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
    const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
    const px=Math.max(.01,x1-x0)*padding,py=Math.max(.01,y1-y0)*padding;
    return [x0-px,x1+px,y0-py,y1+py];
  }
  function wire(ids, draw) { ids.forEach(id=>$(id).addEventListener('input',draw)); draw(); }
  function setEpoch(id) { const value=+$(id).value; $(id+'-value').textContent=value; return value; }

  const metricLabels={critical_sum:'Sum of 4 absolute errors',critical_unit_mean:'Mean absolute error (4 outputs)',relation_relevant_mean:'Mean absolute error (2 relevant outputs)'};
  wire(['learn-mode','learn-summary','learn-metric','learn-epoch','learn-paper'],()=>{
    const mode=$('learn-mode').value,summary=$('learn-summary').value,metric=$('learn-metric').value,epoch=setEpoch('learn-epoch');
    const curves=D.sim1.curves[metric],ref=D.paper_reference.figure3;
    const ymax=Math.max(...Object.values(curves).flatMap(d=>d.mean.map((v,i)=>Math.max(v+d.sd[i],d.seed0[i]))),...Object.entries(ref).filter(([k])=>k.includes('_')).flatMap(([,v])=>Array.isArray(v)?v:[]))*1.04;
    const rows=[];
    ['new','old'].forEach(which=>{
      const series=['consistent','penguin'].map((c,i)=>{
        const d=curves[`${c}_${mode}_${which}`],v=d[summary][epoch];rows.push([which==='new'?'New knowledge':'Old knowledge',c==='consistent'?'Consistent average':'Penguin',fmt(v,4),summary==='mean'?fmt(d.sd[epoch],4):'—']);
        return {name:c,values:d[summary],sd:summary==='mean'?d.sd:null,color:i?ORANGE:BLUE};
      });
      lineChart('learn-'+which,{series,yMax:ymax,cursor:epoch,label:metricLabels[metric],paper:$('learn-paper').checked?['consistent','penguin'].map((c,i)=>({x:ref.epochs,y:ref[`${mode}_${which}_${c}`],color:i?ORANGE:BLUE})):[]});
    });
    $('learn-readout').textContent=`Epoch ${epoch} · New-item error: consistent ${rows[0][2]}, penguin ${rows[1][2]}. Old-item error: consistent ${rows[2][2]}, penguin ${rows[3][2]}. Lower is better.`;
    $('learn-note').textContent=`${summary==='mean'?'Mean of 32 independent seeds; shading is ±1 seed SD, clipped at zero.':'Single prespecified seed 0; no uncertainty band.'} ${mode==='focused'?'2':'34'} updates per epoch, including 2 new examples. ${metric==='critical_sum'?'Primary paper-prose definition; the figure scale remains unresolved.':'Alternative aggregation diagnostic. Paper points stay in their published scale.'}`;
    table('learn-table',['Knowledge','Condition','Error','Seed SD'],rows);
  });

  const repData=D.sim1.seed0,repBounds=boundsOf(Object.values(repData.branches).flatMap(b=>b.pca.flat()));
  const targets={trout:[0,1,0,1],cardinal:[1,0,1,0],penguin:[1,0,0,1]};
  const critValues=(b,name,e)=>{const isa=b[name+'_isa_crit'][e],can=b[name+'_can_crit'][e];return [isa[0],isa[1],can[2],can[3]];};
  function predictionStory(id, values, target, reps, before) {
    const top=reps?92:28,height=reps?288:224,svg=setup(id,'Recorded representation and four attribute predictions',400,height);
    if(reps){
      text(svg,200,16,'Eight representation units',{'text-anchor':'middle','font-size':12});
      reps.forEach((v,i)=>{const r=add(svg,'rect',{x:64+i*35,y:29,width:27,height:27,fill:shade(v),stroke:'#d5dde3'});r.append(node('title',{},`Unit ${i+1}: ${fmt(v,4)}`));});
      add(svg,'path',{d:'M200 62Q199 70 200 78M196 74L200 79L204 74',fill:'none',stroke:'#65716d','stroke-width':1.2});
    }
    const L=90,W=230;
    ['bird','fish','fly','swim'].forEach((name,i)=>{
      const y=top+i*39,v=values[i];text(svg,L-12,y+14,name,{'text-anchor':'end',fill:'#444','font-size':13});
      add(svg,'rect',{x:L,y,width:W,height:20,fill:'#eef1f3'});
      add(svg,'rect',{x:L,y,width:W*v,height:20,fill:BLUE,opacity:.82});
      add(svg,'line',{x1:L+W*target[i],x2:L+W*target[i],y1:y-4,y2:y+24,stroke:'#65716d','stroke-width':1.4,'stroke-dasharray':'3 2'});
      if(before)add(svg,'line',{x1:L+W*before[i],x2:L+W*before[i],y1:y-2,y2:y+22,stroke:'#8a8f94','stroke-width':2.3});
      text(svg,L+W+12,y+14,fmt(v,2),{'font-size':12});
    });
    text(svg,L,top+174,'0',{'font-size':11});text(svg,L+W,top+174,'1',{'font-size':11,'text-anchor':'end'});
  }
  wire(['pair-mode','pair-epoch'],()=>{
    const mode=$('pair-mode').value,e=setEpoch('pair-epoch');
    ['trout','penguin'].forEach(item=>{
      const b=repData.branches[item+'_'+mode],values=critValues(b,'new',e),old=critValues(b,'robin',e),before=critValues(b,'robin',0);
      predictionStory('pair-'+item,values,targets[item],b.new_rep[e]);
      predictionStory('pair-old-'+item,old,[1,0,1,0],null,before);
      $('pair-'+item+'-text').textContent=`${values.every((v,i)=>targets[item][i]?v>.5:v<.5)?'All four displayed predictions are on the correct side of 0.5.':'At least one of these four predictions is still on the wrong side of 0.5.'} Epoch ${e}; seed 0.`;
    });
    $('pair-readout').textContent=`The same initial knowledge, ${e} epochs of ${mode==='focused'?'new-only':'interleaved'} training. The prediction bars above use the actual saved outputs; the numerical comparison below covers every seed.`;
    $('learn-mode').value=mode;$('learn-epoch').value=e;$('learn-epoch').dispatchEvent(new Event('input'));
  });
  wire(['rep-item','rep-mode','rep-epoch'],()=>{
    const item=$('rep-item').value,mode=$('rep-mode').value,e=setEpoch('rep-epoch'),b=repData.branches[`${item}_${mode}`],coords=b.pca[e];
    const points=coords.map((p,i)=>({x:p[0],y:p[1],name:i===8?item:repData.items[i],color:i===8?ORANGE:i<4?'#83928c':i<6?BLUE:GREEN,active:i===8,dx:i<4?-8:8,anchor:i<4?'end':'start',dy:i%2?16:-9}));
    projection('rep-pca',points,b.pca.slice(0,e+1).map(p=>p[8]),repBounds,'Principal component 1','Principal component 2');
    $('rep-pca-note').textContent=`Fixed PCA axes explain ${fmt(100*repData.pca_variance_explained.reduce((a,v)=>a+v,0),1)}% of variance in the eight pretrained representations. Orange trail: new concept; all points are seed 0.`;
    const values=critValues(b,'new',e);
    barChart('rep-predictions',['bird','fish','fly','swim'].map((name,i)=>({name,mean:values[i],target:targets[item][i],color:targets[item][i]?BLUE:'#a5b6be'})),{label:'Output activation (0–1)',max:1.07});
    $('rep-strip').innerHTML=b.new_rep[e].map((v,i)=>`<div>Unit ${i+1}<i style="background:${shade(v)}" title="Activation ${fmt(v,4)}"></i><b>${fmt(v,2)}</b></div>`).join('');
    $('rep-matrix').innerHTML='<div class="schema-matrix-row schema-matrix-heading"><span>Concept / unit</span>'+Array.from({length:8},(_,i)=>`<span>${i+1}</span>`).join('')+'</div>'+b.all_rep[e].map((rep,i)=>`<div class="schema-matrix-row ${i===8?'new-concept':''}"><span>${i===8?item:repData.items[i]}</span>${rep.map((v,k)=>`<i style="background:${shade(v)}" title="${i===8?item:repData.items[i]}, unit ${k+1}: ${fmt(v,4)}"></i>`).join('')}</div>`).join('');
    $('rep-readout').textContent=`${item}, ${mode}, epoch ${e}. Targets [bird, fish, fly, swim] = [${targets[item].join(', ')}]. Predicted activations = [${values.map(v=>fmt(v)).join(', ')}].`;
    table('rep-old-table',['Concept','bird (is a)','fish (is a)','fly (can)','swim (can)'],[['robin',...critValues(b,'robin',e).map(v=>fmt(v,4))],['robin target',1,0,1,0],['salmon',...critValues(b,'salmon',e).map(v=>fmt(v,4))],['salmon target',0,1,0,1]]);
  });

  wire(['plastic-experiment','plastic-denominator'],()=>{
    const exp=$('plastic-experiment').value,den=$('plastic-denominator').value,conditions=exp==='fig6'?['OPA','NPA','NM']:['NPA','NN','NU'],data=D.sim2[exp],ref=D.paper_reference[exp.replace('fig','figure')],rows=[];
    $('plastic-conditions').textContent=exp==='fig6'?'OPA: familiar associations. NPA: a consistent new animal alongside familiar animals. NM: new associations from a different environment.':'NPA: pretrained network with a consistent new animal. NN: entirely new network. NU: reset input/output connections while keeping learned internal structure.';
    ['representation','hidden','output'].forEach((layer,l)=>{
      const key=layer==='output'?den:layer;
      const bars=conditions.map((c,i)=>{const d=data[c][key];rows.push([c,layer+(key==='output_540'?' (540 weights)':''),fmt(d.mean*1000,5),fmt(d.sd*1000,5),fmt(ref[c][l]*1000,5)]);return {name:c,mean:d.mean*1000,sd:d.sd*1000,paper:ref[c][l]*1000,color:colors[i]};});
      barChart('plastic-'+layer,bars);
    });
    table('plastic-table',['Condition','Layer','Mean × 10⁻³','SD × 10⁻³','Paper × 10⁻³'],rows);
  });
  wire(['ei-scope'],()=>{
    const scope=$('ei-scope').value,rs=['NPA','NM'].map((name,i)=>({name,...D.sim2.ei[name][scope],paper:i?.27:.93,color:colors[i]}));
    barChart('ei-chart',rs,{label:'Update efficiency: net L1 / accumulated L1',max:1.1});
    $('ei-readout').textContent=rs.map(r=>`${r.name}: ${fmt(r.mean)} ± ${fmt(r.sd)} (paper ${fmt(r.paper,2)})`).join(' · ')+'. Both definitions retain NPA > NM across all 32 seeds. Diamonds are reported paper values.';
  });
  wire(['step-item','step-index'],()=>{
    const item=$('step-item').value,e=setEpoch('step-index'),steps=D.sim2.step_traces[item],s=steps[e],trail=steps.slice(0,e+1).map(p=>[p.x,p.y]);
    projection('step-path',steps.slice(0,e+1).map((p,i)=>({x:p.x,y:p.y,name:String(i),active:i===e,color:i===e?ORANGE:BLUE})),trail,boundsOf(steps.map(p=>[p.x,p.y]),.3),'Fish–bird direction (projected item-weight change)','Orthogonal animal–plant direction');
    $('step-readout').textContent=e===0?'No updates yet. Net displacement and path length are zero; EI is undefined.':`${s.label} · Net L1 displacement ${fmt(s.tc,4)} / accumulated L1 path ${fmt(s.sc,4)} = EI ${fmt(s.ei,4)}. Additional deterministic replay; all normally trainable parameters update.`;
  });

  wire(['freeze-item','freeze-summary','freeze-epoch','freeze-criterion'],()=>{
    const item=$('freeze-item').value,summary=$('freeze-summary').value,e=setEpoch('freeze-epoch'),d=D.sim2.freezing[item];
    const max=Math.max(...Object.values(D.sim2.freezing).flatMap(f=>f.incorrect_mean.map((v,i)=>Math.max(v+f.incorrect_sd[i],f.incorrect_seed0[i]))))*1.05;
    lineChart('freeze-chart',{series:[{name:item,values:summary==='mean'?d.incorrect_mean:d.incorrect_seed0,sd:summary==='mean'?d.incorrect_sd:null,color:BLUE}],yMax:max,cursor:e,label:'Incorrect scored outputs (out of 56)'});
    $('freeze-readout').textContent=`Epoch ${e}: ${summary==='mean'?fmt(d.incorrect_mean[e],3)+' incorrect outputs on average across 32 seeds':d.incorrect_seed0[e]+' incorrect outputs in seed 0'}. ${d.sustained_from_by20_through_100}/32 seeds were persistently all-correct from epoch 20 or earlier through epoch 100.`;
    const sustained=$('freeze-criterion').value==='sustained';let n=0;
    $('freeze-seeds').innerHTML=d.correct_by_seed.map((flags,i)=>{
      const first=d.sustained_epoch_by_seed[i],success=sustained?(first!==null&&first<=e):flags[e],relapsed=!flags[e]&&flags.slice(0,e).some(Boolean);if(success)n++;
      const desc=`Seed ${i}: ${success?'meets':'does not meet'} the criterion at epoch ${e}${relapsed?'; previously correct, now incorrect':''}`;
      return `<span class="${success?'correct':''} ${relapsed?'relapsed':''}" title="${desc}" aria-label="${desc}">${i}</span>`;
    }).join('');
    $('freeze-seeds-text').textContent=`${n} of 32 networks ${sustained?`are all-correct from epoch ${e} through epoch 100`:`are all-correct at epoch ${e}`}. Every circle uses the same 56-output test.`;
  });
  table('freeze-table',['Concept','All-correct at 20','Persistent from ≤20 through 100','Ever all-correct by 100','All-correct at 100'],Object.entries(D.sim2.freezing).map(([name,d])=>[name,...['correct_by20','sustained_from_by20_through_100','ever_correct_within_100','correct_by100'].map(k=>`${d[k]} / 32`)]));

  wire(['comp-rule','comp-timing','comp-probe','comp-epoch','comp-input-family','comp-input-position'],()=>{
    const rule=$('comp-rule').value,timing=$('comp-timing').value,probe=$('comp-probe').value,e=setEpoch('comp-epoch'),mode=`${rule}_${timing}`,d=D.sim3[mode],ref=D.paper_reference.figure9;
    $('comp-convention').textContent=rule==='normalized'?'Printed-equation reconstruction: each weight vector stays normalized. It produces very low responses under these parameters; the Figure 9 discrepancy is explained below.':'This demonstration uses the PDPTool x diagnostic with the paper’s activation and bias rules. It illustrates the reported dynamics, but has not been confirmed as the author’s original implementation.';
    $('comp-phase').textContent=e===0?'Before training':e<=100?'Learning rows':'Learning columns';
    const scale=Math.max(...d.seed0_weights.flat(2));
    const family=$('comp-input-family').value,position=+$('comp-input-position').value,probeIndex=(family==='row'?0:5)+position;
    const activity=d.seed0_probe_activity[e][probeIndex],winner=d.seed0_probe_winner[e][probeIndex];
    $('comp-input').innerHTML=Array.from({length:25},(_,k)=>`<i class="${(family==='row'?Math.floor(k/5):k%5)===position?'active':''}"></i>`).join('');
    $('comp-input').setAttribute('aria-label',`Test pattern: ${family} ${position+1}, five active inputs`);
    $('comp-fields').innerHTML=d.seed0_weights[e].map((w,i)=>`<div class="schema-field ${i===winner?'winner':''}"><span>Unit ${i+1}</span><div class="schema-field-grid">${w.map((v,k)=>`<i style="background:${shade(v/scale)}" title="Unit ${i+1}, row ${Math.floor(k/5)+1}, column ${k%5+1}: weight ${fmt(v,3)}"></i>`).join('')}</div><div class="schema-field-response" role="img" aria-label="Unit ${i+1} activation ${fmt(activity[i],5)}"><b style="height:${100*activity[i]}%"></b></div><small>${fmt(activity[i],3)}</small></div>`).join('');
    $('comp-test-readout').textContent=`${family==='row'?'Row':'Column'} ${position+1} → unit ${winner+1} wins, activity ${fmt(activity[winner],5)}. These are seed 0 responses at epoch ${e}; the test does not learn.`;
    $('comp-scale').textContent=`Squares: saved seed 0 weights, pale gray = 0, blue = ${fmt(scale,3)} (one fixed scale over time for this convention). Bars: measured responses on a fixed 0–1 scale. The aggregate curves below summarize all 32 seeds.`;
    lineChart('comp-change',{series:[{name:'L1 weight change',values:d.dw_mean.map((v,i)=>i?v:null),sd:d.dw_sd,color:BLUE}],maxX:200,yMax:1.8,cursor:e,switchAt:100,label:'Epoch endpoint L1 weight change',paper:[{x:ref.epochs.slice(1),y:ref.weight_change_l1.slice(1),color:INK}]});
    const rowKey='row_'+probe,colKey='col_'+probe;
    lineChart('comp-activation',{series:[{name:'Rows',values:d[rowKey+'_mean'],sd:d[rowKey+'_sd'],color:BLUE},{name:'Columns',values:d[colKey+'_mean'],sd:d[colKey+'_sd'],color:ORANGE}],maxX:200,yMax:1.05,cursor:e,switchAt:100,label:'Winning unit activation',paper:[{x:ref.epochs,y:ref.row_probe,color:BLUE},{x:ref.epochs,y:ref.column_probe,color:ORANGE}]});
    $('comp-readout').textContent=`Epoch ${e} · Mean L1 change ${fmt(d.dw_mean[e],4)}; row response ${fmt(d[rowKey+'_mean'][e],4)}; column response ${fmt(d[colKey+'_mean'][e],4)}. Mean-curve peak ${fmt(d.summary.mean_curve_peak_l1,4)} at epoch ${d.summary.mean_curve_peak_epoch}; maximum across any seed ${fmt(d.summary.max_observed_epoch_l1,4)}.`;
    table('comp-rmse',['Compared curve','Mean-curve RMSE','Seed 0 RMSE','Paper reading uncertainty'],D.rmse.filter(r=>r.figure===9&&r.condition===mode&&['weight_change_l1','row_'+probe,'column_'+probe].includes(r.metric)).map(r=>[r.metric,fmt(r.mean_rmse,5),fmt(r.seed0_rmse,5),'±'+r.uncertainty]));
  });

  const pushBounds=boundsOf(['trout','penguin'].flatMap(item=>D.sim2.step_traces[item].map(s=>[s.x,s.y])),.28);
  wire(['push-index'],()=>{
    const e=setEpoch('push-index');
    ['trout','penguin'].forEach(item=>{
      const steps=D.sim2.step_traces[item],current=steps[e],svg=setup('push-'+item,'One arrow per projected update; shared fixed axes',450,280),L=52,R=406,T=28,B=230;
      const X=v=>L+(v-pushBounds[0])/(pushBounds[1]-pushBounds[0])*(R-L),Y=v=>B-(v-pushBounds[2])/(pushBounds[3]-pushBounds[2])*(B-T);
      const defs=add(svg,'defs',{});
      [BLUE,ORANGE].forEach((color,i)=>{const m=node('marker',{id:`push-${item}-${i}`,viewBox:'0 0 10 10',refX:8,refY:5,markerWidth:5,markerHeight:5,orient:'auto'});m.append(node('path',{d:'M0 1L9 5L0 9',fill:'none',stroke:color,'stroke-width':1.5}));defs.append(m);});
      add(svg,'path',{d:`M${L},${T}V${B}H${R}`,stroke:'#ddd',fill:'none'});
      text(svg,L,T-12,'Animal–plant direction',{'font-size':10});text(svg,(L+R)/2,267,'Fish–bird direction',{'font-size':11,'text-anchor':'middle'});
      add(svg,'line',{x1:X(0),y1:Y(0),x2:X(current.x),y2:Y(current.y),stroke:'#8a8f94','stroke-dasharray':'4 4','stroke-width':1.3});
      for(let i=1;i<=e;i++){const p=steps[i-1],q=steps[i],c=(i-1)%2;add(svg,'line',{x1:X(p.x),y1:Y(p.y),x2:X(q.x),y2:Y(q.y),stroke:c?ORANGE:BLUE,'stroke-width':i===e?2.5:1.7,'marker-end':`url(#push-${item}-${c})`,opacity:i===e?1:.7});}
      add(svg,'circle',{cx:X(0),cy:Y(0),r:3,fill:'#65716d'});text(svg,X(0)-8,Y(0)-10,'start',{'text-anchor':'end','font-size':11});
      if(e){add(svg,'circle',{cx:X(current.x),cy:Y(current.y),r:3.5,fill:'#65716d'});text(svg,X(current.x)+9,Y(current.y)-8,`update ${e}`,{'font-size':11});}
      $('push-'+item+'-text').textContent=e?`Net displacement ${fmt(current.tc,3)} / total path ${fmt(current.sc,3)} = EI ${fmt(current.ei,3)}.`:'Before learning: no movement yet; EI is undefined.';
    });
    $('push-readout').textContent=e?`Update ${e}: ${e%2?'“is a” (blue)':'“can” (orange)'}. Compare the latest arrow with the one before it.`:'Step forward to compare how the two facts move each new item’s weights.';
  });
  const PLAY_SVG='<svg viewBox="0 0 48 48" width="38" height="38" aria-hidden="true" focusable="false"><g class="play-mark" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 9 Q27 16 37 24 Q27 32 15 39 Q13 25 15 9 Z"/><path d="M17 11 Q26 18 34 24 Q27 30 17 36" opacity=".35"/></g><g class="pause-mark" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M17 11 Q16 24 17 37 M30 11 Q32 24 30 37"/></g></svg>';
  const timers=new Map();
  function stop(id) { clearInterval(timers.get(id));timers.delete(id);const b=document.querySelector(`[data-play="${id}"]`);if(b){b.setAttribute('aria-label','Play');b.title='Play';b.setAttribute('aria-pressed','false');} }
  function stopAll(){[...timers.keys()].forEach(stop);}
  document.querySelectorAll('[data-play]').forEach(button=>{
    const id=button.dataset.play;button.setAttribute('aria-pressed','false');button.setAttribute('aria-label','Play');button.title='Play';button.innerHTML=PLAY_SVG;
    button.addEventListener('click',()=>{
      if(timers.has(id)){stop(id);return;}
      stopAll();const slider=$(id);if(+slider.value>=+slider.max)slider.value=slider.min;
      button.setAttribute('aria-label','Pause');button.title='Pause';button.setAttribute('aria-pressed','true');
      timers.set(id,setInterval(()=>{slider.value=Math.min(+slider.max,+slider.value+1);slider.dispatchEvent(new Event('input'));if(+slider.value===+slider.max)stop(id);},id==='push-index'?700:120));
    });
  });
  document.querySelectorAll('[data-reset]').forEach(button=>button.addEventListener('click',()=>{const id=button.dataset.reset;stop(id);$(id).value=0;$(id).dispatchEvent(new Event('input'));}));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stopAll();});
  document.querySelectorAll('[data-download]').forEach(button=>button.addEventListener('click',()=>{
    button.dataset.download.split(',').forEach(id=>{
      const svg=$(id).cloneNode(true);svg.setAttribute('xmlns',NS);
      const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}));
      const a=document.createElement('a');a.href=url;a.download=`schema2013-${id}.svg`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
  }));
  function route(scroll=false){
    stopAll();const hash=location.hash.slice(1),articles=[...document.querySelectorAll('.book-section')],active=articles.find(a=>a.id===hash)||$('introduction');
    articles.forEach(a=>a.hidden=a!==active);
    document.querySelectorAll('[data-chapter]').forEach(a=>{if(a.dataset.chapter===active.id)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
    document.querySelector('.navigation-toggle')?.setAttribute('aria-expanded','false');
    if(scroll){window.scrollTo({top:0,behavior:'instant'});const h=active.querySelector('h1');h.setAttribute('tabindex','-1');h.focus({preventScroll:true});}
  }
  window.addEventListener('hashchange',()=>route(true));route();
})();
