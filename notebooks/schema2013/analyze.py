"""Post-run comparison: never imported by the trainer or used for tuning."""
from __future__ import annotations
import argparse
import csv
import html
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from materials import ROOT,DATA
from experiments import sustained_correct_through_end_epoch

COLORS={'consistent':'#187b8c','penguin':'#d26430','OPA':'#7f8c8d','NPA':'#187b8c','NM':'#d26430','NN':'#9186be','NU':'#b34c63'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':150,'savefig.dpi':170,'svg.fonttype':'none'})


def load_results(folder):
    manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete':raise RuntimeError('Training is not complete')
    results=[json.loads((folder/f'seed_{s:03d}/results.json').read_text(encoding='utf-8')) for s in manifest['seed_list']]
    return manifest,results


def stats(values):
    v=np.array(values,dtype=float)
    return {'mean':float(v.mean()),'sd':float(v.std(ddof=1)) if len(v)>1 else 0.,
            'min':float(v.min()),'max':float(v.max()),'seed0':float(v[0]),'n':len(v)}


def trace(results,mode,which,condition,metric='critical_sum'):
    animals=('trout','cardinal') if condition=='consistent' else ('penguin',)
    return np.array([np.mean([[t[which][metric] for t in r['simulation1'][a+'_'+mode]] for a in animals],axis=0) for r in results])


def band(ax,x,y,color,label,style='-'):
    m=y.mean(axis=0);sd=y.std(axis=0,ddof=1) if len(y)>1 else np.zeros_like(m)
    ax.plot(x,m,style,color=color,label=label,lw=1.8)
    ax.fill_between(x,m-sd,m+sd,color=color,alpha=.12,linewidth=0)


def save(fig,path):
    fig.savefig(path,bbox_inches='tight',facecolor='white')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def fig3(results,ref,out,metric='critical_sum'):
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for i,mode in enumerate(('focused','interleaved')):
        for j,which in enumerate(('new','old')):
            ax=axs[i,j]
            for c in ('consistent','penguin'):
                y=trace(results,mode,which,c,metric)
                band(ax,np.arange(101),y,COLORS[c],f'Reconstruction: {c}')
                key=f'{mode}_{which}_{c}'
                ax.plot(ref['epochs'],ref[key],'o',ms=4,mfc='white',mec=COLORS[c],label=f'Paper (approx.): {c}')
            ax.set(title=f'{mode.capitalize()} | '+('new knowledge' if which=='new' else 'old knowledge'),
                   xlabel='Epoch (equal new-item exposure)',ylabel=metric.replace('_',' '),ylim=(0,None))
            ax.grid(alpha=.18);ax.legend(fontsize=8)
    fig.suptitle(f'Figure 3 comparison | {metric}\nMean +/- seed SD; open circles are approximate paper readings',fontsize=13)
    save(fig,out/f'figure3_{metric}.png')


def bar_figure(results,reference,experiment,number,out):
    conditions=('OPA','NPA','NM') if number==6 else ('NPA','NN','NU')
    fig,axs=plt.subplots(1,3,figsize=(12.4,4.8),layout='constrained')
    for idx,(ax,layer) in enumerate(zip(axs,reference['layers'])):
        for i,c in enumerate(conditions):
            v=np.array([np.mean([row['layers'][layer]['mean_square'] for row in r[experiment][c]]) for r in results])*1000
            bar_label='Reconstruction mean +/- seed SD' if i==0 else None
            ref_label='Paper reading (approx.)' if i==0 else None
            ax.bar(i-.12,v.mean(),width=.42,color=COLORS[c],alpha=.82,
                   yerr=v.std(ddof=1) if len(v)>1 else 0,capsize=3,label=bar_label)
            paper=reference[c][reference['layers'].index(layer)]*1000
            ax.plot(i+.17,paper,'D',color='black',ms=6,linestyle='none',label=ref_label)
        ax.set(xticks=range(3),xticklabels=conditions,title=layer.capitalize(),ylabel='Mean squared change (x 0.001)',ylim=(0,None))
        ax.grid(axis='y',alpha=.18)
        if idx==0:
            ax.legend(fontsize=8,loc='upper right')
    fig.suptitle(f'Figure {number} | bars: reconstruction mean +/- seed SD; diamonds: approximate paper readings',fontsize=12)
    save(fig,out/f'figure{number}_comparison.png')


def fig9(results,ref,out):
    panels=(
        ('normalized_start','Literal equation: x/n (start bias)'),
        ('pdptool_start','Diagnostic: PDPTool x (start bias)'),
        ('pdptool_end','Diagnostic: PDPTool x (end bias, init 0)'),
    )
    fig,axs=plt.subplots(2,3,figsize=(15.5,8),layout='constrained')
    for j,(mode,title) in enumerate(panels):
        y=np.array([[x['weight_change_l1'] for x in r['simulation3'][mode]] for r in results])
        band(axs[0,j],np.arange(1,201),y[:,1:],'#187b8c','Mean +/- seed SD')
        axs[0,j].plot(ref['epochs'][1:],ref['weight_change_l1'][1:],'o',ms=4,mfc='white',mec='black',
                      label='Paper reading (+/-0.04)')
        axs[0,j].set(title=title,ylabel='Epoch endpoint weight change (L1)' if j==0 else '',ylim=(0,1.8))
        for (fixed_key,max_key,c,short) in (
            ('row_probe','row_max','#187b8c','row'),
            ('column_probe','column_max','#d26430','column'),
        ):
            a_fixed=np.array([[x[fixed_key] for x in r['simulation3'][mode]] for r in results])
            a_max=np.array([[x[max_key] for x in r['simulation3'][mode]] for r in results])
            band(axs[1,j],np.arange(201),a_fixed,c,f'{short} fixed probe')
            axs[1,j].plot(np.arange(201),a_max.mean(axis=0),'--',color=c,lw=1.3,alpha=.85,label=f'{short} max probe')
            axs[1,j].plot(ref['epochs'],ref[fixed_key],'o',ms=4,mfc='white',mec=c,
                          label=f'Paper {short} (+/-0.03)')
        axs[1,j].set(ylabel='Winning activation' if j==0 else '',xlabel='Epoch',ylim=(0,1.04))
        for ax in axs[:,j]:
            ax.axvline(100,color='#666',ls=':',lw=1);ax.grid(alpha=.18)
        axs[0,j].legend(fontsize=7.5,loc='upper left')
        axs[1,j].legend(fontsize=7,ncol=2,loc='center right' if j==0 else 'lower right')
    fig.suptitle('Figure 9 | literal x/n vs public PDPTool x diagnostics (unverified as author code); solid=fixed probe, dashed=max probe',fontsize=12)
    save(fig,out/'figure9_comparison.png')


def mechanisms(results,ref,out):
    fig,axs=plt.subplots(1,2,figsize=(12.4,4.9),layout='constrained')
    x_pos=np.arange(2);width=.34
    for offset,field,bar_label,alpha in (
        (-width/2,'ei_incoming_representation','Incoming rep (incl. bias)',.88),
        (width/2,'ei_item_connections_only','Item->rep only (excl. bias)',.52),
    ):
        means=[];sds=[]
        for c in ('NPA','NM'):
            v=[np.mean([x[field] for x in r['simulation2'][c]]) for r in results]
            means.append(float(np.mean(v)))
            sds.append(float(np.std(v,ddof=1)) if len(v)>1 else 0.)
        axs[0].bar(x_pos+offset,means,yerr=sds,width=width,
                   color=[COLORS['NPA'],COLORS['NM']],alpha=alpha,edgecolor='#243240',linewidth=.7,
                   capsize=3,label=bar_label)
    axs[0].plot(x_pos,[ref['npa_ei_incoming_representation'],ref['nm_ei_incoming_representation']],
                'D',mfc='white',mec='black',ms=8,linestyle='none',label='Paper reported EI')
    axs[0].set(xticks=x_pos,xticklabels=['NPA','NM'],ylabel='EI: net L1 / path L1',ylim=(0,1.08),
               title='Representation update coherence (EI)')
    axs[0].grid(axis='y',alpha=.18);axs[0].legend(fontsize=8,loc='upper right')

    for animal,color in (('trout','#187b8c'),('cardinal','#398e4a'),('penguin','#d26430'),
                         ('xyzzx','#8d6cab'),('yzxxy','#a78443'),('zxyyz','#666')):
        y=np.array([[x['incorrect_outputs'] for x in r['freezing'][animal]['trace']] for r in results])
        axs[1].plot(np.arange(101),y.mean(axis=0),label=animal,color=color)
    axs[1].axvline(20,color='#999',ls=':',label='Epoch 20 reference')
    axs[1].set(title='Frozen shared weights (only new input row learns)',xlabel='Epoch',ylabel='Incorrect scored outputs (seed mean)')
    axs[1].grid(alpha=.18);axs[1].legend(fontsize=8,ncol=2)
    fig.suptitle('Mechanism checks | both EI definitions shown alongside reported paper values',fontsize=12)
    save(fig,out/'mechanisms.png')


def comparisons(results,ref):
    rows=[]
    def add(name,values,paper,source,uncertainty=0.):
        row={'measure':name,'paper':paper,'reference_type':source,'reading_uncertainty':uncertainty,**stats(values)}
        row['mean_minus_paper']=row['mean']-paper;rows.append(row)
    mapping=[('npa_error_before','NPA','before_error','new'),('npa_error_after','NPA','after_error','new'),
             ('nm_error_before','NM','before_error','new'),('nm_error_after','NM','after_error','new'),
             ('opa_error_before','OPA','before_error','old'),('opa_error_after','OPA','after_error','old'),
             ('npa_old_error_before','NPA','before_error','old'),('npa_old_error_after','NPA','after_error','old')]
    for key,c,when,group in mapping:
        add(key,[np.mean([x[when][group] for x in r['simulation2'][c]]) for r in results],ref['text_values'][key],'reported_prose_rounded')
    for c in ('NPA','NM'):
        paper_ei=ref['text_values'][c.lower()+'_ei_incoming_representation']
        add(c.lower()+'_ei_incoming_representation',
            [np.mean([x['ei_incoming_representation'] for x in r['simulation2'][c]]) for r in results],
            paper_ei,'reported_prose_rounded')
        add(c.lower()+'_ei_item_connections_only',
            [np.mean([x['ei_item_connections_only'] for x in r['simulation2'][c]]) for r in results],
            paper_ei,'reported_prose_alternative_scope')
    for num,exp,conds in ((6,'simulation2',('OPA','NPA','NM')),(7,'simulation2prime',('NPA','NN','NU'))):
        unc=ref[f'figure{num}']['reading_uncertainty']
        for c in conds:
            for i,layer in enumerate(ref[f'figure{num}']['layers']):
                paper_val=ref[f'figure{num}'][c][i]
                add(f'fig{num}_{c}_{layer}',
                    [np.mean([x['layers'][layer]['mean_square'] for x in r[exp][c]]) for r in results],
                    paper_val,'approximate_figure_reading',unc)
                if layer=='output':
                    add(f'fig{num}_{c}_output_excl_fixed_bias',
                        [np.mean([x['layers']['output']['mean_square_excluding_fixed_bias'] for x in r[exp][c]]) for r in results],
                        paper_val,'approximate_figure_reading_540_denominator',unc)
    rmse=[]
    for metric in ('critical_sum','critical_unit_mean','relation_relevant_mean'):
        for mode in ('focused','interleaved'):
            for which in ('new','old'):
                unc=ref['figure3']['reading_uncertainty_'+which]
                for condition in ('consistent','penguin'):
                    key=f'{mode}_{which}_{condition}'; y=trace(results,mode,which,condition,metric)
                    selected=y[:,ref['figure3']['epochs']];reference=np.array(ref['figure3'][key])
                    rmse.append({'figure':3,'condition':key,'metric':metric,'reading_uncertainty':unc,
                                 'mean_curve_rmse':float(np.sqrt(np.mean((selected.mean(axis=0)-reference)**2))),
                                 'seed0_rmse':float(np.sqrt(np.mean((selected[0]-reference)**2)))})
                    if metric=='critical_sum':
                        add('fig3_'+key+'_epoch100',y[:,-1],reference[-1],'approximate_figure_reading',unc)
    fig9_metrics=(
        ('weight_change_l1','weight_change_l1',ref['figure9']['reading_uncertainty_weight_change']),
        ('row_probe','row_probe',ref['figure9']['reading_uncertainty_activation']),
        ('column_probe','column_probe',ref['figure9']['reading_uncertainty_activation']),
        ('row_max','row_probe',ref['figure9']['reading_uncertainty_activation']),
        ('column_max','column_probe',ref['figure9']['reading_uncertainty_activation']),
    )
    for mode in ('normalized_start','normalized_end','pdptool_start','pdptool_end'):
        for metric,ref_key,unc in fig9_metrics:
            ids=ref['figure9']['epochs'];values=ref['figure9'][ref_key]
            if metric=='weight_change_l1':ids,values=ids[1:],values[1:]
            y=np.array([[r['simulation3'][mode][i][metric] for i in ids] for r in results]);reference=np.array(values)
            rmse.append({'figure':9,'condition':mode,'metric':metric,'reading_uncertainty':unc,
                         'mean_curve_rmse':float(np.sqrt(np.mean((y.mean(axis=0)-reference)**2))),
                         'seed0_rmse':float(np.sqrt(np.mean((y[0]-reference)**2)))})
    return rows,rmse


def _sustained_epoch(item_entry):
    if 'sustained_correct_through_100_epoch' in item_entry:
        return item_entry['sustained_correct_through_100_epoch']
    return sustained_correct_through_end_epoch([x['all_scored_outputs_correct'] for x in item_entry['trace']])


def evidence(results):
    n=len(results)
    a=trace(results,'focused','new','consistent');b=trace(results,'focused','new','penguin')
    c=trace(results,'focused','old','consistent');d=trace(results,'focused','old','penguin')
    inter=trace(results,'interleaved','old','penguin')
    counts={'consistent_learns_faster_at_epoch20':int((a[:,20]<b[:,20]).sum()),
            'consistent_less_interference_at_epoch100':int((c[:,-1]<d[:,-1]).sum()),
            'interleaving_reduces_penguin_interference':int((inter[:,-1]<d[:,-1]).sum())}
    counts['NPA_representation_change_exceeds_NM']=sum(np.mean([x['layers']['representation']['mean_square'] for x in r['simulation2']['NPA']])>np.mean([x['layers']['representation']['mean_square'] for x in r['simulation2']['NM']]) for r in results)
    counts['NPA_EI_exceeds_NM']=sum(np.mean([x['ei_incoming_representation'] for x in r['simulation2']['NPA']])>np.mean([x['ei_incoming_representation'] for x in r['simulation2']['NM']]) for r in results)
    counts['NPA_item_only_EI_exceeds_NM']=sum(np.mean([x['ei_item_connections_only'] for x in r['simulation2']['NPA']])>np.mean([x['ei_item_connections_only'] for x in r['simulation2']['NM']]) for r in results)
    frozen={}
    for animal in results[0]['freezing']:
        firsts=[r['freezing'][animal]['first_correct_epoch'] for r in results]
        sustained=[_sustained_epoch(r['freezing'][animal]) for r in results]
        relapses=[{'seed':int(r['seed']),'first_correct_epoch':f,'sustained_correct_through_100_epoch':s}
                  for r,f,s in zip(results,firsts,sustained) if f is not None and f!=s]
        frozen[animal]={
            'correct_by20':int(sum(r['freezing'][animal]['trace'][20]['all_scored_outputs_correct'] for r in results)),
            'sustained_from_by20_through_100':int(sum(s is not None and s<=20 for s in sustained)),
            'ever_correct_within_100':int(sum(f is not None for f in firsts)),
            'correct_by100':int(sum(r['freezing'][animal]['trace'][100]['all_scored_outputs_correct'] for r in results)),
            'relapse_after_first_correct_cases':relapses,
        }
    competitive={}
    for mode in results[0]['simulation3']:
        l1_matrix=np.array([[x['weight_change_l1'] for x in r['simulation3'][mode]] for r in results])
        mean_curve=l1_matrix.mean(axis=0)
        peak_epoch=int(np.argmax(mean_curve))
        competitive[mode]={
            'max_observed_epoch_l1':float(l1_matrix.max()),
            'mean_curve_peak_l1':float(mean_curve[peak_epoch]),
            'mean_curve_peak_epoch':peak_epoch,
            'row_activation_epoch100':stats([r['simulation3'][mode][100]['row_probe'] for r in results]),
            'column_activation_epoch200':stats([r['simulation3'][mode][200]['column_probe'] for r in results]),
            'row_max_epoch100':stats([r['simulation3'][mode][100]['row_max'] for r in results]),
            'column_max_epoch200':stats([r['simulation3'][mode][200]['column_max'] for r in results]),
        }
    return {'n_independent_pretraining_seeds':n,'direction_counts':{k:int(v) for k,v in counts.items()},'frozen':frozen,'competitive':competitive}


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(out,manifest,rows,rmse,ev):
    n=ev['n_independent_pretraining_seeds'];by={r['measure']:r for r in rows}
    def val(key):
        r=by[key];return f"{r['mean']:.3f} ± {r['sd']:.3f}"
    def table(data,headers):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in data)+'</tbody></table>'
    textrows=[[r['measure'],f"{r['paper']:.3f}",r['reference_type'],f"{r['mean']:.3f} ± {r['sd']:.3f}",f"{r['seed0']:.3f}",f"{r['mean_minus_paper']:+.3f}"]
              for r in rows if r['reference_type'].startswith('reported_prose')]
    barrows=[[r['measure'],f"{r['paper']:.6f} (±{r['reading_uncertainty']:.6f})",f"{r['mean']:.6f} ± {r['sd']:.6f}",f"{r['mean_minus_paper']:+.6f}"]
             for r in rows if r['measure'].startswith(('fig6','fig7')) and not r['measure'].endswith('_excl_fixed_bias')]
    exclrows=[[r['measure'],f"{r['paper']:.6f} (±{r['reading_uncertainty']:.6f})",f"{r['mean']:.6f} ± {r['sd']:.6f}",f"{r['mean_minus_paper']:+.6f}"]
              for r in rows if r['measure'].endswith('_excl_fixed_bias')]
    fig9_rmse_rows=[[r['condition'],r['metric'],f"±{r['reading_uncertainty']:.2f}",f"{r['mean_curve_rmse']:.5f}",f"{r['seed0_rmse']:.5f}"]
                    for r in rmse if r['figure']==9]
    direction_labels={'consistent_learns_faster_at_epoch20':'集中学习第 20 epoch：一致项目误差更低',
                      'consistent_less_interference_at_epoch100':'集中学习第 100 epoch：一致项目对旧知识干扰更少',
                      'interleaving_reduces_penguin_interference':'交错学习降低企鹅对旧知识的干扰',
                      'NPA_representation_change_exceeds_NM':'NPA 的表征层连接变化大于 NM',
                      'NPA_EI_exceeds_NM':'NPA 的更新效率 EI（含表征层偏置）高于 NM',
                      'NPA_item_only_EI_exceeds_NM':'NPA 的更新效率 EI（仅项目→表征连接）高于 NM'}
    relapse_notes=[]
    for animal,info in ev['frozen'].items():
        for case in info['relapse_after_first_correct_cases']:
            s=case['sustained_correct_through_100_epoch']
            s_text='第 100 轮仍未全对' if s is None else f'第 {s} 轮起截至第 100 轮持续全对'
            relapse_notes.append(f"{animal}（seed {case['seed']}：第 {case['first_correct_epoch']} 轮首次全对，{s_text}）")
    relapse_summary='；'.join(relapse_notes) if relapse_notes else '无中途回跳案例'

    sections=[]
    sections.append(f'''<h1>McClelland (2013) 模型复现与原文对比</h1>
<p class="lead">全部模拟条件已经实现并运行。<strong>当前结论是机制与部分趋势复现，尚不能称为原论文数值结果的完整复现。</strong></p>
<p>固定随机种子 0–{n-1}，共 {n} 个独立预训练网络/架构；单次示例固定为 seed 0。所有结果均来自实际训练。原文数字、近似读图值（附读图不确定度）与本次计算结果分别保存。</p>
<div class="note">主版本严格使用论文文字中的更新规则。公开训练矩阵与图 2 的少量差异、图 3 的误差聚合尺度、竞争学习公式与图 9 的不一致，均保留并报告。没有根据参考曲线优化参数或挑选种子。</div>
<h2>1. 执行范围与条件</h2>
<p>Rumelhart 网络：8 维表征、15 个隐藏单元、36 个输出；固定输出偏置 -2；0/1 目标；学习率 0.1；无动量、无衰减；逐样例更新。32 个基础样例预训练 1000 epoch。模拟 1 使用 9 个项目输入；模拟 2/2′ 使用 11 个输入，预留输入在预训练期间不激活。</p>
<p>模拟 1 覆盖 3 个新动物 × 2 种训练方式。模拟 2 覆盖 OPA/NPA/NM，模拟 2′ 覆盖 NPA/NN/NU，每个条件按原文做 4 次内层重复。冻结实验覆盖 6 个新项目。竞争模型覆盖论文公式主版本及有来源的规则/偏置更新时间对照。</p>
<p>图中的色带/误差条为独立种子间标准差，不是原论文的误差条，也不是置信区间。原文并未报告可直接比较的这类跨种子样本。</p>
<h2>2. 主要方向是否出现</h2>''')
    sections.append(table([[direction_labels[k],f'{v}/{n}'] for k,v in ev['direction_counts'].items()],['判据（不是显著性检验）','满足的独立种子数']))
    sections.append(f'''<p>两种表征层更新效率（EI）定义并列报告（原文报告值为 NPA 0.93、NM 0.27）：</p>
<ul>
<li><strong>含表征层共享偏置（主指标）</strong>：NPA 为 {val("npa_ei_incoming_representation")}，NM 为 {val("nm_ei_incoming_representation")}。</li>
<li><strong>仅项目→表征连接（不含共享偏置）</strong>：NPA 为 {val("npa_ei_item_connections_only")}，NM 为 {val("nm_ei_item_connections_only")}（NPA 更接近 0.93，但 NM 高于 0.27）。</li>
</ul>
<p>部分种子未满足“NPA 表征变化大于 NM”（满足 24/{n}）：观察个别种子可见预训练后 <code>rep_bias</code> 使新项目初始输出偏向某一类别或处于 sigmoid 低斜率区，但这目前仅作为<strong>待验证的候选解释</strong>，尚未做控制干预证明其为唯一成因。</p>''')
    sections.append('<h2>3. 图 3：学习与干扰</h2><p>主图按方法正文：对 fish、bird、fly、swim 的绝对误差求和，再对测试样例取平均。原图纵轴向下误差增大；这里使用常规向上误差增大的坐标，数值未翻转或缩放。空心点是近似读图值（新知识读图不确定度约 ±0.01，旧知识约 ±0.005）。</p><img src="figure3_critical_sum.png" alt="Figure 3 comparison"><p class="note">原文曲线与正文的聚合尺度存在未解决差异。下面只展示两种显式的归一化诊断，不用它们替换主指标，也不据此宣布匹配。各条件误差与预测快照已保留，拿到原作者测量脚本后可重新计算。</p><details><summary>查看误差归一化诊断</summary><img src="figure3_critical_unit_mean.png" alt="Mean across four outputs"><img src="figure3_relation_relevant_mean.png" alt="Relation relevant mean"></details>')
    sections.append('<h2>4. 图 6/7：连接变化</h2><p>主表使用各层进入参数的平均平方变化（含偏置；输出层固定偏置变化为零但计入 576 参数主分母）。下方同时导出排除 36 个固定输出偏置的 540 参数对照。</p><img src="figure6_comparison.png" alt="Figure 6"><img src="figure7_comparison.png" alt="Figure 7">')
    sections.append(table(barrows,['指标（主分母）','原图近似值（读图不确定度）','本次均值 ± SD','均值差']))
    sections.append('<details><summary>查看输出层排除 36 个固定偏置（540 参数分母）对照表</summary>'+table(exclrows,['指标（540 分母）','原图近似值（读图不确定度）','本次均值 ± SD','均值差'])+'</details>')
    sections.append('<h2>5. 正文数值与冻结实验</h2>'+table(textrows,['指标','原文报告','口径说明','本次均值 ± SD','固定 seed 0','均值差']))
    frozen_rows=[[a,f"{v['correct_by20']}/{n}",f"{v['sustained_from_by20_through_100']}/{n}",f"{v['ever_correct_within_100']}/{n}",f"{v['correct_by100']}/{n}"]
                 for a,v in ev['frozen'].items()]
    sections.append('<img src="mechanisms.png" alt="Mechanisms">'+table(frozen_rows,['冻结实验项目','第 20 轮全对','≤20 轮起截至第 100 轮持续全对','100 轮内曾全对','第 100 轮全对']))
    sections.append(f'<p>“全对”要求所有有效输出（含目标为 1 和目标为 0 的全部 28×2 个计分单元，排除屏蔽名称）均严格落在正确一侧（0.5 边界）。“截至第 100 轮持续全对”仅描述第 0–100 轮观测窗口内不再回跳，<strong>不能据此声称第 100 轮之后的最终渐近收敛</strong>。观测到的中途回跳案例：{html.escape(relapse_summary)}。</p>')
    lit=ev['competitive']['normalized_start'];p_start=ev['competitive']['pdptool_start'];p_end=ev['competitive']['pdptool_end']
    sections.append(f'''<h2>6. 图 9：竞争学习公式差异、偏置时序与探针口径</h2>
<p>按论文印刷公式将权重更新到 <code>x/n</code>（保持权重和为 1），{n} 个种子单轮最大观测 L1 变化为 {lit['max_observed_epoch_l1']:.4f}（均值曲线峰值 {lit['mean_curve_peak_l1']:.4f}），第 100 轮固定行探针活动为 {lit['row_activation_epoch100']['mean']:.4f}；原图行活动接近 0.99，第二个变化峰约 1.43（读图不确定度：权重变化约 ±0.04，活动约 ±0.03）。</p>
<div class="note"><strong>字面公式差异与随机种子无关：</strong>归一化概率向量间 L1 距离不超过 2；每轮 5 次呈现、学习率 0.1、获胜活动 ≤ 1，每轮端点 L1 变化严格不超过 5 × 0.1 × 2 = 1.0，低于原图约 1.43 的峰值。</div>
<p>公开 PDPTool 的 <code>cl_run.m</code> 使用未除以 <code>n</code> 的 <code>x</code> 作为目标。将该更新约定结合论文的 hedged softmax 与偏置规则作为<strong>诊断对照（不能认定为作者当年的实际未公开代码）</strong>：</p>
<ul>
<li><code>pdptool_start</code>（轮初加偏置）：均值曲线峰值 {p_start['mean_curve_peak_l1']:.4f}（第 {p_start['mean_curve_peak_epoch']} 轮），单种子最大观测值 {p_start['max_observed_epoch_l1']:.4f}。</li>
<li><code>pdptool_end</code>（第 1 轮从 0 偏置起步、轮末加偏置）：均值曲线峰值 {p_end['mean_curve_peak_l1']:.4f}（第 {p_end['mean_curve_peak_epoch']} 轮），单种子最大观测值 {p_end['max_observed_epoch_l1']:.4f}；第 100 轮固定行探针 {p_end['row_activation_epoch100']['mean']:.4f}（最大行探针 {p_end['row_max_epoch100']['mean']:.4f}）。</li>
</ul>
<p>此外，原图箭头标注“Activation by best row/column pattern”，而图注写“for one example member”，存在探针口径歧义。实测下表中同时保留固定探针（<code>row_probe</code>/<code>column_probe</code>）与最大探针（<code>row_max</code>/<code>column_max</code>）及 <code>start/end</code> 两种时序的近似读图 RMSE（不能笼统概括为图 9 整体 RMSE &lt; 0.01，改为最大探针也并非更吻合）：</p>
<img src="figure9_comparison.png" alt="Figure 9 literal and diagnostic comparison">''')
    sections.append(table(fig9_rmse_rows,['模式与偏置时序','比较指标','原图读图不确定度','32 种子均值曲线 RMSE','固定 seed 0 RMSE']))
    sections.append('<h2>7. 数据与代码审计</h2><p>公开 PDPTool 的 36 列数据缺少图 2 中的 tall，并包含图示未显示的 leaves/branch。主版本保留原始矩阵，没有猜测改写。原始随机种子及 2013 专用脚本未取得；图表读数有明确精度限制。详见 <a href="../../../data/schema2013/PROVENANCE.md">来源与差异记录</a>。</p><ul><li><a href="../../../notebooks/schema2013/README.md">运行说明</a> · <a href="../../../notebooks/schema2013/model.py">模型代码</a> · <a href="../../../notebooks/schema2013/experiments.py">实验代码</a></li><li><a href="comparison.csv">原文数值对比 CSV</a> · <a href="curve_rmse.csv">曲线 RMSE 与尺度对照</a> · <a href="evidence.json">全部方向判据</a></li><li><a href="run_manifest.json">运行参数、版本与哈希</a> · <a href="seed_000/results.json">预先指定 seed 0 完整结果</a></li></ul><h2>8. 原图并排核对入口</h2><p>以下为本地论文中的原始嵌入图像。数字化参考点为手工近似读数，不是作者原始数据。</p>')
    for num in (3,6,7,9):sections.append(f'<details><summary>原论文 Figure {num}</summary><img class="original" src="../../../data/schema2013/reference_figures/figure{num}.png" alt="Original figure {num}"></details>')
    sections.append('<p>参考：<a href="https://web.stanford.edu/~jlmcc/papers/McClellandOF_JEPGRapidNeocorticalLearning.pdf">McClelland (2013), DOI 10.1037/a0033812</a>；<a href="https://web.stanford.edu/group/pdplab/resources.html">Stanford PDPTool</a>。</p>')
    css='body{font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;color:#243240;max-width:1180px;margin:32px auto;padding:0 24px}h1{font-size:30px}h2{margin-top:42px;border-bottom:1px solid #dce3e9;padding:0 0 8px}a{color:#146d83}img{display:block;width:100%;height:auto;margin:20px 0}.original{max-width:900px}table{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}td,th{border-bottom:1px solid #dce3e9;padding:8px;text-align:left}th{background:#eef4f6}tr:nth-child(even){background:#fafcfd}.note{background:#fff7e7;border-left:4px solid #d4932b;padding:14px 18px;margin:20px 0}.lead{font-size:19px}details{border:1px solid #dce3e9;border-radius:5px;padding:12px;margin:16px 0}summary{cursor:pointer}@media(max-width:700px){body{padding:0 12px}table{display:block;overflow:auto}}'
    (out/'comparison.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>McClelland 2013 复现对比</title><style>'+css+'</style><body>'+''.join(sections)+'</body></html>',encoding='utf-8')


def write_analysis_manifest(folder):
    """Record the inputs and implementation that produced the comparison artifacts."""
    sources=[Path(__file__),DATA/'paper_reference.json',*sorted((DATA/'reference_figures').glob('*.png'))]
    inputs=[folder/'run_manifest.json',*sorted(folder.glob('seed_*/results.json'))]
    outputs=[folder/'comparison.json',folder/'comparison.csv',folder/'curve_rmse.csv',
             folder/'evidence.json',folder/'comparison.html',*sorted(folder.glob('*.png')),*sorted(folder.glob('*.svg'))]
    def hashes(paths):
        return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result={'hash_algorithm':'raw_bytes_sha256','analysis_source_sha256':hashes(sources),
            'input_sha256':hashes(inputs),'output_sha256':hashes(outputs),
            'python':__import__('sys').version,'numpy':np.__version__,'matplotlib':matplotlib.__version__,
            'paper_url':'https://web.stanford.edu/~jlmcc/papers/McClellandOF_JEPGRapidNeocorticalLearning.pdf',
            'reference_points':'Manual approximate visual readings, not author raw data.',
            'analysis_status':'complete'}
    (folder/'analysis_manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=ROOT/'outputs/schema2013/full');args=parser.parse_args()
    folder=args.results.resolve();manifest,results=load_results(folder)
    ref=json.loads((DATA/'paper_reference.json').read_text(encoding='utf-8'))
    for metric in ('critical_sum','critical_unit_mean','relation_relevant_mean'):fig3(results,ref['figure3'],folder,metric)
    bar_figure(results,ref['figure6'],'simulation2',6,folder)
    bar_figure(results,ref['figure7'],'simulation2prime',7,folder)
    fig9(results,ref['figure9'],folder);mechanisms(results,ref['text_values'],folder)
    rows,rmse=comparisons(results,ref);ev=evidence(results)
    write_csv(folder/'comparison.csv',rows);write_csv(folder/'curve_rmse.csv',rmse)
    for filename,data in (('comparison.json',rows),('evidence.json',ev)):
        (folder/filename).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    report(folder,manifest,rows,rmse,ev)
    write_analysis_manifest(folder)
    print(json.dumps({'n_seeds':len(results),'direction_counts':ev['direction_counts'],'report':str(folder/'comparison.html')},ensure_ascii=False))


if __name__=='__main__':main()
