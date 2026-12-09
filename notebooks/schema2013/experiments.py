"""All simulations in the article, with independent, recorded random streams."""
from pathlib import Path
import json
import numpy as np
from model import Rumelhart, Competitive, layer_changes, grid_patterns
from materials import base_patterns, new_patterns, known_patterns, fig3_errors, sim2_error


def stream(seed, *path):
    return np.random.default_rng(np.random.SeedSequence([seed, *path]))


def pretrain(seed, n_items, output_dir):
    rng = stream(seed, 100, n_items)
    model = Rumelhart(n_items, rng)
    initial = model.state()
    base = base_patterns()
    curve = []
    for epoch in range(1001):
        if epoch % 20 == 0:
            error = model.predict(base) - np.array([p.target for p in base])
            curve.append({'epoch': epoch, 'mean_sse': float(np.mean(np.sum(error**2, axis=1)))})
        if epoch < 1000:
            model.epoch(base, rng)
    assert np.array_equal(initial['item_rep'][8:], model.item_rep[8:])
    np.savez_compressed(output_dir / f'pretrained_{n_items}_inputs.npz', **model.state())
    return model, curve


def simulation1(model, seed, output_dir):
    base = base_patterns()
    interference = known_patterns(('canary','robin','salmon','sunfish'))
    result = {}
    for animal_id, animal in enumerate(('trout','cardinal','penguin')):
        new = new_patterns(animal)
        for mode_id, mode in enumerate(('focused','interleaved')):
            branch = model.clone()
            train = new if mode == 'focused' else base + new
            rng = stream(seed, 1, animal_id, mode_id)
            history, representations, predictions, states = [], [], [], {}
            for epoch in range(101):
                history.append({'epoch':epoch, 'new_presentations':epoch*2,
                                'total_updates':epoch*len(train),
                                'new':fig3_errors(branch,new), 'old':fig3_errors(branch,interference)})
                if seed == 0:
                    representations.append(branch.sigmoid(branch.item_rep + branch.rep_bias))
                    predictions.append(branch.predict(new + interference))
                    for k,v in branch.state().items():
                        states.setdefault(k,[]).append(v)
                if epoch < 100:
                    branch.epoch(train, rng)
            result[animal+'_'+mode] = history
            if seed == 0:
                np.savez_compressed(output_dir / f'{animal}_{mode}_trajectory.npz',
                                    representation=np.array(representations),
                                    predictions=np.array(predictions),
                                    **{k:np.array(v) for k,v in states.items()})
    return result


def plasticity_run(branch, train, rng):
    before = branch.state()
    new = [p for p in train if p.novel]
    old = [p for p in train if not p.novel]
    before_error = {k:sim2_error(branch,p) for k,p in (('new',new),('old',old)) if p}
    path = {'item_l1':0.,'rep_incoming_l1':0.}
    for _ in range(5):
        step = branch.epoch(train,rng,track=True)
        for k in path:
            path[k] += step[k]
    after = branch.state()
    d_item = float(np.abs(after['item_rep']-before['item_rep']).sum())
    d_bias = float(np.abs(after['rep_bias']-before['rep_bias']).sum())
    predictions=branch.predict(train)
    corr=np.corrcoef(predictions)
    mean_target=np.mean([p.target for p in train],axis=0)
    return {'before_error':before_error,
            'after_error':{k:sim2_error(branch,p) for k,p in (('new',new),('old',old)) if p},
            'layers':layer_changes(before,after),
            'ei_incoming_representation':(d_item+d_bias)/path['rep_incoming_l1'] if path['rep_incoming_l1'] else None,
            'ei_item_connections_only':d_item/path['item_l1'] if path['item_l1'] else None,
            'update_l1':path, 'net_l1':{'item':d_item,'rep_bias':d_bias},
            'minimum_between_output_correlation':float(corr[np.triu_indices(len(train),1)].min()),
            'output_mean_target_correlations':[float(np.corrcoef(o,mean_target)[0,1]) for o in predictions]}


def simulation2(model, seed):
    opa = known_patterns(('canary','salmon','sunfish'))
    familiar = known_patterns(('canary','salmon'))
    nm = sum([new_patterns(n,8+i) for i,n in enumerate(('xyzzx','yzxxy','zxyyz'))],[])
    result={'OPA':[],'NPA':[],'NM':[]}
    for c_id,c in enumerate(result):
        for run in range(4):
            animal='trout' if run < 2 else 'cardinal'
            train=opa if c=='OPA' else nm if c=='NM' else familiar+new_patterns(animal)
            row=plasticity_run(model.clone(),train,stream(seed,2,c_id,run))
            row.update({'run':run,'variant':animal if c=='NPA' else c})
            result[c].append(row)
    return result


def simulation2prime(model, seed):
    opa=known_patterns(('canary','salmon','sunfish'))
    result={'NPA':[],'NN':[],'NU':[]}
    for c_id,c in enumerate(result):
        for run in range(4):
            rng=stream(seed,3,c_id,run)
            animal='trout' if run < 2 else 'cardinal'
            if c=='NN':
                branch=Rumelhart(11,rng)
            elif c=='NU':
                branch=model.new_units(rng)
            else:
                branch=model.clone()
            train=known_patterns(('canary','salmon'))+new_patterns(animal) if c=='NPA' else opa
            row=plasticity_run(branch,train,rng)
            row.update({'run':run,'variant':animal if c=='NPA' else c})
            result[c].append(row)
    return result


def sustained_correct_through_end_epoch(all_correct_flags):
    """Earliest epoch k with all scored outputs correct for every epoch k..end.

    Describes behavior through the final recorded epoch (100) only; it does not
    certify asymptotic convergence beyond the simulated window.
    """
    flags = [bool(x) for x in all_correct_flags]
    return next((i for i in range(len(flags)) if all(flags[i:])), None)


def freezing(model,seed):
    result={}
    for index,animal in enumerate(('trout','cardinal','penguin','xyzzx','yzxxy','zxyyz')):
        branch=model.clone(); before=branch.state()
        train=new_patterns(animal)
        rng=stream(seed,4,index)
        trace=[]
        target=np.array([p.target for p in train]);mask=np.array([p.mask for p in train],dtype=bool)
        for epoch in range(101):
            pred=branch.predict(train)
            # Every scored output (both target=1 and target=0, excluding masked names)
            # must lie strictly on the correct side of the 0.5 boundary.
            correct=np.where(target>.5,pred>.5,pred<.5)
            trace.append({'epoch':epoch,'all_scored_outputs_correct':bool(correct[mask].all()),
                          'incorrect_outputs':int((~correct[mask]).sum()),
                          'critical_error':sim2_error(branch,train)})
            if epoch<100:
                branch.epoch(train,rng,freeze_except_item=8)
        after=branch.state()
        for k in branch.keys:
            if k=='item_rep':
                assert np.array_equal(before[k][np.arange(11)!=8],after[k][np.arange(11)!=8])
            else:
                assert np.array_equal(before[k],after[k])
        flags=[r['all_scored_outputs_correct'] for r in trace]
        result[animal]={'first_correct_epoch':next((r['epoch'] for r in trace if r['all_scored_outputs_correct']),None),
                        'sustained_correct_through_100_epoch':sustained_correct_through_end_epoch(flags),
                        'trace':trace,'frozen_parameters_unchanged':True}
    return result


def simulation3(seed,output_dir):
    rows,columns=grid_patterns()
    result={}
    for mode in ('normalized','pdptool'):
        for timing in ('start','end'):
            # Identical starting weights and orders for all convention checks.
            rng=stream(seed,5)
            model=Competitive(rng,mode,timing)
            trace=[]; weights=[]; biases=[]
            for epoch in range(201):
                change=0. if epoch==0 else model.epoch(rows if epoch<=100 else columns,rng)
                row_acts=[float(model.activations(p).max()) for p in rows]
                col_acts=[float(model.activations(p).max()) for p in columns]
                trace.append({'epoch':epoch,'weight_change_l1':change,
                              'row_probe':row_acts[0],'column_probe':col_acts[0],
                              'row_mean':float(np.mean(row_acts)),'column_mean':float(np.mean(col_acts)),
                              'row_max':max(row_acts),'column_max':max(col_acts),
                              'weight_sum_min':float(model.w.sum(axis=1).min()),
                              'weight_sum_max':float(model.w.sum(axis=1).max()),
                              'bias_sum':float(model.bias.sum())})
                if seed==0:
                    weights.append(model.w.copy());biases.append(model.bias.copy())
            key=mode+'_'+timing
            result[key]=trace
            if seed==0:
                np.savez_compressed(output_dir/f'competitive_{key}_trajectory.npz',
                                    weights=np.array(weights),biases=np.array(biases))
    return result


def run_seed(seed,output_dir):
    folder=Path(output_dir)/f'seed_{seed:03d}';folder.mkdir(parents=True,exist_ok=True)
    sim1,p1=pretrain(seed,9,folder)
    sim2,p2=pretrain(seed,11,folder)
    result={'seed':seed,'pretraining':{'9':p1,'11':p2},
            'simulation1':simulation1(sim1,seed,folder),
            'simulation2':simulation2(sim2,seed),
            'simulation2prime':simulation2prime(sim2,seed),
            'freezing':freezing(sim2,seed),
            'simulation3':simulation3(seed,folder)}
    (folder/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return {'seed':seed,'pretraining_sse':p2[-1]['mean_sse'],
            'npa_ei':float(np.mean([r['ei_incoming_representation'] for r in result['simulation2']['NPA']])),
            'nm_ei':float(np.mean([r['ei_incoming_representation'] for r in result['simulation2']['NM']]))}
