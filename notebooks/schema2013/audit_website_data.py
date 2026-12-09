"""Check browser display data against saved runs, rather than trusting the exporter."""
import hashlib
import json
from pathlib import Path
import numpy as np
from materials import ROOT, AI, ITEMS, known_patterns
from model import Rumelhart, Competitive, grid_patterns


def main():
    folder=ROOT/'outputs/schema2013/full_v2'
    script=(ROOT/'website/schema_data.js').read_text(encoding='utf-8')
    data=json.loads(script.split('=',1)[1].strip().removesuffix(';'))
    manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    results=[json.loads((folder/f'seed_{s:03d}/results.json').read_text(encoding='utf-8')) for s in manifest['seed_list']]
    checks=0
    def close(actual,expected,tolerance=5.01e-5):
        nonlocal checks
        np.testing.assert_allclose(actual,expected,rtol=0,atol=tolerance)
        checks+=1
    assert data['provenance']['seeds']==manifest['seed_list']==list(range(32))
    for metric,curves in data['sim1']['curves'].items():
        for key,curve in curves.items():
            animal,mode,which=key.split('_')
            animals=('trout','cardinal') if animal=='consistent' else (animal,)
            values=np.array([np.mean([[t[which][metric] for t in r['simulation1'][a+'_'+mode]] for a in animals],axis=0) for r in results])
            close(curve['mean'],values.mean(axis=0));close(curve['sd'],values.std(axis=0,ddof=1));close(curve['seed0'],values[0])
    for mode,entry in data['sim3'].items():
        for field,metric in [('dw','weight_change_l1'),('row_probe','row_probe'),('col_probe','column_probe'),('row_max','row_max'),('col_max','column_max')]:
            values=np.array([[t[metric] for t in r['simulation3'][mode]] for r in results])
            close(entry[field+'_mean'],values.mean(axis=0));close(entry[field+'_sd'],values.std(axis=0,ddof=1))
            if field+'_seed0' in entry:close(entry[field+'_seed0'],values[0])
        with np.load(folder/'seed_000'/f'competitive_{mode}_trajectory.npz') as archive:
            close(entry['seed0_weights'],archive['weights'],5.01e-4)
            model=Competitive(np.random.default_rng(0));activities=[];winners=[]
            for weights,bias in zip(archive['weights'],archive['biases']):
                model.w=weights;model.bias=bias
                probes=np.concatenate(grid_patterns())
                activities.append([model.activations(p) for p in probes])
                winners.append([int(np.argmax(model.w@p+model.bias)) for p in probes])
            close(entry['seed0_probe_activity'],activities,5.01e-6)
            close(entry['seed0_probe_winner'],winners,0)
    for animal,entry in data['sim2']['freezing'].items():
        values=np.array([[t['incorrect_outputs'] for t in r['freezing'][animal]['trace']] for r in results])
        close(entry['incorrect_mean'],values.mean(axis=0));close(entry['incorrect_sd'],values.std(axis=0,ddof=1));close(entry['incorrect_seed0'],values[0],0)
        assert entry['correct_by_seed']==[[t['all_scored_outputs_correct'] for t in r['freezing'][animal]['trace']] for r in results]
        assert entry['sustained_epoch_by_seed']==[r['freezing'][animal]['sustained_correct_through_100_epoch'] for r in results]
        checks+=2
    for figure,experiment in [('fig6','simulation2'),('fig7','simulation2prime')]:
        for condition,layers in data['sim2'][figure].items():
            for layer,entry in layers.items():
                source_layer='output' if layer=='output_540' else layer
                metric='mean_square_excluding_fixed_bias' if layer=='output_540' else 'mean_square'
                values=np.array([np.mean([trial['layers'][source_layer][metric] for trial in r[experiment][condition]]) for r in results])
                close(entry['mean'],values.mean(),1e-15);close(entry['sd'],values.std(ddof=1),1e-15)
    for condition,scopes in data['sim2']['ei'].items():
        for scope,entry in scopes.items():
            metric='ei_item_connections_only' if scope=='item_only' else 'ei_incoming_representation'
            values=np.array([np.mean([trial[metric] for trial in r['simulation2'][condition]]) for r in results])
            close(entry['mean'],values.mean(),5.01e-6);close(entry['sd'],values.std(ddof=1),5.01e-6)
    # Independently rebuild predictions from actual weight snapshots; ensure isa/can
    # and old/new pattern indices were not swapped when making browser output bars.
    from materials import new_patterns
    crit=[AI[x] for x in ('bird','fish','fly','swim')]
    for key,entry in data['sim1']['seed0']['branches'].items():
        animal,_=key.split('_')
        patterns=new_patterns(animal)+known_patterns(('canary','robin','salmon','sunfish'))
        with np.load(folder/'seed_000'/f'{key}_trajectory.npz') as archive:
            for epoch in (0,20,100):
                model=Rumelhart.from_state({k:archive[k][epoch] for k in Rumelhart.keys})
                predictions=model.predict(patterns)
                close(entry['new_rep'][epoch],model.sigmoid(model.item_rep[8]+model.rep_bias))
                close(entry['all_rep'][epoch],model.sigmoid(model.item_rep+model.rep_bias))
                for prefix,item in [('new',animal),('robin','robin'),('salmon','salmon')]:
                    for relation in ('isa','can'):
                        index=next(i for i,p in enumerate(patterns) if p.name.lower()==item+'_'+relation)
                        close(entry[prefix+'_'+relation+'_crit'][epoch],predictions[index,crit])
    # Validate all input/output hashes for both generated artifact families.
    hash_count=0
    for filename in ('analysis_manifest.json','website_manifest.json'):
        record=json.loads((folder/filename).read_text(encoding='utf-8'))
        for key,mapping in record.items():
            if key.endswith('_sha256'):
                for relative,expected in mapping.items():
                    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected, relative
                    hash_count+=1
    report={'status':'pass','array_or_statistic_comparisons':checks,'raw_hashes_verified':hash_count,
            'display_tolerance':{'curves_and_activations':5.01e-5,'competitive_weights':5.01e-4},
            'seed0_predictions_recomputed_epochs':[0,20,100]}
    (folder/'website_data_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
