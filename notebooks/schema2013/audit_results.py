"""Verify exported artifacts against source files and actual saved networks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from model import Rumelhart
from materials import ROOT,DATA,BASE,base_patterns,new_patterns,known_patterns,fig3_errors
from experiments import sustained_correct_through_end_epoch
from run_all import hash_source_file


def verify_manifest_sources(manifest, repo_root=ROOT):
    algorithm = manifest.get('source_hash_algorithm', 'raw_bytes_sha256')
    for name, expected in manifest['source_sha256'].items():
        rel = Path(name.replace('\\', '/'))
        actual = hash_source_file(repo_root / rel, algorithm)
        assert actual == expected, f'{rel.as_posix()} changed since training ({algorithm})'
    return algorithm


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=ROOT/'outputs/schema2013/full');args=parser.parse_args()
    folder=args.results.resolve();manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete'
    hash_algorithm=verify_manifest_sources(manifest,ROOT)
    # Downloaded / archival PDPTool files always retain raw-byte SHA-256 checks.
    source=json.loads((DATA/'source_manifest.json').read_text(encoding='utf-8'))
    for f in source['files']:
        assert hashlib.sha256((DATA/'source_pdptool'/f['file']).read_bytes()).hexdigest()==f['sha256']
    original=(DATA/'source_pdptool/EightThings.pat').read_text().splitlines()
    base=base_patterns()
    for line,p in zip(original,base):
        values=np.array(list(map(int,line.split()[1:])))
        assert int(np.argmax(values[:8]))==p.item
        assert int(np.argmax(values[8:12]))==p.relation
        np.testing.assert_array_equal(values[12:],p.target)
    assert len(original)==len(base)==32
    checks=0
    old=known_patterns(('canary','robin','salmon','sunfish'))
    for seed in manifest['seed_list']:
        f=folder/f'seed_{seed:03d}'
        results=json.loads((f/'results.json').read_text(encoding='utf-8'))
        assert results['seed']==seed
        model=Rumelhart.from_state(np.load(f/'pretrained_9_inputs.npz'))
        for animal in ('trout','cardinal','penguin'):
            for mode in ('focused','interleaved'):
                history=results['simulation1'][animal+'_'+mode]
                assert len(history)==101
                for group,patterns in (('new',new_patterns(animal)),('old',old)):
                    actual=fig3_errors(model,patterns)
                    for k,v in actual.items():
                        np.testing.assert_allclose(history[0][group][k],v,atol=1.e-13)
                    checks+=1
                if seed==0:
                    snapshots=np.load(f/f'{animal}_{mode}_trajectory.npz')
                    for epoch in (0,20,100):
                        loaded=Rumelhart.from_state({k:snapshots[k][epoch] for k in Rumelhart.keys})
                        for group,patterns in (('new',new_patterns(animal)),('old',old)):
                            for k,v in fig3_errors(loaded,patterns).items():
                                np.testing.assert_allclose(history[epoch][group][k],v,atol=1.e-13)
                            checks+=1
        assert all(x['frozen_parameters_unchanged'] for x in results['freezing'].values())
        for item_data in results['freezing'].values():
            if 'sustained_correct_through_100_epoch' in item_data:
                flags=[r['all_scored_outputs_correct'] for r in item_data['trace']]
                assert item_data['sustained_correct_through_100_epoch']==sustained_correct_through_end_epoch(flags)
                checks+=1
        for mode in ('normalized_start','normalized_end'):
            for row in results['simulation3'][mode]:
                np.testing.assert_allclose([row['weight_sum_min'],row['weight_sum_max']],1.,atol=1.e-13)
                assert row['weight_change_l1']<=1.+1.e-12
    pngs=list(folder.glob('*.png'));svgs=list(folder.glob('*.svg'))
    assert len(pngs)>=7 and len(pngs)==len(svgs)
    report={'source_and_training_hashes':'pass','source_hash_algorithm':hash_algorithm,
            'public_matrix_roundtrip':'pass',
            'independent_seeds':len(manifest['seed_list']),'checkpoint_metric_comparisons':checks,
            'competitive_literal_invariants':'pass','saved_figures':len(pngs),'status':'pass'}
    (folder/'artifact_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
