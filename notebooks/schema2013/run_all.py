"""Run all original simulation conditions; default seeds fixed BEFORE results."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
from experiments import run_seed
from materials import ROOT, DATA


SOURCE_HASH_ALGORITHM = 'lf_normalized_sha256_v1'


def hash_source_file(path: Path, algorithm: str = SOURCE_HASH_ALGORITHM) -> str:
    raw = path.read_bytes()
    if algorithm == 'raw_bytes_sha256':
        return hashlib.sha256(raw).hexdigest()
    if algorithm == 'lf_normalized_sha256_v1':
        return hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()
    raise ValueError(f'Unsupported source hash algorithm: {algorithm!r}')


def normalize_manifest_hashes(mapping: dict[str, str]) -> dict[str, str]:
    return {k.replace('\\', '/'): v for k, v in mapping.items()}


def git_metadata(repo_root: Path) -> dict[str, object]:
    try:
        head = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        )
        if not head:
            return {'git_head': 'unknown', 'git_dirty': 'unknown'}
        return {'git_head': head, 'git_dirty': bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {'git_head': 'unknown', 'git_dirty': 'unknown'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,default=32,help='Use every seed in range(N), no seed selection')
    parser.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/schema2013/full')
    parser.add_argument('--resume',action='store_true',help='Reuse results only when code/data signature matches')
    args=parser.parse_args()
    if args.seeds<1 or args.workers<1:parser.error('seeds and workers must be positive')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('materials.py'),
             Path(__file__).with_name('experiments.py'),DATA/'base_patterns.json']
    hashes={f.relative_to(ROOT).as_posix():hash_source_file(f,SOURCE_HASH_ALGORITHM) for f in sources}
    manifest_path=args.output/'run_manifest.json'
    if args.resume:
        if not manifest_path.exists():parser.error('--resume requires an existing run manifest')
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        old_algo=old.get('source_hash_algorithm','raw_bytes_sha256')
        expected={f.relative_to(ROOT).as_posix():hash_source_file(f,old_algo) for f in sources}
        if normalize_manifest_hashes(old['source_sha256'])!=expected:
            parser.error('Code/data changed; use a new output directory')
    elif any(args.output.glob('seed_*/results.json')):
        parser.error('Output already contains results; choose a new directory or --resume')
    git_info=git_metadata(ROOT)
    manifest={'started_utc':datetime.now(timezone.utc).isoformat(),'seed_list':list(range(args.seeds)),
              'representative_seed':0,'workers':args.workers,
              'source_hash_algorithm':SOURCE_HASH_ALGORITHM,'source_sha256':hashes,
              'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
              **git_info,
              'settings':{'pretraining_epochs':1000,'learning_rate':.1,'weight_range':[-.45,.45],
                          'output_bias':-2.,'output_bias_trainable':False,'momentum':0.,'weight_decay':0.,
                          'targets':[0,1],'new_names_masked':True,'representation_units':8,'hidden_units':15,
                          'output_units':36,'sim1_epochs':100,'sim2_epochs':5,
                          'sim2_repeats':4,'competitive_gamma':1.7,'competitive_C':4.,
                          'competitive_lr':.1,'competitive_epochs':200},
              'status':'running'}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    start=time.perf_counter()
    seeds=[s for s in range(args.seeds) if not (args.resume and (args.output/f'seed_{s:03d}/results.json').exists())]
    if args.workers == 1:
        for seed in seeds:
            print(json.dumps(run_seed(seed,str(args.output))),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run_seed,s,str(args.output)):s for s in seeds}
            for future in as_completed(futures):
                print(json.dumps(future.result()),flush=True)
    manifest.update(status='complete',elapsed_seconds=time.perf_counter()-start,
                    completed_utc=datetime.now(timezone.utc).isoformat())
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(f'Complete: {args.output}',flush=True)


if __name__=='__main__':
    main()
