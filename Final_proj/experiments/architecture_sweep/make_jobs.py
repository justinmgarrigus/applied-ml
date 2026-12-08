"""Write the report-data job list (jobs.jsonl) for queue_runner.py."""
import json, sys
from pathlib import Path
import sweep

RUNS = Path('/raid/jmg22237/applied-ml-runs')
ROOT = RUNS / 'report-data'
FROZEN = RUNS / 'long-sweep' / 'frozen'
METHODS = ['vmc_sgd', 'adam', 'minsr', 'spring']
E1_PAIRS = sweep.PRODUCTION_PAIRS[:3]
NEW_PAIRS = ((97, 971), (101, 1011), (113, 1131), (127, 1271), (131, 1311))


def frozen(family, method):
    return json.loads((FROZEN / f'{family}_{method}.json').read_text())


def job(group, priority, run_dir, family, size, method, values, pair, horizon, segment, **override):
    spec = sweep.make_spec(Path('/unused'), family, size, method, values, pair, dict(steps=segment, every=1000))
    config = dict(spec['config'], **override)
    return dict(group=group, priority=priority, run_dir=str(run_dir), config=config, horizon=horizon, segment=segment)


jobs = []
# E4: finish the stopped transformer production runs (exact resume from their checkpoints).
for run in sorted((RUNS / 'long-sweep/produce/transformer').glob('*/*/i*')):
    spec = json.loads(sorted(run.glob('spec_*.json'))[0].read_text())
    jobs.append(dict(group='E4-transformer', priority=0, run_dir=str(run), config=spec['config'],
                     horizon=100000, segment=25000))
# E1: batch-size sweep on the MLP at each optimizer's 100k-frozen setting (B=32 is the existing production).
for batch in (128, 512):
    for method in METHODS:
        f = frozen('mlp', method)
        for pair in E1_PAIRS:
            jobs.append(job(f'E1-B{batch}-{method}', 0, ROOT / f'E1/B{batch}/{method}/i{pair[0]}-s{pair[1]}',
                            'mlp', f['size'], method, f['values'], pair, 50000, 10000, batch=batch))
# E1b: model-size control at B=32 (each optimizer at the two sizes it was not frozen at).
for method in METHODS:
    f = frozen('mlp', method)
    for size in 'SML':
        if size != f['size']:
            for pair in E1_PAIRS:
                jobs.append(job(f'E1b-size{size}-{method}', 1, ROOT / f'E1b/{size}/{method}/i{pair[0]}-s{pair[1]}',
                                'mlp', size, method, f['values'], pair, 50000, 10000))
# Redundancy: five more MLP production seeds per optimizer (10 total), 100k.
for method in METHODS:
    f = frozen('mlp', method)
    for pair in NEW_PAIRS:
        jobs.append(job(f'R-mlp-{method}', 2, ROOT / f'R/mlp/{method}/i{pair[0]}-s{pair[1]}',
                        'mlp', f['size'], method, f['values'], pair, 100000, 25000))
# Redundancy: five more GNN and transformer seeds per optimizer, 100k.
for family in ('gnn', 'transformer'):
    for method in METHODS:
        f = frozen(family, method)
        for pair in NEW_PAIRS:
            jobs.append(job(f'R-{family}-{method}', 3, ROOT / f'R/{family}/{method}/i{pair[0]}-s{pair[1]}',
                            family, f['size'], method, f['values'], pair, 100000, 25000))
path = ROOT / 'jobs.jsonl'
existing = {json.loads(l)['run_dir'] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
with path.open('a') as stream:
    for j in jobs:
        if j['run_dir'] not in existing:
            stream.write(json.dumps(j) + '\n')
from collections import Counter
print(Counter((j['priority'], j['group'].split('-')[0]) for j in jobs))


def add_ablations():
    """E5: Born vs floor sampling; E6: exponential vs Cartesian output map (MLP, frozen settings)."""
    extra = []
    for method in METHODS:
        f = frozen('mlp', method)
        for pair in E1_PAIRS:
            extra.append(job(f'E5-born-{method}', 1, ROOT / f'E5/born/{method}/i{pair[0]}-s{pair[1]}',
                             'mlp', f['size'], method, f['values'], pair, 50000, 10000, sampling_floor=0.0))
            extra.append(job(f'E6-exp-{method}', 2, ROOT / f'E6/exponential/{method}/i{pair[0]}-s{pair[1]}',
                             'mlp', f['size'], method, f['values'], pair, 50000, 10000,
                             sampling_floor=0.0, amplitude_map='exponential'))
    existing = {json.loads(l)['run_dir'] for l in path.read_text().splitlines() if l.strip()}
    with path.open('a') as stream:
        for j in extra:
            if j['run_dir'] not in existing:
                stream.write(json.dumps(j) + '\n')
    print('ablations added', len(extra))


add_ablations()
