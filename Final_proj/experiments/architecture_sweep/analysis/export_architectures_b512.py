"""Architecture x optimizer at batch 512 (quantum Hall), compared at the furthest step all four optimizers
reached within each architecture, next to the batch-32 result of the same configurations at that step.

Output: $APPLIED_ML_RUNS/report-data/architecture_search_batch512.csv
Each optimizer uses the configuration selected for it at batch 32 (architecture search); only the
batch changes. MLP: 100k updates. GNN and attention: large-batch runs are slow and were stopped early,
so they are compared at 10k (GNN) and 4k (attention) updates.
"""
import csv
import json
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import numpy as np

RUNS = paths.RUNS
DATA = paths.REPORT
ARCHS = [('MLP', 'mlp', 100000), ('Attention (transformer)', 'transformer', 4000), ('GNN', 'gnn', 10000)]
OPTS = [('SGD', 'vmc_sgd'), ('SGD + momentum', 'momentum'), ('Adam', 'adam'), ('RMSProp', 'rmsprop'),
        ('MinSR', 'minsr'), ('SPRING', 'spring'), ('Simulated annealing', 'sa')]
EXTRA = DATA / 'extra-optimizers'


def curve(run_dir):
    path = run_dir / 'curve.csv'
    return {int(r['step']): float(r['energy']) for r in csv.DictReader(path.open())} if path.exists() else {}


def at(dirs, step):
    return np.array([c[step] for c in (curve(d) for d in dirs) if step in c])


def stats(v):
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, np.median(v), v.min(), len(v)) if len(v) else (None,) * 4 + (0,)


def main():
    rows = []
    for label, arch, step in ARCHS:
        for opt_label, opt in OPTS:
            notes = ''
            if opt == 'sa':
                if arch != 'mlp':
                    continue
                sa = np.array([json.loads(p.read_text())['best_energy'] for p in (EXTRA / 'sa').glob('test_i*.json')])
                m512, s512, med512, best512, n512 = stats(sa)
                m32, s32, med32, best32, n32 = m512, s512, med512, None, n512
                notes = ('no batch: every proposal scored with the exact energy (8,512 configurations); best visited '
                         'state after 100,000 proposals; same value in both batch columns; MLP only')
                size = 'M'
            elif opt in ('momentum', 'rmsprop'):
                if arch == 'mlp':
                    b512 = list((EXTRA / 'batch512' / opt).glob('i*'))
                    b32 = list((EXTRA / 'produce' / opt).glob('*/i*'))
                    notes = 'lighter tuning (4 settings, selected at batch 32 and 20k updates)'
                else:
                    b512 = list((EXTRA / f'architectures/{arch}/B512' / opt).glob('i*'))
                    b32 = list((EXTRA / f'architectures/{arch}/B32' / opt).glob('i*'))
                    notes = 'UNTUNED for this architecture: MLP-selected settings, size M (as Adam); deadline run'
                size = 'M'
            if opt != 'sa':
                if opt not in ('momentum', 'rmsprop'):
                    b512 = (list((DATA / 'E1/B512' / opt).glob('i*')) if arch == 'mlp'
                            else list((DATA / f'E7/{arch}/B512' / opt).glob('i*')))
                    b32 = list((RUNS / 'long-sweep/produce' / arch / opt).glob('*/i*')) + list((DATA / 'R' / arch / opt).glob('i*'))
                    size = json.loads((RUNS / f'long-sweep/frozen/{arch}_{opt}.json').read_text())['size']
                m512, s512, med512, best512, n512 = stats(at(b512, step))
                m32, s32, med32, best32, n32 = stats(at(b32, step))
            rows.append(dict(architecture=label, optimizer=opt_label, compared_at_updates=step,
                             b512_mean=m512, b512_std=s512, b512_median=med512, b512_best_seed=best512, b512_n=n512,
                             b32_mean=m32, b32_std=s32, b32_median=med32, b32_n=n32,
                             selected_size=size, notes=notes))
    out = DATA / 'architecture_search_batch512.csv'
    fields = list(rows[0])
    with out.open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{r[k]:.6g}' if isinstance(r[k], (float, np.floating)) else ('' if r[k] is None else r[k]))
                        for k in fields})
    print(out)
    for r in rows:
        f = lambda m, s, n: f'{m:.4f}±{s:.4f} (n={n})' if m is not None else 'pending'
        print(f"{r['architecture'][:11]:11s} {r['optimizer']:20s} @{r['compared_at_updates'] // 1000:>3d}k  "
              f"B512 {f(r['b512_mean'], r['b512_std'], r['b512_n'])}   B32 {f(r['b32_mean'], r['b32_std'], r['b32_n'])}")


if __name__ == '__main__':
    main()
