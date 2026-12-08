"""Architecture-search result: best (selected) configuration per architecture x optimizer, quantum Hall.

Output: $APPLIED_ML_RUNS/report-data/architecture_search.csv
For each (architecture, optimizer): the model size and hyperparameters selected by successive halving
at 100k updates on the tuning seeds, then the exact final energy error of that configuration on the
test seeds (batch 32, 100k updates): mean, std, median, best seed, worst seed, and mean fidelity.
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
ARCHS = [('MLP', 'mlp'), ('Attention (transformer)', 'transformer'), ('GNN', 'gnn')]
OPTS = [('SGD', 'vmc_sgd'), ('Adam', 'adam'), ('MinSR', 'minsr'), ('SPRING', 'spring')]
PARAMS = {('mlp', 'S'): 6402, ('mlp', 'M'): 14466, ('mlp', 'L'): 23042,
          ('transformer', 'S'): 7154, ('transformer', 'M'): 14002, ('transformer', 'L'): 20582,
          ('gnn', 'S'): 7682, ('gnn', 'M'): 13718, ('gnn', 'L'): 23474}
SHAPE = {('mlp', 'S'): '32 wide x 6 layers', ('mlp', 'M'): '64 wide x 4 layers', ('mlp', 'L'): '64 wide x 6 layers',
         ('transformer', 'S'): 'width 16 x 3 blocks', ('transformer', 'M'): 'width 28 x 2 blocks',
         ('transformer', 'L'): 'width 28 x 3 blocks',
         ('gnn', 'S'): 'width 32 x 2 rounds', ('gnn', 'M'): 'width 36 x 3 rounds', ('gnn', 'L'): 'width 48 x 3 rounds'}


def final(run_dir):
    path = run_dir / 'curve.csv'
    if not path.exists():
        return None
    for r in csv.DictReader(path.open()):
        if int(r['step']) == 100000:
            return float(r['energy']), float(r['fidelity'])
    return None


def main():
    rows = []
    for arch_label, arch in ARCHS:
        for opt_label, opt in OPTS:
            frozen = json.loads((RUNS / f'long-sweep/frozen/{arch}_{opt}.json').read_text())
            dirs = list((RUNS / 'long-sweep/produce' / arch / opt).glob('*/i*')) + list((DATA / 'R' / arch / opt).glob('i*'))
            results = [f for f in (final(d) for d in dirs) if f is not None]
            e = np.array([x[0] for x in results])
            f = np.array([x[1] for x in results])
            v = frozen['values']
            rows.append(dict(
                architecture=arch_label, optimizer=opt_label,
                mean_energy_error=e.mean(), std_energy_error=e.std(ddof=1), median_energy_error=np.median(e),
                best_seed_energy_error=e.min(), worst_seed_energy_error=e.max(), mean_fidelity=f.mean(), n_seeds=len(e),
                selected_size=frozen['size'], parameters=PARAMS[(arch, frozen['size'])], shape=SHAPE[(arch, frozen['size'])],
                learning_rate=v['learning_rate'], step_cap=v['max_norm'], damping=v.get('damping', ''),
                memory_mu=0.9 if opt == 'spring' else ''))
    fields = list(rows[0])
    out = DATA / 'architecture_search.csv'
    with out.open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{r[k]:.6g}' if isinstance(r[k], (float, np.floating)) else r[k]) for k in fields})
    print(out)
    for r in rows:
        print(f"{r['architecture'][:11]:11s} {r['optimizer']:7s} mean={r['mean_energy_error']:.3f} std={r['std_energy_error']:.3f} "
              f"best={r['best_seed_energy_error']:.3f} F={r['mean_fidelity']:.3f} n={r['n_seeds']} size={r['selected_size']}")


if __name__ == '__main__':
    main()
