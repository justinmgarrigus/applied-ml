"""Export the two-panel main result (Ising | quantum Hall at batch 512) as CSV. Rerunnable.

Output: /raid/jmg22237/applied-ml-runs/report-data/main_results.csv
One row per (subplot, optimizer): mean final energy error (bar), std across seeds (error bar), n, and
context columns. Energies are exact. Lower is better; 0 is the exact ground state.
"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

RUNS = Path('/raid/jmg22237/applied-ml-runs')
DATA = RUNS / 'report-data'
OPTIMIZERS = [('SGD', 'vmc_sgd', 'sgd'), ('SGD + momentum', 'momentum', 'momentum'), ('Adam', 'adam', 'adam'),
              ('RMSProp', 'rmsprop', 'rmsprop'), ('MinSR', 'minsr', 'damped-minsr'), ('SPRING', 'spring', 'spring'),
              ('Simulated annealing', 'sa', 'sa')]
HORIZON = 100000


def stats(values):
    v = np.array(values, dtype=float)
    return dict(mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, n=len(v), median=np.median(v), best=v.min())


def curve_value(run_dir, step):
    path = Path(run_dir) / 'curve.csv'
    if not path.exists():
        return None
    for row in csv.DictReader(path.open()):
        if int(row['step']) == step:
            return float(row['energy'])
    return None


def ising_rows():
    rows = []
    tests = []
    for sub in ('results', 'results_extra_optimizers'):
        tests += [json.loads(p.read_text()) for p in (RUNS / 'ising-e2' / sub / 'test').glob('*.json')]
    for label, _, key in OPTIMIZERS:
        if key == 'sa':
            ref = json.loads(subprocess.check_output(
                ['git', '-C', '/raid/jmg22237/applied-ml', 'show',
                 'origin/Yiming-dev:Final_proj/benchmarks/ising/optimizer_comparison/stage3_final_results.json']))
            values = [r['best_error'] for r in ref if r['method'] == 'sa']
            note = ("Yiming's stage-3 protocol: 10,000 exact-energy proposals, best visited state, 10 seeds; "
                    "not the E2 protocol used for the other rows")
            horizon, batch = '10,000 proposals', 'n/a (exact energy)'
        else:
            values = [max(r['error'], 1e-15) for r in tests
                      if r['n'] == 6 and r['alpha'] == 2 and r['batch'] == 128 and r['method'] == key]
            note = 'E2 protocol: 16-trial random search on 3 tuning seeds (worst-seed selection), 10 test seeds'
            if key == 'spring':
                note += '; every seed at machine precision (~1e-15), floored at 1e-15'
            horizon, batch = '1,000 updates', 128
        s = stats(values)
        rows.append(dict(subplot='Ising (6 spins)', optimizer=label, unit='J', batch=batch, horizon=horizon,
                         status='measured', estimate_low=None, estimate_high=None, **s, notes=note))
    return rows


LABEL_OF = {'vmc_sgd': 'SGD', 'adam': 'Adam'}


def curve_map(run_dir):
    path = Path(run_dir) / 'curve.csv'
    return {int(r['step']): float(r['energy']) for r in csv.DictReader(path.open())} if path.exists() else {}


def fqhe_rows():
    rows = []
    for label, key, _ in OPTIMIZERS:
        if key == 'sa':
            sa = [json.loads(p.read_text()) for p in (DATA / 'extra-optimizers/sa').glob('test_i*.json')]
            values = [r['best_energy'] for r in sa]
            note = ('no batch: scores every proposal with the exact energy over all 8,512 configurations; best visited '
                    'state; 100,000 proposals; 5 test seeds; MLP size M')
            batch, horizon = 'n/a (exact energy)', '100,000 proposals'
        else:
            if key in ('momentum', 'rmsprop'):
                dirs = list((DATA / 'extra-optimizers/batch512' / key).glob('i*'))
                note = ('lighter tuning (4 settings selected at batch 32, 20k updates); MLP size M; '
                        'batch-32 settings reused at batch 512')
            else:
                dirs = list((DATA / 'E1/B512' / key).glob('i*'))
                frozen = json.loads((RUNS / f'long-sweep/frozen/mlp_{key}.json').read_text())
                note = (f"settings selected at batch 32 by successive halving to 100k; MLP size {frozen['size']}; "
                        'reused at batch 512')
            values = [v for v in (curve_value(d, HORIZON) for d in dirs) if v is not None]
            batch, horizon = 512, '100,000 updates'
            if key in ('momentum', 'rmsprop') and len(values) < len(dirs):
                note = f'IN PROGRESS: {len(values)}/{len(dirs)} seeds have reached 100k (ETA ~11:15 PM); ' + note
            elif len(values) < len(dirs):
                note = f'{len(values)} seeds reached 100k (extra seeds stopped early are excluded); ' + note
        status, low, high = 'measured', None, None
        if key in ('momentum', 'rmsprop') and len(values) < len(dirs):
            # Coarse extrapolation: measured mean at the latest common step x the improvement ratio
            # E(100k)/E(step) of a finished first-order analogue at batch 512 (momentum <- SGD, RMSProp <- Adam).
            analogue = 'vmc_sgd' if key == 'momentum' else 'adam'
            curves = [c for c in (curve_map(d) for d in dirs) if c]
            step = min(max(c) for c in curves)
            now = np.array([c[step] for c in curves if step in c])
            ratios = [c[HORIZON] / c[step] for c in (curve_map(d) for d in (DATA / 'E1/B512' / analogue).glob('i*'))
                      if HORIZON in c and step in c]
            r_mid, r_low, r_high = np.median(ratios), min(ratios), max(ratios)
            s = dict(mean=now.mean() * r_mid, std=now.std(ddof=1) * r_mid, n=len(now),
                     median=np.median(now) * r_mid, best=now.min() * r_mid)
            status, low, high = 'extrapolated', now.mean() * r_low, now.mean() * r_high
            note = (f'EXTRAPOLATED from {step // 1000}k updates (measured mean {now.mean():.4g}) x the median '
                    f'E(100k)/E({step // 1000}k) ratio of {LABEL_OF[analogue]} at batch 512 ({r_mid:.3f}; '
                    f'range {r_low:.3f}-{r_high:.3f} over its seeds); runs finish ~11:15 PM, rerun this script '
                    'to replace with measured values; ' + note)
        else:
            s = stats(values) if values else dict(mean=None, std=None, n=0, median=None, best=None)
        rows.append(dict(subplot='Quantum Hall (8 electrons; batch 512)', optimizer=label, unit='V1', batch=batch,
                         horizon=horizon, status=status, estimate_low=low, estimate_high=high, **s, notes=note))
    return rows


def main():
    rows = ising_rows() + fqhe_rows()
    out = DATA / 'main_results.csv'
    fields = ['subplot', 'optimizer', 'status', 'mean', 'std', 'estimate_low', 'estimate_high', 'n', 'median', 'best',
              'unit', 'batch', 'horizon', 'notes']
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f'{r[k]:.6g}' if isinstance(r[k], (float, np.floating)) else r[k]) for k in fields})
    print(out)
    for r in rows:
        mean = f"{r['mean']:.3g}" if r['mean'] is not None else 'pending'
        std = f"{r['std']:.3g}" if r['std'] is not None else ''
        rng = f" range {r['estimate_low']:.3g}-{r['estimate_high']:.3g}" if r['estimate_low'] is not None else ''
        print(f"{r['subplot'][:12]:12s} {r['optimizer']:20s} {r['status']:12s} mean={mean:>9s} std={std:>9s} n={r['n']}{rng}")


if __name__ == '__main__':
    main()
