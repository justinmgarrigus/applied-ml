"""Wide-format curve CSVs for plotting: ising.csv and fqhe.csv.

Rows: three per optimizer ("<name> median", "<name> 25th percentile", "<name> 75th percentile");
columns: the step values. Source: curves_long.csv (run export_curves.py first).
Ising: steps 0, 1, 50, ..., 1000 updates. Simulated annealing is placed on the same columns using
10 proposals per update (proposal = 10 x step), log-linearly interpolated where a proposal count
was not recorded. Values are floored at 1e-15 (machine precision).
FQHE: steps 0, 1000, ..., 100000. Runs that have not reached 100k are extrapolated per seed from
their last measured point using the relative shape of a finished analogue's median curve
(SGD + momentum <- SGD, RMSProp <- Adam). Simulated annealing's step 0 is the shared initial state
(identical model, initialization seed and energy to the SGD + momentum runs).
"""
import csv
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
import numpy as np

DATA = paths.REPORT
ORDER = ['SGD', 'SGD + momentum', 'Adam', 'RMSProp', 'MinSR', 'SPRING', 'Simulated annealing']
ANALOGUE = {'SGD + momentum': 'SGD', 'RMSProp': 'Adam'}
FLOOR = 1e-15
EXTRAPOLATED = {}


def load():
    runs = {}
    for r in csv.DictReader((DATA / 'curves_long.csv').open()):
        runs.setdefault((r['subplot'], r['optimizer'], int(r['seed'])), {})[int(r['step'])] = float(r['energy_error'])
    return runs


def interp_log(points, x):
    xs = np.array(sorted(points))
    ys = np.log(np.maximum([points[k] for k in xs], FLOOR))
    return float(np.exp(np.interp(x, xs, ys)))


def write(name, steps, table):
    with (DATA / f'{name}.csv').open('w', newline='') as s:
        w = csv.writer(s)
        w.writerow(['optimizer'] + steps)
        for opt in ORDER:
            if opt not in table:
                continue
            values = np.maximum(np.array(table[opt]), FLOOR)       # seeds x steps
            for label, stat in (('median', np.median(values, axis=0)),
                                ('25th percentile', np.percentile(values, 25, axis=0)),
                                ('75th percentile', np.percentile(values, 75, axis=0))):
                w.writerow([f'{opt} {label}'] + [f'{v:.6g}' for v in stat])
    print('wrote', DATA / f'{name}.csv')


def main():
    runs = load()
    # Ising
    steps = [0, 1] + list(range(50, 1001, 50))
    table = {}
    for (sub, opt, seed), pts in runs.items():
        if not sub.startswith('Ising'):
            continue
        if opt == 'Simulated annealing':
            row = [interp_log(pts, 10 * s) for s in steps]
        else:
            row = [pts[s] for s in steps]
        table.setdefault(opt, []).append(row)
    write('ising', steps, table)

    # FQHE
    steps = list(range(0, 100001, 1000))
    fq = {(opt, seed): pts for (sub, opt, seed), pts in runs.items() if sub.startswith('Quantum')}
    medians = {}
    for opt in ('SGD', 'Adam'):
        seeds = [pts for (o, _), pts in fq.items() if o == opt]
        medians[opt] = {s: np.median([p[s] for p in seeds]) for s in steps}
    init = {seed: pts[0] for (o, seed), pts in fq.items() if o == 'SGD + momentum'}
    table = {}
    for (opt, seed), pts in sorted(fq.items()):
        pts = dict(pts)
        if opt == 'Simulated annealing':
            pts[0] = init[seed]
        last = max(pts)
        if last < steps[-1]:
            ref = medians[ANALOGUE[opt]]
            for s in steps:
                if s > last:
                    pts[s] = pts[last] * ref[s] / ref[last]
            EXTRAPOLATED.setdefault(opt, []).append((seed, last))
        table.setdefault(opt, []).append([pts[s] for s in steps])
    write('fqhe', steps, table)
    for opt, items in EXTRAPOLATED.items():
        print(f'{opt}: extrapolated after ' + ', '.join(f'seed {s} from {l // 1000}k' for s, l in sorted(items)))


if __name__ == '__main__':
    main()
