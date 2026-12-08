"""Tables and figures for the 100k-update long sweep.

Usage: python analyze_long.py LONG_ROOT [SHORT_ROOT]
Seed pairs share seed numbers; initial weights match only when both optimizers selected the same size.
Writes LONG_ROOT/analysis/{summary.csv, paired_wins.csv, rankings.json, REPORT.md,
learning_curves.png/pdf, horizon_comparison.csv}. SHORT_ROOT (the 5k-tuned/20k sweep)
is optional and adds the horizon comparison.
"""
import csv
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

FAMILIES = ['mlp', 'transformer', 'gnn']
METHODS = ['vmc_sgd', 'adam', 'minsr', 'spring']
LABEL = {'mlp': 'MLP', 'transformer': 'Transformer', 'gnn': 'GNN',
         'vmc_sgd': 'SGD', 'adam': 'Adam', 'minsr': 'MinSR', 'spring': 'SPRING'}
COLOR = {'vmc_sgd': '#7a7a7a', 'adam': '#3b7dd8', 'minsr': '#1f6f78', 'spring': '#c8551a'}
CHECKPOINTS = (5000, 20000, 50000, 100000)


def load(root):
    runs = {}
    for run_dir in sorted(root.glob('produce/*/*/*/i*-s*')):
        family, method = run_dir.parts[-4], run_dir.parts[-3]
        curve = [dict(step=int(r['step']), energy=float(r['energy']), fidelity=float(r['fidelity']))
                 for r in csv.DictReader((run_dir / 'curve.csv').open())] if (run_dir / 'curve.csv').exists() else []
        final = run_dir / 'segments' / '100000.json'
        status = json.loads(final.read_text()) if final.exists() else None
        runs.setdefault((family, method), []).append(dict(dir=run_dir, pair=run_dir.name, curve=curve, final=status,
                                                          size=run_dir.parts[-2].split('_')[0]))
    return runs


def at(run, step):
    for row in run['curve']:
        if row['step'] == step:
            return row
    return None


def main(root, short_root=None):
    root = Path(root)
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    runs = load(root)
    rows = []
    for family in FAMILIES:
        for method in METHODS:
            cell = [r for r in runs.get((family, method), []) if r['final'] and r['final']['status'] == 'completed']
            total = len(runs.get((family, method), []))
            if not cell:
                continue
            frozen = json.loads((root / 'frozen' / f'{family}_{method}.json').read_text())
            energies = [r['final']['energy'] for r in cell]
            fidelities = [r['final']['fidelity'] for r in cell]
            row = dict(family=family, method=method, size=frozen['size'],
                       setting=json.dumps(frozen['values'], sort_keys=True), seeds=f'{len(cell)}/{total}',
                       energy_median=statistics.median(energies), energy_min=min(energies), energy_max=max(energies),
                       fidelity_median=statistics.median(fidelities), fidelity_min=min(fidelities),
                       fidelity_max=max(fidelities),
                       L0_median=statistics.median(r['final']['L0_probability'] for r in cell))
            for step in CHECKPOINTS[:-1]:
                values = [at(r, step)['energy'] for r in cell if at(r, step)]
                row[f'energy_median_{step // 1000}k'] = statistics.median(values) if values else None
            rows.append(row)
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    paired, rankings = [], {}
    for family in FAMILIES:
        final = {m: {r['pair']: r['final']['energy'] for r in runs.get((family, m), [])
                     if r['final'] and r['final']['status'] == 'completed'} for m in METHODS}
        for a, b in combinations(METHODS, 2):
            seeds = sorted(set(final[a]) & set(final[b]))
            if seeds:
                wins = sum(final[a][s] < final[b][s] for s in seeds)
                losses = sum(final[b][s] < final[a][s] for s in seeds)       # exact ties count for neither
                paired.append(dict(family=family, a=a, b=b, seeds=len(seeds), a_wins=wins, b_wins=losses,
                                   median_difference=statistics.median(final[a][s] - final[b][s] for s in seeds)))
        medians = {r['method']: r['energy_median'] for r in rows if r['family'] == family}
        if medians:
            rankings[family] = sorted(medians, key=medians.get)
    with (out / 'paired_wins.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    def kendall(x, y):
        common = [m for m in METHODS if m in x and m in y]
        pairs = list(combinations(common, 2))
        agree = sum((x.index(a) < x.index(b)) == (y.index(a) < y.index(b)) for a, b in pairs)
        return (2 * agree - len(pairs)) / len(pairs) if pairs else None
    agreement = {f'{f}~{g}': kendall(rankings[f], rankings[g]) for f, g in combinations(FAMILIES, 2)
                 if f in rankings and g in rankings}
    (out / 'rankings.json').write_text(json.dumps(dict(rankings=rankings, kendall_tau=agreement,
                                                       spring_first={f: o[0] == 'spring' for f, o in rankings.items()}),
                                                  indent=1))

    horizon = []
    if short_root:
        short = {(r['family'], r['method']): r for r in csv.DictReader((Path(short_root) / 'analysis/summary.csv').open())}
        for r in rows:
            s = short.get((r['family'], r['method']))
            if s:
                horizon.append(dict(family=r['family'], method=r['method'],
                                    tuned_5k_final_20k=float(s['energy_median']),
                                    tuned_100k_at_20k=r.get('energy_median_20k'),
                                    tuned_100k_final_100k=r['energy_median']))
        with (out / 'horizon_comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(horizon[0]))
            writer.writeheader()
            writer.writerows(horizon)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for column, family in enumerate(FAMILIES):
        for method in METHODS:
            cell = [r for r in runs.get((family, method), []) if r['curve']]
            if not cell:
                continue
            n = min(len(r['curve']) for r in cell)
            steps = np.array([row['step'] for row in cell[0]['curve'][:n]])
            for row_index, key in ((0, 'energy'), (1, 'fidelity')):
                values = np.array([[row[key] for row in r['curve'][:n]] for r in cell])
                ax = axes[row_index, column]
                ax.plot(steps, np.median(values, axis=0), color=COLOR[method], label=LABEL[method], lw=1.6)
                ax.fill_between(steps, values.min(axis=0), values.max(axis=0), color=COLOR[method], alpha=.15, lw=0)
        axes[0, column].set_title(LABEL[family])
        axes[0, column].set_yscale('log')
        axes[1, column].set_xlabel('Optimizer updates')
    axes[0, 0].set_ylabel('Exact energy E - E0 (V1)')
    axes[1, 0].set_ylabel('Ground-state fidelity')
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Ne=8 FQHE, Cartesian + floor sampling: settings selected at 100k, 5 paired seeds (median, range)')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'learning_curves.{ext}', dpi=160)

    lines = ['# Architecture x optimizer sweep, 100k updates (Ne=8)', '',
             '| Family | Optimizer | Size | Final E (V1) median [range] | Fidelity median [range] | Seeds | Setting |',
             '|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {LABEL[r['family']]} | {LABEL[r['method']]} | {r['size']} | {r['energy_median']:.3f} "
                     f"[{r['energy_min']:.3f}-{r['energy_max']:.3f}] | {r['fidelity_median']:.3f} "
                     f"[{r['fidelity_min']:.3f}-{r['fidelity_max']:.3f}] | {r['seeds']} | {r['setting']} |")
    lines += ['', 'Rankings by median final energy (best first):', '']
    lines += [f"- {LABEL[f]}: " + ' < '.join(LABEL[m] for m in o) for f, o in rankings.items()]
    lines += ['', f'Kendall tau between family rankings: {json.dumps(agreement)}', '', 'Seed-paired wins:', '']
    lines += [f"- {LABEL[p['family']]}: {LABEL[p['a']]} beats {LABEL[p['b']]} on {p['a_wins']}/{p['seeds']} "
              f"(median dE {p['median_difference']:+.3f})" for p in paired]
    if horizon:
        lines += ['', 'Horizon comparison (median E):', '',
                  '| Cell | 5k-tuned, at 20k | 100k-tuned, at 20k | 100k-tuned, at 100k |', '|---|---|---|---|']
        lines += [f"| {LABEL[h['family']]}/{LABEL[h['method']]} | {h['tuned_5k_final_20k']:.3f} | "
                  f"{h['tuned_100k_at_20k']:.3f} | {h['tuned_100k_final_100k']:.3f} |" for h in horizon]
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:3])
