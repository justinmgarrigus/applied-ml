"""Tables and figures for the architecture x optimizer sweep.

Usage: python analyze.py ROOT
Writes ROOT/analysis/{summary.csv, paired_wins.csv, rankings.json, REPORT.md,
learning_curves.png/pdf, tuning_landscape.png/pdf}.
"""
import csv
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

FAMILIES = ['mlp', 'transformer', 'gnn']
LABEL = {'mlp': 'MLP', 'transformer': 'Transformer', 'gnn': 'GNN',
         'vmc_sgd': 'SGD', 'adam': 'Adam', 'minsr': 'MinSR', 'spring': 'SPRING'}
METHODS = ['vmc_sgd', 'adam', 'minsr', 'spring']
COLOR = {'vmc_sgd': '#7a7a7a', 'adam': '#3b7dd8', 'minsr': '#1f6f78', 'spring': '#c8551a'}


def load(root):
    runs = {}
    for path in sorted(root.glob('produce/*/*/*/*/*/result.json')):
        result = json.loads(path.read_text())
        spec = result['spec']
        curve = list(csv.DictReader((path.parent / 'curve.csv').open()))
        result['curve'] = [(int(r['step']), float(r['energy']), float(r['fidelity'])) for r in curve]
        runs.setdefault((spec['family'], spec['method']), []).append(result)
    return runs


def main(root):
    root = Path(root)
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    frozen = json.loads((root / 'frozen_settings.json').read_text())
    runs = load(root)

    rows = []
    for family in FAMILIES:
        for method in METHODS:
            cell = runs.get((family, method), [])
            if not cell:
                continue
            energies = [r['final_energy'] for r in cell]
            fidelities = [r['final_fidelity'] for r in cell]
            setting = frozen[f'{family}/{method}']
            rows.append(dict(
                family=family, method=method, size=setting['size'], parameters=cell[0]['parameter_count'],
                setting=json.dumps(setting['values'], sort_keys=True), seeds=len(cell),
                completed=sum(r['status'] == 'completed' for r in cell),
                energy_median=statistics.median(energies), energy_min=min(energies), energy_max=max(energies),
                fidelity_median=statistics.median(fidelities), fidelity_min=min(fidelities),
                fidelity_max=max(fidelities),
                L0_median=statistics.median(r['final_L0_probability'] for r in cell),
                support_median=statistics.median(r['final_effective_support'] for r in cell),
                train_seconds_median=statistics.median(r['training_seconds'] for r in cell)))
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Seed-paired comparisons inside each family (same initial weights, same sampling seed).
    paired, rankings = [], {}
    for family in FAMILIES:
        by_seed = {m: {tuple(r['spec']['pair']): r['final_energy'] for r in runs.get((family, m), [])} for m in METHODS}
        for a, b in combinations(METHODS, 2):
            seeds = sorted(set(by_seed[a]) & set(by_seed[b]))
            wins = sum(by_seed[a][s] < by_seed[b][s] for s in seeds)
            paired.append(dict(family=family, a=a, b=b, seeds=len(seeds), a_wins=wins, b_wins=len(seeds) - wins,
                               median_difference=statistics.median(by_seed[a][s] - by_seed[b][s] for s in seeds)
                               if seeds else None))
        medians = {r['method']: r['energy_median'] for r in rows if r['family'] == family}
        rankings[family] = sorted(medians, key=medians.get)
    with (out / 'paired_wins.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    # Ranking agreement between families: Kendall tau over the four optimizers.
    def kendall(x, y):
        pairs = list(combinations(METHODS, 2))
        agree = sum((x.index(a) < x.index(b)) == (y.index(a) < y.index(b)) for a, b in pairs)
        return (2 * agree - len(pairs)) / len(pairs)
    agreement = {f'{f}~{g}': kendall(rankings[f], rankings[g]) for f, g in combinations(FAMILIES, 2)
                 if f in rankings and g in rankings}
    spring_first = {f: rankings[f][0] == 'spring' for f in rankings}
    (out / 'rankings.json').write_text(json.dumps(dict(rankings=rankings, kendall_tau=agreement,
                                                       spring_first=spring_first), indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for column, family in enumerate(FAMILIES):
        for method in METHODS:
            cell = runs.get((family, method), [])
            if not cell:
                continue
            steps = np.array([s for s, _, _ in cell[0]['curve']])
            n = min(len(r['curve']) for r in cell)
            energy = np.array([[e for _, e, _ in r['curve'][:n]] for r in cell])
            fidelity = np.array([[f for _, _, f in r['curve'][:n]] for r in cell])
            for row, values in ((0, energy), (1, fidelity)):
                ax = axes[row, column]
                ax.plot(steps[:n], np.median(values, axis=0), color=COLOR[method], label=LABEL[method], lw=1.6)
                ax.fill_between(steps[:n], values.min(axis=0), values.max(axis=0), color=COLOR[method], alpha=.15, lw=0)
        axes[0, column].set_title(LABEL[family])
        axes[0, column].set_yscale('log')
        axes[1, column].set_xlabel('Optimizer updates')
    axes[0, 0].set_ylabel('Exact energy E - E0 (V1)')
    axes[1, 0].set_ylabel('Ground-state fidelity')
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Ne=8 FQHE, Cartesian + floor sampling: best tuned model per family, 5 paired seeds (median, range)')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'learning_curves.{ext}', dpi=160)

    lines = ['# Architecture x optimizer sweep (Ne=8)', '',
             '| Family | Optimizer | Size (params) | Final E (V1), median [range] | Fidelity, median [range] | Setting |',
             '|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {LABEL[r['family']]} | {LABEL[r['method']]} | {r['size']} ({r['parameters']:,}) | "
                     f"{r['energy_median']:.3f} [{r['energy_min']:.3f}-{r['energy_max']:.3f}] | "
                     f"{r['fidelity_median']:.3f} [{r['fidelity_min']:.3f}-{r['fidelity_max']:.3f}] | {r['setting']} |")
    lines += ['', 'Rankings by median final energy (best first):', '']
    for family, order in rankings.items():
        lines.append(f"- {LABEL[family]}: " + ' < '.join(LABEL[m] for m in order))
    lines += ['', f'Kendall tau between family rankings: {json.dumps(agreement)}', '',
              'Seed-paired wins (lower final energy, same init and sampling seed):', '']
    for p in paired:
        lines.append(f"- {LABEL[p['family']]}: {LABEL[p['a']]} beats {LABEL[p['b']]} on {p['a_wins']}/{p['seeds']} seeds "
                     f"(median E difference {p['median_difference']:+.3f})")
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
