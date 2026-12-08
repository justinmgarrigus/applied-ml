"""Export per-step energy-error curves for the two-panel figure (Ising | quantum Hall at batch 512).

Outputs (in /raid/jmg22237/applied-ml-runs/report-data/):
  curves_long.csv     one row per (subplot, optimizer, seed, step): exact energy error
  curves_summary.csv  one row per (subplot, optimizer, step): n, median, q25, q75, mean
  curves_preview.png  quick-look plot (median lines, interquartile bands)
Rerunnable; runs still in progress are included up to the step they have reached.
Ising simulated annealing is re-run here (Yiming's selected schedule and seeds) because the committed
results contain only endpoints; its x-axis counts proposals (10,000), not updates.
"""
import contextlib, csv, io, json, subprocess, sys
from pathlib import Path
import numpy as np

RUNS = Path('/raid/jmg22237/applied-ml-runs')
DATA = RUNS / 'report-data'
FLOOR = 1e-15
OPTIMIZERS = [('SGD', 'vmc_sgd', 'sgd'), ('SGD + momentum', 'momentum', 'momentum'), ('Adam', 'adam', 'adam'),
              ('RMSProp', 'rmsprop', 'rmsprop'), ('MinSR', 'minsr', 'damped-minsr'), ('SPRING', 'spring', 'spring'),
              ('Simulated annealing', 'sa', 'sa')]
ISING_E0 = -7.727406610312549


def ising_sa_histories():
    """Re-run Yiming's selected Ising SA on seeds 7-16 (10,000 exact-energy proposals) and keep best-so-far."""
    sys.path.insert(0, str(RUNS / 'ising-minsr/src/Final_proj/shared'))
    import ising_annealing as sa
    params = json.loads(subprocess.check_output(
        ['git', '-C', '/raid/jmg22237/applied-ml', 'show',
         'origin/Yiming-dev:Final_proj/benchmarks/ising/optimizer_comparison/stage3_selected.json']))['sa']['params']
    out = {}
    for seed in range(7, 17):
        work = RUNS / 'ising-e2/sa_history' / f'seed{seed}'
        csv_path = next(work.rglob('*.csv'), None) if work.exists() else None
        if csv_path is None:
            args = sa.parser().parse_args(['--n', '6', '--hidden', '12', '--steps', '10000', '--seed', str(seed),
                                           '--search-seed', str(seed + 1), '--output', str(work)] +
                                          sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in params.items()], []))
            with contextlib.redirect_stdout(io.StringIO()):
                sa.run(args, work.parent)
            csv_path = next(work.rglob('*.csv'))
        rows = list(csv.DictReader(csv_path.open()))
        out[seed] = [(0, float(rows[0]['best_energy']) - ISING_E0)] + \
                    [(int(r['step']), float(r['best_energy']) - ISING_E0) for r in rows if int(r['step']) % 50 == 0]
    return out


def collect():
    long = []
    # Ising: E2 baseline cell (N=6, 12 hidden, B=128, 1,000 updates), test seeds 7-16.
    tests = []
    for sub in ('results', 'results_extra_optimizers'):
        tests += [json.loads(p.read_text()) for p in (RUNS / 'ising-e2' / sub / 'test').glob('*.json')]
    for label, _, key in OPTIMIZERS:
        if key == 'sa':
            for seed, points in ising_sa_histories().items():
                long += [('Ising (6 spins)', label, seed, s, e, 'proposals') for s, e in points]
            continue
        for r in tests:
            if r['n'] == 6 and r['alpha'] == 2 and r['batch'] == 128 and r['method'] == key and r.get('history'):
                long += [('Ising (6 spins)', label, r['seed'], int(h['step']), h['energy_error'], 'updates')
                         for h in r['history'] if 'energy_error' in h]
    # Quantum Hall, batch 512, MLP; SA uses exact energies (no batch).
    for label, key, _ in OPTIMIZERS:
        if key == 'sa':
            for p in sorted((DATA / 'extra-optimizers/sa').glob('test_i*.json')):
                r = json.loads(p.read_text())
                long.append(('Quantum Hall (batch 512)', label, r['init_seed'], 0, None, 'proposals'))
                long += [('Quantum Hall (batch 512)', label, r['init_seed'], h['step'], h['best'], 'proposals')
                         for h in r['history']]
            continue
        base = DATA / ('extra-optimizers/batch512' if key in ('momentum', 'rmsprop') else 'E1/B512') / key
        for d in sorted(base.glob('i*')):
            path = d / 'curve.csv'
            if path.exists():
                rows = list(csv.DictReader(path.open()))
                if key not in ('momentum', 'rmsprop') and not any(int(r['step']) == 100000 for r in rows):
                    continue        # extra seeds stopped early are excluded, as in main_results.csv
                seed = int(d.name.split('-')[0][1:])
                long += [('Quantum Hall (batch 512)', label, seed, int(r['step']), float(r['energy']), 'updates')
                         for r in csv.DictReader(path.open())]
    return [row for row in long if row[4] is not None]


def main():
    long = collect()
    with (DATA / 'curves_long.csv').open('w', newline='') as s:
        w = csv.writer(s)
        w.writerow(['subplot', 'optimizer', 'seed', 'step', 'energy_error', 'step_unit'])
        w.writerows(long)
    groups = {}
    for sub, opt, seed, step, e, unit in long:
        groups.setdefault((sub, opt, step, unit), []).append(max(e, FLOOR))
    summary = []
    for (sub, opt, step, unit), v in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        v = np.array(v)
        summary.append([sub, opt, step, unit, len(v), np.median(v), np.percentile(v, 25), np.percentile(v, 75), v.mean()])
    with (DATA / 'curves_summary.csv').open('w', newline='') as s:
        w = csv.writer(s)
        w.writerow(['subplot', 'optimizer', 'step', 'step_unit', 'n_seeds', 'median', 'q25', 'q75', 'mean'])
        w.writerows([r[:5] + [f'{x:.6g}' for x in r[5:]] for r in summary])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'SGD': '#0072B2', 'SGD + momentum': '#56B4E9', 'Adam': '#E69F00', 'RMSProp': '#CC79A7',
              'MinSR': '#009E73', 'SPRING': '#D55E00', 'Simulated annealing': '#999999'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, sub in zip(axes, ('Ising (6 spins)', 'Quantum Hall (batch 512)')):
        for opt in colors:
            rows = [r for r in summary if r[0] == sub and r[1] == opt]
            if not rows:
                continue
            steps = np.array([r[2] for r in rows])
            if opt == 'Simulated annealing' and sub.startswith('Ising'):
                steps = steps / 10      # 10,000 proposals drawn on the 1,000-update axis
            ax.plot(steps, [r[5] for r in rows], color=colors[opt], label=opt, lw=1.4)
            ax.fill_between(steps, [r[6] for r in rows], [r[7] for r in rows], color=colors[opt], alpha=0.15, lw=0)
        ax.set_yscale('log')
        ax.set_title(sub)
        ax.set_xlabel('Updates' + (' (SA: proposals / 10)' if sub.startswith('Ising') else ' (SA: proposals)'))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('Energy error (median, IQR)')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DATA / 'curves_preview.png', dpi=160)
    counts = {}
    for sub, opt, step, unit, n, *_ in summary:
        counts.setdefault((sub, opt), [0, 0])
        counts[(sub, opt)] = [max(counts[(sub, opt)][0], step), max(counts[(sub, opt)][1], n)]
    for (sub, opt), (last, n) in counts.items():
        print(f'{sub:26s} {opt:20s} last step {last:>6d}  seeds {n}')


if __name__ == '__main__':
    main()
