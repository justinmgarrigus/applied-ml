"""Report figures. Rerun at any time: each figure uses whatever data exists and skips itself otherwise.

Output: /raid/jmg22237/applied-ml-runs/report-data/figures/*.png and *.pdf, plus numbers.json
(every plotted number, so the text can quote them exactly).
"""
import csv
import json
import statistics as st
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path('/raid/jmg22237/applied-ml-runs')
DATA = RUNS / 'report-data'
OUT = DATA / 'figures'
OUT.mkdir(exist_ok=True)
METHODS = ['vmc_sgd', 'adam', 'minsr', 'spring']
LABEL = {'vmc_sgd': 'SGD', 'adam': 'Adam', 'minsr': 'MinSR', 'spring': 'SPRING',
         'mlp': 'MLP', 'transformer': 'Transformer', 'gnn': 'GNN'}
COLOR = {'vmc_sgd': '#0072B2', 'adam': '#E69F00', 'minsr': '#009E73', 'spring': '#D55E00'}
ISING_KEY = {'vmc_sgd': 'sgd', 'adam': 'adam', 'minsr': 'damped-minsr', 'spring': 'spring'}
NUMBERS = {}

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'legend.frameon': False,
                     'savefig.bbox': 'tight', 'figure.dpi': 110})


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200)
    plt.close(fig)
    print('wrote', name)


# ---------------------------------------------------------------- data loaders
def read_curve(run_dir):
    path = Path(run_dir) / 'curve.csv'
    if not path.exists():
        return None
    rows = [r for r in csv.DictReader(path.open()) if r.get('energy')]
    steps = np.array([int(r['step']) for r in rows])
    order = np.argsort(steps)
    return dict(step=steps[order], energy=np.array([float(r['energy']) for r in rows])[order],
                fidelity=np.array([float(r['fidelity']) for r in rows])[order])


def value_at(curve, step):
    hit = np.where(curve['step'] == step)[0]
    return (curve['energy'][hit[0]], curve['fidelity'][hit[0]]) if len(hit) else (None, None)


def fqhe_runs(family, method, horizon=100000, extra=True):
    """Production runs (100k-selected settings) that reached the horizon, plus redundancy seeds."""
    dirs = list((RUNS / 'long-sweep/produce' / family / method).glob('*/i*'))
    if extra:
        dirs += list((DATA / 'R' / family / method).glob('i*'))
    runs = []
    for d in sorted(dirs):
        c = read_curve(d)
        if c is not None and value_at(c, horizon)[0] is not None:
            runs.append(dict(dir=d, curve=c, energy=value_at(c, horizon)[0], fidelity=value_at(c, horizon)[1]))
    return runs


def e2_results():
    rows = []
    for sub in ('results', 'results_small_batch'):
        path = RUNS / 'ising-e2' / sub / 'test'
        rows += [json.loads(p.read_text()) for p in path.glob('*.json')] if path.exists() else []
    return rows


def fig_ising_batch():
    """Ising counterpart of the FQHE batch sweep: median test error vs batch, per network width."""
    rows = e2_results()
    cells = {}
    for r in rows:
        cells.setdefault((r['n'], r['alpha'], r['batch'], r['method']), []).append(r['error'])
    batches = sorted({b for (_, _, b, _) in cells})
    if len(batches) < 3:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    NUMBERS['ising_batch'] = {}
    for ax, alpha in zip(axes, (2, 8, 32)):
        for m in METHODS:
            pts = [(b, float(np.median(np.maximum(cells[(10, alpha, b, ISING_KEY[m])], 1e-15))))
                   for b in batches if len(cells.get((10, alpha, b, ISING_KEY[m]), [])) >= 5]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', ms=3, color=COLOR[m], label=LABEL[m])
                NUMBERS['ising_batch'][f'N10_a{alpha}_{m}'] = pts
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(batches, [str(b) for b in batches])
        ax.set_xlabel('Samples per update (batch)')
        ax.set_title(f'{10 * alpha} hidden units (P={100 * alpha + 1:,})')
    axes[0].set_ylabel('Median final energy error (J)')
    axes[0].legend(fontsize=7)
    fig.suptitle('Ising, 10 spins: optimizer ranking vs batch size (tuned per cell, 10 test seeds)', fontsize=9, y=1.03)
    save(fig, 'fig_ising_batch')


def ising_main():
    """Ising numbers for the main figure: E2 baseline cell (N=6, 2N hidden, B=128, 1,000 updates)."""
    rows = [r for r in e2_results() if r['n'] == 6 and r['alpha'] == 2 and r['batch'] == 128]
    out = {m: [r['error'] for r in rows if r['method'] == ISING_KEY[m]] for m in METHODS}
    if all(len(v) == 10 for v in out.values()):
        return out, rows, 'E2 baseline (N=6, 12 hidden, B=128, 1,000 updates, 10 test seeds)'
    ref = json.loads(subprocess.check_output(
        ['git', '-C', '/raid/jmg22237/applied-ml', 'show',
         'origin/Yiming-dev:Final_proj/benchmarks/ising/optimizer_comparison/stage3_final_results.json']))
    mine = json.loads((RUNS / 'ising-minsr/work/minsr_results.json').read_text())
    out = {m: [r['final_error'] for r in ref if r['method'] == ISING_KEY[m]] for m in ('vmc_sgd', 'adam', 'spring')}
    out['minsr'] = [r['final_error'] for r in mine['final']]
    return out, None, 'stage-3 protocol (N=6, 12 hidden, B=128, 250 updates, 10 test seeds)'


def summary(values):
    v = np.array(values, dtype=float)
    return dict(n=len(v), mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


# ---------------------------------------------------------------- figures
def fig_main():
    ising, _, ising_note = ising_main()
    fqhe = {m: [r['energy'] for r in fqhe_runs('mlp', m)] for m in METHODS}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    NUMBERS['main'] = dict(ising_note=ising_note, ising={}, fqhe={})
    for ax, data, title, unit, log in ((axes[0], ising, 'Ising chain (6 spins)', 'J', True),
                                       (axes[1], fqhe, 'Quantum Hall (8 electrons)', 'V$_1$', False)):
        for i, m in enumerate(METHODS):
            v = np.array(data[m], dtype=float)
            v = np.maximum(v, 1e-15) if log else v
            s = summary(v)
            NUMBERS['main']['ising' if log else 'fqhe'][m] = s
            ax.bar(i, s['mean'], color=COLOR[m], alpha=0.85, width=0.65)
            ax.errorbar(i, s['mean'], yerr=s['std'] if not log else None, color='black', capsize=3, lw=1)
            jitter = (np.random.default_rng(i).random(len(v)) - 0.5) * 0.3
            ax.scatter(i + jitter, v, s=9, color='black', alpha=0.55, zorder=3, lw=0)
        ax.set_xticks(range(4), [LABEL[m] for m in METHODS])
        ax.set_title(title)
        ax.set_ylabel(f'Final energy error ({unit})')
        if log:
            ax.set_yscale('log')
    axes[0].text(0.02, 0.02, 'bars: mean; dots: seeds', transform=axes[0].transAxes, fontsize=7, color='gray')
    axes[1].text(0.02, 0.97, 'bars: mean ± std; dots: seeds', transform=axes[1].transAxes, fontsize=7,
                 color='gray', va='top')
    fig.suptitle('Lower is better (0 = exact ground state). The best optimizer flips between the two problems.',
                 fontsize=9, y=1.03)
    save(fig, 'fig_main_flip')


def band(ax, curves, color, label, key='energy', log=True, ls='-'):
    n = min(len(c['step']) for c in curves)
    steps = curves[0]['step'][:n]
    values = np.array([c[key][:n] for c in curves])
    ax.plot(steps, np.median(values, axis=0), color=color, label=label, lw=1.5, ls=ls)
    ax.fill_between(steps, np.percentile(values, 25, axis=0), np.percentile(values, 75, axis=0),
                    color=color, alpha=0.18, lw=0)


def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    _, rows, _ = ising_main()
    if rows and all(r.get('history') for r in rows):
        for m in METHODS:
            hist = [r['history'] for r in rows if r['method'] == ISING_KEY[m]]
            curves = [dict(step=np.array([h['step'] for h in x]),
                           energy=np.maximum(np.array([h['energy_error'] for h in x]), 1e-15)) for x in hist]
            band(axes[0], curves, COLOR[m], LABEL[m])
        axes[0].set_yscale('log')
        axes[0].set_title('Ising chain (6 spins)')
        axes[0].set_ylabel('Energy error (J)')
        axes[0].set_xlabel('Optimizer updates')
    else:
        axes[0].text(0.5, 0.5, 'Ising curves pending (E2)', ha='center', transform=axes[0].transAxes)
    for m in METHODS:
        runs = fqhe_runs('mlp', m)
        if runs:
            band(axes[1], [r['curve'] for r in runs], COLOR[m], LABEL[m])
    axes[1].set_yscale('log')
    axes[1].set_title('Quantum Hall (8 electrons, MLP)')
    axes[1].set_ylabel('Energy error (V$_1$)')
    axes[1].set_xlabel('Optimizer updates')
    axes[1].legend(fontsize=8)
    fig.suptitle('Training curves (median and interquartile range over test seeds; exact energy)', fontsize=9, y=1.02)
    save(fig, 'fig_curves')


def fig_horizon():
    """Hyperparameters chosen at a 5k-update horizon vs at the 100k horizon (MLP, FQHE)."""
    rows = []
    for m in METHODS:
        short = []
        for p in (RUNS / 'architecture-sweep/produce/mlp').glob(f'*/{m}/*/*/result.json'):
            r = json.loads(p.read_text())
            if r['status'] == 'completed':
                short.append(r['final_energy'])
        long_runs = fqhe_runs('mlp', m, extra=False)
        at20 = [value_at(r['curve'], 20000)[0] for r in long_runs]
        at100 = [r['energy'] for r in long_runs]
        if short and long_runs:
            rows.append((m, np.median(short), np.median(at20), np.median(at100)))
    if not rows:
        return
    NUMBERS['horizon'] = {m: dict(tuned5k_at20k=a, tuned100k_at20k=b, tuned100k_at100k=c) for m, a, b, c in rows}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    width = 0.26
    for j, (label, alpha, hatch) in enumerate((('tuned for 5k, run to 20k', 0.45, '//'),
                                               ('tuned for 100k, at 20k', 0.7, ''),
                                               ('tuned for 100k, at 100k', 1.0, ''))):
        for i, row in enumerate(rows):
            ax.bar(i + (j - 1) * width, row[j + 1], width, color=COLOR[row[0]], alpha=alpha, hatch=hatch,
                   edgecolor='white', label=label if i == 0 else None)
    ax.set_xticks(range(len(rows)), [LABEL[r[0]] for r in rows])
    ax.set_ylabel('Median final energy error (V$_1$)')
    ax.set_title('Tuning on a short horizon picks the wrong settings (MLP, quantum Hall)')
    handles = [plt.Rectangle((0, 0), 1, 1, color='gray', alpha=a, hatch=h) for a, h in ((0.45, '//'), (0.7, ''), (1, ''))]
    ax.legend(handles, ['tuned for 5k, run to 20k', 'tuned for 100k, at 20k', 'tuned for 100k, at 100k'], fontsize=7)
    save(fig, 'fig_horizon_overfitting')


def fig_sampling():
    """Born vs floor sampling: the presentation's SPRING runs (replicated) plus E5 (all optimizers)."""
    rep = DATA / 'replication-curves'
    have_rep = all((rep / f'{n}.csv').exists() for n in ('floor_s71', 'floor_s137', 'born_s71', 'born_s137'))
    e5 = {m: [read_curve(d) for d in (DATA / 'E5/born' / m).glob('i*')] for m in METHODS}
    e5 = {m: [c for c in v if c is not None and len(c['step']) > 1] for m, v in e5.items()}
    if not have_rep and not any(e5.values()):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    if have_rep:
        for name, style in (('floor_s71', '-'), ('floor_s137', '--'), ('born_s71', '-'), ('born_s137', '--')):
            rows = list(csv.DictReader((rep / f'{name}.csv').open()))
            steps = [int(r['step']) for r in rows if int(r['step']) <= 12000]
            energy = [float(r['energy']) for r in rows if int(r['step']) <= 12000]
            color = COLOR['spring'] if 'floor' in name else '#555555'
            axes[0].plot(steps, energy, style, color=color, lw=1.4,
                         label=('floor (a=1/3)' if 'floor' in name else 'Born') + f", seed {name.split('_s')[1]}")
        axes[0].set_title('SPRING, first 12k updates')
        axes[0].set_xlabel('Optimizer updates')
        axes[0].set_ylabel('Energy error (V$_1$)')
        axes[0].legend(fontsize=7)
    # Right: every optimizer, Born vs floor at the latest common step.
    labels, born, floor = [], [], []
    for m in METHODS:
        if not e5[m]:
            continue
        step = min(c['step'][-1] for c in e5[m])
        pairs = {d.name for d in (DATA / 'E5/born' / m).glob('i*')}          # same seeds as the Born runs
        floor_runs = [read_curve(d) for d in (RUNS / 'long-sweep/produce/mlp' / m).glob('*/i*') if d.name in pairs]
        fl = [value_at(c, step)[0] for c in floor_runs if c is not None]
        bo = [value_at(c, step)[0] for c in e5[m]]
        labels.append(f'{LABEL[m]}\n({step // 1000}k)')
        born.append(np.median(bo))
        floor.append(np.median([x for x in fl if x is not None]))
    if labels:
        x = np.arange(len(labels))
        axes[1].bar(x - 0.18, born, 0.36, color='#555555', label='Born sampling')
        axes[1].bar(x + 0.18, floor, 0.36, color=COLOR['spring'], label='floor sampling')
        axes[1].set_xticks(x, labels)
        axes[1].set_ylabel('Median energy error (V$_1$)')
        axes[1].set_title('All optimizers (MLP, 3 seeds)')
        axes[1].legend(fontsize=7)
        NUMBERS['sampling'] = dict(zip(labels, zip(born, floor)))
    save(fig, 'fig_sampling_floor_vs_born')


def fig_architectures():
    table = {}
    for family in ('mlp', 'transformer', 'gnn'):
        for m in METHODS:
            runs = fqhe_runs(family, m)
            if runs:
                table[(family, m)] = summary([r['energy'] for r in runs])
    if not table:
        return
    NUMBERS['architectures'] = {f'{f}/{m}': s for (f, m), s in table.items()}
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    families = ['mlp', 'transformer', 'gnn']
    for i, f in enumerate(families):
        for j, m in enumerate(METHODS):
            s = table.get((f, m))
            if not s:
                continue
            x = i + (j - 1.5) * 0.2
            ax.bar(x, s['median'], 0.18, color=COLOR[m], label=LABEL[m] if i == 0 else None)
            ax.plot([x, x], [s['min'], s['max']], color='black', lw=0.8)
            ax.text(x, s['max'] + 0.05, f"n={s['n']}", ha='center', fontsize=5, color='gray', rotation=90)
    ax.set_xticks(range(3), [LABEL[f] for f in families])
    ax.set_ylabel('Final energy error (V$_1$), median, range')
    ax.set_yscale('log')
    ax.set_title('Optimizer x architecture (quantum Hall, 100k updates)')
    ax.legend(fontsize=7, ncol=4, loc='upper left')
    save(fig, 'fig_architectures')


def fig_batch(all_batches=False):
    """E1: does a larger batch (more samples per update) change the ranking? Quantum Hall MLP."""
    batches = (32, 128, 512, 2048)
    data = {}
    for m in METHODS:
        data[(m, 32)] = [c for c in (read_curve(d) for d in (RUNS / 'long-sweep/produce/mlp' / m).glob('*/i*'))
                         if c is not None]
        for b in batches[1:]:
            data[(m, b)] = [c for c in (read_curve(d) for d in (DATA / f'E1/B{b}' / m).glob('i*')) if c is not None]
    usable = [b for b in batches if all(len(data[(m, b)]) >= 3 for m in METHODS)]
    def latest(b):   # latest step that at least 3 runs of every optimizer have reached at this batch
        return min(sorted((c['step'][-1] for c in data[(m, b)]), reverse=True)[2] for m in METHODS)
    usable = [b for b in usable if latest(b) >= 10000]
    if not all_batches:   # main version: the longest horizon reached by at least three batch sizes
        best = max((s for s in (100000, 50000, 20000, 10000) if sum(latest(b) >= s for b in usable) >= 3), default=None)
        if best is None:
            return
        usable = [b for b in usable if latest(b) >= best]
    if len(usable) < 2:
        return
    step = min(latest(b) for b in usable)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    key = 'batch_all' if all_batches else 'batch'
    NUMBERS[key] = dict(step=int(step), batches=usable)
    for m in METHODS:
        xs, ys, lo, hi = [], [], [], []
        for b in usable:
            v = [value_at(c, step)[0] for c in data[(m, b)]]
            v = [x for x in v if x is not None]
            xs.append(b); ys.append(np.median(v)); lo.append(min(v)); hi.append(max(v))
        axes[0].plot(xs, ys, 'o-', color=COLOR[m], label=LABEL[m])
        axes[0].fill_between(xs, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        NUMBERS[key][m] = {str(b): dict(median=y, n=len([x for x in (value_at(c, step)[0] for c in data[(m, b)]) if x is not None]))
                               for b, y in zip(xs, ys)}
        for b, ls in zip(usable, (':', '--', '-', '-.')):
            curves = [c for c in data[(m, b)] if c['step'][-1] >= step]
            if curves:
                band(axes[1], [dict(step=c['step'][1:] * b, energy=c['energy'][1:]) for c in curves], COLOR[m], None, ls=ls)
    axes[0].set_xscale('log', base=2)
    axes[0].set_yscale('log')
    axes[0].set_xticks(usable, [str(b) for b in usable])
    axes[0].set_xlabel('Samples per update (batch)')
    axes[0].set_ylabel(f'Energy error at {step // 1000}k updates (V$_1$)')
    axes[0].set_title(f'Same number of updates ({step // 1000}k)')
    axes[0].legend(fontsize=7)
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Total samples drawn')
    axes[1].set_ylabel('Energy error (V$_1$)')
    axes[1].set_title('Same number of samples drawn')
    axes[1].text(0.02, 0.03, 'line style = batch: dotted 32, dashed 128,\nsolid 512, dash-dot 2048', transform=axes[1].transAxes, fontsize=6.5, color='gray')
    fig.suptitle('Quantum Hall MLP: with more samples per update, SPRING overtakes Adam', fontsize=9, y=1.02)
    save(fig, 'fig_batch_size_all' if all_batches else 'fig_batch_size')


def fig_ratio():
    """E2: Ising with wider networks and smaller batches (P >> B), vs FQHE."""
    rows = e2_results()
    if not rows:
        return
    cells = {}
    for r in rows:
        cells.setdefault((r['n'], r['alpha'], r['batch'], r['method']), []).append(r['error'])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    NUMBERS['ising_ratio'] = {}
    for ax, n in zip(axes, (6, 10)):
        for m in METHODS:
            for b, style in ((128, '-'), (16, '--')):
                pts = sorted((n * a * n + 1, np.median(np.maximum(v, 1e-15))) for (nn, a, bb, mm), v in cells.items()
                             if nn == n and bb == b and mm == ISING_KEY[m] and len(v) >= 5)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], style, marker='o', ms=3, color=COLOR[m],
                            label=f'{LABEL[m]}, B={b}' if n == 6 else None)
                    NUMBERS['ising_ratio'][f'N{n}_B{b}_{m}'] = pts
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Network parameters P')
        ax.set_title(f'Ising, {n} spins (solid: B=128, dashed: B=16)')
    axes[0].set_ylabel('Median final energy error (J)')
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle('Ising made harder: more parameters per sample (10 test seeds per point, tuned per cell)',
                 fontsize=9, y=1.02)
    save(fig, 'fig_ising_parameters_vs_batch')


def fig_size():
    """E1b: is Adam's lead an artifact of model size? Every optimizer at every MLP size, B=32."""
    pairs = ('i17-s171', 'i29-s291', 'i43-s431')
    frozen = {m: json.loads((RUNS / f'long-sweep/frozen/mlp_{m}.json').read_text()) for m in METHODS}
    params = {'S': 6402, 'M': 14466, 'L': 23042}
    data = {}
    for m in METHODS:
        for size in 'SML':
            if size == frozen[m]['size']:
                dirs = [d for d in (RUNS / 'long-sweep/produce/mlp' / m).glob('*/i*') if d.name in pairs]
            else:
                dirs = list((DATA / f'E1b/{size}' / m).glob('i*'))
            data[(m, size)] = [c for c in (read_curve(d) for d in dirs) if c is not None]
    steps = [min(c['step'][-1] for c in v) for v in data.values() if v]
    if not steps or not any((DATA / 'E1b').glob('*/*/i*')):
        return
    step = min(steps)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    NUMBERS['size'] = dict(step=int(step))
    for m in METHODS:
        pts = [(params[s], np.median([value_at(c, step)[0] for c in data[(m, s)]])) for s in 'SML' if data[(m, s)]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color=COLOR[m], label=LABEL[m])
        NUMBERS['size'][m] = pts
    ax.set_xlabel('MLP parameters')
    ax.set_ylabel(f'Median energy error at {step // 1000}k')
    ax.set_title('Same tuned settings, three model sizes (quantum Hall)')
    ax.legend(fontsize=7)
    save(fig, 'fig_model_size')


def fig_cost():
    """Seconds per 1,000 updates (packed GPU jobs, production runs)."""
    rows = {}
    for family in ('mlp', 'transformer', 'gnn'):
        for m in METHODS:
            per = []
            for d in (RUNS / 'long-sweep/produce' / family / m).glob('*/i*'):
                s = d / 'train/training_summary.json'
                if s.exists():
                    j = json.loads(s.read_text())
                    if j.get('completed_steps'):
                        per.append(1000 * j['training_seconds'] / j['completed_steps'])
            if per:
                rows[(family, m)] = st.median(per)
    if not rows:
        return
    NUMBERS['cost_seconds_per_1k'] = {f'{f}/{m}': v for (f, m), v in rows.items()}
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, f in enumerate(('mlp', 'transformer', 'gnn')):
        for j, m in enumerate(METHODS):
            if (f, m) in rows:
                ax.bar(i + (j - 1.5) * 0.2, rows[(f, m)], 0.18, color=COLOR[m], label=LABEL[m] if i == 0 else None)
    ax.set_xticks(range(3), ['MLP', 'Transformer', 'GNN'])
    ax.set_ylabel('Seconds per 1,000 updates')
    ax.set_title('Training cost (A100, 8 jobs per GPU)')
    ax.legend(fontsize=7, ncol=2)
    save(fig, 'fig_cost')


def fig_direction():
    """How well does a batch of B samples estimate the exact update direction? (cosine similarity)"""
    d = DATA / 'direction'
    series = [('ising_N6_P73', 'Ising, P=73'), ('ising_N10_P801', 'Ising, P=801'),
              ('ising_N10_P3201', 'Ising, P=3,201'), ('spring_20k', 'Quantum Hall MLP, P=14,466'),
              ('adam_20k', 'Quantum Hall MLP, P=23,042')]
    series = [(k, label) for k, label in series if (d / f'{k}.json').exists()]
    if not series:
        return
    shades = plt.cm.viridis(np.linspace(0.0, 0.85, len(series)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    NUMBERS['direction'] = {}
    for (key, label), color in zip(series, shades):
        r = json.loads((d / f'{key}.json').read_text())
        bs = sorted(int(b) for b in r['batches'])
        for ax, metric in zip(axes, ('cos_gradient', 'cos_sr')):
            ys = [r['batches'][str(b)][metric]['mean'] for b in bs]
            ax.plot(bs, ys, marker='o', ms=3, color=color, label=label, ls='--' if 'Quantum' in label else '-')
        NUMBERS['direction'][key] = {b: {m: r['batches'][str(b)][m]['mean'] for m in ('cos_gradient', 'cos_sr')} for b in bs}
    for ax, title in zip(axes, ('Gradient (what SGD / Adam use)', 'Curvature-aware step (MinSR / SPRING)')):
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Samples per update (batch)')
        ax.set_title(title)
        ax.axvline(32, color='gray', lw=0.6, ls=':')
        ax.set_xticks([4, 16, 64, 256, 1024], ['4', '16', '64', '256', '1024'])
    axes[0].set_ylabel('Cosine with the exact direction')
    axes[1].legend(fontsize=6.5, loc='upper left')
    fig.suptitle('Estimating the curvature-aware step needs far more samples per parameter than the gradient '
                 '(dotted line: batch 32)', fontsize=8.5, y=1.02)
    save(fig, 'fig_direction_quality')


def fig_memory():
    """SPRING's memory accumulates direction information across batches (fixed quantum Hall state)."""
    path = DATA / 'direction' / 'memory_spring_20k.json'
    if not path.exists():
        return
    r = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    styles = {0.0: ('MinSR (no memory)', COLOR['minsr'], '-'), 0.5: ('memory 0.5', '#c4a484', '--'),
              0.9: ('SPRING (memory 0.9)', COLOR['spring'], '-'), 0.99: ('memory 0.99', '#7a2e00', ':')}
    NUMBERS['memory'] = {}
    for ax, B in zip(axes, (32, 128, 512)):
        for mu, (label, color, ls) in styles.items():
            ys = r['curves'][f'B{B}_mu{mu}']
            ax.plot(range(1, len(ys) + 1), ys, color=color, ls=ls, label=label, lw=1.5)
            NUMBERS['memory'][f'B{B}_mu{mu}'] = dict(after1=ys[0], after10=ys[9], final=ys[-1])
        ax.set_title(f'batch {B}')
        ax.set_xlabel('Batches seen')
    axes[0].set_ylabel('Cosine with exact direction')
    axes[0].legend(fontsize=6.5)
    fig.suptitle('Memory lets SPRING combine many small batches into a better step (quantum Hall, fixed state)',
                 fontsize=8.5, y=1.03)
    save(fig, 'fig_memory')


def fig_design():
    """Output map x sampling ablation (MLP, frozen settings, 3 matched seeds, 50k updates)."""
    configs = [('Exponential map\n+ Born sampling', lambda m: DATA / 'E6/exponential' / m, '#bdbdbd'),
               ('Cartesian map\n+ Born sampling', lambda m: DATA / 'E5/born' / m, '#7f7f7f'),
               ('Cartesian map\n+ floor sampling (ours)', None, '#252525')]
    step = 50000
    table = {}
    for m in METHODS:
        pairs = {d.name for d in (DATA / 'E6/exponential' / m).glob('i*')}
        for label, where, _ in configs:
            dirs = list(where(m).glob('i*')) if where else [d for d in (RUNS / 'long-sweep/produce/mlp' / m).glob('*/i*') if d.name in pairs]
            v = [value_at(c, step)[0] for c in (read_curve(d) for d in dirs) if c is not None]
            v = [x for x in v if x is not None]
            if len(v) >= 3:
                table[(m, label)] = v
    if len(table) < 12:
        return
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    NUMBERS['design'] = {}
    for i, m in enumerate(METHODS):
        for j, (label, _, color) in enumerate(configs):
            v = table[(m, label)]
            x = i + (j - 1) * 0.26
            ax.bar(x, np.median(v), 0.24, color=color, label=label if i == 0 else None)
            ax.plot([x, x], [min(v), max(v)], color='black', lw=0.8)
            NUMBERS['design'][f'{m} | {label.replace(chr(10), " ")}'] = summary(v)
    ax.set_xticks(range(4), [LABEL[m] for m in METHODS])
    ax.set_ylabel('Energy error at 50k (V$_1$)')
    ax.set_title('Output-layer and sampling design (quantum Hall MLP; median, range of 3 seeds)')
    ax.legend(fontsize=6.5, ncol=3, loc='upper left')
    save(fig, 'fig_design_ablation')


def fig_architecture_batch():
    """E7: does the batch-size flip hold for the transformer and GNN? Median curves per batch size."""
    pairs = ('i17-s171', 'i29-s291', 'i43-s431')
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.4), sharey='row')
    NUMBERS['architecture_batch'] = {}
    found = False
    for row, family in enumerate(('transformer', 'gnn')):
        for col, b in enumerate((32, 128, 512)):
            ax = axes[row, col]
            curves = {}
            for m in METHODS:
                dirs = ([d for d in (RUNS / 'long-sweep/produce' / family / m).glob('*/i*') if d.name in pairs] if b == 32
                        else list((DATA / f'E7/{family}/B{b}' / m).glob('i*')))
                cs = [c for c in (read_curve(d) for d in dirs) if c is not None and len(c['step']) > 1]
                if cs:
                    curves[m] = cs
            if not curves:
                ax.set_visible(False)
                continue
            found = True
            horizon = min(max(c['step'][-1] for c in cs) for cs in curves.values())
            horizon = min(horizon, 30000)
            for m, cs in curves.items():
                cs = [dict(step=c['step'][c['step'] <= horizon], energy=c['energy'][c['step'] <= horizon]) for c in cs
                      if c['step'][-1] >= horizon]
                if cs:
                    band(ax, cs, COLOR[m], LABEL[m] if (row, col) == (0, 0) else None)
                    NUMBERS['architecture_batch'][f'{family}_B{b}_{m}'] = dict(
                        step=int(horizon), n=len(cs), median=float(np.median([c['energy'][-1] for c in cs])))
            ax.set_yscale('log')
            ax.set_title(f'{LABEL[family]}, batch {b}', fontsize=8)
            if row == 1:
                ax.set_xlabel('Optimizer updates')
        axes[row, 0].set_ylabel('Energy error (V$_1$)')
    if not found:
        plt.close(fig)
        return
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle('Transformer and GNN: optimizer ranking at larger batches (median over available seeds; '
                 'large-batch runs are shorter)', fontsize=8.5, y=1.01)
    fig.tight_layout()
    save(fig, 'fig_architecture_batch')


def fig_all_optimizers():
    """Quantum Hall MLP, batch 32: all six optimizers (SA uses exact energies; best visited state)."""
    extra = DATA / 'extra-optimizers'
    series = {m: fqhe_runs('mlp', m) for m in METHODS}
    for m in ('momentum', 'rmsprop'):
        runs = []
        for d in sorted((extra / 'produce' / m).glob('*/i*')):
            c = read_curve(d)
            if c is not None and value_at(c, 100000)[0] is not None:
                runs.append(dict(dir=d, curve=c, energy=value_at(c, 100000)[0], fidelity=value_at(c, 100000)[1]))
        series[m] = runs
    sa = [json.loads(p.read_text()) for p in sorted((extra / 'sa').glob('test_i*.json'))]
    labels = dict(LABEL, momentum='SGD +\nmomentum', rmsprop='RMSProp', sa='Simulated\nannealing*')
    colors = dict(COLOR, momentum='#56B4E9', rmsprop='#CC79A7', sa='#999999')
    order = ['vmc_sgd', 'momentum', 'adam', 'rmsprop', 'minsr', 'spring']
    values = {m: [r['energy'] for r in series[m]] for m in order if series.get(m)}
    if sa:
        values['sa'] = [r['best_energy'] for r in sa]
    if len(values) < 5:
        return
    NUMBERS['all_optimizers'] = {m: summary(v) for m, v in values.items()}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    keys = [m for m in order + ['sa'] if m in values]
    for i, m in enumerate(keys):
        v = np.array(values[m])
        axes[0].bar(i, v.mean(), color=colors[m], width=0.65, alpha=0.9)
        axes[0].errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None, color='black', capsize=3, lw=1)
        axes[0].scatter(i + (np.random.default_rng(i).random(len(v)) - 0.5) * 0.3, v, s=7, color='black', alpha=0.5, lw=0, zorder=3)
    axes[0].set_xticks(range(len(keys)), [labels[m] for m in keys], fontsize=7)
    axes[0].set_ylabel('Final energy error (V$_1$)')
    axes[0].set_title('100k updates, batch 32 (mean ± std; dots: seeds)', fontsize=8)
    for m in order:
        if series.get(m):
            band(axes[1], [r['curve'] for r in series[m]], colors[m], labels[m].replace('\n', ' '))
    for r in sa:
        steps = [h['step'] for h in r['history']]
        axes[1].plot(steps, [h['best'] for h in r['history']], color=colors['sa'], lw=0.8, alpha=0.7)
    axes[1].plot([], [], color=colors['sa'], label='Simulated annealing* (best so far)')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Updates (SA: proposals)')
    axes[1].set_ylabel('Energy error (V$_1$)')
    axes[1].legend(fontsize=6)
    fig.suptitle('Quantum Hall MLP: six optimizers. *SA scores each proposal with the exact energy '
                 '(more information than the 32-sample estimates)', fontsize=8, y=1.03)
    save(fig, 'fig_all_optimizers')


if __name__ == '__main__':
    for f in (fig_main, fig_curves, fig_horizon, fig_sampling, fig_architectures, fig_batch, fig_ratio,
              fig_size, fig_cost, fig_ising_batch, fig_direction, fig_memory,
              lambda: fig_batch(all_batches=True), fig_design,
              fig_architecture_batch, fig_all_optimizers):
        try:
            f()
        except Exception as exc:
            print(f'{f.__name__} skipped: {type(exc).__name__}: {exc}')
    (OUT / 'numbers.json').write_text(json.dumps(NUMBERS, indent=1, default=float))
