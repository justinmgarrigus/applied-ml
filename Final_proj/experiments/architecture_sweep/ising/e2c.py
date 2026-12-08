"""E2: does SPRING's Ising advantage over Adam depend on the sample-to-parameter ratio?

Grid: N in {6, 10} spins x hidden/N in {2, 8, 32} (P = N*hidden + 1) x batch in {16, 128}
x optimizer in {spring, damped-minsr, adam, sgd}. Per cell, Yiming's stage-3 protocol at reduced
size: TRIALS random configurations on tuning seeds 101-103, selected by worst tuning-seed error,
then 10 disjoint test seeds 7-16. 1,000 updates per run. ED is evaluation only.
Results are written one JSON per run under results/, so the script resumes after interruption.
"""
import contextlib, io, json, os, shutil, sys
import multiprocessing as mp
from itertools import product
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
sys.path.insert(0, str(paths.SHARED))
HERE = paths.ISING          # outputs live in the run-data directory
RESULTS = HERE / 'results_extra_optimizers'
TRIALS, STEPS = 16, 1000
TUNE_SEEDS, TEST_SEEDS = (101, 102, 103), tuple(range(7, 17))
CAPS = [0.03, 0.1, 0.3, 1.0, 1e3]
LR = {'momentum': (0.001, 0.5), 'rmsprop': (0.0003, 0.1), 'sgd': (0.003, 1.0), 'adam': (0.001, 0.3), 'spring': (0.01, 0.5), 'damped-minsr': (0.01, 0.5)}
CELLS = [(n, alpha, batch, method) for n, alpha, batch, method in
         product((6,), (2,), (128,), ('momentum', 'rmsprop'))]


def sample(method, rng):
    lo, hi = LR[method]
    p = dict(lr=round(float(10 ** rng.uniform(np.log10(lo), np.log10(hi))), 5), max_norm=float(rng.choice(CAPS)))
    if method == 'adam':
        p['beta2'] = float(rng.choice([0.9, 0.99, 0.999]))
    if method == 'momentum':
        p['momentum'] = float(rng.choice([0.5, 0.8, 0.9, 0.95, 0.99]))
    if method == 'rmsprop':
        p['decay'] = float(rng.choice([0.9, 0.99, 0.999]))
    if method in ('spring', 'damped-minsr'):
        p['damping'] = round(float(10 ** rng.uniform(-5, -1)), 7)
        p['mu'] = float(rng.choice([0.5, 0.9, 0.99])) if method == 'spring' else 0.0
    return p


def key(cell, params, seed):
    n, alpha, batch, method = cell
    tag = '_'.join(f'{k}{v:g}' for k, v in sorted(params.items()))
    return f'N{n}_a{alpha}_B{batch}_{method}_{tag}_s{seed}'


def run(job):
    cell, params, seed, phase = job
    out = RESULTS / phase / f'{key(cell, params, seed)}.json'
    if out.exists():
        return json.loads(out.read_text())
    n, alpha, batch, method = cell
    import ising_backend as b
    work = HERE / 'work' / out.stem
    flags = ['--n', str(n), '--hidden', str(alpha * n), '--steps', str(STEPS), '--batch-size', str(batch),
             '--log-every', '50', '--optimizer', method, '--learning-rate', str(params['lr']),
             '--max-norm', str(params['max_norm']), '--seed', str(seed), '--output', str(work)]
    for k, flag in (('beta2', '--adam-beta2'), ('damping', '--damping'), ('mu', '--mu'), ('momentum', '--momentum'), ('decay', '--rmsprop-decay')):
        if k in params:
            flags += [flag, str(params[k])]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = b.run(b.parser().parse_args(flags))
        row = dict(error=r['final']['energy_error'], fidelity=r['final']['ground_state_fidelity'],
                   seconds=r.get('training_seconds_including_jit'))
        if phase == 'test' and (work / 'training.csv').exists():
            import csv as _csv
            rows = list(_csv.DictReader((work / 'training.csv').open()))
            cols = [c for c in rows[0] if c in ('step', 'energy_error', 'exact_energy_error', 'ground_state_fidelity')] if rows else []
            row['history'] = [{c: float(x[c]) for c in cols if x.get(c) not in (None, '')} for x in rows]
    except Exception as exc:  # divergence or numerical failure counts as a failed run
        row = dict(error=float('inf'), fidelity=0.0, failure=f'{type(exc).__name__}: {exc}')
    shutil.rmtree(work, ignore_errors=True)
    result = dict(n=n, alpha=alpha, P=n * alpha * n + 1, batch=batch, method=method, params=params,
                  seed=seed, phase=phase, **row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, default=str))
    return result


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 56
    os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    tune = []
    for index, cell in enumerate(CELLS):
        rng = np.random.default_rng(2026 + index)
        for params in [sample(cell[3], rng) for _ in range(TRIALS)]:
            tune += [(cell, params, s, 'tune') for s in TUNE_SEEDS]
    # Largest models first, so the slowest jobs do not form the tail.
    tune.sort(key=lambda j: -j[0][0] * j[0][1])
    with mp.get_context('spawn').Pool(workers) as pool:
        tuned = pool.map(run, tune, chunksize=1)
    selected = {}
    for r in tuned:
        cell = (r['n'], r['alpha'], r['batch'], r['method'])
        selected.setdefault(cell, {}).setdefault(json.dumps(r['params'], sort_keys=True), []).append(r['error'])
    choice = {cell: json.loads(min(v, key=lambda p: max(v[p]))) for cell, v in selected.items()}
    (HERE / 'selected_extra_optimizers.json').write_text(json.dumps({str(k): v for k, v in choice.items()}, indent=1))
    test = [(cell, params, s, 'test') for cell, params in choice.items() for s in TEST_SEEDS]
    with mp.get_context('spawn').Pool(workers) as pool:
        tested = pool.map(run, test, chunksize=1)
    (HERE / 'test_results_extra_optimizers.json').write_text(json.dumps(tested, default=str))
    print('done', len(tuned), 'tuning runs,', len(tested), 'test runs')


if __name__ == '__main__':
    main()
