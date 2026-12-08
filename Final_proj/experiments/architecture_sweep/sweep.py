"""Architecture x optimizer sweep on Ne8 FQHE (Cartesian amplitudes, floor a=1/3).

Phases (each resumable; finished jobs with result.json are skipped):
  tune     every (family, size, optimizer setting) on two tuning seed pairs
  extend   pre-registered rule: if a cell's best setting sits on the edge of its
           grid in a hyperparameter that has a natural next value, also run that
           next value (same seeds), then re-freeze; applied identically to all cells
  freeze   per (family, optimizer) cell, pick size + setting with the lowest
           median final exact energy over the tuning seeds (team protocol)
  produce  five new paired seeds with the frozen setting, longer budget

Architecture initial weights depend only on (family, size, init_seed), so all
optimizers in a family start from identical parameters for a given seed.
"""
import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REFERENCE = PROJECT / 'benchmarks/fqhe/references/ne8'

FAMILIES = {
    'mlp': dict(variant='mlp', readout='legacy_additive', sizes={'S': (32, 6), 'M': (64, 4), 'L': (64, 6)}),
    'transformer': dict(variant='transformer', readout='final', sizes={'S': (16, 3), 'M': (28, 2), 'L': (28, 3)}),
    'gnn': dict(variant='gnn', readout='final', sizes={'S': (32, 2), 'M': (36, 3), 'L': (48, 3)}),
}
# Twelve settings per optimizer. SR grids follow the team's Ne8 MinSR study and include the
# presentation's SPRING setting (lr 0.01, damping 0.01, cap 0.03, mu 0.9).
GRIDS = {
    'vmc_sgd': dict(learning_rate=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0], max_norm=[0.03, 0.1]),
    'adam': dict(learning_rate=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], max_norm=[0.03, 0.1]),
    'minsr': dict(learning_rate=[0.01, 0.05], damping=[0.001, 0.01, 0.1], max_norm=[0.03, 0.1]),
    'spring': dict(learning_rate=[0.01, 0.05], damping=[0.001, 0.01, 0.1], max_norm=[0.03, 0.1]),
}
# Next value outward for the extension rule (multiplicative steps of the grid).
EXTEND = dict(learning_rate=3.0, damping=10.0, max_norm=3.0)
TUNING_PAIRS = ((7, 71), (11, 111))
PRODUCTION_PAIRS = ((17, 171), (29, 291), (43, 431), (59, 591), (83, 831))
BASE = dict(ne=8, flux=21, two_lz=0, v3=0.0, amplitude_map='cartesian', sampling_floor=1 / 3,
            batch=32, sweeps=2, burn_sweeps=50, refresh_every=25, pair_chunk=2, mu=0.9,
            damping=0.01, native_threads=1, cpus=None, backend='auto', source=None,
            max_runtime_seconds=None, log_every=250)
BUDGET = dict(tune=dict(steps=5000, every=1000), produce=dict(steps=20000, every=250))


def settings(method):
    grid = GRIDS[method]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def tag(values):
    return '_'.join(f'{k[:2]}{v:g}' for k, v in sorted(values.items()))


def make_spec(root, family, size, method, values, pair, budget):
    width, layers = FAMILIES[family]['sizes'][size]
    steps, every = budget['steps'], budget['every']
    config = dict(BASE, method=method, variant=FAMILIES[family]['variant'], readout=FAMILIES[family]['readout'],
                  width=width, layers=layers, init_seed=pair[0], seed=pair[1], steps=steps,
                  checkpoint_every=every, keep_checkpoints=steps // every + 2, **values)
    output = root / family / size / method / tag(values) / f'i{pair[0]}-s{pair[1]}'
    return dict(config=config, output=str(output), eval_steps=list(range(0, steps + 1, every)),
                reference=str(REFERENCE), family=family, size=size, method=method, values=values, pair=pair)


def run_jobs(specs, gpus, per_gpu, python, log):
    pending = [s for s in specs if not (Path(s['output']) / 'result.json').exists()]
    print(f'{len(specs)} jobs, {len(pending)} to run on GPUs {gpus} x {per_gpu}', flush=True)
    slots = [(gpu, k) for k in range(per_gpu) for gpu in gpus]
    cores = sorted(os.sched_getaffinity(0))
    per_slot = max(1, len(cores) // len(slots))
    lock, queue = threading.Lock(), list(pending)

    def worker(index):
        gpu, _ = slots[index]
        cpu_list = ','.join(map(str, cores[index * per_slot:(index + 1) * per_slot]))
        while True:
            with lock:
                if not queue:
                    return
                spec = queue.pop(0)
            output = Path(spec['output'])
            if output.exists() and not (output / 'result.json').exists():
                import shutil
                shutil.rmtree(output)          # a previously interrupted job restarts cleanly
            output.mkdir(parents=True)
            (output / 'spec.json').write_text(json.dumps(spec, indent=1))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            env.pop('PYTHONPATH', None)
            with (output / 'job.log').open('w') as stream:
                code = subprocess.run(['taskset', '-c', cpu_list, python, str(HERE / 'job.py'), str(output / 'spec.json')],
                                      stdout=stream, stderr=subprocess.STDOUT, env=env).returncode
            line = (output / 'job.log').read_text().strip().splitlines()[-1:] if code == 0 else [f'FAILED exit {code}']
            with lock:
                with open(log, 'a') as stream:
                    stream.write(f"{spec['family']}/{spec['size']}/{spec['method']}/{tag(spec['values'])}/"
                                 f"i{spec['pair'][0]}: {line[0] if line else ''}\n")

    with ThreadPoolExecutor(len(slots)) as pool:
        list(pool.map(worker, range(len(slots))))


def load_results(specs):
    results = []
    for spec in specs:
        path = Path(spec['output']) / 'result.json'
        if path.exists():
            results.append(json.loads(path.read_text()))
    return results


def score(result):
    energy = result.get('final_energy')
    ok = result['status'] == 'completed' and energy is not None and energy == energy
    return energy if ok else float('inf')


def tuning_table(root, extra=()):
    """Median final energy over tuning seeds for every tuned (family, size, method, setting)."""
    table = {}
    for path in sorted(root.glob('tune/*/*/*/*/*/result.json')):
        result = json.loads(path.read_text())
        spec = result['spec']
        key = (spec['family'], spec['size'], spec['method'], tag(spec['values']))
        table.setdefault(key, dict(values=spec['values'], energies=[]))['energies'].append(score(result))
    rows = []
    for (family, size, method, name), entry in table.items():
        if len(entry['energies']) == len(TUNING_PAIRS):
            rows.append(dict(family=family, size=size, method=method, setting=name, values=entry['values'],
                             median_energy=statistics.median(entry['energies']), energies=entry['energies']))
    return rows


def freeze(rows):
    frozen = {}
    for family, method in itertools.product(FAMILIES, GRIDS):
        cell = [r for r in rows if r['family'] == family and r['method'] == method]
        if cell:
            best = min(cell, key=lambda r: r['median_energy'])
            frozen[f'{family}/{method}'] = dict(size=best['size'], values=best['values'],
                                                median_energy=best['median_energy'])
    return frozen


def extension_specs(root, frozen, rows):
    """Pre-registered boundary rule: if the frozen value of a tuned hyperparameter is the
    largest or smallest value tried for that cell, also try the next value outward."""
    specs = []
    for name, cell in frozen.items():
        family, method = name.split('/')
        tried_rows = [r for r in rows if r['family'] == family and r['size'] == cell['size'] and r['method'] == method]
        for key, step in EXTEND.items():
            if len(GRIDS[method].get(key, ())) < 2:
                continue
            tried = sorted({r['values'][key] for r in tried_rows})
            value = cell['values'][key]
            for edge, factor in ((tried[-1], step), (tried[0], 1 / step)):
                if abs(value - edge) <= 1e-12 * max(1.0, abs(edge)):
                    values = dict(cell['values'], **{key: float(f'{edge * factor:.6g}')})
                    for pair in TUNING_PAIRS:
                        specs.append(make_spec(root / 'tune', family, cell['size'], method, values, pair, BUDGET['tune']))
    return specs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--phases', nargs='+', default=['tune', 'extend', 'produce'],
                     choices=['tune', 'extend', 'produce'])
    cli.add_argument('--gpus', default='0,1,2,3,4,5')
    cli.add_argument('--per-gpu', type=int, default=8)
    cli.add_argument('--python', default=sys.executable)
    cli.add_argument('--families', nargs='+', default=list(FAMILIES))
    cli.add_argument('--methods', nargs='+', default=list(GRIDS))
    args = cli.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(',')]
    assert set(gpus) <= {0, 1, 2, 3, 4, 5}, 'only GPUs 0-5 are authorized for this sweep'
    log = root / 'progress.log'
    (root / 'protocol.json').write_text(json.dumps(dict(
        families=FAMILIES, grids=GRIDS, extend=EXTEND, tuning_pairs=TUNING_PAIRS,
        production_pairs=PRODUCTION_PAIRS, base=BASE, budget=BUDGET,
        selection='per (family, optimizer): lowest median final exact energy over tuning pairs, across sizes and settings'),
        indent=1))
    if 'tune' in args.phases:
        specs = [make_spec(root / 'tune', f, size, m, v, pair, BUDGET['tune'])
                 for f in args.families for size in FAMILIES[f]['sizes'] for m in args.methods
                 for v in settings(m) for pair in TUNING_PAIRS]
        run_jobs(specs, gpus, args.per_gpu, args.python, log)
    if 'extend' in args.phases:
        for round_index in range(3):  # at most three outward steps per hyperparameter
            rows = tuning_table(root)
            frozen = freeze(rows)
            specs = [s for s in extension_specs(root, frozen, rows) if not (Path(s['output']) / 'result.json').exists()]
            if not specs:
                break
            print(f'extension round {round_index + 1}: {len(specs)} jobs', flush=True)
            run_jobs(specs, gpus, args.per_gpu, args.python, log)
    rows = tuning_table(root)
    frozen = freeze(rows)
    (root / 'tuning_table.json').write_text(json.dumps(rows, indent=1))
    (root / 'frozen_settings.json').write_text(json.dumps(frozen, indent=1))
    if 'produce' in args.phases:
        specs = []
        for name, cell in frozen.items():
            family, method = name.split('/')
            if family in args.families and method in args.methods:
                specs += [make_spec(root / 'produce', family, cell['size'], method, cell['values'], pair,
                                    BUDGET['produce']) for pair in PRODUCTION_PAIRS]
        run_jobs(specs, gpus, args.per_gpu, args.python, log)


if __name__ == '__main__':
    main()
