"""Quick FQHE study for SGD+momentum and RMSProp (MLP, size M, batch 32, Cartesian + floor sampling).

Tuning: 4 settings x tuning pairs (7,71), (11,111), to TUNE_STEPS = 20k updates; select by median exact
energy at 20k. Test: the selected setting on test pairs (17,171) ... (83,831) to TEST_STEPS = 30k
(extra_phase2.py then continues these and five more seeds to 100k).
Both optimizers use the shared step cap: theta -= min(lr, cap/|d|) d, as for Adam.
"""
import json, os, subprocess, sys, threading, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep

import paths
ROOT = paths.EXTRA
PY = paths.PYTHON
REFERENCE = str(paths.FQHE_REFERENCE)
GPUS, PER_GPU = (4, 5, 6, 7), 5
# Reduced for the deadline: 4 settings each, bracketing the frozen SGD (lr 0.03, cap 0.1) and Adam (lr 1e-3, cap 0.03).
GRIDS = {'momentum': [dict(learning_rate=lr, max_norm=c) for lr in (0.01, 0.03) for c in (0.03, 0.1)],
         'rmsprop': [dict(learning_rate=lr, max_norm=c) for lr in (3e-4, 1e-3) for c in (0.03, 0.1)]}
TUNE_STEPS, TEST_STEPS = 20000, 30000


def spec(method, values, pair, horizon, segment, phase):
    config = sweep.make_spec(Path('/unused'), 'mlp', 'M', method, values, pair, dict(steps=segment, every=1000))['config']
    run_dir = ROOT / phase / method / sweep.tag(values) / f'i{pair[0]}-s{pair[1]}'
    return dict(config=config, run_dir=str(run_dir), horizon=horizon, segment=segment)


def done_steps(run_dir):
    from job import checkpoint_step
    return checkpoint_step(Path(run_dir) / 'train')


def run_all(jobs):
    lock, queue = threading.Lock(), list(jobs)
    slots = [g for _ in range(PER_GPU) for g in GPUS]

    def worker(i):
        gpu = slots[i]
        cores = ','.join(str(c) for c in range(64 + i * 4, 68 + i * 4))
        while True:
            with lock:
                if not queue:
                    return
                job = queue.pop(0)
            run_dir = Path(job['run_dir'])
            run_dir.mkdir(parents=True, exist_ok=True)
            while done_steps(run_dir) < job['horizon']:
                target = min(job['horizon'], (done_steps(run_dir) // job['segment'] + 1) * job['segment'])
                spec_path = run_dir / f'spec_{target}.json'
                spec_path.write_text(json.dumps(dict(config=job['config'], run_dir=str(run_dir), target=target,
                                                     eval_every=1000, keep_every=5000, reference=REFERENCE)))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda',
                           XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1')
                env.pop('PYTHONPATH', None)
                with (run_dir / f'segment_{target}.log').open('w') as out:
                    code = subprocess.run(['taskset', '-c', cores, PY, str(HERE / 'seg_job.py'), str(spec_path)],
                                          stdout=out, stderr=subprocess.STDOUT, env=env).returncode
                marker = run_dir / 'segments' / f'{target}.json'
                if code or not marker.exists() or json.loads(marker.read_text())['status'] != 'completed':
                    break
            with lock, open(ROOT / 'progress.log', 'a') as log:
                log.write(f"{run_dir.relative_to(ROOT)} reached {done_steps(run_dir)} exit {code}\n")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(slots))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def energy_at(run_dir, step):
    import csv
    p = Path(run_dir) / 'curve.csv'
    if not p.exists():
        return float('inf')
    for r in csv.DictReader(p.open()):
        if int(r['step']) == step:
            return float(r['energy'])
    return float('inf')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    tune = [spec(m, v, pair, TUNE_STEPS, TUNE_STEPS, 'tune') for m, grid in GRIDS.items() for v in grid for pair in sweep.TUNING_PAIRS]
    run_all(tune)
    selected = {}
    for m, grid in GRIDS.items():
        scores = []
        for v in grid:
            dirs = [spec(m, v, pair, TUNE_STEPS, TUNE_STEPS, 'tune')['run_dir'] for pair in sweep.TUNING_PAIRS]
            scores.append((statistics.median(energy_at(d, TUNE_STEPS) for d in dirs), v))
        best = min(scores, key=lambda s: s[0])
        selected[m] = dict(values=best[1], median_energy_tune=best[0], table=[dict(values=v, median=s) for s, v in scores])
    (ROOT / 'selected.json').write_text(json.dumps(selected, indent=1))
    print('selected', {m: s['values'] for m, s in selected.items()}, flush=True)
    produce = [spec(m, selected[m]['values'], pair, TEST_STEPS, 10000, 'produce')
               for m in GRIDS for pair in sweep.PRODUCTION_PAIRS]
    run_all(produce)
    print('done', flush=True)


if __name__ == '__main__':
    main()
