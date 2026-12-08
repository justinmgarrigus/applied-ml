"""Long-horizon (100k-update) selection and production for the architecture sweep.

Selection per (family, optimizer) cell, by successive halving on the two tuning seeds:
  candidates  the original 12-setting grid at the cell's best 5k size, plus the best
              5k setting at every size (so slow-but-steady settings stay in the pool)
  rung 1      all candidates, continued from their 5k tuning checkpoints to 25k
  rung 2      best 6 (median exact energy over seeds at 25k) continued to 50k
  rung 3      best 3 continued to 100k; the best at 100k is frozen
Production: five new paired seeds per cell at the frozen setting, 0 -> 100k.

Every run advances in 25k-update segments (exact resume), scored every 1k updates.
One queue feeds `per_gpu` concurrent jobs on each of GPUs 0-5; the next job is taken
round-robin across cells, so all twelve cells progress together. A cell advances to
its next rung, and then to production, as soon as its own work is done.
State is read from disk, so the scheduler can be restarted at any time.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep  # noqa: E402

SEGMENT, EVAL_EVERY, KEEP_EVERY, HORIZON = 25000, 1000, 5000, 100000
RUNGS = [(25000, 6), (50000, 3), (100000, 1)]   # (rung end, survivors kept after it)
CELL_ORDER = [(f, m) for f in ('transformer', 'gnn', 'mlp') for m in ('spring', 'minsr', 'adam', 'vmc_sgd')]


def candidates(rows, family, method):
    cell = [r for r in rows if r['family'] == family and r['method'] == method]
    best = min(cell, key=lambda r: r['median_energy'])
    chosen = {}
    for values in sweep.settings(method):
        chosen[(best['size'], sweep.tag(values))] = (best['size'], values)
    for size in sweep.FAMILIES[family]['sizes']:
        here = [r for r in cell if r['size'] == size]
        if here:
            top = min(here, key=lambda r: r['median_energy'])
            chosen[(size, top['setting'])] = (size, top['values'])
    return list(chosen.values())


class Run:
    """One training run (candidate x seed, or production seed) that advances by segments."""

    def __init__(self, root, kind, family, method, size, values, pair, source=None):
        self.family, self.method, self.size, self.values, self.pair, self.kind = family, method, size, values, pair, kind
        self.dir = root / kind / family / method / f'{size}_{sweep.tag(values)}' / f'i{pair[0]}-s{pair[1]}'
        spec = sweep.make_spec(Path('/unused'), family, size, method, values, pair, dict(steps=SEGMENT, every=EVAL_EVERY))
        self.config = spec['config']
        self.source = source            # 5k tuning run to continue from (selection runs only)

    def done_steps(self):
        segments = self.dir / 'segments'
        finished = [json.loads(p.read_text()) for p in segments.glob('*.json')] if segments.exists() else []
        if any(s['status'] != 'completed' for s in finished):
            return None                 # diverged / failed: never advanced again
        if finished:
            return max(s['target'] for s in finished)
        return 5000 if self.source is not None else 0   # selection runs continue from their 5k checkpoint

    def energy_at(self, step):
        segment = self.dir / 'segments' / f'{step}.json'
        if not segment.exists():
            return float('inf')
        data = json.loads(segment.read_text())
        energy = data.get('energy')
        return energy if data['status'] == 'completed' and energy is not None and energy == energy else float('inf')

    def prepare(self):
        if self.source is not None and not (self.dir / 'train').exists():
            self.dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(self.source) / 'train', self.dir / 'train')
            shutil.copy(Path(self.source) / 'curve.csv', self.dir / 'curve.csv')
        self.dir.mkdir(parents=True, exist_ok=True)


class Cell:
    def __init__(self, root, family, method, rows):
        self.family, self.method, self.root = family, method, root
        self.selection = []
        for size, values in candidates(rows, family, method):
            for pair in sweep.TUNING_PAIRS:
                source = (root.parent / 'architecture-sweep' / 'tune' / family / size / method /
                          sweep.tag(values) / f'i{pair[0]}-s{pair[1]}')
                self.selection.append(Run(root, 'select', family, method, size, values, pair, source=source))
        self.production = None

    def name(self):
        return f'{self.family}/{self.method}'

    def settings(self, runs):
        groups = {}
        for run in runs:
            groups.setdefault((run.size, sweep.tag(run.values)), []).append(run)
        return groups

    def alive_after(self, rung_index):
        """Candidate groups still in contention after completing rungs [0, rung_index)."""
        groups = self.settings(self.selection)
        for end, keep in RUNGS[:rung_index]:
            ranked = sorted(groups, key=lambda k: statistics.median(r.energy_at(end) for r in groups[k]))
            groups = {k: groups[k] for k in ranked[:keep]}
        return groups

    def frozen(self):
        groups = self.alive_after(len(RUNGS))
        (size, _), runs = next(iter(groups.items()))
        return size, runs[0].values, statistics.median(r.energy_at(HORIZON) for r in runs)

    def ready_jobs(self, running):
        """Segments that can start now. Returns [] while this cell waits on running work."""
        for index, (end, _) in enumerate(RUNGS):
            groups = self.alive_after(index)
            runs = [r for group in groups.values() for r in group]
            # A run still short of this rung's end (running or not) holds the cell at this rung.
            # Runs already working on a later rung must not block it.
            pending = [r for r in runs if r.done_steps() is not None and r.done_steps() < end]
            if pending:
                return [r for r in pending if r.dir not in running]
        if self.production is None:
            size, values, energy = self.frozen()
            (self.root / 'frozen').mkdir(exist_ok=True)
            viable = energy != float('inf')
            (self.root / 'frozen' / f'{self.family}_{self.method}.json').write_text(json.dumps(
                dict(size=size, values=values, median_energy_100k=energy if viable else None,
                     status='frozen' if viable else 'no viable candidate: every candidate failed or diverged'),
                indent=1))
            # Production only for a viable selection; a cell whose candidates all failed is reported, not run.
            self.production = ([Run(self.root, 'produce', self.family, self.method, size, values, pair)
                                for pair in sweep.PRODUCTION_PAIRS] if viable else [])
        return [r for r in self.production if r.done_steps() is not None and r.done_steps() < HORIZON
                and r.dir not in running]

    def finished(self, running):
        return self.production is not None and not self.ready_jobs(running) and \
            not any(r.dir in running for r in self.production)


def external_running():
    """Run directories of long_job.py processes alive on this machine (survive a scheduler restart)."""
    busy = set()
    output = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    for line in output.splitlines():
        parts = line.split()
        if parts and 'long_job.py' in line and parts[-1].endswith('.json') and 'spec_' in parts[-1]:
            busy.add(Path(parts[-1]).parent)
    return busy


def status_snapshot(cells, running):
    snapshot = {}
    for cell in cells:
        sel = cell.selection
        snapshot[cell.name()] = dict(
            selection_runs=len(sel),
            selection_steps_done=sum(max(r.done_steps() or 0, 0) for r in sel),
            production=None if cell.production is None else [r.done_steps() for r in cell.production],
            running=sum(1 for r in running if str(r).startswith(str(cell.root)) and f'/{cell.family}/{cell.method}/' in str(r)))
    return snapshot


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--gpus', default='0,1,2,3,4,5')
    cli.add_argument('--per-gpu', type=int, default=8)
    cli.add_argument('--python', default=sys.executable)
    cli.add_argument('--dry-run', action='store_true', help='print the initial job list and exit')
    args = cli.parse_args()
    gpus = [int(g) for g in args.gpus.split(',')]
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = json.loads((root.parent / 'architecture-sweep' / 'tuning_table.json').read_text())
    cells = [Cell(root, f, m, rows) for f, m in CELL_ORDER]
    if args.dry_run:
        for cell in cells:
            groups = cell.settings(cell.selection)
            missing = [r.source for r in cell.selection if not (Path(r.source) / 'train/checkpoint_latest.npz').exists()]
            print(f'{cell.name():20s} {len(groups):2d} candidates, {len(cell.selection)} runs, missing sources: {len(missing)}')
        return
    (root / 'protocol.json').write_text(json.dumps(dict(
        rungs=RUNGS, segment=SEGMENT, eval_every=EVAL_EVERY, horizon=HORIZON, cell_order=CELL_ORDER,
        candidates={c.name(): sorted({f'{r.size}_{sweep.tag(r.values)}' for r in c.selection}) for c in cells},
        production_pairs=sweep.PRODUCTION_PAIRS, tuning_pairs=sweep.TUNING_PAIRS,
        selection='successive halving on median exact energy over tuning seeds at 25k/50k/100k'), indent=1))
    log = root / 'progress.log'
    lock = threading.Lock()
    running = {}                         # run dir -> slot
    slots = [(gpu, k) for k in range(args.per_gpu) for gpu in gpus]
    cores = sorted(os.sched_getaffinity(0))
    per_slot = max(1, len(cores) // len(slots))
    pointer = [0]
    failures = {}

    def next_job():
        busy = set(running) | external_running()
        if len(busy) >= len(slots):
            return None                  # orphaned jobs from a previous scheduler still hold slots
        for offset in range(len(cells)):
            cell = cells[(pointer[0] + offset) % len(cells)]
            jobs = cell.ready_jobs(busy)
            if jobs:
                pointer[0] = (pointer[0] + offset + 1) % len(cells)
                return min(jobs, key=lambda r: r.done_steps())
        return None

    def worker(index):
        gpu, _ = slots[index]
        cpu_list = ','.join(map(str, cores[index * per_slot:(index + 1) * per_slot]))
        while True:
            with lock:
                job = next_job()
                if job is None:
                    busy = set(running) | external_running()
                    if not busy and all(c.finished(busy) for c in cells):
                        return
                else:
                    running[job.dir] = index
            if job is None:
                time.sleep(30)
                continue
            try:
                job.prepare()
                start = job.done_steps()
                target = min(start + SEGMENT, HORIZON) if start % SEGMENT == 0 else (start // SEGMENT + 1) * SEGMENT
                spec = dict(config=job.config, run_dir=str(job.dir), start=start, target=target,
                            eval_every=EVAL_EVERY, keep_every=KEEP_EVERY, reference=str(sweep.REFERENCE))
                spec_path = job.dir / f'spec_{target}.json'
                spec_path.write_text(json.dumps(spec, indent=1))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda',
                           XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                env.pop('PYTHONPATH', None)
                begin = time.time()
                with (job.dir / f'segment_{target}.log').open('w') as stream:
                    code = subprocess.run(['taskset', '-c', cpu_list, args.python, str(HERE / 'long_job.py'),
                                           str(spec_path)], stdout=stream, stderr=subprocess.STDOUT, env=env).returncode
                if code and not (job.dir / 'segments' / f'{target}.json').exists():
                    failures[job.dir] = failures.get(job.dir, 0) + 1
                    if failures[job.dir] >= 2:   # second crash: record as failed so the cell can proceed
                        (job.dir / 'segments').mkdir(exist_ok=True)
                        (job.dir / 'segments' / f'{target}.json').write_text(json.dumps(dict(
                            status='failed', error=f'exit {code}', start=start, target=target, energy=None)))
                message = f'exit {code}' if code else (job.dir / f'segment_{target}.log').read_text().strip().splitlines()[-1]
                with lock, open(log, 'a') as stream:
                    stream.write(f"{time.strftime('%H:%M:%S')} gpu{gpu} {job.kind}/{job.family}/{job.method}/"
                                 f"{job.size}_{sweep.tag(job.values)}/i{job.pair[0]} {start}->{target} "
                                 f"{time.time() - begin:.0f}s {message.split(': ', 1)[-1]}\n")
            except Exception as exc:  # keep the slot alive; record and move on
                with lock, open(log, 'a') as stream:
                    stream.write(f"{time.strftime('%H:%M:%S')} ERROR {job.dir}: {type(exc).__name__}: {exc}\n")
                failures[job.dir] = failures.get(job.dir, 0) + 1
                if failures[job.dir] >= 2:
                    (job.dir / 'segments').mkdir(parents=True, exist_ok=True)
                    (job.dir / 'segments' / f'scheduler_error.json').write_text(json.dumps(dict(
                        status='failed', error=str(exc), target=-1, energy=None)))
            finally:
                with lock:
                    running.pop(job.dir, None)
                    (root / 'status.json').write_text(json.dumps(dict(
                        time=time.strftime('%Y-%m-%d %H:%M:%S'), running=len(running),
                        cells=status_snapshot(cells, running)), indent=1, default=str))

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(slots))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print('long sweep complete', flush=True)


if __name__ == '__main__':
    main()
