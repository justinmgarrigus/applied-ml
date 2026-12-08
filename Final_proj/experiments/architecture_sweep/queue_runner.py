"""Priority + round-robin queue that keeps a set of GPUs busy with FQHE run segments.

Usage: python queue_runner.py --root ROOT --gpus 4,5,6,7 --per-gpu 8
Jobs are read (and re-read every loop) from ROOT/jobs.jsonl, one JSON object per line:
  {"group": str, "priority": int, "run_dir": str, "config": {...}, "horizon": int, "segment": int}
Lower priority numbers run first; within a priority, groups are served round-robin.
A run advances one segment at a time (seg_job.py), so long runs report results early.
New lines may be appended while the queue runs. Restarting is safe: state is on disk and
seg_job.py processes left from an earlier queue are counted as busy.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / 'benchmarks/fqhe/references/ne8'


def busy_dirs():
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    dirs = set()
    for line in out.splitlines():
        parts = line.split()
        if parts and 'seg_job.py' in line and parts[-1].endswith('.json') and not line.startswith('taskset'):
            dirs.add(str(Path(parts[-1]).parent))
    return dirs


def state(job):
    run_dir = Path(job['run_dir'])
    segments = run_dir / 'segments'
    if segments.exists():
        for marker in segments.glob('*.json'):
            if json.loads(marker.read_text()).get('status') in ('diverged', 'failed'):
                return 'dead', None
    summary = run_dir / 'train' / 'training_summary.json'
    done = json.loads(summary.read_text()).get('completed_steps', 0) if summary.exists() else 0
    if done >= job['horizon']:
        return 'done', None
    reference = job.get('reference', str(REFERENCE))
    return 'ready', min(job['horizon'], (done // job['segment'] + 1) * job['segment']), reference


def load_jobs(root):
    jobs, seen = [], set()
    path = root / 'jobs.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                job = json.loads(line)
                if job['run_dir'] not in seen:
                    seen.add(job['run_dir'])
                    jobs.append(job)
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--gpus', default='4,5,6,7')
    cli.add_argument('--per-gpu', type=int, default=8)
    cli.add_argument('--python', default=sys.executable)
    args = cli.parse_args()
    gpus = [int(g) for g in args.gpus.split(',')]
    assert set(gpus) <= {4, 5, 6, 7}, 'only GPUs 4-7 are authorized'
    root = args.root.resolve()
    slots = [(gpu, k) for k in range(args.per_gpu) for gpu in gpus]
    cores = [c for c in sorted(os.sched_getaffinity(0)) if c >= 64]   # leave low cores for CPU experiments
    per_slot = max(1, len(cores) // len(slots))
    lock, running, failures, pointer = threading.Lock(), {}, {}, {}

    def pick():
        busy = set(running) | busy_dirs()
        if len(busy) >= len(slots):
            return None
        ready = []
        for job in load_jobs(root):
            if job['run_dir'] in busy or failures.get(job['run_dir'], 0) >= 2:
                continue
            st = state(job)
            if st[0] == 'ready':
                ready.append((job, st[1]))
        if not ready:
            return None
        top = min(j['priority'] for j, _ in ready)
        ready = [r for r in ready if r[0]['priority'] == top]
        groups = sorted({j['group'] for j, _ in ready})
        last = pointer.get(top)
        group = next((g for g in groups if last is None or g > last), groups[0])
        pointer[top] = group
        return next(r for r in ready if r[0]['group'] == group)

    def worker(index):
        gpu, _ = slots[index]
        cpu_list = ','.join(map(str, cores[index * per_slot:(index + 1) * per_slot]))
        while True:
            with lock:
                choice = pick()
                if choice:
                    running[choice[0]['run_dir']] = index
            if not choice:
                time.sleep(30)
                continue
            job, target = choice
            run_dir = Path(job['run_dir'])
            try:
                run_dir.mkdir(parents=True, exist_ok=True)
                spec = dict(config=job['config'], run_dir=str(run_dir), target=target, eval_every=job.get('eval_every', 1000),
                            keep_every=job.get('keep_every', 5000), reference=job.get('reference', str(REFERENCE)))
                spec_path = run_dir / f'spec_{target}.json'
                spec_path.write_text(json.dumps(spec, indent=1))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda',
                           XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                env.pop('PYTHONPATH', None)
                begin = time.time()
                with (run_dir / f'segment_{target}.log').open('w') as stream:
                    code = subprocess.run(['taskset', '-c', cpu_list, args.python, str(HERE / 'seg_job.py'), str(spec_path)],
                                          stdout=stream, stderr=subprocess.STDOUT, env=env).returncode
                tail = (run_dir / f'segment_{target}.log').read_text().strip().splitlines()[-1:] or ['']
                if code:
                    with lock:
                        failures[job['run_dir']] = failures.get(job['run_dir'], 0) + 1
                        if failures[job['run_dir']] >= 2:
                            (run_dir / 'segments').mkdir(exist_ok=True)
                            (run_dir / 'segments' / f'failed_{target}.json').write_text(json.dumps(
                                dict(status='failed', error=f'exit {code}: {tail[0][-300:]}', target=target)))
                with lock, open(root / 'progress.log', 'a') as stream:
                    stream.write(f"{time.strftime('%m-%d %H:%M:%S')} gpu{gpu} {job['group']} {run_dir.name} ->{target} "
                                 f"{time.time() - begin:.0f}s {'exit %d' % code if code else tail[0].split(': ', 1)[-1]}\n")
            except Exception as exc:
                with lock, open(root / 'progress.log', 'a') as stream:
                    stream.write(f"{time.strftime('%m-%d %H:%M:%S')} ERROR {run_dir}: {type(exc).__name__}: {exc}\n")
                    failures[job['run_dir']] = failures.get(job['run_dir'], 0) + 1
            finally:
                with lock:
                    running.pop(job['run_dir'], None)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(slots))]
    for thread in threads:
        thread.start()
    while True:                       # runs until killed; new jobs can be appended at any time
        time.sleep(60)
        with lock:
            (root / 'status.json').write_text(json.dumps(dict(time=time.strftime('%F %T'), running=len(running)), indent=1))


if __name__ == '__main__':
    main()
