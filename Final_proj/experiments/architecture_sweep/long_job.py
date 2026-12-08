"""Advance one run by one segment, then score its new checkpoints exactly.

Usage: python long_job.py SPEC.json
SPEC: {"config": runner config, "run_dir": dir, "start": int, "target": int,
       "eval_every": int, "keep_every": int, "reference": dir}
start == 0 starts a fresh run; otherwise the run resumes from its checkpoint at
`start` (the runner restores parameters, optimizer state, walkers and RNGs exactly).
Appends rows to RUN/curve.csv and writes RUN/segments/<target>.json.
"""
import csv
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / 'shared'
sys.path[:0] = [str(SHARED), str(SHARED / 'vendor/jaqmc_spring/src'), str(HERE)]

FIELDS = ['step', 'energy', 'fidelity', 'variance', 'effective_support', 'L0_probability']


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    run_dir, start, target = Path(spec['run_dir']), spec['start'], spec['target']
    train_dir = run_dir / 'train'
    from fqh_spring.train import load_config, run
    from job import checkpoint_step, evaluate_checkpoints

    config_path = run_dir / f'config_{target}.json'
    config_path.write_text(json.dumps(dict(spec['config'], steps=target, checkpoint_every=spec['eval_every'],
                                           log_every=spec['eval_every'], keep_checkpoints=100000), indent=1))
    config = load_config(config_path)
    config['output'] = str(train_dir)
    # Resume from the checkpoint actually on disk. After a hard crash mid-segment it lies between
    # `start` (the last completed segment) and `target`; the crashed segment's checkpoints were not
    # pruned yet, so they are scored below together with the new ones.
    resume_from = checkpoint_step(train_dir)
    if resume_from < start:
        raise RuntimeError(f'expected a checkpoint at or after {start}, found {resume_from}')
    if resume_from == 0 and train_dir.exists():
        shutil.rmtree(train_dir)        # crashed before any update: initialization is deterministic, start over
    status, error, begin = 'completed', None, time.perf_counter()
    try:
        run(config, resume=bool(resume_from))
    except (FloatingPointError, RuntimeError, ArithmeticError) as exc:
        status, error = 'diverged', f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    wall = time.perf_counter() - begin

    first = start + spec['eval_every'] if start else 0
    steps = list(range(first, target + 1, spec['eval_every']))
    rows = evaluate_checkpoints(train_dir, steps, spec['reference'])
    curve = run_dir / 'curve.csv'
    new_file = not curve.exists()
    with curve.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    # Keep every keep_every-th checkpoint (and the resumable latest); scored ones are no longer needed.
    for path in (train_dir / 'checkpoints').glob('step_*.npz'):
        step = int(path.stem.split('_')[1])
        if step % spec['keep_every'] and step != target:
            path.unlink()
    last = rows[-1] if rows else {}
    if status == 'completed' and last.get('step') != target:
        status = 'incomplete'
    summary = json.loads((train_dir / 'training_summary.json').read_text()) if (train_dir / 'training_summary.json').exists() else {}
    result = dict(status=status, error=error, start=start, target=target, energy=last.get('energy'),
                  fidelity=last.get('fidelity'), L0_probability=last.get('L0_probability'),
                  training_seconds=summary.get('training_seconds'), segment_wall_seconds=wall)
    (run_dir / 'segments').mkdir(exist_ok=True)
    (run_dir / 'segments' / f'{target}.json').write_text(json.dumps(result, indent=1))
    print(f"{run_dir}: {start}->{target} {status} E={result['energy']} F={result['fidelity']}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
