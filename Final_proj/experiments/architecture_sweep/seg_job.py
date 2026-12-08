"""Advance one FQHE run to `target` updates (fresh or exact resume), then score new checkpoints.

Usage: python seg_job.py SPEC.json
SPEC: {"config": runner config, "run_dir": dir, "target": int, "eval_every": int,
       "keep_every": int, "reference": dir}
The start point is read from RUN/train/training_summary.json (0 if the run is new), so a
run stopped at any step resumes exactly. Appends exact evaluations to RUN/curve.csv and
writes RUN/segments/<target>.json.
"""
import csv
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / 'shared'
sys.path[:0] = [str(SHARED), str(SHARED / 'vendor/jaqmc_spring/src'), str(HERE)]

FIELDS = ['step', 'energy', 'fidelity', 'variance', 'effective_support', 'L0_probability']


def completed_steps(train_dir):
    summary = train_dir / 'training_summary.json'
    return json.loads(summary.read_text()).get('completed_steps', 0) if summary.exists() else 0


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    run_dir, target, every = Path(spec['run_dir']), spec['target'], spec['eval_every']
    train_dir = run_dir / 'train'
    from fqh_spring.train import load_config, run
    from job import evaluate_checkpoints

    start = completed_steps(train_dir) if (train_dir / 'checkpoint_latest.npz').exists() else 0
    config_path = run_dir / f'config_{target}.json'
    config_path.write_text(json.dumps(dict(spec['config'], steps=target, checkpoint_every=every,
                                           log_every=every, keep_checkpoints=100000), indent=1))
    config = load_config(config_path)
    config['output'] = str(train_dir)
    if start == 0 and train_dir.exists():
        raise RuntimeError(f'{train_dir} exists without a resumable checkpoint')
    status, error, begin = 'completed', None, time.perf_counter()
    try:
        run(config, resume=bool(start))
    except (FloatingPointError, RuntimeError, ArithmeticError) as exc:
        status, error = 'diverged', f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    wall = time.perf_counter() - begin
    reached = completed_steps(train_dir)

    curve = run_dir / 'curve.csv'
    have = set()
    if curve.exists():
        have = {int(r['step']) for r in csv.DictReader(curve.open())}
    steps = [s for s in range(0, reached + 1, every) if s not in have and s > (max(have) if have else -1)]
    rows = evaluate_checkpoints(train_dir, steps, spec['reference']) if steps else []
    with curve.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not have:
            writer.writeheader()
        writer.writerows(rows)
    for path in (train_dir / 'checkpoints').glob('step_*.npz'):
        step = int(path.stem.split('_')[1])
        if step % spec['keep_every'] and step != reached:
            path.unlink()
    last = rows[-1] if rows else {}
    if status == 'completed' and reached < target:
        status = 'stopped'              # SIGTERM / time limit: resumable, not a failure
    summary = json.loads((train_dir / 'training_summary.json').read_text())
    result = dict(status=status, error=error, start=start, target=target, reached=reached,
                  energy=last.get('energy'), fidelity=last.get('fidelity'),
                  L0_probability=last.get('L0_probability'),
                  training_seconds=summary.get('training_seconds'), segment_wall_seconds=wall)
    (run_dir / 'segments').mkdir(exist_ok=True)
    if status != 'stopped':
        (run_dir / 'segments' / f'{target}.json').write_text(json.dumps(result, indent=1))
    print(f"{run_dir}: {start}->{reached}/{target} {status} E={result['energy']} F={result['fidelity']}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
