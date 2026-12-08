"""A hard crash (no training summary written) must not strand a run: the job scripts resume from the
checkpoint on disk, or start over when no update was saved. Simulated on a tiny Ne=4 problem.
Run: JAX_PLATFORMS=cpu python -m pytest Final_proj/experiments/architecture_sweep/tests
"""
import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / 'shared'), str(HERE.parents[1] / 'shared/vendor/jaqmc_spring/src')]

import jax  # noqa: E402
jax.config.update('jax_enable_x64', True)
from fqh_spring.train import load_config, run  # noqa: E402
from job import checkpoint_step  # noqa: E402
import long_job  # noqa: E402
import seg_job  # noqa: E402

CONFIG = dict(method='adam', ne=4, flux=9, amplitude_map='cartesian', sampling_floor=1 / 3, variant='mlp',
              readout='legacy_additive', width=8, layers=2, batch=4, sweeps=1, burn_sweeps=2, refresh_every=2,
              learning_rate=0.01, max_norm=0.03, backend='cpu', cpus=1, init_seed=7, seed=71)


@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    from fqh_spring.references import build_reference
    path = tmp_path_factory.mktemp('ref') / 'ne4'
    build_reference(4, path, eigenpairs=4)
    return str(path)


def train_directly(train_dir, steps):
    """Advance a run with the trainer alone, then delete the summary, as a SIGKILL would leave it."""
    path = train_dir.parent / f'direct_{steps}.json'
    path.write_text(json.dumps(dict(CONFIG, steps=steps, checkpoint_every=1, log_every=1, keep_checkpoints=100)))
    config = load_config(path)
    config['output'] = str(train_dir)
    run(config, resume=(train_dir / 'checkpoint_latest.npz').exists())
    (train_dir / 'training_summary.json').unlink()


def curve_steps(run_dir):
    return [int(r['step']) for r in csv.DictReader((run_dir / 'curve.csv').open())]


def test_seg_job_resumes_mid_segment_crash(tmp_path, reference):
    run_dir = tmp_path / 'run'
    spec = lambda target: dict(config=CONFIG, run_dir=str(run_dir), target=target, eval_every=1, keep_every=100,
                               reference=reference)
    (run_dir).mkdir()
    (tmp_path / 's3.json').write_text(json.dumps(spec(3)))
    seg_job.main(tmp_path / 's3.json')
    assert checkpoint_step(run_dir / 'train') == 3
    train_directly(run_dir / 'train', 5)               # crash at step 5 of the 3 -> 6 segment
    (tmp_path / 's6.json').write_text(json.dumps(spec(6)))
    seg_job.main(tmp_path / 's6.json')
    assert checkpoint_step(run_dir / 'train') == 6
    assert curve_steps(run_dir) == list(range(0, 7))   # every step scored exactly once
    assert json.loads((run_dir / 'segments/6.json').read_text())['status'] == 'completed'


def test_seg_job_restarts_when_nothing_was_saved(tmp_path, reference):
    run_dir = tmp_path / 'run'
    (run_dir / 'train').mkdir(parents=True)            # crashed before the first checkpoint
    (run_dir / 'train/partial.log').write_text('crashed')
    (tmp_path / 's2.json').write_text(json.dumps(dict(config=CONFIG, run_dir=str(run_dir), target=2, eval_every=1,
                                                      keep_every=100, reference=reference)))
    seg_job.main(tmp_path / 's2.json')
    assert checkpoint_step(run_dir / 'train') == 2 and curve_steps(run_dir) == [0, 1, 2]


def test_long_job_resumes_crash_in_first_segment(tmp_path, reference):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    train_directly(run_dir / 'train', 2)               # production run 0 -> 4 crashed at step 2
    (tmp_path / 'p4.json').write_text(json.dumps(dict(config=CONFIG, run_dir=str(run_dir), start=0, target=4,
                                                      eval_every=1, keep_every=100, reference=reference)))
    long_job.main(tmp_path / 'p4.json')
    assert checkpoint_step(run_dir / 'train') == 4
    assert curve_steps(run_dir) == [0, 1, 2, 3, 4]
    assert json.loads((run_dir / 'segments/4.json').read_text())['status'] == 'completed'
