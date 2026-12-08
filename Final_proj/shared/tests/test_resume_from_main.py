"""Runs started by the previously published trainer must resume with this one, bit for bit.

tests/fixtures/main_runs/<map>/ holds a 2-update run made with main's library before the
transformer/GNN, Adam, momentum, RMSProp and sampling-floor additions, plus the parameters main
itself reaches after 4 updates. Resuming the 2-update run here to 4 updates must be accepted and
must reproduce those parameters exactly.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from fqh_spring.train import load_config, run

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'main_runs'


@pytest.mark.parametrize('amplitude_map', ['exponential', 'cartesian'])
def test_main_run_resumes_bit_for_bit(tmp_path, amplitude_map):
    run_dir = tmp_path / amplitude_map
    shutil.copytree(FIXTURES / amplitude_map, run_dir)
    expected = np.load(run_dir / 'expected_parameters_after_4_steps.npz')
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(dict(
        method='spring', ne=4, flux=9, amplitude_map=amplitude_map, variant='mlp', readout='legacy_additive',
        width=8, layers=2, batch=4, sweeps=1, burn_sweeps=2, refresh_every=2, checkpoint_every=1, log_every=1,
        keep_checkpoints=10, backend='cpu', cpus=1, init_seed=7, seed=71, steps=4)))
    config = load_config(config_path)
    config['output'] = str(run_dir)
    run(config, resume=True)
    summary = json.loads((run_dir / 'training_summary.json').read_text())
    assert summary['completed_steps'] == 4
    trained = np.load(run_dir / 'trained_parameters.npz')
    assert set(trained.files) == set(expected.files)
    for name in expected.files:
        assert np.array_equal(trained[name], expected[name]), name
