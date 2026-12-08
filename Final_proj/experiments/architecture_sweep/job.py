"""Run one sweep job: train with the shared runner, then score checkpoints exactly.

Usage: python job.py SPEC.json
SPEC holds {"config": {...runner config...}, "output": dir, "eval_steps": [...],
"reference": ne8 reference dir}. Writes OUTPUT/result.json and OUTPUT/curve.csv.
Training never reads the reference; it is loaded only after training finishes.
"""
import csv
import json
import sys
import time
import traceback
from pathlib import Path

SHARED = Path(__file__).resolve().parents[2] / 'shared'
sys.path[:0] = [str(SHARED), str(SHARED / 'vendor/jaqmc_spring/src')]


def checkpoint_step(train_dir):
    """Update count of the run's resumable checkpoint (0 if there is none).

    Read from the checkpoint itself, not training_summary.json: the summary is only written when
    run() returns, so after a hard crash (SIGKILL, out of memory) it is missing or stale.
    """
    import numpy as np
    path = Path(train_dir) / 'checkpoint_latest.npz'
    if not path.exists():
        return 0
    with np.load(path, allow_pickle=False) as archive:
        return int(json.loads(str(archive['metadata']))['step'])


def evaluate_checkpoints(run_dir, steps, reference_dir):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    import numpy as np
    from fqh_spring.cartesian import make_amplitude
    from fqh_spring.evaluate import _read_parameter_payload, read_parameters, state_diagnostics
    from fqh_spring.references import load_reference

    reference = load_reference(Path(reference_dir))
    anchor = {k: jnp.asarray(v) for k, v in read_parameters(run_dir / 'initial_parameters.npz').items()}
    amplitude_map = json.loads((run_dir / 'run_config.json').read_text())['configuration'].get('amplitude_map', 'exponential')
    if amplitude_map == 'cartesian':
        forward = jax.jit(jax.vmap(make_amplitude(anchor), in_axes=(None, 0)))
    else:   # exponential map: psi = exp(log_psi); shift by the max before exponentiating
        from fqh_spring import model as _model
        _log = jax.jit(jax.vmap(_model.log_psi, in_axes=(None, 0)))
        forward = lambda p, x: _log(p, x)
    occupations = reference['occupations']
    rows = []
    for index, step in enumerate(steps):
        path = run_dir / 'checkpoints' / f'step_{step:012d}.npz'
        if not path.exists():
            break
        params, _ = _read_parameter_payload(path)
        params = {k: jnp.asarray(v) for k, v in params.items()}
        psi = np.concatenate([np.asarray(forward(params, jnp.asarray(occupations[s:s + 1024])))
                              for s in range(0, len(occupations), 1024)])
        if amplitude_map != 'cartesian':
            psi = np.exp(psi - psi.real.max())
        if not np.isfinite(psi).all() or np.linalg.norm(psi) == 0:
            rows.append(dict(step=step, energy=float('nan'), fidelity=float('nan')))
            continue
        final = index == len(steps) - 1
        d = state_diagnostics(psi, reference, angular=final)
        rows.append(dict(step=step, energy=d['exact_variational_energy_V1'], fidelity=d['ground_state_fidelity'],
                         variance=d['exact_residual_variance_V1_squared'],
                         effective_support=d['effective_occupation_support'],
                         L0_probability=d.get('exact_L0_probability')))
    return rows


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    output = Path(spec['output'])
    run_dir = output / 'train'
    output.mkdir(parents=True, exist_ok=True)
    from fqh_spring.train import load_config, run

    config_path = output / 'config.json'
    config_path.write_text(json.dumps(spec['config'], indent=1))
    config = load_config(config_path)
    config['output'] = str(run_dir)
    status, error, begin = 'completed', None, time.perf_counter()
    try:
        run(config)
    except (FloatingPointError, RuntimeError, ArithmeticError) as exc:
        status, error = 'diverged', f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    wall = time.perf_counter() - begin
    rows = evaluate_checkpoints(run_dir, spec['eval_steps'], spec['reference'])
    with (output / 'curve.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['step', 'energy', 'fidelity', 'variance',
                                                    'effective_support', 'L0_probability'])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    if (run_dir / 'training_summary.json').exists():
        summary = json.loads((run_dir / 'training_summary.json').read_text())
    run_config = json.loads((run_dir / 'run_config.json').read_text())
    last = rows[-1] if rows else {}
    complete = status == 'completed' and last.get('step') == spec['eval_steps'][-1]
    result = dict(spec=spec, status=status if complete or status != 'completed' else 'incomplete', error=error,
                  final_step=last.get('step'), final_energy=last.get('energy'), final_fidelity=last.get('fidelity'),
                  final_variance=last.get('variance'), final_effective_support=last.get('effective_support'),
                  final_L0_probability=last.get('L0_probability'),
                  parameter_count=run_config['parameter_count'], device=run_config['device'],
                  training_seconds=summary.get('training_seconds'), job_wall_seconds=wall)
    (output / 'result.json').write_text(json.dumps(result, indent=1, default=str))
    print(f"{output.name}: {result['status']} E={result['final_energy']} F={result['final_fidelity']}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
