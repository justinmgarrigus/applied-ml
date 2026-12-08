"""Standalone transformer/GNN wavefunctions, Adam/momentum/RMSProp, and opt-in floor sampling."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

jax.config.update('jax_enable_x64', True)

from fqh_spring import arch_models, model
from fqh_spring.optimizer import make_optimizer
from fqh_spring.train import load_config, run


@pytest.mark.parametrize('kind', ['transformer', 'gnn'])
def test_standalone_model_schema_and_dispatch(kind):
    params = model.initialize(10, width=8, layers=2, kind=kind, seed=3)
    info = model.architecture(params)
    assert info['variant'] == kind and info['orbitals'] == 10 and info['base_layers'] == 2
    assert info['parameter_count'] == ravel_pytree(params)[0].size
    assert model.variant(params) == kind and model.readout_kind(params) == 'final'
    occupation = jnp.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 0], dtype=jnp.float64)
    value = model.log_psi(params, occupation)
    assert jnp.iscomplexobj(value) and jnp.isfinite(value)
    # Small initial readout: the starting state is close to uniform.
    assert abs(value) < 0.5
    # A different occupation gives a different coefficient.
    assert model.log_psi(params, occupation[::-1]) != value
    with pytest.raises(ValueError):
        model.initialize(10, width=8, layers=2, kind=kind, readout='legacy_additive')


@pytest.mark.parametrize('kind', ['transformer', 'gnn'])
def test_standalone_model_gradients_match_finite_differences(kind):
    params = model.initialize(10, width=8, layers=2, kind=kind, seed=5)
    occupation = jnp.array([0, 1, 1, 0, 0, 1, 0, 1, 0, 0], dtype=jnp.float64)
    flat, unravel = ravel_pytree(params)
    for part in (jnp.real, jnp.imag):
        function = lambda vector: part(model.log_psi(unravel(vector), occupation))
        gradient = jax.grad(function)(flat)
        direction = jax.random.normal(jax.random.PRNGKey(1), flat.shape, dtype=jnp.float64)
        step = 1e-6
        numeric = (function(flat + step * direction) - function(flat - step * direction)) / (2 * step)
        assert jnp.allclose(gradient @ direction, numeric, rtol=1e-6, atol=1e-9)


def test_transformer_width_must_split_into_heads():
    with pytest.raises(ValueError, match='divisible'):
        arch_models.initialize(10, width=6, layers=1, kind='transformer')


def test_adam_direction_matches_optax_adam():
    import optax
    params = dict(w=jnp.ones(4, dtype=jnp.float64))
    gradient = dict(w=jnp.arange(1.0, 5.0))
    raw, _ = make_optimizer('adam').update(gradient, make_optimizer('adam').init(params), params)
    reference = optax.adam(0.01)
    expected, _ = reference.update(gradient, reference.init(params), params)
    assert jnp.allclose(-0.01 * raw['w'], expected['w'])


@pytest.mark.parametrize('method,reference', [('momentum', 'sgd_momentum'), ('rmsprop', 'rmsprop')])
def test_momentum_and_rmsprop_directions_match_optax(method, reference):
    import optax
    params = dict(w=jnp.ones(4, dtype=jnp.float64))
    gradients = [dict(w=jnp.arange(1.0, 5.0)), dict(w=jnp.array([2.0, -1.0, 0.5, 3.0]))]
    ours = make_optimizer(method)
    ref = optax.sgd(1.0, momentum=0.9) if reference == 'sgd_momentum' else optax.rmsprop(1.0, decay=0.9)
    ours_state, ref_state = ours.init(params), ref.init(params)
    for g in gradients:
        raw, ours_state = ours.update(g, ours_state, params)
        expected, ref_state = ref.update(g, ref_state, params)
        assert jnp.allclose(-raw['w'], expected['w'])


def _config(tmp_path, name, **overrides):
    config = dict(method='spring', ne=4, flux=9, amplitude_map='cartesian', sampling_floor=1 / 3,
                  variant='mlp', readout='legacy_additive', width=8, layers=2, steps=3, batch=4,
                  sweeps=1, burn_sweeps=2, refresh_every=2, checkpoint_every=1, log_every=1,
                  keep_checkpoints=10, backend='cpu', cpus=1, init_seed=7, seed=71)
    config.update(overrides)
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(config))
    config = load_config(path)
    config['output'] = str(tmp_path / name)
    return config


def test_floor_validation(tmp_path):
    with pytest.raises(ValueError, match='requires amplitude_map'):
        _config(tmp_path, 'bad', amplitude_map='exponential', variant='mlp')
    with pytest.raises(ValueError, match='nonnegative'):
        _config(tmp_path, 'negative', sampling_floor=-1.0)
    born = _config(tmp_path, 'born', sampling_floor=0.0)
    assert 'sampling_floor' not in born


@pytest.mark.parametrize('variant,readout', [('mlp', 'legacy_additive'), ('transformer', 'final'), ('gnn', 'final')])
@pytest.mark.parametrize('method', ['spring', 'minsr', 'vmc_sgd', 'adam', 'momentum', 'rmsprop'])
def test_every_architecture_trains_with_every_optimizer(tmp_path, variant, readout, method):
    from fqh_spring.evaluate import evaluate
    from fqh_spring.references import build_reference

    config = _config(tmp_path, f'{variant}_{method}', variant=variant, readout=readout, method=method)
    run(config)
    output = tmp_path / f'{variant}_{method}'
    metadata = json.loads((output / 'run_config.json').read_text())
    assert metadata['sampling_floor'] == pytest.approx(1 / 3)
    assert metadata['architecture']['variant'] == variant
    summary = json.loads((output / 'training_summary.json').read_text())
    assert summary['status'] == 'completed' and summary['completed_steps'] == 3
    rows = (output / 'metrics.csv').read_text().splitlines()
    assert len(rows) == 4 and 'importance_ess' in rows[0]
    first = np.load(output / 'checkpoints/step_000000000000.npz')
    last = np.load(output / 'checkpoint_latest.npz')
    assert any(not np.array_equal(first[name], last[name]) for name in first.files if name.startswith('param_'))
    reference = tmp_path / 'ne4_reference'
    if not reference.exists():
        build_reference(4, reference, eigenpairs=4)
    result = evaluate(output / 'checkpoint_latest.npz', reference, tmp_path / f'{variant}_{method}_eval.json')
    assert np.isfinite(result['exact_variational_energy_V1']) and 0 <= result['ground_state_fidelity'] <= 1
