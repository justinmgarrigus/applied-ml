"""How well does a batch of B samples estimate each optimizer's ideal update? (quantum Hall, exact)

For a saved MLP checkpoint we build, on the complete 8,512-configuration sector, the exact tangent
matrix T (how the normalized state moves per parameter) and the exact imaginary-time residual r.
Exact targets:
  gradient direction  f* = Re(T^H r)                 (what SGD / Adam estimate; half the energy gradient)
  MinSR/SR direction  d* = argmin ||T d - r||^2 + lam ||d||^2   (what MinSR / SPRING estimate)
Batch estimates use B configurations drawn exactly from the floor proposal q ~ |u|^2 + a and the
same self-normalized importance weights as training (fqh_spring.cartesian.make_fit), giving f_B and
d_B = A^T (A A^T + lam I)^-1 b on the 2B realified rows. Reported, averaged over K batches:
  cos(f_B, f*), cos(d_B, d*), and the fraction of the ideal imaginary-time step that each direction
  captures, max_c 1 - ||T(c d) - r||^2 / ||r||^2.
Usage: python direction_quality.py RUN_DIR STEP OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import paths  # noqa: E402
sys.path[:0] = [str(paths.SHARED)]
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from fqh_spring import model
from fqh_spring.evaluate import _read_parameter_payload, read_parameters
from fqh_spring.references import load_reference

REF = paths.FQHE_REFERENCE
BATCHES = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
K = 24
FLOOR = 1 / 3


def main(run_dir, step, out):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'train/run_config.json').read_text())['configuration']
    lam = float(config['damping'])
    if config.get('amplitude_map') != 'cartesian' or abs(float(config.get('sampling_floor', 0.0)) - FLOOR) > 1e-12:
        raise ValueError('This analysis assumes the Cartesian amplitude with floor sampling a=1/3; '
                         f"run uses amplitude_map={config.get('amplitude_map')}, sampling_floor={config.get('sampling_floor', 0.0)}")
    anchor = {k: jnp.asarray(v) for k, v in read_parameters(run_dir / 'train/initial_parameters.npz').items()}
    params, _ = _read_parameter_payload(run_dir / 'train/checkpoints' / f'step_{step:012d}.npz')
    params = {k: jnp.asarray(v) for k, v in params.items()}
    ref = load_reference(REF)
    occ = jnp.asarray(ref['occupations'], dtype=jnp.float64)
    H = ref['H']

    ell0 = np.asarray(model.batch_log_psi(anchor, occ))
    ell = np.asarray(model.batch_log_psi(params, occ))
    u = np.exp(ell0) * (1 + ell - ell0)                       # raw Cartesian amplitudes, all configurations
    score = jax.jit(lambda p, x: jax.vmap(lambda row: ravel_pytree(row)[0])(model.score_tree(p, x)))
    J = np.concatenate([np.asarray(score(params, occ[i:i + 256])) for i in range(0, len(occ), 256)])
    J = np.exp(ell0)[:, None] * J                              # d u / d theta (complex)
    P = J.shape[1]
    Hu = H @ u

    # Exact quantities (weights |u|^2 / Z, i.e. the full sector).
    Z = np.vdot(u, u).real
    w_exact = np.full(len(u), 1.0 / Z)
    A_star, b_star, energy = rows(J, u, Hu, w_exact)
    f_star = A_star.T @ b_star
    d_star = A_star.T @ np.linalg.solve(A_star @ A_star.T + lam * np.eye(len(b_star)), b_star)

    q = np.abs(u) ** 2 + FLOOR
    q = q / q.sum()
    rng = np.random.default_rng(0)
    result = dict(run=str(run_dir), step=step, parameters=P, damping=lam, exact_energy=float(energy),
                  floor=FLOOR, K=K, batches={})
    capture = lambda d: float((b_star @ (A_star @ d)) ** 2 / ((A_star @ d) @ (A_star @ d)) / (b_star @ b_star))
    cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    result['exact_capture'] = dict(sr=capture(d_star), gradient=capture(f_star))
    for B in BATCHES:
        stats = dict(cos_gradient=[], cos_sr=[], capture_gradient=[], capture_sr=[])
        for _ in range(K):
            idx = rng.choice(len(u), size=B, p=q)
            ua, Ja, Hua = u[idx], J[idx], Hu[idx]
            dens = np.abs(ua) ** 2
            inv = 1.0 / (dens + FLOOR)
            w = inv / np.sum(inv * dens)                     # self-normalized weights, as in training
            A, b, _ = rows(Ja, ua, Hua, w)
            f_B = A.T @ b
            d_B = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(len(b)), b)
            stats['cos_gradient'].append(cos(f_B, f_star))
            stats['cos_sr'].append(cos(d_B, d_star))
            stats['capture_gradient'].append(capture(f_B))
            stats['capture_sr'].append(capture(d_B))
        result['batches'][B] = {k: dict(mean=float(np.mean(v)), std=float(np.std(v))) for k, v in stats.items()}
        print(B, {k: round(np.mean(v), 4) for k, v in stats.items()}, flush=True)
    Path(out).write_text(json.dumps(result, indent=1))


def rows(J, u, Hu, w):
    """Realified weighted tangent rows A and residual b: ||T d - r||^2 = ||A d - b||^2."""
    bra = w * u.conj()
    energy = bra @ Hu
    root = np.sqrt(w)
    T = root[:, None] * (J - u[:, None] * (bra @ J))
    r = root * (Hu - energy * u)
    return np.concatenate([T.real, T.imag]), np.concatenate([r.real, r.imag]), energy.real


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
