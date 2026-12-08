"""Why SPRING beats MinSR: memory accumulates direction information across batches (quantum Hall, exact).

At a fixed saved state we draw a sequence of independent batches and apply the SPRING recursion
  d_k = m_k + A_k^T (A_k A_k^T + lam I)^-1 (b_k - A_k m_k),   m_k = mu d_{k-1},
reporting cos(d_k, d*) against the exact damped-SR direction d* (built on all 8,512 configurations).
mu = 0 is MinSR. Parameters are frozen, so this isolates the estimation effect of memory.
Usage: python memory_quality.py RUN_DIR STEP OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import direction_quality as dq
import jax.numpy as jnp
import jax
from jax.flatten_util import ravel_pytree

MUS = (0.0, 0.5, 0.9, 0.99)
BATCHES = (32, 128, 512)
STEPS, REPEATS = 60, 6


def main(run_dir, step, out):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'train/run_config.json').read_text())['configuration']
    lam = float(config['damping'])
    if config.get('amplitude_map') != 'cartesian' or abs(float(config.get('sampling_floor', 0.0)) - dq.FLOOR) > 1e-12:
        raise ValueError('This analysis assumes the Cartesian amplitude with floor sampling a=1/3; '
                         f"run uses amplitude_map={config.get('amplitude_map')}, sampling_floor={config.get('sampling_floor', 0.0)}")
    anchor = {k: jnp.asarray(v) for k, v in dq.read_parameters(run_dir / 'train/initial_parameters.npz').items()}
    params, _ = dq._read_parameter_payload(run_dir / 'train/checkpoints' / f'step_{step:012d}.npz')
    params = {k: jnp.asarray(v) for k, v in params.items()}
    ref = dq.load_reference(dq.REF)
    occ = jnp.asarray(ref['occupations'], dtype=jnp.float64)
    ell0 = np.asarray(dq.model.batch_log_psi(anchor, occ))
    ell = np.asarray(dq.model.batch_log_psi(params, occ))
    u = np.exp(ell0) * (1 + ell - ell0)
    score = jax.jit(lambda p, x: jax.vmap(lambda row: ravel_pytree(row)[0])(dq.model.score_tree(p, x)))
    J = np.exp(ell0)[:, None] * np.concatenate([np.asarray(score(params, occ[i:i + 256])) for i in range(0, len(occ), 256)])
    Hu = ref['H'] @ u
    A_star, b_star, _ = dq.rows(J, u, Hu, np.full(len(u), 1.0 / np.vdot(u, u).real))
    d_star = A_star.T @ np.linalg.solve(A_star @ A_star.T + lam * np.eye(len(b_star)), b_star)
    q = np.abs(u) ** 2 + dq.FLOOR
    q /= q.sum()
    cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)) if np.linalg.norm(x) > 0 else 0.0
    result = dict(run=str(run_dir), step=step, damping=lam, steps=STEPS, repeats=REPEATS, curves={})
    for B in BATCHES:
        for mu in MUS:
            traces = []
            for rep in range(REPEATS):
                rng = np.random.default_rng(1000 * rep + B)          # same batches for every mu
                d = np.zeros_like(d_star)
                trace = []
                for _ in range(STEPS):
                    idx = rng.choice(len(u), size=B, p=q)
                    dens = np.abs(u[idx]) ** 2
                    inv = 1.0 / (dens + dq.FLOOR)
                    A, b, _ = dq.rows(J[idx], u[idx], Hu[idx], inv / np.sum(inv * dens))
                    m = mu * d
                    d = m + A.T @ np.linalg.solve(A @ A.T + lam * np.eye(len(b)), b - A @ m)
                    trace.append(cos(d, d_star))
                traces.append(trace)
            mean = np.mean(traces, axis=0)
            result['curves'][f'B{B}_mu{mu}'] = mean.tolist()
            print(f'B={B} mu={mu}: cos after 1, 10, {STEPS} batches = {mean[0]:.3f}, {mean[9]:.3f}, {mean[-1]:.3f}', flush=True)
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
