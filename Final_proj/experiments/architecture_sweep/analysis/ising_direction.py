"""Ising counterpart of direction_quality.py: exact vs batch-estimated gradient and SR directions.

Trains the stage-3 RBM briefly with the team's backend (to get a realistic mid-training state),
then builds the full 2^N basis, the exact tangent T and residual r, and compares batch estimates
(Born sampling, as in Ising training) against the exact directions.
Usage: python ising_direction.py N HIDDEN TRAIN_STEPS OPTIMIZER OUT.json
"""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
sys.path.insert(0, str(paths.SHARED))
sys.path.insert(0, str(Path(__file__).parent))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import ising_backend as b
from direction_quality import rows

BATCHES = (4, 8, 16, 32, 64, 128, 256, 512)
K, LAM = 24, 0.001


def main(n, hidden, steps, optimizer, out):
    work = Path(out).with_suffix('.work')
    with contextlib.redirect_stdout(io.StringIO()):
        b.run(b.parser().parse_args(['--n', str(n), '--hidden', str(hidden), '--steps', str(steps),
                                     '--optimizer', optimizer, '--log-every', str(steps), '--output', str(work)]))
    with np.load(work / 'trained_parameters.npz') as z:
        params = {k: jnp.asarray(z[k]) for k in z.files}
    flat, unravel = ravel_pytree(params)
    index = np.arange(2 ** n)
    spins = jnp.asarray(2 * ((index[:, None] >> np.arange(n)) & 1) - 1, dtype=jnp.float64)
    logpsi = jax.vmap(lambda p, s: b.log_psi(p, s), in_axes=(None, 0))
    ell = np.asarray(logpsi(params, spins))
    u = np.exp(ell - ell.max())
    grads = np.asarray(jax.vmap(lambda s: ravel_pytree(jax.grad(lambda p: b.log_psi(p, s))(params))[0])(spins))
    J = u[:, None] * grads
    # H = -J sum Z_i Z_{i+1} - h sum X_i on the ring (J = h = 1).
    s = np.asarray(spins)
    diag = -np.sum(s * np.roll(s, -1, axis=1), axis=1)
    Hu = diag * u
    for i in range(n):
        Hu = Hu - u[index ^ (1 << i)]
    Z = u @ u
    A_star, b_star, energy = rows(J.astype(complex), u.astype(complex), Hu.astype(complex), np.full(len(u), 1 / Z))
    f_star = A_star.T @ b_star
    d_star = A_star.T @ np.linalg.solve(A_star @ A_star.T + LAM * np.eye(len(b_star)), b_star)
    # A batch that sees one configuration only yields a zero vector: no direction information (cos 0).
    cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)) if np.linalg.norm(x) > 0 else 0.0
    q = u ** 2 / Z
    rng = np.random.default_rng(0)
    result = dict(n=n, hidden=hidden, parameters=int(flat.size), train_steps=steps, optimizer=optimizer,
                  exact_energy=float(energy), batches={})
    for B in BATCHES:
        cg, cs = [], []
        for _ in range(K):
            idx = rng.choice(len(u), size=B, p=q)
            w = 1.0 / (B * u[idx] ** 2)                      # Born sampling: self-normalized weights 1/(B |u|^2)
            A, bb, _ = rows(J[idx].astype(complex), u[idx].astype(complex), Hu[idx].astype(complex), w)
            f_B = A.T @ bb
            d_B = A.T @ np.linalg.solve(A @ A.T + LAM * np.eye(len(bb)), bb)
            cg.append(cos(f_B, f_star))
            cs.append(cos(d_B, d_star))
        result['batches'][B] = dict(cos_gradient=dict(mean=float(np.mean(cg)), std=float(np.std(cg))),
                                    cos_sr=dict(mean=float(np.mean(cs)), std=float(np.std(cs))))
        print(B, round(np.mean(cg), 4), round(np.mean(cs), 4), flush=True)
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
