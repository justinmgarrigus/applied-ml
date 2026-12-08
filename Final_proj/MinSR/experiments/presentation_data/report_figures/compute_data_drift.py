"""Usage: python compute_data_drift.py ne8_spring/SPRING-i7-s71,ne8_spring/SPRING-i7-s137 500 <floor_dir>

Training-data drift: q_t(x) ∝ |psi_t(x)|^2 + a over the full Ne=8 sector, from saved checkpoints (no training)."""
import json, sys
from pathlib import Path
import numpy as np
# Folder with harness.py and runs/ including train/checkpoints (checkpoints are not in the repository).
FLOOR = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parents[1] / "ne8_floor"
sys.path.insert(0, str(FLOOR))
from harness import Evaluator, read_json
ev = Evaluator(8)
jax, jnp = ev.jax, ev.jnp
gs = ev.data["eigenvectors"][:, np.argsort(ev.data["eigenvalues"])[0]]
p_gs = np.abs(gs) ** 2
EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

def run(job):
    job = FLOOR / "runs" / job
    a = read_json(job / "input.json")["sampling_floor"]
    anchor = {k: jnp.asarray(v) for k, v in ev.read_parameters(job / "train/initial_parameters.npz").items()}
    amp = jax.jit(jax.vmap(ev.make_amplitude(anchor), in_axes=(None, 0)))
    rows, q0 = [], None
    for ck in sorted((job / "train/checkpoints").glob("step_*.npz")):
        step = int(ck.stem.split("_")[1])
        if step % EVERY:
            continue
        params = {k: jnp.asarray(v) for k, v in ev.read_parameters(ck).items()}
        psi = np.asarray(amp(params, ev.occupations))
        q = np.abs(psi) ** 2 + a; q /= q.sum()
        p = np.abs(psi) ** 2; p /= p.sum()
        if q0 is None: q0 = q
        fid = abs(np.vdot(gs, psi / np.linalg.norm(psi))) ** 2
        rows.append(dict(step=step, tv_q_q0=0.5 * np.abs(q - q0).sum(), tv_p_gs=0.5 * np.abs(p - p_gs).sum(),
                         infidelity=1 - fid, q=q))
    for i, r in enumerate(rows):
        r["tv_q_prev"] = 0.5 * np.abs(r["q"] - rows[i - 1]["q"]).sum() if i else 0.0
    return [{k: float(v) for k, v in r.items() if k != "q"} for r in rows]

if __name__ == "__main__":
    out = {job: run(job) for job in sys.argv[1].split(",")}
    (Path(__file__).resolve().parent / "data_drift.json").write_text(json.dumps(out))
    for job, rows in out.items():
        for r in rows[::max(1, len(rows)//8)] + [rows[-1]]:
            print(job, r)
