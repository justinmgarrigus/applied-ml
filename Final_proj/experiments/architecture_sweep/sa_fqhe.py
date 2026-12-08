"""Gradient-free simulated annealing on the quantum Hall MLP weights (port of Yiming's Ising SA).

Model: MLP size M (14,466 parameters), Cartesian amplitude anchored at the initial weights, identical
initialization seeds to the other optimizers. Objective: the exact Rayleigh energy over all 8,512
configurations (no sampling noise: SA sees more information per step than the sampled optimizers).
Proposal: symmetric Gaussian on all weights with RMS norm = proposal scale; geometric temperature and
scale schedules; Metropolis acceptance; the best visited state is reported (as in the Ising study).
Tuning: 8 random schedules on init seeds 7 and 11 (30k proposals), selected by median best energy;
test: init seeds 17, 29, 43, 59, 83 with 100k proposals.
Usage: python sa_fqhe.py GPU_INDEX WORKER_COUNT   (workers split the job list)
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / 'shared'), str(HERE)]
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from fqh_spring import model
from fqh_spring.cartesian import make_amplitude
from fqh_spring.references import load_reference

ROOT = Path('/raid/jmg22237/applied-ml-runs/report-data/extra-optimizers/sa')
REF = Path('/raid/jmg22237/applied-ml-arch/Final_proj/benchmarks/fqhe/references/ne8')
TUNE_SEEDS, TEST_SEEDS = (7, 11), (17, 29, 43, 59, 83)


def schedules():
    rng = np.random.default_rng(2026)
    out = []
    for _ in range(8):
        t0 = 10 ** rng.uniform(-3, 0)
        s0 = 10 ** rng.uniform(-2, -0.3)
        out.append(dict(temperature=round(t0, 6), final_temperature=round(min(10 ** rng.uniform(-6, -3), t0), 8),
                        proposal_scale=round(s0, 5), final_proposal_scale=round(s0 * 10 ** rng.uniform(-2, 0), 6)))
    return out


def anneal(init_seed, sched, steps, ref, occ):
    params = model.initialize(22, width=64, layers=4, kind='mlp', seed=init_seed, readout='legacy_additive')
    flat, unravel = ravel_pytree(params)
    amp = jax.jit(jax.vmap(make_amplitude(params), in_axes=(None, 0)))
    H = ref['H']

    def energy(vec):
        u = np.asarray(amp(unravel(jnp.asarray(vec)), occ))
        return float(np.vdot(u, H @ u).real / np.vdot(u, u).real)

    rng = np.random.default_rng(1000 + init_seed)
    current = np.asarray(flat)
    e_cur = energy(current)
    best, e_best = current.copy(), e_cur
    history, accepted = [], 0
    for k in range(steps):
        f = k / max(steps - 1, 1)
        temp = np.exp((1 - f) * np.log(sched['temperature']) + f * np.log(sched['final_temperature']))
        scale = np.exp((1 - f) * np.log(sched['proposal_scale']) + f * np.log(sched['final_proposal_scale']))
        trial = current + scale / np.sqrt(current.size) * rng.standard_normal(current.size)
        e_new = energy(trial)
        if e_new <= e_cur or np.log(rng.random()) < -(e_new - e_cur) / temp:
            current, e_cur = trial, e_new
            accepted += 1
            if e_cur < e_best:
                best, e_best = current.copy(), e_cur
        if (k + 1) % 1000 == 0:
            history.append(dict(step=k + 1, current=e_cur, best=e_best))
    return dict(init_seed=init_seed, schedule=sched, steps=steps, best_energy=e_best, final_energy=e_cur,
                acceptance=accepted / steps, history=history, parameters=int(current.size))


def main():
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    ref = load_reference(REF)
    occ = jnp.asarray(ref['occupations'], dtype=jnp.float64)
    ROOT.mkdir(parents=True, exist_ok=True)
    tune = [(i, s, j) for i, s in enumerate(schedules()) for j in TUNE_SEEDS]
    for index, (i, sched, seed) in enumerate(tune):
        out = ROOT / f'tune_s{i}_i{seed}.json'
        if index % workers == worker and not out.exists():
            t = time.time()
            r = anneal(seed, sched, 30000, ref, occ)
            r['seconds'] = time.time() - t
            out.write_text(json.dumps(r))
            print(out.name, r['best_energy'], f"{r['seconds']:.0f}s", flush=True)
    # Wait for every worker's tuning results, then each worker takes its share of the test runs.
    while len(list(ROOT.glob('tune_*.json'))) < len(tune):
        time.sleep(20)
    scores = {}
    for p in ROOT.glob('tune_*.json'):
        r = json.loads(p.read_text())
        scores.setdefault(json.dumps(r['schedule'], sort_keys=True), []).append(r['best_energy'])
    chosen = json.loads(min(scores, key=lambda k: statistics.median(scores[k])))
    (ROOT / 'selected.json').write_text(json.dumps(dict(schedule=chosen, scores={k: v for k, v in scores.items()}), indent=1))
    for index, seed in enumerate(TEST_SEEDS):
        out = ROOT / f'test_i{seed}.json'
        if index % workers == worker and not out.exists():
            t = time.time()
            r = anneal(seed, chosen, 100000, ref, occ)
            r['seconds'] = time.time() - t
            out.write_text(json.dumps(r))
            print(out.name, r['best_energy'], f"{r['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
