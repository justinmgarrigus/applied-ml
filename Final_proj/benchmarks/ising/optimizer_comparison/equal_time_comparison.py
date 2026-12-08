"""STAGE 4: equal-training-time comparison (default budget 60 s per run).

All six methods run through compiled lax.scan loops (same optimization level), the
same RBM/Hamiltonian from shared/ising_backend.py, and exact ED evaluation only at
checkpoints (excluded from the budget). The budget is converted to a fixed number of
updates per method from a serial calibration of wall-clock time per step (median of 3 probes; CPU process
time was rejected because it counts spinning XLA threads and varies by method); runs then execute a fixed number of steps.
SA is a JAX re-implementation of shared/ising_annealing.py (same Gaussian proposal,
Metropolis rule and geometric schedules), needed because the NumPy loop is too slow
and memory-heavy at ~10^6 proposals. Phases: calibrate, tune, final.
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared"))
HERE = Path(__file__).resolve().parent
METHODS = ["spring", "sgd", "momentum", "adam", "rmsprop", "sa"]
CAPS = [0.03, 0.1, 0.3, 1.0, 1e3]
LR = {"sgd": (0.001, 1.0), "momentum": (0.0003, 0.5), "adam": (0.0003, 0.3),
      "rmsprop": (0.0001, 0.1), "spring": (0.003, 0.5)}
NCHUNK = 40


def configs(method, trials, rng):
    """trials-1 random draws plus the stage-3 selected config (same for every method)."""
    out = [json.loads((HERE / "stage3_selected.json").read_text())[method]["params"]]
    while len(out) < trials:
        if method == "sa":
            t0 = 10 ** rng.uniform(-3, 0); s0 = round(10 ** rng.uniform(-2, -0.3), 5)
            out.append(dict(temperature=round(t0, 6), final_temperature=round(min(10 ** rng.uniform(-6, -3), t0), 8),
                            proposal_scale=s0, final_proposal_scale=round(s0 * 10 ** rng.uniform(-2, 0), 6)))
            continue
        lo, hi = LR[method]
        p = dict(lr=round(float(10 ** rng.uniform(np.log10(lo), np.log10(hi))), 6), max_norm=float(rng.choice(CAPS)))
        if method == "momentum": p["momentum"] = float(rng.choice([0.5, 0.8, 0.9, 0.95, 0.99]))
        if method == "adam": p["beta2"] = float(rng.choice([0.9, 0.99, 0.999]))
        if method == "rmsprop": p["decay"] = float(rng.choice([0.9, 0.99, 0.999]))
        if method == "spring":
            p["damping"] = round(float(10 ** rng.uniform(-5, -1)), 7); p["mu"] = float(rng.choice([0.5, 0.9, 0.99]))
        out.append(p)
    return out


def build(method, params, seed, chunk):
    """Return (state0, advance(state)->state, error(state)) with compiled chunked loops."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax, jax.numpy as jnp, optax, ising_backend as b
    n, hid = 6, 12
    states = b.enumerate_spins(n); Hn = b.dense_hamiltonian(n); H = jnp.asarray(Hn)
    e0 = float(np.linalg.eigvalsh(Hn)[0]); init = b.init_params(seed, n, hid)
    if method == "sa":
        c = init["c"]
        def energy(w): return b.exact_energy({"W": w, "c": c}, states, H)
        steps_total = chunk * NCHUNK
        def body(carry, i):
            w, e, best, key = carry; key, k1, k2 = jax.random.split(key, 3)
            f = i / jnp.maximum(steps_total - 1, 1)
            T = jnp.exp((1 - f) * np.log(params["temperature"]) + f * np.log(params["final_temperature"]))
            s = jnp.exp((1 - f) * np.log(params["proposal_scale"]) + f * np.log(params["final_proposal_scale"]))
            prop = w + s / np.sqrt(w.size) * jax.random.normal(k1, w.shape)
            cand = energy(prop); d = cand - e
            ok = jnp.isfinite(d) & ((d <= 0) | (jnp.log(jax.random.uniform(k2)) < -d / T))
            w = jnp.where(ok, prop, w); e = jnp.where(ok, cand, e); best = jnp.minimum(best, e)
            return (w, e, best, key), None
        @jax.jit
        def advance(st, start):
            return jax.lax.scan(body, st, start + jnp.arange(chunk))[0]
        w0 = init["W"]; st0 = (w0, energy(w0), energy(w0), jax.random.PRNGKey(seed + 1))
        err = lambda st: float(st[2]) - e0
        return st0, (lambda st, k: advance(st, k * chunk)), err
    spring = method == "spring"
    if spring: opt = b.make_spring(params["lr"], params["damping"], params["mu"], params["max_norm"])
    else:
        extra = {"momentum": (params.get("momentum"),), "adam": (params.get("beta2"),), "rmsprop": (params.get("decay"),)}.get(method, ())
        opt = b.FIRST_ORDER[method](params["lr"], params["max_norm"], *extra)
    def step(cr, _):
        p, st, key = cr; key, k = jax.random.split(key)
        pr = jnp.exp(2 * b.batch_log_psi(p, states)); pr = pr / pr.sum()
        s = states[jax.random.categorical(k, jnp.log(pr), shape=(128,))]
        g = b.energy_covariance_gradient(p, s)
        if spring: u, st = opt.update(jax.tree.map(lambda x: .5 * x, g), st, p, data=s)
        else: u, st = opt.update(g, st, p)
        return (optax.apply_updates(p, u), st, key), None
    advance = jax.jit(lambda cr: jax.lax.scan(step, cr, None, length=chunk)[0])
    cr0 = (init, opt.init(init), jax.random.PRNGKey(seed + 1))
    err = lambda cr: float(b.exact_energy(cr[0], states, H)) - e0
    return cr0, (lambda cr, k: advance(cr)), err


def run_one(method, params, seed, chunk, curve=False):
    import jax
    st, adv, err = build(method, params, seed, chunk)
    st = adv(st, 0); jax.block_until_ready(st)  # compile (excluded); chunk 0 is re-run below
    st, adv, err = build(method, params, seed, chunk) if False else (build(method, params, seed, chunk)[0], adv, err)
    pts = []; cpu = wall = 0.0
    for k in range(NCHUNK):
        t0, w0 = time.process_time(), time.perf_counter()
        st = adv(st, k); jax.block_until_ready(st)
        cpu += time.process_time() - t0; wall += time.perf_counter() - w0
        if curve or k == NCHUNK - 1:
            e = err(st); pts.append((cpu, wall, (k + 1) * chunk, e if np.isfinite(e) else 1e9))
    return dict(final_error=pts[-1][3], cpu_seconds=cpu, wall_seconds=wall, steps=chunk * NCHUNK,
                curve=pts if curve else None)


def worker(spec):
    method, params, seed, chunk, curve = spec
    r = run_one(method, params, seed, chunk, curve)
    return dict(method=method, params=params, seed=seed, **r)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("calibrate", "tune", "final"))
    cli.add_argument("--budget", type=float, default=60.0)
    cli.add_argument("--trials", type=int, default=20)
    cli.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    cli.add_argument("--tag", default="stage4")
    a = cli.parse_args()
    cal_path = HERE / f"{a.tag}_calibration.json"
    if a.phase == "calibrate":
        cal = {}
        for m in METHODS:
            p = json.loads((HERE / "stage3_selected.json").read_text())[m]["params"]
            probe = 2000
            while True:  # grow the probe until it takes >= 2 s of wall time
                r = run_one(m, p, 7, probe // NCHUNK or 1)
                if r["wall_seconds"] >= 2.0: break
                probe *= 4
            rates = [r["steps"] / r["wall_seconds"]] + [
                (lambda q: q["steps"] / q["wall_seconds"])(run_one(m, p, 7, probe // NCHUNK or 1)) for _ in range(2)]
            rate = float(np.median(rates))
            chunk = max(int(rate * a.budget / NCHUNK), 1)
            cal[m] = dict(steps_per_wall_second=rate, chunk=chunk, steps=chunk * NCHUNK, budget_seconds=a.budget)
            print(m, f"{rate:,.0f} steps/s -> {chunk * NCHUNK:,} steps", flush=True)
        cal_path.write_text(json.dumps(cal, indent=2) + "\n")
        sys.exit()
    cal = json.loads(cal_path.read_text())
    if a.phase == "tune":
        rng = np.random.default_rng(4242)
        specs = [(m, p, s, cal[m]["chunk"], False) for m in METHODS for p in configs(m, a.trials, rng) for s in a.seeds]
        nproc = 4
    else:
        sel = json.loads((HERE / f"{a.tag}_selected.json").read_text())
        specs = [(m, sel[m]["params"], s, cal[m]["chunk"], True) for s in a.seeds for m in METHODS]
        nproc = 1  # serial: honest timings
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, maxtasksperchild=1 if nproc > 1 else None) as pool:
        rows = []
        for i, r in enumerate(pool.imap(worker, specs, chunksize=1)):
            rows.append(r)
            if i % 20 == 0: print(f"{i + 1}/{len(specs)}", flush=True)
    (HERE / f"{a.tag}_{a.phase}_results.json").write_text(json.dumps(rows) + "\n")
    if a.phase == "tune":
        groups = {}
        for r in rows: groups.setdefault((r["method"], json.dumps(r["params"], sort_keys=True)), []).append(r["final_error"])
        sel = {}
        for (m, p), v in groups.items():
            w = float(np.max(v))
            if m not in sel or w < sel[m]["worst_tuning_error"]:
                sel[m] = dict(params=json.loads(p), worst_tuning_error=w, mean_tuning_error=float(np.mean(v)),
                              tuning_seeds=a.seeds, trials=a.trials, budget_seconds=a.budget)
        (HERE / f"{a.tag}_selected.json").write_text(json.dumps(sel, indent=2) + "\n")
        print(json.dumps(sel, indent=1))
