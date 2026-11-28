"""STAGE 3: equal-budget tuning and final comparison (the headline experiment).

Fairness rules, identical for every method:
  * 40 random-search trials per method, same tuning seeds (101-105), log-uniform
    continuous ranges for learning rate and (where present) damping/schedules,
    uniform choice for the discrete knobs; update-norm cap searched for all
    gradient methods including "no cap" (1e3).
  * Selection by the WORST tuning-seed error (robust to instability), not the mean.
  * Final runs use the selected config on disjoint seeds 7-16 (10 seeds).
  * Same model (N=6, hidden=12, J=h=1), same initialization seed per run index,
    250 updates x 128 IID Born draws for sampled methods; SA runs 10,000 exact-energy
    proposals (about the same wall time, not the same work).
ED is evaluation only. Raw run dirs go to --workdir (outside the repo); final
per-run metrics are copied into stage3_final/.
"""
import argparse, io, contextlib, json, multiprocessing as mp, os, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared"))
HERE = Path(__file__).resolve().parent
TRIALS = 40
SA_STEPS = 10_000
CAPS = [0.03, 0.1, 0.3, 1.0, 1e3]
LR = {"sgd": (0.003, 1.0), "momentum": (0.001, 0.5), "adam": (0.001, 0.3),
      "rmsprop": (0.0003, 0.1), "spring": (0.01, 0.5)}
METHODS = ["spring", "sgd", "momentum", "adam", "rmsprop", "sa"]


def sample_configs(method, rng):
    out = []
    for _ in range(TRIALS):
        if method == "sa":
            t0 = 10 ** rng.uniform(-3, 0)
            out.append(dict(temperature=round(t0, 6),
                            final_temperature=round(min(10 ** rng.uniform(-6, -3), t0), 8),
                            proposal_scale=(s0 := round(10 ** rng.uniform(-2, -0.3), 5)),
                            final_proposal_scale=round(s0 * 10 ** rng.uniform(-2, 0), 6)))
            continue
        lo, hi = LR[method]
        p = dict(lr=round(float(10 ** rng.uniform(np.log10(lo), np.log10(hi))), 5),
                 max_norm=float(rng.choice(CAPS)))
        if method == "momentum":
            p["momentum"] = float(rng.choice([0.5, 0.8, 0.9, 0.95, 0.99]))
        if method == "adam":
            p["beta2"] = float(rng.choice([0.9, 0.99, 0.999]))
        if method == "rmsprop":
            p["decay"] = float(rng.choice([0.9, 0.99, 0.999]))
        if method == "spring":
            p["damping"] = round(float(10 ** rng.uniform(-5, -1)), 7)
            p["mu"] = float(rng.choice([0.5, 0.9, 0.99]))
        out.append(p)
    return out


def job(spec):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    method, params, seed, phase, workdir = spec
    out = Path(workdir) / phase / f"{method}_{abs(hash(json.dumps(params, sort_keys=True))) % 10**8}_seed{seed}"
    with contextlib.redirect_stdout(io.StringIO()):
        if method == "sa":
            import ising_annealing as sa
            a = sa.parser().parse_args(
                ["--n", "6", "--hidden", "12", "--steps", str(SA_STEPS), "--seed", str(seed),
                 "--search-seed", str(seed + 1), "--output", str(out)] +
                sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in params.items()], []))
            r = sa.run(a, out.parent)
            row = dict(final_error=r["final"]["energy_error"], best_error=r["best"]["energy_error"],
                       fidelity=r["best"]["fidelity"], seconds=r["training_seconds"])
        else:
            import ising_backend as b
            f = ["--n", "6", "--hidden", "12", "--steps", "250", "--batch-size", "128",
                 "--log-every", "25", "--optimizer", method, "--learning-rate", str(params["lr"]),
                 "--max-norm", str(params["max_norm"]), "--seed", str(seed), "--output", str(out)]
            for key, flag in (("momentum", "--momentum"), ("beta2", "--adam-beta2"),
                              ("decay", "--rmsprop-decay"), ("damping", "--damping"), ("mu", "--mu")):
                if key in params:
                    f += [flag, str(params[key])]
            r = b.run(b.parser().parse_args(f))
            row = dict(final_error=r["final"]["energy_error"], best_error=r["final"]["energy_error"],
                       fidelity=r["final"]["ground_state_fidelity"],
                       seconds=r["training_seconds_including_jit"])
    if phase == "final":
        keep = HERE / "stage3_final" / out.name
        keep.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "metrics.json", keep / "metrics.json")
    shutil.rmtree(out, ignore_errors=True)
    return dict(method=method, params=params, seed=seed, phase=phase, **row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("tune", "final"))
    cli.add_argument("--seeds", type=int, nargs="+", required=True)
    cli.add_argument("--workdir", required=True)
    a = cli.parse_args()
    if a.phase == "tune":
        rng = np.random.default_rng(2026)
        specs = [(m, p, s, "tune", a.workdir) for m in METHODS
                 for p in sample_configs(m, rng) for s in a.seeds]
    else:
        sel = json.loads((HERE / "stage3_selected.json").read_text())
        specs = [(m, sel[m]["params"], s, "final", a.workdir) for m in METHODS for s in a.seeds]
    with mp.get_context("spawn").Pool(4) as pool:
        rows = pool.map(job, specs, chunksize=1)
    (HERE / f"stage3_{a.phase}_results.json").write_text(json.dumps(rows, indent=2) + "\n")
    if a.phase == "tune":
        groups = {}
        for r in rows:
            groups.setdefault((r["method"], json.dumps(r["params"], sort_keys=True)), []).append(r["best_error"])
        sel = {}
        for (m, p), v in groups.items():
            worst = float(np.max(v))
            if m not in sel or worst < sel[m]["worst_tuning_error"]:
                sel[m] = dict(params=json.loads(p), worst_tuning_error=worst,
                              mean_tuning_error=float(np.mean(v)), tuning_seeds=a.seeds, trials=TRIALS)
        (HERE / "stage3_selected.json").write_text(json.dumps(sel, indent=2) + "\n")
        print(json.dumps(sel, indent=1))
    print(len(rows), "runs")
