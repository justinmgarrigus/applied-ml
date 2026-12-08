"""Add damped MinSR to Yiming's stage-3 equal-budget Ising comparison (Yiming-dev 7fb690a).

Same protocol as fair_comparison.py: N=6, hidden=12, J=h=1, 250 updates x 128 Born draws,
40 trials tuned on seeds 101-105, selection by worst tuning-seed error, final on seeds 7-16.
Candidate set: SPRING's own 40 sampled (lr, max_norm, damping) triples with mu forced to 0,
so MinSR and SPRING are tuned over identical candidates and differ only in memory.
"""
import json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COMPARE = HERE / "source/Final_proj/benchmarks/ising/optimizer_comparison"
sys.path.insert(0, str(COMPARE))
import fair_comparison as fc  # noqa: E402

TUNE_SEEDS, FINAL_SEEDS = [101, 102, 103, 104, 105], list(range(7, 17))
WORK = HERE / "work"


def spring_candidates():
    rng = np.random.default_rng(2026)          # replays fair_comparison's draw order; spring is first
    return fc.sample_configs("spring", rng)


def main():
    spring = spring_candidates()
    recorded = [r["params"] for r in json.loads((COMPARE / "stage3_tune_results.json").read_text())
                if r["method"] == "spring" and r["seed"] == TUNE_SEEDS[0]]
    assert spring == recorded, "replayed SPRING candidates differ from Yiming's recorded trials"
    candidates = [dict(p, mu=0.0) for p in spring]
    specs = [("damped-minsr", p, s, "tune", str(WORK)) for p in candidates for s in TUNE_SEEDS]
    with mp.get_context("spawn").Pool(6) as pool:
        tune = pool.map(fc.job, specs, chunksize=1)
    groups = {}
    for r in tune:
        groups.setdefault(json.dumps(r["params"], sort_keys=True), []).append(r["best_error"])
    best = min(groups, key=lambda k: max(groups[k]))
    selected = dict(params=json.loads(best), worst_tuning_error=float(max(groups[best])),
                    mean_tuning_error=float(np.mean(groups[best])), tuning_seeds=TUNE_SEEDS, trials=len(candidates))
    specs = [("damped-minsr", selected["params"], s, "final", str(WORK)) for s in FINAL_SEEDS]
    with mp.get_context("spawn").Pool(6) as pool:
        final = pool.map(fc.job, specs, chunksize=1)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "minsr_tune_results.json").write_text(json.dumps(tune, indent=2) + "\n")
    (out / "minsr_selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    (out / "minsr_final_results.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(selected, indent=1))
    errs = [r["final_error"] for r in final]
    print("final errors:", ["%.2e" % e for e in errs], "median %.2e" % np.median(errs))


if __name__ == "__main__":
    main()
