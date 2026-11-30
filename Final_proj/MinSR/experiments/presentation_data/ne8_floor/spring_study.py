"""SPRING on Ne8 with floor sampling, the exact counterpart of study.py's `matched` MinSR runs.

Same code (17622b5), model, sampler, batch, lr, damping, step cap, init_seed 7 and sampling seeds 71/137;
only mu = 0.9 (memory) and the SPRING entry point differ. Purpose: full SPRING curves for the slide, and a
check that they reproduce the group's ne8_cartesian_floor_102k results (0.263 / 0.428 V1 at 102k).
"""
from concurrent.futures import ThreadPoolExecutor
import traceback

import harness
from harness import HERE, MATCHED, PROJECT, Evaluator, make_config, read_json, train

harness.ENTRY = PROJECT / "SPRING/FQHE/training/run.py"
STEPS, EVERY = 102_000, 250
SETTINGS = dict(MATCHED, method="spring", mu=0.9)
SEEDS = (71, 137)
CPUS = ["0,2", "4,6"]


def run(index):
    seed = SEEDS[index]
    job = HERE / f"runs/ne8_spring/SPRING-i7-s{seed}"
    if (job / "metrics.json").exists():
        return f"{job.name}: done already"
    config = make_config(8, init_seed=7, seed=seed, steps=STEPS, every=EVERY, settings=SETTINGS)
    summary = job / "train/training_summary.json"
    if not summary.exists() or read_json(summary).get("status") != "completed":
        train(job, config, device="gpu", cpus=CPUS[index])
    result = Evaluator(8).run(job, angular_final=True)
    final = result["final"]
    return (f"spring s{seed}: E={final['energy']:.4f} F={final['fidelity']:.4f} "
            f"support={final['effective_support']:.1f} train_s={result['training_seconds']:.0f} "
            f"init_sha={result['initial_parameters_sha256'][:12]}")


def guarded(index):
    try:
        return run(index)
    except Exception:
        return f"FAILED seed {SEEDS[index]}:\n{traceback.format_exc()}"


if __name__ == "__main__":
    with ThreadPoolExecutor(len(SEEDS)) as pool:
        for line in pool.map(guarded, range(len(SEEDS))):
            print(line, flush=True)
