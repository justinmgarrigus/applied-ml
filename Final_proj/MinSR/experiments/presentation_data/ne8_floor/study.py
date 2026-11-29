"""E3': MinSR on Ne8 with Cartesian amplitudes and floor sampling, aligned with SPRING's 102k run.

matched : SPRING's batch/lr/damping/cap with mu = 0 (only the memory differs)
stepcap : lr 0.1 so MinSR's raw step (~0.35 * lr) also reaches the shared 0.03 cap,
          giving the same per-update parameter distance SPRING has in practice
Seeds follow the group slides: sampling seeds 71 and 137, one initialization (init_seed 7).
"""
from concurrent.futures import ThreadPoolExecutor
import json, sys, traceback
from harness import HERE, MATCHED, Evaluator, make_config, read_json, train

STEPS, EVERY = 102_000, 250
VARIANTS = {"matched": MATCHED, "stepcap": dict(MATCHED, learning_rate=0.1)}
JOBS = [(name, seed) for name in VARIANTS for seed in (71, 137)]
CPUS = ["0,2", "4,6", "8,10", "12,14"]


def run(index):
    name, seed = JOBS[index]
    job = HERE / f"runs/ne8_{name}/MinSR-i7-s{seed}"
    if (job / "metrics.json").exists():
        return f"{job.name} {name}: done already"
    config = make_config(8, init_seed=7, seed=seed, steps=STEPS, every=EVERY, settings=VARIANTS[name])
    if not (job / "train/training_summary.json").exists() or read_json(job / "train/training_summary.json").get("status") != "completed":
        train(job, config, device="gpu", cpus=CPUS[index])
    result = Evaluator(8).run(job, angular_final=True)
    final = result["final"]
    return f"{name} s{seed}: E={final['energy']:.4f} F={final['fidelity']:.4f} support={final['effective_support']:.1f} train_s={result['training_seconds']:.0f}"


def guarded(index):
    try:
        return run(index)
    except Exception:
        return f"FAILED {JOBS[index]}:\n{traceback.format_exc()}"


if __name__ == "__main__":
    with ThreadPoolExecutor(len(JOBS)) as pool:
        for line in pool.map(guarded, range(len(JOBS))):
            print(line, flush=True)
