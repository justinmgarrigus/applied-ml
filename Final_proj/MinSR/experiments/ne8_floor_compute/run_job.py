"""Run one job end to end: train (or resume), evaluate exactly, write small results.

    python run_job.py --list
    python run_job.py --job A-spring-i7-s71 [--device gpu|cpu]

Raw training output (checkpoints) goes to work/<job>/ and is not committed.
Committed output goes to results/<group>/<job>/ (tens of KB; A/B also keep the
initial and final parameters, ~0.6 MB each). A job whose results/.../metrics.json
exists is skipped; an interrupted job resumes from its last checkpoint.
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # this parent process only evaluates; training is a child
from harness import HERE, SOURCE_COMMIT, Evaluator, check_source, make_config, read_json, train, write_json  # noqa: E402
from jobs import OUTPUT, jobs  # noqa: E402


def gpu_name():
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader", "-i", visible],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except Exception:
        return None


def branch_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def run(name, device):
    job = jobs()[name]
    out = HERE / OUTPUT / "results" / job["group"] / name
    if (out / "metrics.json").exists():
        return f"{name}: already done"
    check_source()
    work = HERE / OUTPUT / "work" / name
    config = make_config(job, device)
    finished = work / "train/training_summary.json"
    if not (finished.exists() and read_json(finished).get("status") == "completed"):
        train(work, config, device)
    rows, diagnostics, result = Evaluator(8).run(work)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy(work / "train/metrics.csv", out / "mc_metrics.csv")
    for meta in ("run_config.json", "training_summary.json"):
        shutil.copy(work / "train" / meta, out / meta)
    shutil.copy(work / "input.json", out / "input.json")
    write_json(out / "endpoint_diagnostics.json", diagnostics)
    if job["keep_parameters"]:
        shutil.copy(work / "train/initial_parameters.npz", out / "initial_parameters.npz")
        last = sorted((work / "train/checkpoints").glob("step_*.npz"))[-1]
        shutil.copy(last, out / "final_parameters.npz")
    import jax
    write_json(out / "environment.json", dict(
        gpu=gpu_name() if device == "gpu" else None, device=result["device"], python=platform.python_version(),
        jax=jax.__version__, source_commit=SOURCE_COMMIT, branch_commit=branch_commit(),
        process=read_json(work / "process.json") if (work / "process.json").exists() else None))
    write_json(out / "metrics.json", dict(result, job=job))   # written last: marks the job complete
    final = result["final"]
    return (f"{name}: E={final['energy']:.4f} V1  F={final['fidelity']:.4f}  "
            f"L0={result['final_L0_probability']:.4f}  train={result['training_seconds'] / 3600:.2f} h on {result['device']}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job")
    cli.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--list", action="store_true")
    args = cli.parse_args()
    if args.list or not args.job:
        for name, job in jobs().items():
            done = (HERE / OUTPUT / "results" / job["group"] / name / "metrics.json").exists()
            print(f"{'done' if done else 'todo'}  {name}")
        sys.exit(0)
    print(run(args.job, args.device), flush=True)
