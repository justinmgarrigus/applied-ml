"""Schedule many jobs over the visible GPUs (each job is a separate run_job.py process).

    python run_all.py --groups A B C --gpus 0,1,2,3 --per-gpu 2

Jobs run in priority order (A, B, C, D). Completed jobs are skipped and
interrupted ones resume, so the command can simply be rerun. One log per job
is written to logs/<job>.log.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import queue
import subprocess
import sys

from jobs import OUTPUT, jobs

HERE = Path(__file__).resolve().parent


def visible_gpus():
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return [str(i) for i, line in enumerate(out.stdout.splitlines()) if line.startswith("GPU")]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--groups", nargs="+", default=["A", "B", "C"])
    cli.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all)")
    cli.add_argument("--per-gpu", type=int, default=2, help="concurrent jobs per GPU")
    cli.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--workers", type=int, default=4, help="CPU workers when --device cpu")
    args = cli.parse_args()
    todo = [name for name, job in jobs().items() if job["group"] in args.groups]
    slots = queue.Queue()
    if args.device == "gpu":
        gpus = args.gpus.split(",") if args.gpus else visible_gpus()
        if not gpus:
            sys.exit("no GPU visible; pass --device cpu to run on CPU")
        for _ in range(args.per_gpu):
            for gpu in gpus:
                slots.put(gpu)
    else:
        for _ in range(args.workers):
            slots.put(None)
    (HERE / OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} jobs on {slots.qsize()} slots", flush=True)

    def launch(name):
        slot = slots.get()
        try:
            env = dict(os.environ)
            if slot is not None:
                env["CUDA_VISIBLE_DEVICES"] = slot
            with (HERE / OUTPUT / "logs" / f"{name}.log").open("a") as log:
                result = subprocess.run([sys.executable, str(HERE / "run_job.py"), "--job", name,
                                         "--device", args.device], cwd=HERE, env=env, stdout=subprocess.PIPE,
                                        stderr=log, text=True)
            line = result.stdout.strip() or f"{name}: FAILED (exit {result.returncode}); see logs/{name}.log"
            print(line, flush=True)
            return result.returncode
        finally:
            slots.put(slot)

    with ThreadPoolExecutor(slots.qsize()) as pool:
        codes = list(pool.map(launch, todo))
    failed = sum(1 for code in codes if code)
    print(f"finished: {len(codes) - failed} ok, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
