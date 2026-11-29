"""Five-minute check that this machine reproduces the reference setup before the long jobs.

    python smoke_test.py [--device gpu|cpu]

Runs 200 updates of MinSR (matched) and SPRING on Ne8 with floor sampling and
compares exact energies with values recorded on the authors' machines.
Step 0 is deterministic (same initialization everywhere). Step 200 depends on
floating-point summation order, so it is compared with a tolerance taken from the
observed CPU-vs-GPU spread.
"""
import argparse
import json
import os
import shutil
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
from harness import HERE, Evaluator, check_source, make_config, train  # noqa: E402
from jobs import VARIANTS  # noqa: E402

STEPS, EVERY = 200, 50
INITIAL_ENERGY = 8.320506346064887   # exact energy at step 0, identical on CPU and GPU
# exact energy at step 200; RTX 4060 (CUDA) and CPU agreed to 3e-13 in a fresh clone
REFERENCE = {"minsr-matched": 5.7047265258085, "spring": 5.2676986549702}
TOLERANCE = 1e-4                     # V1; a wrong setting moves E_200 by ~0.1 or more


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = cli.parse_args()
    check_source()
    evaluator, report, ok = Evaluator(8), {}, True
    for variant in ("minsr-matched", "spring"):
        method, settings = VARIANTS[variant]
        job = dict(method=method, settings=settings, init_seed=7, seed=71, steps=STEPS, every=EVERY)
        work = HERE / "work" / f"smoke-{args.device}-{variant}"
        shutil.rmtree(work, ignore_errors=True)
        summary, device = train(work, make_config(job, args.device), args.device)
        rows, _, result = evaluator.run(work, angular_final=False)
        e0, e200 = rows[0]["energy"], rows[-1]["energy"]
        entry = dict(device=device, seconds_per_update=summary["training_seconds"] / STEPS,
                     energy_step0=e0, energy_step200=e200, acceptance=rows[-1]["acceptance"],
                     importance_ess=rows[-1]["importance_ess"])
        if INITIAL_ENERGY is not None:
            entry["step0_ok"] = abs(e0 - INITIAL_ENERGY) < 1e-6
            entry["step200_ok"] = abs(e200 - REFERENCE[variant]) < TOLERANCE
            ok &= entry["step0_ok"] and entry["step200_ok"]
        report[variant] = entry
    print(json.dumps(report, indent=1))
    if INITIAL_ENERGY is None:
        print("reference values not set; recording only")
    else:
        hours = {v: 102_000 * r["seconds_per_update"] / 3600 for v, r in report.items()}
        print("estimated hours per 102k-update job (one job on this device):",
              {v: round(h, 2) for v, h in hours.items()})
        print("SMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
