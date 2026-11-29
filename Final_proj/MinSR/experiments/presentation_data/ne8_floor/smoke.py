"""E0 smoke test: 200 MinSR updates on Ne8 with floor sampling, matched to SPRING's settings."""
import csv, json, sys
from pathlib import Path
from harness import HERE, MATCHED, Evaluator, make_config, train

job = HERE / "runs/smoke/ne8_matched_s71"
config = make_config(8, init_seed=7, seed=71, steps=200, every=50, settings=MATCHED)
summary, device = train(job, config, device="gpu", cpus="0,2")
result = Evaluator(8).run(job, angular_final=False)
rows = list(csv.DictReader((job / "train/metrics.csv").open()))
print(json.dumps(dict(device=device, training_seconds=summary["training_seconds"],
                      sec_per_update=summary["training_seconds"] / 200,
                      compile=summary["current_launch_compile_seconds"],
                      metrics_columns=list(rows[0].keys()),
                      last_mc_row=rows[-1],
                      exact_initial=dict((k, result["initial"][k]) for k in ("energy", "fidelity", "effective_support")),
                      exact_final=dict((k, result["final"][k]) for k in ("energy", "fidelity", "effective_support", "acceptance"))), indent=1))
