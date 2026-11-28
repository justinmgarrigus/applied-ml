"""Summarize finished jobs into results/summary.csv (one row per job)."""
import csv
import json
from pathlib import Path

from jobs import OUTPUT

HERE = Path(__file__).resolve().parent
FIELDS = ["job", "group", "variant", "init_seed", "seed", "steps", "final_energy", "final_fidelity",
          "final_L0_probability", "final_effective_support", "best_energy", "target_step",
          "training_hours", "device"]


def main():
    rows = []
    for path in sorted((HERE / OUTPUT / "results").glob("*/*/metrics.json")):
        m = json.loads(path.read_text())
        job = m["job"]
        rows.append(dict(job=job["name"], group=job["group"], variant=job["variant"], init_seed=job["init_seed"],
                         seed=job["seed"], steps=job["steps"], final_energy=m["final"]["energy"],
                         final_fidelity=m["final"]["fidelity"], final_L0_probability=m["final_L0_probability"],
                         final_effective_support=m["final"]["effective_support"], best_energy=m["best_energy"],
                         target_step=m["target_step"], training_hours=m["training_seconds"] / 3600,
                         device=m["device"]))
    out = HERE / OUTPUT / "results/summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} finished jobs -> {out}")


if __name__ == "__main__":
    main()
