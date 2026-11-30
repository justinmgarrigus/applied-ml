"""Does choosing a checkpoint by its sampled (training) energy pick the best model?

For each MinSR run, over the saved checkpoints from 52k to 102k updates, compare the checkpoint with the lowest
32-sample training estimate (mc_energy) against its exact energy and against the truly best exact checkpoint.
Writes model_selection.csv next to this script (used for the backup slide on best-of-many-runs).
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
rows = []
for run in sorted(RUNS.glob("minsr-*")):
    curve = [r for r in csv.DictReader(open(run / "curve.csv")) if r["mc_energy"] and int(r["step"]) >= 52000]
    pick = min(curve, key=lambda r: float(r["mc_energy"]))
    best = min(curve, key=lambda r: float(r["energy"]))
    rows.append(dict(run=run.name, checkpoints=len(curve), lowest_sampled_energy=f"{float(pick['mc_energy']):.4f}",
                     picked_step=pick["step"], exact_energy_of_pick=f"{float(pick['energy']):.4f}",
                     best_exact_energy=f"{float(best['energy']):.4f}", best_step=best["step"]))
with open(HERE / "model_selection.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
for r in rows:
    print(r)
