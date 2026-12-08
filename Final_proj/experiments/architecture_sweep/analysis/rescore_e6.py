"""Rescore E6 (exponential-map) runs with the corrected evaluator, from the kept 5k checkpoints."""
import csv, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import paths  # noqa: E402
sys.path[:0] = [str(paths.SHARED), str(paths.EXPERIMENT)]
from job import evaluate_checkpoints
REF = str(paths.FQHE_REFERENCE)
run = Path(sys.argv[1])
steps = sorted(int(p.stem.split('_')[1]) for p in (run / 'train/checkpoints').glob('step_*.npz'))
rows = evaluate_checkpoints(run / 'train', steps, REF)
(run / 'curve_wrong_cartesian_eval.csv').exists() or (run / 'curve.csv').rename(run / 'curve_wrong_cartesian_eval.csv')
with (run / 'curve.csv').open('w', newline='') as s:
    w = csv.DictWriter(s, fieldnames=['step', 'energy', 'fidelity', 'variance', 'effective_support', 'L0_probability'])
    w.writeheader(); w.writerows(rows)
print(run.parent.name, run.name, [(r['step'], round(r['energy'], 3)) for r in rows][-3:])
