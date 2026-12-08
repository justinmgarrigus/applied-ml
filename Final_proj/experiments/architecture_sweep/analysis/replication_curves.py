"""Exact curves (every 1,000 updates) for the presentation's floor/Born SPRING replication runs."""
import csv, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import paths  # noqa: E402
sys.path[:0] = [str(paths.SHARED), str(paths.EXPERIMENT)]
from job import evaluate_checkpoints
REF = str(paths.FQHE_REFERENCE)
name, horizon = sys.argv[1], int(sys.argv[2])
rows = evaluate_checkpoints(paths.REPLICATION / 'spring' / name, list(range(0, horizon + 1, 1000)), REF)
out = paths.REPORT / 'replication-curves' / f'{name}.csv'
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w', newline='') as s:
    w = csv.DictWriter(s, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(name, len(rows), rows[-1]['step'], rows[-1]['energy'])
