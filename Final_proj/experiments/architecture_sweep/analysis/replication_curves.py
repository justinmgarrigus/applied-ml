"""Exact curves (every 1,000 updates) for the presentation's floor/Born SPRING replication runs."""
import csv, sys
from pathlib import Path
sys.path[:0] = ['/raid/jmg22237/applied-ml-arch/Final_proj/shared', '/raid/jmg22237/applied-ml-arch/Final_proj/experiments/architecture_sweep']
from job import evaluate_checkpoints
REF = '/raid/jmg22237/applied-ml-arch/Final_proj/benchmarks/fqhe/references/ne8'
name, horizon = sys.argv[1], int(sys.argv[2])
rows = evaluate_checkpoints(Path('/raid/jmg22237/applied-ml-replication/spring') / name, list(range(0, horizon + 1, 1000)), REF)
out = Path(__file__).parent / f'{name}.csv'
with out.open('w', newline='') as s:
    w = csv.DictWriter(s, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(name, len(rows), rows[-1]['step'], rows[-1]['energy'])
