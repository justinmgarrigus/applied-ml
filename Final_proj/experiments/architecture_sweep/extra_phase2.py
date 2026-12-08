"""Phase 2: run the selected momentum / RMSProp settings on all 10 MLP test seeds to 100k (exact resume)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra_optimizers as eo
import make_jobs
selected = json.loads((eo.ROOT / 'selected.json').read_text())
pairs = list(eo.sweep.PRODUCTION_PAIRS) + list(make_jobs.NEW_PAIRS)
jobs = [eo.spec(m, selected[m]['values'], p, 100000, 10000, 'produce') for m in selected for p in pairs]
eo.run_all(jobs)
print('phase 2 done', flush=True)
