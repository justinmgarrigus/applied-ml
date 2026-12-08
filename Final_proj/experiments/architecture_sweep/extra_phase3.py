"""Phase 3: momentum / RMSProp at batch 128 and 512 (selected batch-32 settings, 5 test seeds, 100k)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra_optimizers as eo
selected = json.loads((eo.ROOT / 'selected.json').read_text())
jobs = []
for batch in (512, 128):
    for m in selected:
        for p in eo.sweep.PRODUCTION_PAIRS:
            j = eo.spec(m, selected[m]['values'], p, 100000, 10000, 'produce')
            j['config'] = dict(j['config'], batch=batch)
            j['run_dir'] = str(eo.ROOT / f'batch{batch}' / m / f'i{p[0]}-s{p[1]}')
            jobs.append(j)
eo.run_all(jobs)
print('phase 3 done', flush=True)
