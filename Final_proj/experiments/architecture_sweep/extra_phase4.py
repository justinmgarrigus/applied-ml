"""Phase 4 (deadline, untuned): momentum / RMSProp on the GNN and transformer at batch 32 and 512.
Settings reused from the MLP selection (momentum lr 0.01, cap 0.03; RMSProp lr 1e-3, cap 0.1); model size M
(the size Adam selected for both architectures). Horizons match the existing batch-512 comparison:
GNN 10k updates, transformer 4k updates. Seeds (17,171), (29,291), (43,431)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra_optimizers as eo
eo.PER_GPU = 6
selected = json.loads((eo.ROOT / 'selected.json').read_text())
jobs = []
for family, horizon in (('transformer', 4000), ('gnn', 10000)):
    for batch in (512, 32):
        for m in selected:
            for p in eo.sweep.PRODUCTION_PAIRS[:3]:
                config = eo.sweep.make_spec(Path('/unused'), family, 'M', m, selected[m]['values'], p,
                                            dict(steps=horizon, every=1000))['config']
                jobs.append(dict(config=dict(config, batch=batch), horizon=horizon, segment=horizon,
                                 run_dir=str(eo.ROOT / 'architectures' / family / f'B{batch}' / m / f'i{p[0]}-s{p[1]}')))
eo.run_all(jobs)
print('phase 4 done', flush=True)
