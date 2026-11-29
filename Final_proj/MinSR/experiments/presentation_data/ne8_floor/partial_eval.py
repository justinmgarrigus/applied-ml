"""Exact evaluation of the checkpoints saved so far by the running Ne8 floor jobs (read-only)."""
import csv, json, sys
from pathlib import Path
import numpy as np
from harness import HERE, Evaluator, read_json

ev = Evaluator(8)
H = ev.data["H"]; gs = ev.data["eigenvectors"][:, np.argsort(ev.data["eigenvalues"])[0]]
out = {}
for train in sorted((HERE / "runs").glob("ne8_*/MinSR-*/train")):
    anchor = ev.read_parameters(train / "initial_parameters.npz")
    mc = {int(r["step"]): r for r in csv.DictReader((train / "metrics.csv").open())}
    rows = []
    for ck in sorted((train / "checkpoints").glob("step_*.npz")):
        step = int(ck.stem.split("_")[1])
        if step % 1000 and step != 250:
            continue
        try:
            psi = ev.psi(ev.read_parameters(ck), anchor, "cartesian")
        except Exception:
            continue          # checkpoint being written
        e = float(np.vdot(psi, H @ psi).real); f = float(abs(np.vdot(gs, psi)) ** 2)
        p = np.abs(psi) ** 2
        m = mc.get(step, {})
        rows.append(dict(step=step, energy=e - ev.e0, fidelity=f, support=float(1 / np.sum(p ** 2)),
                         update_norm=float(m["update_norm"]) if m else None, cap_active=float(m["cap_active"]) if m else None,
                         acceptance=float(m["acceptance"]) if m else None))
    key = f"{train.parent.parent.name.replace('ne8_', '')}-{train.parent.name.split('-')[-1]}"
    out[key] = rows
    r = rows[-1]; r12 = next((x for x in rows if x["step"] == 12000), None)
    print(key, "last step", r["step"], "E %.3f F %.3f support %.0f" % (r["energy"], r["fidelity"], r["support"]),
          "| 12k E %.3f F %.3f" % (r12["energy"], r12["fidelity"]) if r12 else "")
(HERE / "analysis").mkdir(exist_ok=True)
(HERE / "analysis/partial_curves.json").write_text(json.dumps(out))
