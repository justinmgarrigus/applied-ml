# Optimizer x architecture study (Ising and quantum Hall)

This folder holds the experiment harnesses, analysis scripts and curated results behind the
final-report optimizer study. The headline findings are summarized in
[results/RESULTS.md](results/RESULTS.md); every plotted number is in
[results/figures/numbers.json](results/figures/numbers.json).

## Findings in one paragraph

On the 6-spin Ising chain SPRING reaches machine precision while first-order methods stall at
1e-4 to 1e-3 J. On the 8-electron quantum Hall problem with 32 samples per update, Adam and RMSProp
beat SPRING by 2-3x; with 512 samples per update SPRING is best again (0.0017 V1, 6x below Adam,
lower on every test seed). Exact measurements show why: the curvature-aware SPRING/MinSR step needs
far more samples per parameter to estimate than the gradient, and SPRING's memory recovers part of
that accuracy across batches. Tuning on short (5k-update) runs selected the wrong settings; final
settings were selected at the 100k evaluation horizon.

## Layout

| Path | Contents |
|---|---|
| `sweep.py`, `job.py` | Stage 1: 3 architectures x 3 sizes x 4 optimizers x 12 settings, 5k updates, 2 tuning seeds |
| `long_sweep.py`, `long_job.py` | Stage 2: successive halving to 100k (25k / 50k / 100k rungs) and 5 production seeds |
| `queue_runner.py`, `seg_job.py`, `make_jobs.py` | Priority / round-robin GPU queue for the follow-up experiments (batch sweep, size control, sampling and output-map ablations, extra seeds) |
| `extra_optimizers.py`, `extra_phase{2,3,4}.py` | SGD+momentum and RMSProp: tuning, 10-seed MLP runs, batch 128/512, quick GNN/transformer runs |
| `sa_fqhe.py` | Simulated annealing on the quantum Hall MLP weights (port of the Ising SA baseline) |
| `analyze.py`, `analyze_long.py` | Tables for stage 1 and stage 2 |
| `analysis/` | `figures.py` (all report figures), CSV exporters, direction-quality and memory studies, E6 rescoring, replication curves |
| `ising/` | Ising E2 protocol: width x batch grid, small batches, momentum/RMSProp (CPU) |
| `results/` | Figures (PNG/PDF), CSVs, selection records, Ising per-seed results, mechanism measurements |

Library changes live in `Final_proj/shared/fqh_spring/` (transformer/GNN models, Adam, momentum,
RMSProp, opt-in floor sampling) with tests in `Final_proj/shared/tests/test_architecture_sweep.py`.

## Protocol essentials

- Quantum Hall: Ne=8, 22 orbitals, Lz=0 (8,512 configurations), pure V1, Cartesian amplitude,
  floor sampling a=1/3 (Born sampling for the ablations), 2 sweeps per update.
- Selection: tuning seeds (7,71), (11,111); test seeds (17,171), (29,291), (43,431), (59,591),
  (83,831), plus (97,971) ... (131,1311) for 10-seed results. Tuning and test seeds never overlap.
- Evaluation: exact energy and fidelity over all configurations every 1,000 updates. The exact
  solution only scores saved checkpoints and never enters training.
- Batch-size results reuse each optimizer's batch-32 selection; only the batch changes.

## Running and reproducing

No script contains a machine-specific path. Repository locations come from `paths.py`, relative to
the checkout. Run data (checkpoints, per-run curves, logs, exports; several GB, not committed) goes
in one directory set by environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `APPLIED_ML_RUNS` | run-data directory | `applied-ml-runs/` next to the repository checkout |
| `APPLIED_ML_PYTHON` | interpreter for launched jobs | the interpreter running the script |

Environment: Python 3.12 with `Final_proj/shared/requirements-cpu.txt` plus `jax[cuda12]==0.9.1` for
GPUs. The Ising scripts use the repository's `shared/ising_backend.py` and the stage-3 Ising results
in `benchmarks/ising/optimizer_comparison/`.

Example (from this folder):

```bash
export APPLIED_ML_RUNS=/path/to/applied-ml-runs
python sweep.py --root "$APPLIED_ML_RUNS/architecture-sweep" --gpus 0,1,2,3 --per-gpu 8   # stage 1
python long_sweep.py --root "$APPLIED_ML_RUNS/long-sweep" --gpus 0,1,2,3 --per-gpu 8      # stage 2 + production
python make_jobs.py && python queue_runner.py --root "$APPLIED_ML_RUNS/report-data" --gpus 4,5,6,7
python analysis/export_curves.py && python analysis/export_wide.py                       # per-step curves
python analysis/export_main_csv.py && python analysis/figures.py                         # main CSV, figures
```

Choose GPUs with `--gpus` (comma-separated indices) and jobs per GPU with `--per-gpu`.

The curated `results/` folder was regenerated from the run data with these scripts; rerunning the
analysis scripts on the same run data reproduces its CSVs and `numbers.json` byte for byte.

## Known limitations

- Seed-paired comparisons share seed numbers; initial weights match only between optimizers that
  selected the same model size (on the MLP: SGD, SPRING, momentum, RMSProp at M; Adam L; MinSR S).

- One quantum Hall system size (8 electrons).
- SGD+momentum and RMSProp were tuned more lightly (4 settings, selected at 20k updates); their
  GNN/transformer runs are untuned and stopped early (1-3 seeds).
- Large-batch transformer/GNN runs (E7) are short (4k / 10k updates, 1-3 seeds) and are reported as
  supporting evidence only.
- The exponential-map ablation (E6) was first scored with the Cartesian formula; it was rescored from
  saved checkpoints with `analysis/rescore_e6.py` (training was unaffected).
