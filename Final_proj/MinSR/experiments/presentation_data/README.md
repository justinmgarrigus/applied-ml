# MinSR data behind the presentation slides

Everything shown on the two MinSR discussion slides, with the raw results, so other parts of the
presentation and the report can reuse them. All numbers come from exact evaluation of trained models
(no exact data enters training).

| File | What it holds |
|---|---|
| `ising_summary.csv` | 6-spin Ising, equal-budget comparison: median / mean / best / worst final error over 10 test seeds for every optimizer |
| `ne8_summary.csv` | Ne = 8 quantum Hall with floor sampling: error at 12k and 102k updates and final fidelity, per seed |
| `ising_stage3/` | MinSR added to Yiming's stage-3 Ising protocol: script, all 40 tuning trials, selected setting, 10 test runs |
| `ne8_floor/` | Ne = 8 (floor a = 1/3), 102k updates each: 4 MinSR runs and 2 SPRING runs from the same initial weights; curves, metrics, final parameters |
| `ne8_floor/analysis/model_selection.csv` | Choosing a checkpoint by its sampled training energy vs its exact energy (Q&A backup) |
| `slides/` | `make_figures.py` and the figures used on the slides |
| `report_figures/` | `make_report_figures.py` and the MinSR figures made for the report (`figures/`) |

## Ising (slide 1)

Protocol from Yiming-dev `7fb690a` (`benchmarks/ising/optimizer_comparison/fair_comparison.py`), unchanged:
N = 6 periodic ring, J = h = 1, positive RBM with 12 hidden units (73 parameters), 250 updates of 128 Born samples.
Each method gets 40 tuning trials on seeds 101-105 (learning rate included), the setting with the lowest
worst-seed error is kept, and it is run on test seeds 7-16.

MinSR searched exactly SPRING's 40 recorded settings with the memory turned off (mu = 0), so MinSR and SPRING
differ only in memory. Selected: lr 0.10428, damping 3.46e-5, max_norm 1.0.

| Method | Median error (J) | Worst seed (J) |
|---|---:|---:|
| SPRING | 2.9e-8 | 9.0e-7 |
| MinSR | 2.7e-7 | 2.7e-5 |
| Adam | 2.9e-4 | 1.5e-3 |
| SGD | 5.8e-4 | 1.2e-3 |

`ising_stage3/results/yiming_stage3_final_results.json` is a copy of Yiming's final results for the other
methods (needed by the figure script); the MinSR files are ours. Note: on Ising the network has fewer
parameters (73) than samples per batch (128), so MinSR gives the same step as SR without a cost advantage there.

## Quantum Hall, Ne = 8 (slide 2)

Same model and sampler as the group's SPRING run `ne8_cartesian_floor_102k`: 8 electrons, flux 21, Lz = 0
(8,512 configurations), 6-layer 64-wide MLP with Cartesian amplitude (23,042 parameters), floor sampling
a = 1/3, batch 32, damping 0.01, step cap (max_norm) 0.03, 102,000 updates, initialization seed 7,
sampling seeds 71 and 137. Code: SPRING branch commit `17622b5` (floor sampling).

| Run folder | Optimizer | lr | Error at 102k (V1) | Fidelity |
|---|---|---:|---:|---:|
| `minsr-matched-i7-s71` / `s137` | MinSR (mu = 0), same settings as SPRING | 0.01 | 2.03 / 2.15 | 0.067 / 0.072 |
| `minsr-stepcap-i7-s71` / `s137` | MinSR (mu = 0), 10x lr | 0.1 | 0.48 / 0.58 | 0.47 / 0.42 |
| `spring-i7-s71` / `s137` | SPRING (mu = 0.9) | 0.01 | 0.263 / 0.428 | 0.83 / 0.60 |

The SPRING runs were rerun here (`spring_study.py`) with the same code, settings and initial weights as the matched
MinSR runs: all six runs share `initial_parameters_sha256` 96190b45..., and the SPRING and matched MinSR inputs differ
only in `method` and `mu`. They reproduce the group's `ne8_cartesian_floor_102k` results (0.263 / 0.428 at 102k,
1.06 / 1.17 at 12k).

Per run: `curve.csv` and `metrics.json` (exact energy and fidelity every 250 updates), `endpoint_diagnostics.json`
(including the L = 0 weight), `input.json`, and `train/` (Monte Carlo log `metrics.csv`, `run_config.json`,
`training_summary.json`, `trained_parameters.npz`). `analysis/partial_curves.json` has the exact energy every
1,000 updates for the four MinSR runs (used for the 10x-lr backup figure).

The scripts (`harness.py`, `study.py` for MinSR, `spring_study.py` for SPRING, `partial_eval.py`, `smoke.py`) are the ones that produced these runs and
expect a local copy of the SPRING code at `17622b5` in `source/`, which can be made from this repository:

```bash
cd ne8_floor && mkdir -p source && git archive 17622b5 Final_proj | tar -x -C source && git rev-parse 17622b5 > source/COMMIT
```

The intermediate checkpoints (one every 250 updates, about 225 MB per run) are not in the repository;
only the final parameters are.

## Sampled vs exact energy (model selection)

`ne8_floor/analysis/model_selection.py` asks whether picking the checkpoint with the lowest sampled energy
(the 32-sample estimate used during training) picks the best model. Over the 201 checkpoints from 52k to 102k
updates of each run, it does not: for MinSR lr 0.1, seed 137, the lowest sampled energy is 0.21 V1, but that
checkpoint's exact energy is 0.60 V1, worse than the best exact checkpoint (0.57 V1). Taking the minimum of noisy
estimates is biased low; chosen models must be re-evaluated with fresh samples (or exactly, when possible).

## Figures

| Figure | Used on |
|---|---|
| `ising_gain.png` | slide "Why SR-type updates beat SGD and Adam" (left) |
| `schematic.png` | same slide (right): schematic of gradient steps vs solving least squares, not data |
| `fqhe_same.png` | slide "On quantum Hall, memory matters" (full curves, MinSR and SPRING with identical settings) |
| `fqhe_curves.png` | backup on the larger-learning-rate check (adds MinSR at lr 0.1) |

```bash
cd slides && python make_figures.py   # needs numpy and matplotlib; writes figures/*.png
```

## Report figures

```bash
cd report_figures && python make_report_figures.py figures   # needs numpy and matplotlib; writes figures/*.pdf
```

| Figure | What it shows | Data |
|---|---|---|
| `fqhe_memory.pdf` | SPRING vs MinSR (same settings, and MinSR at 10x lr) from identical weights, Ne = 8; mean of seeds 71 and 137 | `ne8_floor/runs/*/curve.csv` |
| `ising_median.pdf` | median exact Ising error of each optimizer over the 10 test seeds | `ising_summary.csv` |
| `optimizers.pdf` | how the optimizers choose a step, on two-parameter toy problems (not data) | none |
| `data_drift.pdf` | how far the sampling distribution moves during SPRING training, and the distance to the exact ground state | `data_drift.json` |

`data_drift.json` was computed by `compute_data_drift.py` from the intermediate SPRING checkpoints, which are
not in the repository (see above); rerunning it needs those checkpoints.
