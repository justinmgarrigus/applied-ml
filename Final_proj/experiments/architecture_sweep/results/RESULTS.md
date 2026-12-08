# Results summary for the report

Every number below is taken from `figures/numbers.json`, which `figures.py` regenerates from the run
directories. Rerun `figures.py` before final submission to pick up runs still in progress (marked
"in progress"). Energies are exact (all 8,512 quantum Hall configurations, or the full Ising basis),
never Monte Carlo estimates. Lower is better and 0 is the exact ground state. Ising errors are in J,
quantum Hall errors in V1.

## 1. Headline: the best optimizer flips between the two problems

`fig_main_flip` (bars = mean, dots = individual seeds) and `fig_curves` (median and interquartile range).

| Optimizer | Ising, 6 spins (10 seeds) | Quantum Hall, 8 electrons, MLP (10 seeds) |
|---|---|---|
| SGD | 3.6e-4 +/- 3.0e-4 | 0.527 +/- 0.176 |
| Adam | 1.6e-4 +/- 5.5e-5 | **0.218 +/- 0.063** |
| MinSR | 2.6e-9 +/- 7.5e-9 | 0.729 +/- 0.105 |
| SPRING | **~1e-15 (machine precision, every seed)** | 0.446 +/- 0.118 |

- Ising: N=6, 12 hidden units (P=73), batch 128, 1,000 updates. Each optimizer gets its own
  16-trial random search on 3 tuning seeds (selected by worst tuning seed), then 10 disjoint test
  seeds 7-16. This is re-collected data (E2 baseline cell), not the teammates' earlier runs.
- Quantum Hall: MLP, batch 32, 100k updates, settings selected at 100k by successive halving on
  2 tuning seeds; 10 test seeds.

## 2. The flip is a batch-size effect

`fig_batch_size` (100k updates, 5 seeds per point; median and range), `fig_batch_size_all` (adds
batch 2,048, compared at the latest step all four batches share).

Quantum Hall MLP, median energy at 100k updates (5 seeds):

| Batch | SGD | Adam | MinSR | SPRING |
|---|---|---|---|---|
| 32 | 0.509 | **0.196** | 0.756 | 0.397 |
| 128 | 0.112 | 0.037 | 0.321 | **0.0086** |
| 512 | 0.039 | 0.0098 | 0.075 | **0.0015** |

Batch 2,048 (3 seeds, compared at 45k updates): SPRING 0.0016, Adam 0.0049, MinSR 0.029, SGD 0.051.

- At batch 32 Adam is about 2x better than SPRING; from batch 128 up SPRING is 3-7x better than Adam.
- The best state in the project is SPRING at batch 512: 0.0015 V1 (previous best in the
  presentation: 0.26 V1 at 102k updates).
- Equal samples (right panel): SPRING at large batch also wins per sample drawn, not only per update.

Ising, same question (`fig_ising_batch`, `fig_ising_parameters_vs_batch`): 2 system sizes x 3
widths (P = 73 to 3,201) x batch 4/8/16/128, each cell tuned separately, 10 test seeds.
SPRING stays best on Ising everywhere, but its lead over Adam shrinks with the batch:
up to 1e11 x at batch 128, down to 1.4-9 x at batch 4. Ising approaches the crossover but does
not reach it in the tested range; quantum Hall at batch 32 is past it.

## 3. Why: the curvature-aware step needs many more samples than the gradient

`fig_direction_quality`. On a saved trained state we build the exact update directions from all
configurations and measure how well a batch of B samples estimates them (cosine with the exact
direction, 24 batches per point; 1 = perfect).

| State | Gradient, B=32 | SR/SPRING step, B=32 | Gradient, B=512 | SR step, B=512 |
|---|---|---|---|---|
| Ising, P=73 | 0.80 | 0.27 | 0.98 | 0.98 |
| Ising, P=801 | 0.56 | 0.06 | 0.95 | 0.80 |
| Ising, P=3,201 | 0.88 | 0.03 | 0.98 | 0.17 |
| Quantum Hall MLP, P=14,466 (SPRING run, 20k) | 0.22 | 0.008 | 0.58 | 0.08 |
| Quantum Hall MLP, P=23,042 (Adam run, 20k) | 0.65 | 0.12 | 0.94 | 0.33 |

- The gradient (what SGD/Adam use) is well estimated from tens to hundreds of samples.
- The curvature-aware step (what MinSR/SPRING use) is not: with many parameters per sample it is
  nearly orthogonal to the true step. Robustness: four more checkpoints (two SPRING seeds, SGD,
  MinSR) give SR cosine 0.008-0.11 vs gradient 0.10-0.30 at batch 32.
- Caveat: the two quantum Hall states are not ordered by parameter count; the trained state
  matters as well as P.

## 4. Why SPRING beats MinSR: memory averages over batches

`fig_memory`. Same fixed quantum Hall state; the SPRING recursion is run over 60 fresh batches.
Cosine with the exact step after 60 batches:

| Batch | MinSR (mu=0) | SPRING (mu=0.9, our setting) | mu=0.99 |
|---|---|---|---|
| 32 | 0.007 | 0.044 | 0.090 |
| 128 | 0.024 | 0.104 | 0.234 |
| 512 | 0.069 | 0.298 | 0.490 |

Memory improves the step 4-13x at the same batch size, consistent with SPRING beating MinSR on
every production seed (same seed numbers; the two selected different MLP sizes, so their initial
weights differ).

## 5. Tuning on a short horizon overfits the schedule

`fig_horizon_overfitting` (MLP, median energy):

| | Tuned for 5k, run to 20k | Tuned for 100k, at 20k | Tuned for 100k, at 100k |
|---|---|---|---|
| SGD | 1.034 | 0.966 | 0.509 |
| Adam | 0.879 | 0.612 | 0.196 |
| MinSR | 1.416 | 1.358 | 0.756 |
| SPRING | 0.980 | 1.020 | 0.397 |

Selecting hyperparameters at 5k updates favoured aggressive settings that win early and then
plateau (SPRING was best at 5k on every architecture and best at 20k on none). Selection at the
evaluation horizon (successive halving: 14-15 candidates -> 6 at 25k -> 3 at 50k -> 1 at 100k)
fixed this. This is the report's overfitting / model-selection story.

## 6. Data coverage and output-layer design (the "feature engineering")

`fig_design_ablation` (MLP, 3 matched seeds, 50k updates, median):

| | Exponential map + Born | Cartesian map + Born | Cartesian map + floor (ours) |
|---|---|---|---|
| SGD | 1.315 | 0.689 | **0.557** |
| Adam | 0.902 | 0.589 | **0.347** |
| MinSR | 1.261 | 2.065 | **1.053** |
| SPRING | 1.133 | 2.101 | **0.729** |

- Our full design is best for all four optimizers.
- The choices interact: the Cartesian map alone helps SGD/Adam but hurts the SR methods under
  plain Born sampling; floor sampling (keeping low-amplitude configurations in each batch) is what
  makes it work for MinSR/SPRING (2-3x). This is consistent with section 3: the SR step depends on
  how well each batch covers the configuration space.
- `fig_sampling_floor_vs_born` (left) also shows the presentation's original SPRING runs,
  replicated: Born sampling stalls near 2-3 V1 by 12k updates while floor sampling keeps improving.

## 7. Architecture dependence

`fig_architectures` (batch 32, 100k updates, 9-10 seeds per cell; median):

| | SGD | Adam | MinSR | SPRING |
|---|---|---|---|---|
| MLP | 0.516 | **0.202** | 0.742 | 0.431 |
| Transformer | **0.804** | 1.006 | 0.959 | 1.339 |
| GNN | 3.661 | 0.659 | 1.649 | **0.575** |

- At batch 32 there is no single best optimizer: the winner depends on the architecture. The MLP is
  the best model overall.
- Model size is not the explanation for Adam's MLP lead (`fig_model_size`): at 50k updates Adam
  beats SPRING at all three MLP sizes (6.4k / 14.5k / 23k parameters: 0.43 vs 0.60, 0.21 vs 0.73,
  0.35 vs 0.49).
- E7, does the batch-size flip hold on the other architectures? (`fig_architecture_batch`,
  supporting evidence only: 1-3 seeds per point and short horizons, because large-batch transformer
  and GNN runs are slow; the transformer at batch 512 was stopped at 4-8k updates.) Yes, in the
  same direction: at larger batches the curvature-aware methods (SPRING / MinSR) beat Adam on both
  architectures, though which of the two is best depends on the architecture. Median energy:
  GNN, 10k updates, 3 seeds: batch 128 SPRING 1.03, Adam 1.80, MinSR 2.28;
  batch 512 SPRING 0.147, Adam 1.28, MinSR 1.24 (2 seeds).
  Transformer, 3 seeds at batch 128 (10k updates): MinSR 1.22, SPRING 1.60, SGD 1.66, Adam 2.23;
  batch 512 (6k updates, 1-2 seeds): SPRING 0.53, MinSR 0.61, Adam 2.26, SGD 2.69.
  At batch 32 SPRING was the worst transformer optimizer. Rerun `figures.py` for the final numbers
  (`numbers.json`, key `architecture_batch`).

## 7b. Six optimizers on quantum Hall (adds SGD+momentum, RMSProp, simulated annealing)

`fig_all_optimizers`. MLP, batch 32, Cartesian + floor sampling, same test seed numbers as the main
study (initial weights are identical only between optimizers that selected the same MLP size); 100k updates (SA: 100k proposals). Final energy error, mean +/- std:

| Optimizer | Mean +/- std (V1) | Best seed | Seeds |
|---|---|---|---|
| **RMSProp** | **0.153 +/- 0.023** | 0.112 | 10 |
| Adam | 0.218 +/- 0.063 | 0.145 | 10 |
| SPRING | 0.446 +/- 0.118 | 0.277 | 10 |
| SGD + momentum | 0.448 +/- 0.225 | 0.243 | 10 |
| SGD | 0.527 +/- 0.176 | 0.305 | 10 |
| MinSR | 0.729 +/- 0.105 | 0.580 | 10 |
| Simulated annealing* | 3.195 +/- 0.250 | 2.782 | 5 |

- At batch 32 the adaptive first-order methods (RMSProp, Adam) are the two best, consistent with the
  batch-size explanation (their gradient-based steps are well estimated from few samples).
- *SA scores every proposal with the exact energy over all 8,512 configurations (more information
  than a 32-sample estimate) and reports the best state visited, as in the Ising SA study; it is still
  far behind: gradient-free search in 14,466 dimensions is slow.
- Protocol difference (state it): momentum and RMSProp were tuned more lightly because of the
  deadline (4 settings each, 2 tuning seeds, selected at 20k updates; chosen: momentum lr 0.01, cap
  0.03; RMSProp lr 1e-3, cap 0.1, decay 0.9). The main four had 14-15 candidates selected at 100k.
  SA: 8 random schedules on 2 tuning seeds at 30k proposals.
- Momentum and RMSProp use the same step cap rule as Adam/SPRING: theta -= min(lr, cap/|d|) d.
- In progress: momentum and RMSProp at batch 128 and 512 (5 seeds, 100k), to check that SPRING also
  overtakes RMSProp at large batch.

## 8. Cost

`fig_cost`: seconds per 1,000 updates with 8 jobs per A100. MLP ~33 s for every optimizer; the
transformer ~160-210 s; GNN ~85-120 s. At batch 32 the MinSR/SPRING solve is a 64 x 64 system, so it
adds almost nothing; the network evaluation dominates.

## 9. Replicability

- Replication of the presentation (before any new work): the floor/Born SPRING runs (slides 5, 12)
  and the MinSR studies on `MinSR_dev` (slides 7-11) were rerun from the original commits and
  matched to the printed digits (largest deviation 3e-8 V1, from GPU floating point).
- All runs are deterministic given (init seed, sampling seed); packed and solo runs produce
  identical results.
- Tuning seeds are disjoint from test seeds everywhere. Exact energies come from a frozen reference
  that training never reads.
- Code: branch `experiments/architecture-sweep` (`Final_proj/experiments/architecture_sweep/`:
  `sweep.py`, `long_sweep.py`, `queue_runner.py`, `seg_job.py`, `make_jobs.py`); analysis scripts
  and figures in this folder.

## 10. Caveats to state in the report

- "Paired" comparisons use the same seed numbers. Initial weights depend on the model size, so they
  are identical only between optimizers that selected the same size: on the MLP, SGD, SPRING,
  SGD+momentum and RMSProp (size M); Adam selected L and MinSR S.

- One evaluation bug was found and fixed: the exponential-map ablation was first scored with the
  Cartesian formula; those 12 runs were rescored from saved checkpoints (training was unaffected,
  and the corrected values agree with an independent teammate run).
- Quantum Hall results use one system size (8 electrons); the batch-size conclusion is for this
  size.
- The direction-quality measurements are at fixed states with idealized independent sampling.
- Hyperparameters for the batch sweep were selected at batch 32 and not retuned per batch, which
  if anything disadvantages the large-batch runs.

## Figure files

All in `figures/` as PNG and PDF: fig_main_flip, fig_curves, fig_batch_size, fig_batch_size_all,
fig_ising_batch, fig_ising_parameters_vs_batch, fig_direction_quality, fig_memory,
fig_horizon_overfitting, fig_design_ablation, fig_sampling_floor_vs_born, fig_architectures,
fig_model_size, fig_cost.
