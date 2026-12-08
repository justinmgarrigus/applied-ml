# Ising optimizer comparison: SPRING, SGD, momentum, Adam, RMSProp, SA

Headline result: **stage 3** (equal tuning budget). Stages 1 and 2 are kept below as history.
Setup: periodic transverse-field Ising ring, `N=6`, `J=h=1`, RBM with 12 hidden units.
ED energy is evaluation only. Sampled methods use 250 updates x 128 IID Born draws;
SA uses 10,000 exact-energy proposals (roughly equal wall time, not equal work).

## Figures

| Figure | Scope |
|---|---|
| [Seven-optimizer convergence](ising_convergence.pdf) | Stage 3 settings, with a damped MinSR control added. Curves show the median and min–max range across seeds 7–16. The six gradient methods run for 1,000 updates. SA shows its best-so-far error over the first 1,000 proposals of its original 10,000-proposal schedule. Errors below `1e-14 J` are clipped for display. |
| [Training-time comparison](equal_time_summary.png) | Six methods across seeds 7–11. Calibration targeted 3 seconds, then assigned a fixed step count per method. Observed median training times span 1.23–3.20 seconds, excluding JIT and evaluation. |
| [Sampled versus exact energy](train_vs_exact.png) | Seed 7 diagnostic. Orange traces show sampled batch energies for gradient methods, and blue traces show exact energies over all 64 configurations. The SA panel shows current and best visited exact energies. |

Rebuild the convergence PDF with `python plot_ising_convergence.py` from this
directory. It reads [the per-seed errors](ising_convergence_data.npz), with seeds
and steps on the first and second axes. See the [MinSR settings](ising_convergence_minsr_settings.json)
and [the other six settings](stage3_selected.json).

The training-time experiment includes its [runner](equal_time_comparison.py),
[calibration](fast_calibration.json), [tuning results](fast_tune_results.json),
[selected settings](fast_selected.json) and [evaluation traces](fast_final_results.json).

## Stage 3 protocol (`fair_comparison.py`)

- 40 random-search trials per method, same tuning seeds 101-105, continuous log-uniform
  learning rate (method-specific range), update-norm cap from {0.03, 0.1, 0.3, 1, none}
  for every gradient method.
- Method-specific knobs: momentum m {0.5,0.8,0.9,0.95,0.99}; Adam b2 {0.9,0.99,0.999};
  RMSProp decay {0.9,0.99,0.999}; SPRING damping 1e-5..1e-1 and mu {0.5,0.9,0.99};
  SA T0, Tf, proposal scale schedule.
- Selection by the **worst** tuning-seed error, not the mean.
- Final runs: selected config on disjoint seeds 7-16 (10 seeds).
- Every trial is recorded: [stage3_tune_results.json](stage3_tune_results.json) (1,200 runs),
  [stage3_selected.json](stage3_selected.json), [stage3_final_results.json](stage3_final_results.json),
  per-run metrics in `stage3_final/`.

| Method | Selected configuration |
|---|---|
| SPRING | lr 0.034, cap 0.1, damping 4.6e-4, mu 0.9 |
| SGD | lr 0.10, cap 1 |
| Momentum | lr 0.053, no cap, m 0.9 |
| Adam | lr 0.069, cap 0.1, b2 0.999 |
| RMSProp | lr 0.0030, cap 0.1, decay 0.9 |
| SA | T 1.0e-3 to 1.5e-5, proposal scale 0.049 to 0.011 |

## Stage 3 results (seeds 7-16, final E-E0 in J)

| Method | Mean | Median | Min - max | Fidelity (mean) |
|---|---:|---:|---|---:|
| SPRING | 1.8e-07 | 2.9e-08 | 9.9e-12 - 9.0e-07 | 1.000000 |
| Adam | 4.2e-04 | 2.9e-04 | 1.8e-04 - 1.5e-03 | 0.99989 |
| SA (best visited) | 4.4e-04 | 4.8e-04 | 3.5e-04 - 8.7e-04 | 0.99995 |
| SGD | 6.6e-04 | 5.8e-04 | 3.5e-04 - 1.2e-03 | 0.99988 |
| RMSProp | 1.8e-03 | 1.6e-03 | 6.9e-04 - 4.8e-03 | 0.99944 |
| Momentum | 1.3e-01 | 3.2e-04 | 2.1e-04 - 1.3 | 0.9618 |

**Momentum caveat.** The selected config (lr 0.053, no cap) was best on the 5 tuning seeds
(worst 5.5e-04) but diverged on one of the 10 evaluation seeds (seed 15, error 1.26). The other nine
seeds range from 2.1e-04 to 3.8e-04, comparable to Adam. The mean
is dominated by that one run, so judge it by the median. This is the same
failure mode as Adam's uncapped config in stage 2: without a cap, large-step
configs can look best on few seeds yet be unstable. Results were not re-selected after
seeing evaluation seeds.

## Limits

Ten evaluation seeds, five tuning seeds, 40 trials per method, one system size and batch
size, 250 steps (not converged). SA uses exact energies. Wall times (about 1 s) are
too small to compare. Adam, SA, SGD and momentum (median) overlap in range, so no
ordering among them is established. Only SPRING's gap is large relative to seed spread.
RMSProp is the weakest here. Adam b1/eps and RMSProp eps stay at optax defaults.

---

# History: stages 1 and 2

## Protocol

Hyperparameters are chosen on tuning seeds 101-103 by lowest mean final error;
the chosen configuration is then run on separate seeds 7-11.

- **Stage 1** (`run_comparison.py`): learning rate only, update-norm cap fixed at 0.1.
  [stage1_tune_results.json](stage1_tune_results.json),
  [stage1_final_results.json](stage1_final_results.json), `stage1_final/`.
- **Stage 2** (`tune_and_compare.py`): wider search.
  [stage2_tune_results.json](stage2_tune_results.json) (588 trials, all configs and
  seeds), [stage2_selected.json](stage2_selected.json),
  [stage2_final_results.json](stage2_final_results.json), `stage2_final/` (per-run metrics).

| Method | Searched (tuning seeds only) | Selected |
|---|---|---|
| VMC-SGD | lr {0.03,0.1,0.3,1} x cap {0.03,0.1,0.3,none} | lr 0.1, cap 0.3 |
| Adam | lr {0.003,0.01,0.03,0.1} x cap x b2 {0.9,0.99,0.999} | lr 0.1, cap none, b2 0.999 |
| RMSProp | lr {0.001,0.003,0.01,0.03} x cap x decay {0.9,0.99,0.999} | lr 0.003, cap none, decay 0.999 |
| SPRING | lr {0.03,0.1,0.3} x cap x damping {1e-4,1e-3,1e-2}; mu fixed 0.9 | lr 0.03, cap 0.3, damping 1e-4 |
| SA | 48 random log-uniform draws of T0, Tf, scale0, scale_f | T0 2.4e-3, Tf 7.3e-6, scale 0.099 to 0.0127 |

"cap none" means `--max-norm 1000`. Adam b1, eps, RMSProp eps and momentum stay at optax defaults.

## Stage 2 results (seeds 7-11, final E-E0, J units)

| Method | Mean | Median | Min - max | Fidelity (mean) |
|---|---:|---:|---|---:|
| SPRING | 1.7e-07 | 1.4e-10 | 1.8e-12 - 8.3e-07 | 1.000000 |
| SA (10,000 proposals, best visited) | 4.5e-04 | 5.0e-04 | 3.4e-04 - 5.2e-04 | 0.999948 |
| VMC-SGD | 6.7e-04 | 6.2e-04 | 3.5e-04 - 1.1e-03 | 0.999864 |
| RMSProp | 1.1e-03 | 9.7e-04 | 7.0e-04 - 1.5e-03 | 0.999674 |
| Adam | 2.5e-01 | 1.0e-03 | 2.7e-04 - 1.3 | 0.923101 |

**Adam caveat.** The selected Adam config (lr 0.1, no cap) won the tuning seeds
(mean 2.8e-04, worst 3.4e-04) but diverged on evaluation seed 7 (error 1.3); the
other four seeds give 2.7e-04 to 3.0e-03. The mean is dominated by that one run, so
the median is the fairer summary. Choosing from three seeds rewarded an unstable
setting; the capped lr 0.03 config (stage 1) was robust. The result was not re-selected
after seeing the evaluation seeds.

Stage 1 (lr only, cap 0.1) gave SPRING 3.7e-06, Adam 5.0e-04, SGD 7.1e-04, RMSProp 1.5e-03.

## Limits

Five evaluation seeds and three tuning seeds, one system size, one batch size, a
coarse grid, fixed 250 steps and 10,000 SA proposals. Final energies are not converged.
SA uses exact energies while the others use sampled gradients; wall times (about 1 s) are
too small to compare. SGD, SA and Adam (excluding the diverged run) overlap in
range, so no ordering among them is established; the gap to SPRING is large relative to
seed spread. SPRING damping and other first-order parameters (b1, eps) were
not exhaustively tuned.
