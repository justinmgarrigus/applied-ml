# Compute request: Ne8 FQHE with floor sampling, MinSR vs SPRING

Requested by Hao Sun (Group 5, MinSR). Everything needed is in this folder; each
job is an independent GPU run followed by an exact (ED) evaluation, and only small
result files need to come back to this branch.

## Why

The group slides show SPRING on Ne8 with Cartesian amplitudes and floor sampling
(a = 1/3) after 102k updates (E - E0 = 0.263 / 0.428 V1 on sampling seeds 71 / 137).
MinSR is SPRING without the carried direction (mu = 0). These runs compare the two
under identical code, settings and seeds, and measure the spread over seeds.

| Variant | Optimizer | Differs from SPRING by |
|---|---|---|
| `spring` | SPRING, mu = 0.9 | (reference: batch 32, lr 0.01, damping 0.01, cap 0.03) |
| `minsr-matched` | MinSR, mu = 0 | memory only |
| `minsr-stepcap` | MinSR, mu = 0, lr 0.1 | memory, and lr raised so MinSR's steps also reach the 0.03 cap (with mu = 0 and lr 0.01 its steps are ~10x shorter) |

## Jobs (priority order)

| Group | Jobs | Updates | What | Required |
|---|---:|---:|---|---|
| A | 2 | 102k | SPRING on the slides' seeds (init 7; sampling 71, 137) | yes |
| B | 4 | 102k | MinSR matched and step-cap on the same seeds | yes |
| C | 15 | 102k | All 3 variants on 5 new (init, sampling) seed pairs | yes |
| D | 300 | 20k | All 3 variants on 100 seeds, for an error histogram | optional |

`python jobs.py` prints the table; `python run_job.py --list` shows done/todo.

## Cost

* One 102k-update job takes about 1 GPU-hour alone on an RTX 4070 Ti SUPER class
  GPU (the group's SPRING run) and ~0.9 h on an RTX 4060 (0.030 s/update measured).
  The whole pipeline is float64, so A100/H100/V100 should be at least as fast.
* Per job: ~0.3 GB GPU memory, ~1.2 GB host RAM, 1-2 CPU cores. Several jobs can share
  a GPU (`--per-gpu`); 3-4 per GPU gave ~1.4x the throughput of one on an 8 GB card.
* A+B+C: 21 jobs, about 21 GPU-hours of single-job time. With 7+ GPUs at 3 jobs each,
  they all run in one round of roughly 2-3 hours. D adds about 60 GPU-hours.

## How to run

```bash
git fetch origin && git checkout minsr/ne8-floor-compute
cd Final_proj/MinSR/experiments/ne8_floor_compute
bash setup.sh                         # extracts source @17622b5, creates .venv (jax[cuda12]==0.9.1)
.venv/bin/python smoke_test.py        # ~5 min; must print "SMOKE TEST PASSED"
.venv/bin/python run_all.py --groups A B C --per-gpu 3            # add --gpus 0,1,... to choose GPUs
.venv/bin/python run_all.py --groups D --per-gpu 3                # optional, after A-C
.venv/bin/python collect.py           # writes results/summary.csv
git add results && git commit -m "Ne8 floor results (groups A-C)" && git push
```

* Rerunning `run_all.py` is safe: finished jobs are skipped and interrupted jobs resume
  from their last checkpoint. Per-job logs are in `logs/`.
* Without a scheduler, a single job is `.venv/bin/python run_job.py --job <name>`
  (set `CUDA_VISIBLE_DEVICES` to pick the GPU).
* `PIPELINE_CHECK_STEPS=400 .venv/bin/python run_all.py --groups A B` dry-runs the
  whole pipeline in a few minutes, writing to `pipeline_check/` (git-ignored).
* Python >= 3.11 (tested 3.12.16); NVIDIA driver supporting CUDA 12 (tested 580).

## What to commit back

Only `results/` (plus `results/summary.csv`). Groups A and B keep initial and final
parameters (~0.8 MB per job); C and D jobs are ~60 KB each. `work/` (checkpoints),
`source/`, `logs/` and `.venv/` are git-ignored and should not be committed.

Per job: `curve.csv` (exact energy, fidelity, effective support and sampler
diagnostics at every saved update), `metrics.json`, `endpoint_diagnostics.json`
(including the L = 0 weight), `mc_metrics.csv`, `input.json`, `run_config.json`,
`training_summary.json`, `environment.json` (GPU, driver, versions, wall time).

## Verification already done (on the requester's machine)

* Fresh clone, `setup.sh` from scratch (73 s), repository unit tests of the floor
  code at 17622b5 (18 passed: floor-weighted fit, optimizer steps, resume).
* `smoke_test.py`: step-0 energy identical and step-200 energies agreeing to 3e-13
  between CPU and GPU; the test tolerance is 1e-4 V1.
* Full dry run of A+B through `run_all.py` and `collect.py`; interrupt-and-resume and
  skip-when-done checked.

Expected: group A should land near the slides' SPRING numbers. The slides do not state
the initialization seed; if A is far from E = 0.263 / 0.428 V1, please say so in the
PR rather than rerunning.
