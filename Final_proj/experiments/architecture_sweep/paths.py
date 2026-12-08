"""Locations used by the experiment and analysis scripts (no machine-specific paths).

Repository locations are derived from this file's position in the checkout. Run data (checkpoints,
curves, logs, exported CSVs and figures) lives outside the repository in one directory:

  APPLIED_ML_RUNS    run-data directory; default: a folder named "applied-ml-runs" next to the
                     repository checkout
  APPLIED_ML_PYTHON  interpreter used for launched jobs; default: the interpreter running the script
"""
import os
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent              # Final_proj/experiments/architecture_sweep
PROJECT = EXPERIMENT.parents[1]                           # Final_proj
REPO = PROJECT.parent                                     # repository root
SHARED = PROJECT / 'shared'
JAQMC = SHARED / 'vendor/jaqmc_spring/src'
FQHE_REFERENCE = PROJECT / 'benchmarks/fqhe/references/ne8'
ISING_COMPARISON = PROJECT / 'benchmarks/ising/optimizer_comparison'
RUNS = Path(os.environ.get('APPLIED_ML_RUNS', REPO.parent / 'applied-ml-runs')).expanduser().resolve()
PYTHON = os.environ.get('APPLIED_ML_PYTHON', sys.executable)

# Run-data subdirectories.
SWEEP_5K = RUNS / 'architecture-sweep'          # stage 1 (sweep.py)
LONG_SWEEP = RUNS / 'long-sweep'                # stage 2 and production (long_sweep.py)
REPORT = RUNS / 'report-data'                   # queue_runner.py jobs, exports and figures
EXTRA = REPORT / 'extra-optimizers'             # momentum / RMSProp / simulated annealing
ISING = RUNS / 'ising-e2'                       # Ising protocol (ising/e2*.py)
REPLICATION = RUNS / 'replication'              # reruns of the presentation's SPRING runs (floor / Born)
