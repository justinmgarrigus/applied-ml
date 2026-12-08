# Run VMC with momentum for Ising

Install per the [shared instructions](../../shared/README.md#install-once-from-the-courserepository-root), then from `Final_proj`:

```bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ising-matplotlib
python Momentum/Ising/training/run.py --n 4 --hidden 3 --batch-size 16 --steps 3 --log-every 1
```

The entry point fixes `--optimizer momentum`. Runs go to new directories under
`Momentum/Ising/results/runs/`; `--output` must not exist. Output files are as for
[VMC](../../VMC/Ising/training/PARAMETERS.md#output-and-evaluation). No resume.
