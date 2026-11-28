"""Portable launcher and exact evaluator (no machine-specific paths).

Training calls the repository's own MinSR/SPRING entry points from commit
17622b5 (the last commit with floor sampling: Metropolis target |u|^2 + a with
importance weights 1/(|u|^2 + a)). `setup.sh` extracts that commit into ./source.
Evaluation rebuilds u_theta(n) on the full Ne8 Lz=0 sector and compares with ED.
"""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE_COMMIT = "17622b57309bfb50ac7b28914d9c1256deeee1e1"
PROJECT = HERE / "source/Final_proj"
ENTRY = {"minsr": PROJECT / "MinSR/FQHE/training/run.py", "spring": PROJECT / "SPRING/FQHE/training/run.py"}
TARGET = 0.01
FLUX = {4: 9, 6: 15, 8: 21}

# Fixed physics/model/sampling settings (identical to SPRING's ne8_cartesian.json at 17622b5).
BASE = dict(two_lz=0, v3=0.0, variant="mlp", readout="legacy_additive", amplitude_map="cartesian",
            sampling_floor=1.0 / 3.0, width=64, layers=6, source=None, sweeps=2, burn_sweeps=50,
            refresh_every=25, pair_chunk=2, native_threads=1, max_runtime_seconds=None)


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_source():
    marker = PROJECT.parent / "COMMIT"
    if not marker.is_file() or marker.read_text().strip() != SOURCE_COMMIT:
        raise SystemExit("source/ missing or wrong commit: run `bash setup.sh` first")


def make_config(job, device):
    """Training configuration for one job from jobs.py."""
    steps, every = job["steps"], job["every"]
    config = dict(BASE, method=job["method"], ne=8, flux=FLUX[8], init_seed=job["init_seed"], seed=job["seed"],
                  steps=steps, checkpoint_every=every, log_every=every, keep_checkpoints=steps // every + 1,
                  cpus=2, backend="auto" if device == "gpu" else "cpu")
    config.update(job["settings"])
    return config


def train(job_dir, config, device):
    """Run one training job; resume an interrupted one with identical settings."""
    job_dir = Path(job_dir)
    checkpoints = job_dir / "train/checkpoints"
    resume = checkpoints.is_dir() and any(checkpoints.glob("step_*.npz"))
    if resume:
        if read_json(job_dir / "input.json") != json.loads(json.dumps(config)):
            raise SystemExit(f"{job_dir}: settings changed; delete the directory to restart")
    else:
        if job_dir.exists():                      # crashed before the first checkpoint
            import shutil
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True)
        write_json(job_dir / "input.json", config)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
    env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # several jobs can share one GPU
    command = [sys.executable, str(ENTRY[config["method"]]), "--config", str(job_dir / "input.json"),
               "--output", str(job_dir / "train")] + (["--resume"] if resume else [])
    started = perf_counter()
    with (job_dir / "train.log").open("a" if resume else "w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
    wall = perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"training exited {result.returncode}; see {job_dir / 'train.log'}")
    summary = read_json(job_dir / "train/training_summary.json")
    runtime = read_json(job_dir / "train/run_config.json")
    assert summary["status"] == "completed" and summary["completed_steps"] == config["steps"], summary
    if device == "gpu" and "cuda" not in runtime["device"].lower():
        raise RuntimeError(f"expected a CUDA device, got {runtime['device']}")
    process = dict(wall_seconds_this_launch=wall, resumed=resume,
                   peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
    write_json(job_dir / "process.json", process)
    return summary, runtime["device"]


class Evaluator:
    """Exact evaluation of every saved checkpoint against the Ne8 ED reference."""

    def __init__(self, ne=8):
        sys.path[:0] = [str(PROJECT / "shared"), str(PROJECT / "shared/vendor/jaqmc_spring/src")]
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from fqh_spring import model
        from fqh_spring.cartesian import make_amplitude
        from fqh_spring.evaluate import read_parameters, state_diagnostics
        from fqh_spring.references import load_reference
        self.jax, self.jnp, self.model = jax, jnp, model
        self.make_amplitude, self.read_parameters = make_amplitude, read_parameters
        self.state_diagnostics = state_diagnostics
        self.data = load_reference(PROJECT / f"benchmarks/fqhe/references/ne{ne}")
        values = np.sort(self.data["eigenvalues"])
        self.e0, self.gap = float(values[0]), float(values[1] - values[0])
        self.occupations = jnp.asarray(self.data["occupations"])
        self.ne = ne

    def psi(self, params, anchor):
        jnp = self.jnp
        params = {k: jnp.asarray(v) for k, v in params.items()}
        anchor = {k: jnp.asarray(v) for k, v in anchor.items()}
        amplitude = self.jax.vmap(self.make_amplitude(anchor), in_axes=(None, 0))
        values = np.asarray(amplitude(params, self.occupations))
        assert np.isfinite(values).all()
        return values / np.linalg.norm(values)

    def run(self, job_dir, angular_final=True):
        job_dir = Path(job_dir)
        trained = job_dir / "train"
        config = read_json(job_dir / "input.json")
        meta = self.data["metadata"]
        assert all(config[key] == meta[key] for key in ("ne", "flux", "two_lz", "v3"))
        run_config = read_json(trained / "run_config.json")
        assert run_config["configuration"].get("amplitude_map") == "cartesian"
        anchor_path = trained / "initial_parameters.npz"
        anchor = self.read_parameters(anchor_path)
        assert file_hash(anchor_path) == run_config["frozen_anchor_sha256"]
        with (trained / "metrics.csv").open(newline="") as stream:
            mc_rows = {int(row["step"]): row for row in csv.DictReader(stream)}
        checkpoints = sorted((trained / "checkpoints").glob("step_*.npz"))
        H = self.data["H"]
        gs = self.data["eigenvectors"][:, np.argsort(self.data["eigenvalues"])[0]]
        rows, eval_seconds = [], 0.0
        for checkpoint in checkpoints:
            started = perf_counter()
            step = int(checkpoint.stem.split("_")[1])
            psi = self.psi(self.read_parameters(checkpoint), anchor)
            energy = float(np.vdot(psi, H @ psi).real)
            fidelity = float(abs(np.vdot(gs, psi)) ** 2)
            prob = np.abs(psi) ** 2
            residual = H @ psi - energy * psi
            eval_seconds += perf_counter() - started
            mc = mc_rows.get(step, {})

            def number(key):
                return float(mc[key]) if mc.get(key) not in (None, "") else None

            error = energy - self.e0
            rows.append(dict(step=step, training_seconds=number("training_seconds") or 0.0,
                             energy=energy, energy_error=error, gap_ratio=error / self.gap, fidelity=fidelity,
                             variance=float(np.vdot(residual, residual).real),
                             effective_support=float(1.0 / np.sum(prob ** 2)),
                             mc_energy=number("energy_estimate"), acceptance=number("acceptance"),
                             importance_ess=number("importance_ess"), cap_active=number("cap_active"),
                             update_norm=number("update_norm"),
                             distinct_configurations=number("distinct_configurations")))
        final_psi = self.psi(self.read_parameters(checkpoints[-1]), anchor)
        diagnostics = self.state_diagnostics(final_psi, self.data, angular=angular_final)
        diagnostics.pop("orbital_occupations", None)
        assert abs(diagnostics["ground_state_fidelity"] - rows[-1]["fidelity"]) < 1e-9
        assert abs(diagnostics["exact_variational_energy_V1"] - rows[-1]["energy"]) < 1e-9
        summary = read_json(trained / "training_summary.json")
        hit = next((row for row in rows if row["gap_ratio"] <= TARGET), None)
        best = min(rows, key=lambda row: row["energy"])
        result = dict(config=config, device=run_config.get("device"), e0=self.e0, gap=self.gap, target=TARGET,
                      target_step=hit["step"] if hit else None,
                      training_seconds=summary["training_seconds"],
                      compilation_seconds=summary.get("current_launch_compile_seconds"),
                      evaluation_seconds=eval_seconds, initial_parameters_sha256=file_hash(anchor_path),
                      final_L0_probability=diagnostics.get("exact_L0_probability"),
                      best_step=best["step"], best_energy=best["energy"], best_fidelity=best["fidelity"],
                      initial=rows[0], final=rows[-1])
        return rows, diagnostics, result
