"""Figures for the report (ICML column width 3.25 in, text width 6.75 in).

optimizers.pdf    Methods: what SGD/momentum/Adam, SR-type (MinSR) and SPRING do with a step (toy problems, not data)
data_drift.pdf    Experiments: the training data move during VMC training (exact, from saved SPRING checkpoints)
fqhe_memory.pdf   Experiments: SPRING vs MinSR from identical weights on Ne = 8 FQHE (exact, mean of two seeds)
ising_median.pdf  Experiments: median exact Ising error of each optimizer over ten test seeds

Usage: python make_report_figures.py [output_dir] [name,name,...]      (needs numpy, matplotlib)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
INK, GRID, CONTOUR = "#222222", "#DDDDDD", "#CFCAC2"
SPRING, MINSR, MINSR_LIGHT = "#BF5700", "#1F5F7A", "#7FA7B8"
SGD, MOM, ADAM = "#7A7A7A", "#7B4FA0", "#3A8D45"
DATA_C, MODEL_C = "#2E9E44", "#C2188B"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
                     "pdf.fonttype": 42})


# ---------------------------------------------------------------- Methods figure (toy problems)
def _quadratic():
    ang = np.deg2rad(30)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return R @ np.diag([1.0, 20.0]) @ R.T


def _paths(H, start, n=10):
    grad = lambda t: H @ t
    out = {}
    t = start.copy(); P = [t.copy()]
    for _ in range(n):
        t = t - 0.085 * grad(t); P.append(t.copy())
    out["sgd"] = np.array(P)
    t = start.copy(); v = np.zeros(2); P = [t.copy()]
    for _ in range(n):
        v = 0.85 * v + grad(t); t = t - 0.008 * v; P.append(t.copy())
    out["mom"] = np.array(P)
    t = start.copy(); m = np.zeros(2); s = np.zeros(2); P = [t.copy()]
    for k in range(1, n + 1):
        g = grad(t); m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g**2
        t = t - 0.3 * (m / (1 - 0.9**k)) / (np.sqrt(s / (1 - 0.999**k)) + 1e-8); P.append(t.copy())
    out["adam"] = np.array(P)
    t = start.copy(); P = [t.copy()]
    for _ in range(3):  # damped natural-gradient (SR) steps with learning rate 0.6: straight toward the fit
        t = t - 0.6 * np.linalg.solve(H + 1e-3 * np.eye(2), grad(t)); P.append(t.copy())
    out["sr"] = np.array(P)
    return out


def _kaczmarz(mu, normals, start, n, lam=1e-3):
    """Each batch: one equation a.t = 0 (a line through the joint solution). Step = argmin |s - mu*s_prev|^2 + fit."""
    t = start.copy(); prev = np.zeros(2); P = [t.copy()]
    for a in normals[:n]:
        u = mu * prev
        step = u + a * (0.0 - a @ (t + u)) / (a @ a + lam)
        t = t + step; prev = step; P.append(t.copy())
    return np.array(P)


def optimizers():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.25), gridspec_kw={"wspace": 0.12})
    # (a) one curved loss: gradient methods vs solving the fit
    H = _quadratic(); start = np.array([-3.0, 1.2])
    gx, gy = np.meshgrid(np.linspace(-3.6, 1.4, 300), np.linspace(-2.9, 1.9, 300))
    Z = 0.5 * (H[0, 0] * gx**2 + 2 * H[0, 1] * gx * gy + H[1, 1] * gy**2)
    ax1.contour(gx, gy, Z, levels=[0.25, 1, 2.5, 5, 9, 15, 24], colors=CONTOUR, linewidths=0.6)
    P = _paths(H, start)
    for key, color, lw, label, xy in (("sgd", SGD, 0.8, "SGD", (-0.2, -2.6)),
                                      ("mom", MOM, 0.8, "Momentum", (-2.75, -1.2)),
                                      ("adam", ADAM, 0.8, "Adam", (-0.25, -0.7))):
        ax1.plot(P[key][:, 0], P[key][:, 1], color=color, lw=lw, marker="o", ms=2.0, zorder=3)
        ax1.text(*xy, label, color=color, fontsize=7.5, ha="center")
    ax1.plot(P["sr"][:, 0], P["sr"][:, 1], color=MINSR, lw=1.8, marker="o", ms=2.6, zorder=4)
    ax1.text(-1.45, 0.78, "SR / MinSR", color=MINSR, fontsize=7.5, ha="center", fontweight="bold")
    ax1.scatter([start[0]], [start[1]], s=14, color=INK, zorder=5)
    ax1.text(start[0] - 0.1, start[1] - 0.38, "start", fontsize=7, ha="center")
    ax1.scatter([0], [0], marker="*", s=70, color=INK, zorder=5)
    ax1.text(0.15, 0.12, "minimum", fontsize=7)
    ax1.set_xlim(-3.6, 1.4); ax1.set_ylim(-2.9, 1.9)
    ax1.set_xlabel("parameter 1"); ax1.set_ylabel("parameter 2", labelpad=1)
    ax1.set_title("(a) one loss surface", fontsize=7.5, loc="left", pad=2)
    # (b) a small batch constrains one direction; memory carries the rest.
    # Batches are random lines through the joint solution; the drawn sequence is the one whose
    # SPRING/MinSR distance ratio after N_B steps is the median over 500 random sequences (not hand-picked).
    N_B, s0 = 16, np.array([-4.2, 0.6])
    def batch_normals(seed):
        ang = np.deg2rad(np.random.default_rng(seed).uniform(75, 105, N_B))
        return np.stack([np.cos(ang), np.sin(ang)], 1)
    ratio = np.array([np.linalg.norm(_kaczmarz(0.7, batch_normals(k), s0, N_B)[-1])
                      / np.linalg.norm(_kaczmarz(0.0, batch_normals(k), s0, N_B)[-1]) for k in range(500)])
    normals = batch_normals(int(np.argmin(np.abs(ratio - np.median(ratio)))))
    xs = np.linspace(-4.6, 1.2, 2)
    for a in normals:
        ax2.plot(xs, -a[0] * xs / a[1], color=CONTOUR, lw=0.5, zorder=1)
    for mu, color, label, xy in ((0.0, MINSR, "MinSR: fit this batch only", (-0.75, -1.3)),
                                 (0.7, SPRING, "SPRING: fit this batch,\nkeep part of the last step", (-1.2, 0.95))):
        P2 = _kaczmarz(mu, normals, s0, N_B)
        ax2.plot(P2[:, 0], P2[:, 1], color=color, lw=1.1, marker="o", ms=2.2, zorder=3)
        ax2.text(*xy, label, color=color, fontsize=7.5, ha="center", fontweight="bold", linespacing=1.0)
    ax2.scatter([s0[0]], [s0[1]], s=14, color=INK, zorder=5)
    ax2.text(s0[0], s0[1] + 0.17, "start", fontsize=7, ha="center")
    ax2.scatter([0], [0], marker="*", s=70, color=INK, zorder=5)
    ax2.text(0.1, -0.42, "fits every\nbatch", fontsize=7, linespacing=1.0)
    ax2.text(-4.5, -1.5, "each gray line: what one\nmini-batch pins down", fontsize=7, color="#777777", linespacing=1.0)
    print("toy (b): median SPRING/MinSR distance ratio after", N_B, "steps:", round(float(np.median(ratio)), 2),
          "; SPRING closer in", f"{100 * (ratio < 1).mean():.0f}% of 500 sequences")
    ax2.set_xlim(-4.6, 1.2); ax2.set_ylim(-1.7, 1.4)
    ax2.set_xlabel("parameter 1")
    ax2.set_title("(b) many small batches", fontsize=7.5, loc="left", pad=2)
    for ax in (ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#BBBBBB")
    fig.savefig(OUT / "optimizers.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- Experiments: data drift (exact, from checkpoints)
def data_drift():
    runs = json.loads((HERE / "data_drift.json").read_text())
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    for rows in runs.values():
        x = [r["step"] / 1000 for r in rows]
        ax.plot(x, [r["tv_q_q0"] for r in rows], color=DATA_C, lw=1.1)
        ax.plot(x, [r["infidelity"] for r in rows], color=MODEL_C, lw=1.1)
    ax.axhline(0, color="#888888", lw=1.0, ls=(0, (4, 2)))
    ax.text(3, 0.43, "training data:\nchange since the start", color=DATA_C, fontsize=7.5, ha="left", va="bottom", linespacing=1.0)
    ax.text(30, 0.86, "model: distance to the exact answer", color=MODEL_C, fontsize=7.5, ha="left")
    ax.text(101, 0.04, "supervised learning: fixed dataset, no change", color="#666666", fontsize=7, ha="right")
    ax.set_xlim(0, 102); ax.set_ylim(-0.03, 1.02)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25k", "50k", "75k", "100k"])
    ax.set_xlabel("Training updates"); ax.set_ylabel("Distance (0 = identical)")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "data_drift.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- Experiments: memory ablation (exact)
def _curve(run):
    with open(DATA / f"ne8_floor/runs/{run}/curve.csv") as stream:
        rows = list(csv.DictReader(stream))
    return [int(r["step"]) / 1000 for r in rows], [float(r["energy"]) for r in rows]


# Line colors and styles copied from figures/ising_convergence.pdf, so a method looks the same in every figure.
METHOD_STYLE = {
    "SPRING": ("#987400", (0, (1, 1.2))),
    "MinSR": ("#333C4E", (0, (6, 1.5, 1, 1.5))),
    "SGD": ("#7650A1", (0, (7, 3))),
    "SGD + momentum": ("#C52B64", (0, (4, 1.5, 1, 1.5, 1, 1.5))),
    "Adam": ("#1964A0", "-"),
    "RMSProp": ("#14816E", (0, (4, 2))),
    "Simulated annealing": ("#BB4B16", (0, (6, 2, 1, 2))),
}
LEGEND = dict(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=7.5,
              handlelength=2.6, columnspacing=1.2, borderaxespad=0)


def fqhe_memory():
    """One line per method: mean exact error of the two sampling seeds (71, 137)."""
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    for label, prefix, color, ls in (("SPRING", "spring", *METHOD_STYLE["SPRING"]),
                                     ("MinSR", "minsr-matched", *METHOD_STYLE["MinSR"]),
                                     ("MinSR, 10\u00d7 learning rate", "minsr-stepcap", "#8A93A6", (0, (4, 2)))):
        curves = [_curve(f"{prefix}-i7-s{seed}") for seed in (71, 137)]
        x = curves[0][0]
        assert x == curves[1][0]
        ax.plot(x, np.mean([c[1] for c in curves], axis=0), color=color, ls=ls, lw=1.3, label=label)
    ax.set_yscale("log"); ax.set_ylim(0.2, 10); ax.set_xlim(0, 102)
    ax.set_yticks([0.2, 0.5, 1, 2, 5]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25k", "50k", "75k", "100k"])
    ax.set_xlabel("Training updates"); ax.set_ylabel(r"Exact energy error ($V_1$)")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(**LEGEND)
    fig.savefig(OUT / "fqhe_memory.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def ising_median():
    """Median exact error over the ten Ising test seeds, from ../ising_summary.csv."""
    with open(DATA / "ising_summary.csv") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: float(r["median_error_J"]))
    names = [r["method"].replace("momentum", "momentum") for r in rows]
    values = [float(r["median_error_J"]) for r in rows]
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    y = np.arange(len(rows))[::-1]
    for yi, name, v in zip(y, names, values):
        color = METHOD_STYLE[name][0]
        ax.barh(yi, v, left=1e-9, height=0.62, color=color,
                hatch="////" if name == "Simulated annealing" else None, edgecolor="white", lw=0)
        exp = int(np.floor(np.log10(v))); man = v / 10 ** exp
        ax.text(v * 1.4, yi, rf"${man:.1f}\times10^{{{exp}}}$", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlim(1e-9, 1)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Median exact energy error $(E-E_0)/J$")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(OUT / "ising_median.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else ["optimizers", "data_drift", "fqhe_memory", "ising_median"]
    for name in which:
        globals()[name]()
        print("wrote", OUT / f"{name}.pdf")
