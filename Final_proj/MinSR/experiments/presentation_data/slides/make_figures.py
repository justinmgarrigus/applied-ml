"""Figures on the MinSR slides.

ising_gain.png   slide 13, left       schematic.png    slide 13, right
fqhe_same.png    slide 14             fqhe_curves.png  backup "Does MinSR just need a larger learning rate?"
"""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
EXP = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#333E48", "#6B7780", "#E6E2DC"
SPRING, MINSR, MINSR_LIGHT, GRAY, GRAY_DARK = "#BF5700", "#1F5F7A", "#7FA7B8", "#9AA3AA", "#5F6B73"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#C8C2B8",
                     "axes.linewidth": 0.8, "savefig.dpi": 300, "mathtext.default": "regular"})



def sci(x):
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"{mantissa}$\times10^{{{int(exponent)}}}$"


def ising_gain():
    """Median (dot) and best-to-worst seed (line) for SGD, Adam, MinSR, SPRING; brackets show the two gains."""
    yim = json.loads((EXP / "ising_stage3/results/yiming_stage3_final_results.json").read_text())
    mins = json.loads((EXP / "ising_stage3/results/minsr_final_results.json").read_text())
    pick = lambda m: [r["final_error"] for r in yim if r["method"] == m]
    data = [("SGD", GRAY, pick("sgd")), ("Adam", GRAY_DARK, pick("adam")),
            ("MinSR", MINSR, [r["final_error"] for r in mins]), ("SPRING", SPRING, pick("spring"))]
    fig, ax = plt.subplots(figsize=(6.2, 2.75))
    med = {}
    for row, (name, color, values) in enumerate(data):
        y = 3 - row
        lo, hi, m = min(values), max(values), st.median(values)
        med[name] = m
        ax.plot([lo, hi], [y, y], color=color, lw=2.4, solid_capstyle="round")
        ax.scatter([m], [y], s=100, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(m, y + 0.3, sci(m), va="bottom", ha="center", fontsize=9.5, color=INK)
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([d[0] for d in data], fontsize=12)
    ax.tick_params(axis="y", length=0)
    for label, (_, color, _) in zip(ax.get_yticklabels(), data):
        label.set_color(color); label.set_fontweight("bold")
    ax.set_xscale("log"); ax.set_xlim(3e-12, 1e2); ax.set_ylim(-0.5, 4.0)
    # brackets in the right margin: gain from solving for the step, then from memory
    for (y0, y1, text) in ((2, 1, "~1000× lower:\nsolve for the step"), (1, 0, "~10× lower:\nadd memory")):
        x = 2e-2
        ax.plot([x, x * 1.6, x * 1.6, x], [y0 - 0.08, y0 - 0.08, y1 + 0.08, y1 + 0.08], color=INK, lw=1.0)
        ax.text(x * 2.4, (y0 + y1) / 2, text, va="center", ha="left", fontsize=9.5, color=INK, linespacing=1.15)
    ax.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Final energy error (log scale) — lower is better", fontsize=10.5)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [Line2D([], [], marker="o", color=INK, lw=0, markersize=8, label="median of 10 test seeds"),
               Line2D([], [], color=INK, lw=2.4, label="range: best to worst seed")]
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=9.5,
              bbox_to_anchor=(0.0, 1.1), handlelength=1.6, columnspacing=1.2)
    fig.savefig(FIG / "ising_gain.png", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return med


def fqhe_curves():
    """Same-settings comparison first (MinSR solid vs SPRING points); 10x-lr MinSR as a lighter check."""
    curves = json.loads((EXP / "ne8_floor/analysis/partial_curves.json").read_text())
    fig, ax = plt.subplots(figsize=(5.0, 2.75))
    style = {"matched": (MINSR, "-", 2.2), "stepcap": (MINSR_LIGHT, (0, (4, 2)), 1.8)}
    finals = {"matched": [], "stepcap": []}
    for key, rows in curves.items():
        variant = key.split("-")[0]
        color, ls, lw = style[variant]
        ax.plot([r["step"] / 1000 for r in rows], [r["energy"] for r in rows], color=color, ls=ls, lw=lw)
        finals[variant].append(rows[-1]["energy"])
    for x, ys in ((12, (1.06, 1.17)), (102, (0.263, 0.428))):
        ax.scatter([x] * 2, ys, marker="o", s=60, color=SPRING, zorder=5, edgecolor="white", linewidth=1)
    for variant, color in (("matched", MINSR), ("stepcap", MINSR_LIGHT)):
        lo, hi = sorted(finals[variant])
        ax.text(105, (lo * hi) ** 0.5, f"{lo:.2f}–{hi:.2f}", va="center", fontsize=9.5, color=INK)
    ax.text(105, (0.263 * 0.428) ** 0.5, "0.26–0.43", va="center", fontsize=9.5, color=SPRING, fontweight="bold")
    ax.set_yscale("log"); ax.set_ylim(0.18, 14); ax.set_xlim(0, 124)
    ax.set_yticks([0.2, 0.5, 1, 2, 5]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticklabels(["0", "20k", "40k", "60k", "80k", "100k"])
    ax.set_xlabel("Training updates")
    ax.set_ylabel("Energy error (log scale)\nlower is better, 0 = exact", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=MINSR, lw=2.2, label="MinSR, same settings as SPRING"),
               Line2D([], [], color=SPRING, marker="o", lw=0, markersize=8, label="SPRING (at 12k and 102k)"),
               Line2D([], [], color=MINSR_LIGHT, lw=1.8, ls=(0, (4, 2)), label="check: MinSR with 10× lr")]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95,
              fontsize=9.2, handlelength=2.2, borderaxespad=0.2, title="2 seeds each, lr 0.01 unless noted",
              title_fontsize=8.8)
    fig.savefig(FIG / "fqhe_curves.png", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def schematic():
    """Linear regression picture: gradient steps with one learning rate vs solving least squares in one step."""
    import numpy as np
    ang = np.deg2rad(32)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    H = R @ np.diag([1.0, 14.0]) @ R.T           # one flat and one steep direction, mixed across both weights
    x_star = np.array([0.0, 0.0])
    f = lambda p: 0.5 * p @ H @ p
    fig, ax = plt.subplots(figsize=(3.0, 2.15))
    gx, gy = np.meshgrid(np.linspace(-3.4, 1.7, 300), np.linspace(-2.0, 1.1, 300))
    Z = 0.5 * (H[0, 0] * gx**2 + 2 * H[0, 1] * gx * gy + H[1, 1] * gy**2)
    ax.contour(gx, gy, Z, levels=[0.3, 1.2, 3, 6, 11, 18], colors="#C8C2B8", linewidths=0.9)
    start = np.array([-2.9, 0.35])
    lr = 0.1
    path = [start]
    for _ in range(12):
        p = path[-1]
        path.append(p - lr * (H @ p))
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=GRAY_DARK, lw=1.5, marker="o", markersize=3.2, zorder=3)
    ax.annotate("", xy=x_star + (start - x_star) * 0.05, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=MINSR, lw=2.4, mutation_scale=14), zorder=4)
    ax.scatter([0], [0], marker="*", s=150, color=SPRING, zorder=5, edgecolor="white", linewidth=0.6)
    ax.scatter([start[0]], [start[1]], s=30, color=INK, zorder=5)
    ax.text(start[0] - 0.05, start[1] + 0.22, "start", fontsize=10, color=INK, ha="center")
    ax.text(0.15, -0.38, "best fit", fontsize=10, color=SPRING, ha="left")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("weight 1", fontsize=10); ax.set_ylabel("weight 2", fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-3.3, 1.6); ax.set_ylim(-1.95, 1.0)
    handles = [Line2D([], [], color=GRAY_DARK, lw=1.5, marker="o", markersize=3.2,
                      label="SGD: gradient steps, one learning rate"),
               Line2D([], [], color=MINSR, lw=2.4, label="MinSR: solve least squares, one step")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False,
              fontsize=10.5, handlelength=1.6)
    fig.savefig(FIG / "schematic.png", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print("loss after 12 gradient steps / start:", f(path[-1]) / f(start))


def fqhe_same_settings():
    """Only the same-settings comparison: MinSR (no memory) vs SPRING (memory)."""
    curves = json.loads((EXP / "ne8_floor/analysis/partial_curves.json").read_text())
    fig, ax = plt.subplots(figsize=(5.0, 2.75))
    finals = []
    for key, rows in curves.items():
        if not key.startswith("matched"):
            continue
        ax.plot([r["step"] / 1000 for r in rows], [r["energy"] for r in rows], color=MINSR, lw=2.2)
        finals.append(rows[-1]["energy"])
    for x, ys in ((12, (1.06, 1.17)), (102, (0.263, 0.428))):
        ax.scatter([x] * 2, ys, marker="o", s=60, color=SPRING, zorder=5, edgecolor="white", linewidth=1)
    lo, hi = sorted(finals)
    ax.text(105, (lo * hi) ** 0.5, f"{lo:.2f}–{hi:.2f}", va="center", fontsize=9.5, color=MINSR, fontweight="bold")
    ax.text(105, (0.263 * 0.428) ** 0.5, "0.26–0.43", va="center", fontsize=9.5, color=SPRING, fontweight="bold")
    ax.set_yscale("log"); ax.set_ylim(0.18, 14); ax.set_xlim(0, 124)
    ax.set_yticks([0.2, 0.5, 1, 2, 5]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticklabels(["0", "20k", "40k", "60k", "80k", "100k"])
    ax.set_xlabel("Training updates")
    ax.set_ylabel("Energy error (log scale)\nlower is better, 0 = exact", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=MINSR, lw=2.2, label="MinSR: no memory"),
               Line2D([], [], color=SPRING, marker="o", lw=0, markersize=8, label="SPRING: memory (at 12k and 102k)")]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95,
              fontsize=9.5, handlelength=2.2, borderaxespad=0.2, title="same settings, 2 seeds each", title_fontsize=9)
    fig.savefig(FIG / "fqhe_same.png", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    print(ising_gain()); fqhe_curves(); schematic(); fqhe_same_settings()
