"""Plot exact Ising energy errors from the bundled seven-method trajectories."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
out = root / "ising_convergence.pdf"
methods = [
    ("spring", "SPRING", "#987400", ":"),
    ("minsr", "MinSR", "#333c4e", (0, (8, 2, 2, 2))),
    ("sgd", "SGD", "#7650a1", (0, (7, 3))),
    ("momentum", "SGD + Momentum", "#c52b64", (0, (5, 2, 1, 2, 1, 2))),
    ("adam", "Adam", "#1964a0", "-"),
    ("rmsprop", "RMSProp", "#14816e", "--"),
    ("sa", "Simulated annealing", "#bb4b16", "-."),
]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 8.0, "axes.linewidth": .75,
    "xtick.labelsize": 7.25, "ytick.labelsize": 7.25,
    "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(3.25, 2.72))
fig.subplots_adjust(left=.212, right=.947, top=.765, bottom=.159)

with np.load(root / "ising_convergence_data.npz", allow_pickle=False) as series:
    steps = series["steps"]
    for key, label, color, style in methods:
        values = np.maximum(series[key], 1e-14)
        ax.fill_between(steps, values.min(axis=0), values.max(axis=0),
                        color=color, alpha=.10, lw=0)
        ax.plot(steps, np.median(values, axis=0), label=label, color=color,
                linestyle=style, lw=1.02)
ax.set(yscale="log", xlim=(0, 1000), xticks=[0,250,500,750,1000],
       xlabel="Optimization step", ylabel=r"Exact energy error $(E-E_0)/J$",
       ylim=(2e-15, 4), yticks=10.0**np.arange(-14, 1, 2))
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y", color="#dce2e8", lw=.7)
ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.555, .997),
           ncol=2, fontsize=7.25, frameon=False, handlelength=2.6,
           handletextpad=.45, columnspacing=.9, labelspacing=.35)
fig.savefig(out)
