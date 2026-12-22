"""Figure for the DQN section of final_report: DQN's training curve next to
the four tabular learners (mean ± std over 5 seeds). Reads saved files only.

    uv run python dqn_figure.py   ->  results/final_dqn.png
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plots

curves = dict(np.load("results/curves.npz"))
dqn = np.load("results/dqn_curves.npz")["returns"]
summary = plots.load_summary()
opt = summary["Optimal"]["return_mean"]

fig, ax = plt.subplots(figsize=(9, 4.4))
x = np.arange(1, dqn.shape[1] + 1)
for name, color in plots.LEARNER_COLORS.items():
    plots.band(ax, x, [plots.moving_average(r) for r in curves[f"{name}|returns"]], color, name,
               plots.RETURN_RANGE)
plots.band(ax, x, [plots.moving_average(r) for r in dqn], "#c0392b", "DQN (neural network)",
           plots.RETURN_RANGE)
ax.axhline(opt, color="black", ls=":", lw=1.6)
ax.text(x[-1] * 1.01, opt, f"Optimal {opt:.1f}", va="center", fontsize=8)
ax.set_ylim(-70, 100); ax.set_xlim(0, x[-1])
ax.set_xlabel("training episode"); ax.set_ylabel(f"return (moving average, {plots.WINDOW} episodes)")
ax.set_title("Training curves: DQN vs the four tables (mean ± std over 5 seeds, ε-greedy training)",
             fontsize=10)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.savefig("results/final_dqn.png", dpi=150, bbox_inches="tight")
print("saved results/final_dqn.png")
