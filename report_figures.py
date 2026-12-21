"""Two extra figures for final_report.pdf.

Reads ONLY saved files (results/eval_per_seed.csv, results/optimal_Q.npy,
results/qtables/*.npy). It trains nothing and changes no result.

    uv run python report_figures.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env import encode

ACTIONS = ["DIG", "HIDE", "TALK", "SACK"]
AGENTS = ["Random", "AlwaysDig", "Heuristic", "Q-learning", "SARSA",
          "Expected SARSA", "Double Q-learning", "Optimal"]
COLOR = {"base": "#CF6F2B", "learn": "#0F8A76", "opt": "#16194F"}


def kind(name):
    if name == "Optimal":
        return "opt"
    return "learn" if name in AGENTS[3:7] else "base"


# ---------------------------------------------------------------------------
# Figure A: test return of every agent, one dot per seed, bar = mean
# ---------------------------------------------------------------------------
returns = {a: [] for a in AGENTS}
with open("results/eval_per_seed.csv") as f:
    for row in csv.DictReader(f):
        returns[row["agent"]].append(float(row["return"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                               gridspec_kw={"width_ratios": [1.15, 1]})
for i, a in enumerate(AGENTS):
    r = np.array(returns[a])
    ax1.bar(i, r.mean(), color=COLOR[kind(a)], width=0.7)
    ax1.text(i, max(r.mean(), 0) + 3, f"{r.mean():.1f}", ha="center", fontsize=9)
ax1.axhline(0, color="black", lw=0.8)
ax1.set_xticks(range(len(AGENTS)))
ax1.set_xticklabels([a.replace(" ", "\n", 1) for a in AGENTS], fontsize=8.5, rotation=30)
ax1.set_ylabel("test return (mean of 5 seeds)")
ax1.set_title("All agents (bar = mean over the 5 seeds)", fontsize=10)
ax1.set_ylim(-45, 100)

# zoom: the top 6 agents, every seed is one dot
top = AGENTS[2:]
rng = np.random.default_rng(0)          # only to spread the dots sideways
for i, a in enumerate(top):
    r = np.array(returns[a])
    ax2.scatter(i + rng.uniform(-0.12, 0.12, len(r)), r, s=28,
                color=COLOR[kind(a)], zorder=3)
    ax2.errorbar(i + 0.3, r.mean(), yerr=r.std(ddof=1), fmt="_", color="black",
                 capsize=4, ms=14)
ax2.set_xticks(range(len(top)))
ax2.set_xticklabels([a.replace(" ", "\n", 1) for a in top], fontsize=8.5)
ax2.set_ylabel("test return of ONE seed")
ax2.set_title("Zoom: each dot = one seed (1000 test games)\nblack bar = mean ± std over the 5 dots",
              fontsize=10)
ax2.set_ylim(79, 90.5)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("results/A_seeds.png", dpi=170)
print("saved results/A_seeds.png")

# ---------------------------------------------------------------------------
# Figure B: true values Q* vs learned values in two important states
# ---------------------------------------------------------------------------
Qstar = np.load("results/optimal_Q.npy")
Qdq2 = np.load("results/qtables/Double_Q-learning_seed2.npy")

s1 = encode((5, 0, 0, 0, 0, 0))   # tunnel 5, guard far, nothing learned, day
s2 = encode((9, 1, 2, 0, 0, 1))   # tunnel 9, guard near, suspicion 2, night

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(4)

v = Qstar[s1]
bars = ax1.bar(x, v, color=["#0F8A76" if a == "DIG" else "#9DB3AA" for a in ACTIONS])
for xi, val in zip(x, v):
    ax1.text(xi, val + 0.15, f"{val:.2f}", ha="center", fontsize=9)
ax1.set_ylim(87, 92)
ax1.set_title("Tunnel 5, guard far, Faria not met, day\n"
              "rule says TALK; all 20 learned tables say DIG", fontsize=10)
ax1.set_ylabel("true value Q* (exact)")

w = 0.38
ax2.bar(x - w / 2, Qstar[s2], w, color="#0F8A76", label="true value Q*")
ax2.bar(x + w / 2, Qdq2[s2], w, color="#CF6F2B", label="Double Q, seed 2 (learned)")
for xi in x:
    ax2.text(xi - w / 2, Qstar[s2][xi] + 1.5, f"{Qstar[s2][xi]:.0f}", ha="center", fontsize=8.5)
    ax2.text(xi + w / 2, Qdq2[s2][xi] + 1.5, f"{Qdq2[s2][xi]:.0f}", ha="center", fontsize=8.5)
ax2.set_ylim(0, 128)
ax2.set_title("Tunnel 9, guard NEAR, suspicion 2, night (a failure state)\n"
              "truth: wait (96); the agent believes DIG is best (91)", fontsize=10)
ax2.legend(fontsize=8.5, loc="upper center", ncol=2, frameon=False)
for ax in (ax1, ax2):
    ax.set_xticks(x)
    ax.set_xticklabels(ACTIONS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("results/B_key_states.png", dpi=170)
print("saved results/B_key_states.png")
