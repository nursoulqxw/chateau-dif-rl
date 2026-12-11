"""
Make all figures from the saved results (run train.py first).

    uv run python plots.py

Figures saved to results/:
    1_learning_curves.png   training return (moving avg 500) of the 3 learners,
                            with the greedy evaluation return of the baselines
                            and of the optimal policy as horizontal lines
    2_policy_agreement.png  % of reachable states where the greedy action is
                            optimal, measured every 500 training episodes
    3_outcomes.png          stacked bars: how every agent's episodes end
    4_policy_heatmap.png    optimal policy vs Q-learning (seed 0), Faria alive
    5_extra_experiments.png Q-learning: exploration, difficulty, reward shaping
    6_overestimation.png    max_a Q(start, a) during training vs the true V*(start)
    7_sensitivity.png       Q-learning return for alpha x epsilon_min   (robustness.py)
    8_robustness.png        trained at p_approach_day 0.4, tested at 0.2..0.6 (robustness.py)
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")                 # write PNG files, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from env import ACTION_NAMES, GUARD_NAMES, encode

RESULTS = "results"
WINDOW = 500                          # moving-average window (episodes)
# Possible range of a return: best about +91 (fast escape), worst -180
# (caught at step 80). Used only to clip the std bands.
RETURN_RANGE = (-180, 92)

# Colors: learners get distinct hues, references are gray / black.
LEARNER_COLORS = {"Q-learning": "#257de0", "SARSA": "#f47230",
                  "Expected SARSA": "#00b894", "Double Q-learning": "#9b59d0"}
VARIANT_COLORS = ["#257de0", "#f47230", "#00b894"]      # fixed order per panel
REFERENCE_STYLE = {
    "Optimal":   dict(color="black", ls=":", lw=1.8),
    "Heuristic": dict(color="#4a4a4a", ls="--", lw=1.4),
    "AlwaysDig": dict(color="#7a7a7a", ls=(0, (6, 3)), lw=1.4),
    "Random":    dict(color="#a8a8a8", ls=(0, (2, 2)), lw=1.4),
}
OUTCOME_COLORS = {"escaped_tunnel": "#00b894", "escaped_sack": "#257de0",
                  "drowned": "#f47230", "caught": "#b3261e", "timeout": "#9a9a9a"}
OUTCOME_LABELS = {"escaped_tunnel": "escaped (tunnel)", "escaped_sack": "escaped (sack)",
                  "drowned": "drowned", "caught": "caught", "timeout": "timeout"}
ACTION_COLORS = ["#257de0", "#d9d9d9", "#00b894", "#f47230"]   # DIG HIDE TALK SACK

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.8, "font.size": 10})


def load_summary():
    with open(os.path.join(RESULTS, "eval_summary.csv")) as f:
        return {row["agent"]: {k: float(v) for k, v in row.items() if k != "agent"}
                for row in csv.DictReader(f)}


def moving_average(x, window=WINDOW):
    """Mean of the last `window` values (shorter at the start)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - window)
    return (c[i] - c[lo]) / (i - lo)


def band(ax, x, runs, color, label, limits):
    """Mean line over seeds with a +-1 std band, clipped to possible values."""
    runs = np.asarray(runs)
    mean, std = runs.mean(axis=0), runs.std(axis=0, ddof=1)
    ax.fill_between(x, np.clip(mean - std, *limits), np.clip(mean + std, *limits),
                    color=color, alpha=0.18, lw=0)
    ax.plot(x, mean, color=color, lw=2, label=label)


def reference_lines(ax, summary, names, metric, x_end):
    """Horizontal lines for baselines / optimal, labelled at the right end.
    Labels closer than `gap` (in data units) are pushed apart so they do not
    overlap; the lines themselves stay at their true values."""
    ys = {n: summary[n][metric + "_mean"] for n in names}
    ymin, ymax = ax.get_ylim()
    gap = 0.04 * (ymax - ymin)
    label_y, last = {}, None
    for name in sorted(names, key=lambda n: ys[n], reverse=True):  # top to bottom
        y = ys[name] if last is None else min(ys[name], last - gap)
        label_y[name] = last = y
    for name in names:
        ax.axhline(ys[name], **REFERENCE_STYLE[name])
        ax.text(x_end * 1.01, label_y[name], f"{name} {ys[name]:.1f}", va="center",
                fontsize=8, color=REFERENCE_STYLE[name]["color"])


def save(fig, name):
    path = os.path.join(RESULTS, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_learning_curves(curves, summary):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    n = curves["Q-learning|returns"].shape[1]
    x = np.arange(1, n + 1)
    for name, color in LEARNER_COLORS.items():
        runs = [moving_average(r) for r in curves[f"{name}|returns"]]
        band(ax, x, runs, color, name, RETURN_RANGE)
    ax.set_ylim(-70, 100)
    reference_lines(ax, summary, ["Optimal", "Heuristic", "AlwaysDig", "Random"],
                    "return", n)
    ax.set_xlim(0, n)
    ax.set_xlabel("training episode")
    ax.set_ylabel(f"return (moving average, {WINDOW} episodes)")
    ax.set_title("Learning curves: mean ± std over 5 seeds\n"
                 "(curves = epsilon-greedy training returns; horizontal lines = "
                 "greedy evaluation of baselines and optimal)", fontsize=10)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "1_learning_curves.png")


def fig_agreement(curves, summary):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = curves["checkpoint_episodes"]
    for name, color in LEARNER_COLORS.items():
        band(ax, x, curves[f"{name}|agreement"], color, name, (0, 100))
    ax.set_ylim(0, 100)
    reference_lines(ax, summary, ["Heuristic", "AlwaysDig"], "agreement", x[-1])
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("training episode")
    ax.set_ylabel("% of reachable states with an optimal greedy action")
    ax.set_title("Policy agreement with the optimal policy (1260 reachable states, "
                 "mean ± std over 5 seeds)", fontsize=10)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "2_policy_agreement.png")


def fig_outcomes(summary):
    names = ["Random", "AlwaysDig", "Heuristic", "Q-learning", "SARSA",
             "Expected SARSA", "Double Q-learning", "Optimal"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(names))
    for key, color in OUTCOME_COLORS.items():
        vals = np.array([summary[n][key + "_mean"] for n in names])
        ax.bar(names, vals, bottom=bottom, color=color, edgecolor="white",
               linewidth=1.5, label=OUTCOME_LABELS[key], width=0.65)
        for i, v in enumerate(vals):          # label only the big segments
            if v >= 5:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center",
                        va="center", fontsize=8, color="white")
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(names)), [n.replace(" ", "\n", 1) if len(n) > 10 else n
                                      for n in names])
    ax.set_ylabel("% of evaluation episodes")
    ax.grid(axis="x", visible=False)
    ax.set_title("How episodes end (greedy evaluation, 1000 episodes x 5 seeds)",
                 fontsize=10)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    save(fig, "3_outcomes.png")


def draw_policy(ax, policy, Q, Q_star, guard, title, check):
    """Action map for faria = 1 (alive), suspicion = 1, day:
    rows = knowledge 0..3, columns = tunnel 5..9 (Faria is met at tunnel >= 5).
    check=True: black frame where the action is NOT optimal, '?' where the
    state was never updated (all Q-values still 0)."""
    tunnels, knowledges = range(5, 10), range(4)
    for r, k in enumerate(knowledges):
        for c, t in enumerate(tunnels):
            s = encode((t, guard, 1, k, 1, 0))
            a = int(policy[s])
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=ACTION_COLORS[a],
                                   edgecolor="white", lw=2))
            label = ACTION_NAMES[a][0]
            if check and not np.any(Q[s]):
                label = "?"
            ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=10)
            if check and Q_star[s, a] < Q_star[s].max() - 1e-6:
                ax.add_patch(Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, fill=False,
                                       edgecolor="black", lw=2))
    ax.set_xlim(0, 5)
    ax.set_ylim(4, 0)
    ax.set_xticks(np.arange(5) + 0.5, [str(t) for t in tunnels])
    ax.set_yticks(np.arange(4) + 0.5, [str(k) for k in knowledges])
    ax.set_xlabel("tunnel")
    ax.set_ylabel("knowledge (lessons)")
    ax.grid(False)
    ax.set_title(title, fontsize=9)


def fig_policy():
    Q_star = np.load(os.path.join(RESULTS, "optimal_Q.npy"))
    pi_star = np.load(os.path.join(RESULTS, "optimal_policy.npy"))
    Q_ql = np.load(os.path.join(RESULTS, "qtables", "Q-learning_seed0.npy"))
    pi_ql = np.argmax(Q_ql, axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for g in range(3):
        draw_policy(axes[0, g], pi_star, Q_star, Q_star, g,
                    f"Optimal, guard {GUARD_NAMES[g]}", check=False)
        draw_policy(axes[1, g], pi_ql, Q_ql, Q_star, g,
                    f"Q-learning (seed 0), guard {GUARD_NAMES[g]}", check=True)
    handles = [Patch(color=ACTION_COLORS[a], label=ACTION_NAMES[a]) for a in range(4)]
    handles.append(Patch(facecolor="white", edgecolor="black", lw=2,
                         label="not optimal (Q-learning only)"))
    fig.legend(handles=handles, ncol=5, loc="lower center", frameon=False)
    fig.suptitle("Policy with Faria alive, suspicion = 1, day (the night slice is "
                 "identical for the optimal policy)\nSACK while Faria is alive is a "
                 "wasted turn, exactly as good as HIDE, so it is not always framed",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    save(fig, "4_policy_heatmap.png")


def fig_extra(curves, extra, summary, extra_summary):
    """Learning curves of Q-learning with one setting changed. The main
    Q-learning run (decay, noise 0.2, no bonus) is the reference in every
    panel. Dotted lines: return of the optimal policy of that environment."""
    panels = [("Exploration", [("epsilon decay 1.0 -> 0.05", None),
                               ("fixed epsilon 0.05", "eps fixed 0.05"),
                               ("fixed epsilon 0.2", "eps fixed 0.2")]),
              ("Difficulty", [("noise_day 0.2", None), ("noise_day 0.5", "noise_day 0.5")]),
              ("Reward shaping", [("faria_bonus 0", None),
                                  ("faria_bonus 20", "faria_bonus 20")])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (title, variants) in zip(axes, panels):
        for (label, run), color in zip(variants, VARIANT_COLORS):
            runs = curves["Q-learning|returns"] if run is None else extra[f"{run}|returns"]
            band(ax, np.arange(1, runs.shape[1] + 1),
                 [moving_average(r) for r in runs], color, label, RETURN_RANGE)
            opt = (summary["Optimal"]["return_mean"] if run is None
                   else extra_summary[run]["optimal_return_mean"])
            if run is None or run == "noise_day 0.5":   # optimum differs only here
                ax.axhline(opt, color=color if run else "black", ls=":", lw=1.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training episode")
        ax.set_ylim(-60, 95)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel(f"true return (moving average, {WINDOW} episodes)")
    fig.suptitle("Q-learning, one setting changed at a time (mean ± std over 5 seeds; "
                 "dotted = optimal policy of that environment)", fontsize=10)
    fig.tight_layout()
    save(fig, "5_extra_experiments.png")


def fig_overestimation(curves):
    """max_a Q(start, a) during training vs the true value V*(start)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = curves["checkpoint_episodes"]
    for name in ["Q-learning", "Double Q-learning"]:
        band(ax, x, curves[f"{name}|q_start"], LEARNER_COLORS[name], name, (-200, 200))
    v = float(curves["v_star_start"])
    ax.axhline(v, color="black", ls=":", lw=1.8)
    ax.text(x[-1] * 1.01, v, f"V*(start) {v:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, x[-1])
    ax.set_xlabel("training episode")
    ax.set_ylabel("max_a Q(start, a)")
    ax.set_title("Value of the start state: learned estimate vs the true V* "
                 "(mean ± std over 5 seeds)", fontsize=10)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "6_overestimation.png")


def fig_sensitivity():
    """Heatmap of the greedy return for alpha x epsilon_min (3 seeds)."""
    with open(os.path.join(RESULTS, "sensitivity.csv")) as f:
        rows = list(csv.DictReader(f))
    alphas = sorted({float(r["alpha"]) for r in rows})
    eps = sorted({float(r["eps_min"]) for r in rows})
    grid = np.zeros((len(alphas), len(eps)))
    std = np.zeros_like(grid)
    for r in rows:
        i, j = alphas.index(float(r["alpha"])), eps.index(float(r["eps_min"]))
        grid[i, j], std[i, j] = float(r["return_mean"]), float(r["return_std"])
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    im = ax.imshow(grid, cmap="Blues", vmin=grid.min() - 1, vmax=grid.max())
    for i in range(len(alphas)):
        for j in range(len(eps)):
            dark = grid[i, j] > (grid.min() + grid.max()) / 2
            ax.text(j, i, f"{grid[i, j]:.2f}\n±{std[i, j]:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if dark else "black")
    ax.set_xticks(range(len(eps)), [str(e) for e in eps])
    ax.set_yticks(range(len(alphas)), [str(a) for a in alphas])
    ax.set_xlabel("final epsilon (epsilon_min)")
    ax.set_ylabel("learning rate alpha")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="greedy return (mean over 3 seeds)")
    ax.set_title("Q-learning sensitivity (20000 episodes; optimal = 89.20)", fontsize=10)
    save(fig, "7_sensitivity.png")


def fig_robustness():
    """Policies trained at p_approach_day = 0.4, tested in other worlds."""
    with open(os.path.join(RESULTS, "robustness.csv")) as f:
        rows = list(csv.DictReader(f))
    p = [float(r["p_approach_day"]) for r in rows]
    series = [("Optimal (recomputed)", "black", ":"),
              ("Q-learning (trained at 0.4)", LEARNER_COLORS["Q-learning"], "-"),
              ("Heuristic", "#4a4a4a", "--")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, color, ls in series:
        m = np.array([float(r[name + " mean"]) for r in rows])
        sd = np.array([float(r[name + " std"]) for r in rows])
        ax.fill_between(p, m - sd, m + sd, color=color, alpha=0.15, lw=0)
        ax.plot(p, m, color=color, ls=ls, lw=2, marker="o", markersize=6, label=name)
    ax.axvline(0.4, color="#bbbbbb", lw=1)
    ax.text(0.402, ax.get_ylim()[0] + 0.3, "training value", fontsize=8, color="#777777")
    ax.set_xticks(p)
    ax.set_xlabel("p_approach_day in the test world (guard comes closer by day)")
    ax.set_ylabel("greedy return (mean ± std, 5 seeds)")
    ax.set_title("Robustness: no retraining, optimal policy recomputed per world",
                 fontsize=10)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "8_robustness.png")


def load_csv_summary(name):
    with open(os.path.join(RESULTS, name)) as f:
        return {row["agent"]: {k: float(v) for k, v in row.items() if k != "agent"}
                for row in csv.DictReader(f)}


def main():
    curves = dict(np.load(os.path.join(RESULTS, "curves.npz")))
    summary = load_summary()
    fig_learning_curves(curves, summary)
    fig_agreement(curves, summary)
    fig_outcomes(summary)
    fig_policy()
    if os.path.exists(os.path.join(RESULTS, "extra_curves.npz")):
        extra = dict(np.load(os.path.join(RESULTS, "extra_curves.npz")))
        fig_extra(curves, extra, summary, load_csv_summary("extra_summary.csv"))
    fig_overestimation(curves)
    if os.path.exists(os.path.join(RESULTS, "sensitivity.csv")):
        fig_sensitivity()
    if os.path.exists(os.path.join(RESULTS, "robustness.csv")):
        fig_robustness()


if __name__ == "__main__":
    main()
