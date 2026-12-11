"""
Tier C experiments (run train.py first: C3 uses its saved Q-tables).

    uv run python robustness.py

C2 Sensitivity: Q-learning with alpha in {0.05, 0.1, 0.2, 0.5} x epsilon_min
   in {0.01, 0.05, 0.1, 0.2}, 3 seeds each, 20000 episodes. Metric: greedy
   evaluation return (1000 episodes per seed), same protocol as train.py.
C3 Robustness: the Q-learning policies trained with p_approach_day = 0.4
   (results/qtables, 5 seeds) are evaluated WITHOUT retraining in worlds with
   p_approach_day in {0.2, 0.3, 0.4, 0.5, 0.6}. For every world we recompute
   the optimal policy with value iteration and also evaluate the heuristic.

Saves results/sensitivity.csv and results/robustness.csv.
"""

import csv
import json
import os
import time

import numpy as np

from env import ChateauEnv, N_STATES, encode, reachable_states
from agents import (QLearningAgent, CautiousHeuristicAgent, OptimalAgent,
                    value_iteration)
from train import CONFIG, RESULTS, train_learner, evaluate, mean_std

ALPHAS = [0.05, 0.1, 0.2, 0.5]
EPS_MINS = [0.01, 0.05, 0.1, 0.2]
SENS_SEEDS = [0, 1, 2]
P_APPROACH = [0.2, 0.3, 0.4, 0.5, 0.6]


class FixedPolicyAgent:
    """Greedy policy of a saved Q-table (no learning, first index on ties)."""
    def __init__(self, Q):
        self.policy = np.argmax(Q, axis=1)

    def act(self, state, greedy=True):
        return int(self.policy[encode(state)])


def sensitivity(cfg):
    env = ChateauEnv(**cfg["env"])
    _, Q_star, _, _ = value_iteration(env, **cfg["vi"])
    reach = reachable_states(env)
    rows = []
    for alpha in ALPHAS:
        for eps_min in EPS_MINS:
            t0 = time.time()
            rets = []
            for seed in SENS_SEEDS:
                agent, _, _ = train_learner(QLearningAgent, seed, cfg, Q_star, reach,
                                            agent_kwargs={"alpha": alpha, "eps_end": eps_min})
                rets.append(evaluate(agent, seed, cfg)["return"])
            m, s = mean_std(rets)
            rows.append({"alpha": alpha, "eps_min": eps_min, "return_mean": m,
                         "return_std": s, "per_seed": json.dumps(rets)})
            print(f"alpha={alpha:<5} eps_min={eps_min:<5} return {m:6.2f} ± {s:5.2f} "
                  f"({time.time() - t0:.1f} s)")
    return rows


def robustness(cfg):
    rows = []
    q_tables = [np.load(os.path.join(RESULTS, "qtables", f"Q-learning_seed{s}.npy"))
                for s in CONFIG["seeds"]]
    for p in P_APPROACH:
        world = {"p_approach_day": p}
        _, Q_star, _, _ = value_iteration(ChateauEnv(**world), **cfg["vi"])
        result = {"p_approach_day": p}
        for name, make in [("Q-learning (trained at 0.4)", lambda s: FixedPolicyAgent(q_tables[s])),
                           ("Heuristic", lambda s: CautiousHeuristicAgent()),
                           ("Optimal (recomputed)", lambda s: OptimalAgent(Q_star))]:
            rets = [evaluate(make(seed), seed, cfg, world)["return"] for seed in cfg["seeds"]]
            result[name + " mean"], result[name + " std"] = mean_std(rets)
        result["Q-learning % of optimal"] = (100 * result["Q-learning (trained at 0.4) mean"]
                                             / result["Optimal (recomputed) mean"])
        rows.append(result)
        print(f"p_approach_day={p}: " + ", ".join(
            f"{k} {v:.2f}" for k, v in result.items() if k.endswith("mean") or "%" in k))
    return rows


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    cfg = json.loads(json.dumps(CONFIG))      # deep copy of the main configuration
    t0 = time.time()
    print("--- C3 robustness (no retraining) ---")
    save_csv(os.path.join(RESULTS, "robustness.csv"), robustness(cfg))
    print("\n--- C2 sensitivity: alpha x epsilon_min (Q-learning, 3 seeds) ---")
    save_csv(os.path.join(RESULTS, "sensitivity.csv"), sensitivity(cfg))
    print(f"total runtime {time.time() - t0:.1f} s")
