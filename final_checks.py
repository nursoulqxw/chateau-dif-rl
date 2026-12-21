"""
Checks added after the Endterm (for the Final defense).

Reads only the saved results (results/optimal_Q.npy, results/qtables/*.npy)
and the model in env.py. It trains nothing and changes no saved file.

    uv run python final_checks.py

1. Re-evaluation: replays the greedy test of train.py with the saved Q-tables
   and checks it gives the same numbers as results/eval_per_seed.csv.
2. Exact 80-step values: computes the expected 80-step return of every saved
   policy exactly from the model (no sampling), and compares with the table.
3. 80-step dynamic programming (teacher's question): backward induction with
   gamma = 1 and a horizon of 80 steps, i.e. the SAME objective as the
   results table, compared with the discounted value-iteration benchmark.
4. One state where the learned policies and the heuristic disagree
   (teacher's question), with the exact action values.
5. Where the agents fail: the test episodes in which a learner was caught.
6. Worked examples of the formulas with real numbers (for the slides).
"""

import csv

import numpy as np

from env import (ChateauEnv, ACTION_NAMES, N_STATES, N_ACTIONS, encode, decode,
                 describe, reachable_states)
from agents import CautiousHeuristicAgent, OptimalAgent, optimal_actions
from train import evaluate, CONFIG

LEARNERS = ["Q-learning", "SARSA", "Expected SARSA", "Double Q-learning"]
SEEDS = range(5)
H = 80                                   # the max_steps of the environment


def load_q(name, seed):
    return np.load(f"results/qtables/{name.replace(' ', '_')}_seed{seed}.npy")


# ----------------------------------------------------------------------------
# The model as flat arrays (same construction as value_iteration in agents.py)
# ----------------------------------------------------------------------------
def model_arrays(env):
    rows, probs, nexts, rewards, terms = [], [], [], [], []
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            for p, s2, r, term in env.transition_probs(decode(s), a):
                rows.append(s * N_ACTIONS + a)
                probs.append(p)
                nexts.append(encode(s2))
                rewards.append(r)
                terms.append(term)
    return (np.array(rows), np.array(probs), np.array(nexts),
            np.array(rewards), 1.0 - np.array(terms, dtype=float))


def backup(model, V, gamma=1.0):
    """Q(s,a) = sum_s' P(s'|s,a) * [ r + gamma * V(s') * (1 - terminated) ]"""
    rows, probs, nexts, rewards, alive = model
    q = np.bincount(rows, weights=probs * (rewards + gamma * V[nexts] * alive),
                    minlength=N_STATES * N_ACTIONS)
    return q.reshape(N_STATES, N_ACTIONS)


def exact_80_step_value(model, policy):
    """Expected undiscounted return of a fixed policy over at most 80 steps:
    80 policy-evaluation sweeps, V_80 = 0 (truncation adds nothing)."""
    V = np.zeros(N_STATES)
    for _ in range(H):
        V = backup(model, V)[np.arange(N_STATES), policy]
    return V


def main():
    cfg = CONFIG
    env = ChateauEnv()
    model = model_arrays(env)
    start = encode((0, 0, 0, 0, 0, 0))
    Q_star = np.load("results/optimal_Q.npy")
    heur = CautiousHeuristicAgent()

    # 1) Re-evaluation against the saved CSV -----------------------------------
    print("1) Re-evaluation of the saved Q-tables (1000 greedy test episodes per seed)")
    saved = {(r["agent"], int(r["seed"])): r
             for r in csv.DictReader(open("results/eval_per_seed.csv"))}
    for name in LEARNERS:
        same = True
        for seed in SEEDS:
            row = evaluate(OptimalAgent(load_q(name, seed)), seed, cfg)
            ref = saved[(name, seed)]
            for key in ("return", "caught", "escaped_tunnel", "steps"):
                same &= abs(row[key] - float(ref[key])) < 1e-9
        print(f"   {name:18s} identical to results/eval_per_seed.csv: {same}")

    # 2) Exact 80-step values --------------------------------------------------
    print("\n2) Exact expected 80-step return from the start state (no sampling)")
    print(f"   {'agent':18s} {'exact mean ± std':>18s}   {'table (sampled)':>15s}")
    summary = {r["agent"]: r for r in csv.DictReader(open("results/eval_summary.csv"))}
    for name in LEARNERS:
        vals = [exact_80_step_value(model, load_q(name, s).argmax(axis=1))[start]
                for s in SEEDS]
        print(f"   {name:18s} {np.mean(vals):8.2f} ± {np.std(vals):5.2f}      "
              f"{float(summary[name]['return_mean']):8.2f}")
    heur_pol = np.array([heur.act(decode(s)) for s in range(N_STATES)])
    vi_pol = optimal_actions(Q_star)
    print(f"   {'Heuristic':18s} {exact_80_step_value(model, heur_pol)[start]:8.2f}"
          f"              {float(summary['Heuristic']['return_mean']):8.2f}")
    v_vi = exact_80_step_value(model, vi_pol)[start]
    print(f"   {'Optimal (VI)':18s} {v_vi:8.2f}              "
          f"{float(summary['Optimal']['return_mean']):8.2f}")

    # 3) 80-step dynamic programming -------------------------------------------
    print("\n3) Dynamic programming for the 80-step, undiscounted return")
    V = np.zeros(N_STATES)                         # V_80 = 0
    worse_at = {}
    reach = reachable_states(env)               # sorted state indices
    for t in reversed(range(H)):                   # t = 79, 78, ..., 0
        Q_t = backup(model, V)                     # gamma = 1
        best = Q_t.max(axis=1)
        worse_at[H - t] = sum(Q_t[s, vi_pol[s]] < best[s] - 1e-6 for s in reach)
        V = best
    print(f"   finite-horizon optimum V_0(start)          = {V[start]:.4f}")
    print(f"   discounted VI policy, exact 80-step value  = {v_vi:.4f}")
    print("   reachable states where the VI action is strictly worse, by steps left:")
    for left in (80, 40, 20, 10, 5, 2, 1):
        print(f"      {left:2d} steps left: {worse_at[left]}")

    # 4) Learned policies vs the heuristic -------------------------------------
    print("\n4) A state where the learned policies and the heuristic disagree")
    for state in [(5, 0, 0, 0, 0, 0), (5, 0, 0, 1, 1, 0)]:
        s = encode(state)
        picks = [ACTION_NAMES[load_q(n, sd)[s].argmax()] for n in LEARNERS for sd in SEEDS]
        print(f"   {state}  {describe(state)}")
        print(f"      heuristic: {heur.rule(state)[1]}")
        print(f"      learned (20 tables): " +
              ", ".join(f"{a} x{picks.count(a)}" for a in ACTION_NAMES if picks.count(a)))
        print("      Q* (discounted):     " +
              "  ".join(f"{ACTION_NAMES[a]} {Q_star[s, a]:.2f}" for a in range(N_ACTIONS)))

    # 5) Where the agents fail -------------------------------------------------
    print("\n5) Test episodes that ended with the learner CAUGHT")
    for name in LEARNERS:
        for seed in SEEDS:
            agent = OptimalAgent(load_q(name, seed))
            test_env = ChateauEnv(**{**cfg["env"], "faria_bonus": 0.0})
            test_env.reset(seed=cfg["eval_seed_offset"] + seed)
            for ep in range(cfg["eval_episodes"]):
                state = test_env.reset()
                path = []
                while True:
                    a = agent.act(state)
                    path.append((state, ACTION_NAMES[a]))
                    state, r, term, trunc, info = test_env.step(a)
                    if term or trunc:
                        break
                if info["caught"]:
                    print(f"   {name}, seed {seed}, test episode {ep}:")
                    for st, a in path[-3:]:
                        print(f"      {describe(st)}  -> {a}")

    # 6) Worked examples for the slides ----------------------------------------
    print("\n6) Formulas with real numbers")
    s9 = encode((9, 0, 0, 0, 0, 0))
    print(f"   Q*((9, far, 0, 0, not met, day), DIG) = {Q_star[s9, 0]:.2f}"
          "   (one dig -> tunnel 10 -> escape: -1 + 100 = 99, nothing after)")
    print("   First Q-learning update of that pair, Q = 0, alpha = 0.1:"
          f"  0 + 0.1 * (99 - 0) = {0 + 0.1 * (99 - 0):.1f}")
    for ep in (0, 7000, 14000, 19999):
        frac = min(1.0, ep / 14000)
        print(f"   epsilon at episode {ep:5d} = 1.0 + {frac:.2f} * (0.05 - 1.0) = "
              f"{1.0 + frac * (0.05 - 1.0):.3f}")


if __name__ == "__main__":
    main()
