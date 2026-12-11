"""
Main experiment: train the learners, evaluate every agent, save results/.

    uv run python train.py           # full run (20000 episodes x 5 seeds)
    uv run python train.py --quick   # fast test (2000 episodes, 200 eval)

Agents: Random, AlwaysDig, Heuristic (baselines), Q-learning, SARSA,
Expected SARSA, Double Q-learning (learners), Optimal (value iteration).

Extra experiments (Q-learning, one setting changed at a time):
    exploration : epsilon decay 1.0 -> 0.05 (main run) vs fixed 0.05 vs fixed 0.2
    difficulty  : noise_day 0.2 (main run) vs 0.5
    shaping     : faria_bonus 0 (main run) vs 20

Protocol (same for every agent and seed):
  * Learners train with epsilon-greedy for N episodes (env seed = seed).
    Every 500 episodes we measure the policy agreement with the optimal
    policy and max_a Q(start, a).
  * Then the GREEDY policy (epsilon = 0) plays 1000 evaluation episodes in a
    fresh env with seed 100000 + seed. All agents get the same eval seed.
  * Metrics per seed, then mean +- std over the 5 seeds (std with ddof=1).
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from env import ChateauEnv, START_STATE, N_STATES, encode, decode, reachable_states
from agents import (RandomAgent, AlwaysDigAgent, CautiousHeuristicAgent,
                    QLearningAgent, SARSAAgent, ExpectedSARSAAgent,
                    DoubleQLearningAgent, OptimalAgent,
                    value_iteration, save_optimal, policy_agreement, play_episode)

RESULTS = "results"
OUTCOME_KEYS = ["escaped_tunnel", "escaped_sack", "drowned", "caught", "timeout"]
LEARNERS = {"Q-learning": QLearningAgent, "SARSA": SARSAAgent,
            "Expected SARSA": ExpectedSARSAAgent,
            "Double Q-learning": DoubleQLearningAgent}
BASELINES = {"Random": RandomAgent, "AlwaysDig": AlwaysDigAgent,
             "Heuristic": CautiousHeuristicAgent}

CONFIG = {
    "seeds": [0, 1, 2, 3, 4],
    "train_episodes": 20000,
    "eval_episodes": 1000,
    "eval_seed_offset": 100000,       # eval env seed = 100000 + seed
    "checkpoint_every": 500,          # policy agreement measured every 500 eps
    "agent": {"alpha": 0.1, "gamma": 0.99, "eps_start": 1.0,
              "eps_end": 0.05, "decay_fraction": 0.7},
    "env": {},                        # {} = all default env parameters
    "vi": {"gamma": 0.99, "theta": 1e-8},
    "efficiency_window": 500,         # moving average for "episodes to 90%"
    "efficiency_level": 0.9,          # 90% of the optimal return
}

# Extra experiments: name -> (algorithm, env changes, agent changes).
# The main Q-learning run is the reference of every experiment.
EXTRA_RUNS = {
    "eps fixed 0.05": (QLearningAgent, {}, {"eps_start": 0.05, "eps_end": 0.05}),
    "eps fixed 0.2":  (QLearningAgent, {}, {"eps_start": 0.2, "eps_end": 0.2}),
    "noise_day 0.5":  (QLearningAgent, {"noise_day": 0.5}, {}),
    "faria_bonus 20": (QLearningAgent, {"faria_bonus": 20.0}, {}),
}


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------
def train_learner(cls, seed, cfg, Q_star, reach, env_kwargs=None, agent_kwargs=None):
    """Train one learner. Returns (agent, per-episode returns, checkpoints).
    The logged return is the TRUE return (without the optional faria_bonus),
    so shaped and unshaped runs can be compared."""
    env_kwargs = {**cfg["env"], **(env_kwargs or {})}
    agent_kwargs = {**cfg["agent"], **(agent_kwargs or {})}
    n = cfg["train_episodes"]
    env = ChateauEnv(**env_kwargs)
    env.reset(seed=seed)                 # seed the env once, then it continues
    agent = cls(n_episodes=n, seed=seed, **agent_kwargs)

    returns = np.zeros(n)
    ckpt = {"episode": [], "agreement": [], "q_start": []}
    s0 = encode(START_STATE)
    for ep in range(n):
        agent.set_episode(ep)
        total, _ = agent.train_episode(env)
        met_faria = env.state[4] >= 1                 # bonus was paid once
        returns[ep] = total - env.faria_bonus * met_faria
        if (ep + 1) % cfg["checkpoint_every"] == 0:
            ckpt["episode"].append(ep + 1)
            ckpt["agreement"].append(policy_agreement(agent.greedy_policy(), Q_star, reach))
            ckpt["q_start"].append(agent.Q[s0].max())
    return agent, returns, ckpt


def evaluate(agent, seed, cfg, env_kwargs=None):
    """Greedy evaluation. Always with faria_bonus = 0 (the true reward)."""
    env_kwargs = {**cfg["env"], **(env_kwargs or {}), "faria_bonus": 0.0}
    env = ChateauEnv(**env_kwargs)
    env.reset(seed=cfg["eval_seed_offset"] + seed)
    rets, steps, lessons, outs = [], [], [], []
    for _ in range(cfg["eval_episodes"]):
        total, info, final = play_episode(env, agent)
        rets.append(total)
        steps.append(info["steps"])
        lessons.append(final[3])                      # knowledge at the end
        outs.append(info["outcome"])
    row = {"return": float(np.mean(rets)),
           "steps": float(np.mean(steps)),
           "lessons": float(np.mean(lessons))}
    for k in OUTCOME_KEYS:
        row[k] = 100.0 * float(np.mean([o == k for o in outs]))
    row["escaped"] = row["escaped_tunnel"] + row["escaped_sack"]
    return row


def overestimation(agent, V_star, reach, min_visits=0):
    """Mean of max_a Q(s,a) - V*(s) over the reachable states: > 0 means the
    learner thinks the states are better than they really are.
    min_visits > 0: only states updated at least that often (rarely visited
    states still have Q close to 0, which hides the overestimation)."""
    states = [s for s in reach if agent.visits[s] >= min_visits]
    return float(np.mean(agent.Q[states].max(axis=1) - V_star[states]))


def episodes_to_level(returns, target, window):
    """First episode where the moving average (last `window` episodes) of the
    training return reaches `target`. NaN if it never does."""
    c = np.cumsum(np.insert(returns, 0, 0.0))
    i = np.arange(window, len(returns) + 1)           # full windows only
    avg = (c[i] - c[i - window]) / window
    hit = np.flatnonzero(avg >= target)
    return float(i[hit[0]]) if len(hit) else float("nan")


def policy_table(agent):
    """Greedy action of an agent in every state (works for any agent whose
    greedy action does not depend on randomness)."""
    if hasattr(agent, "greedy_policy"):
        return agent.greedy_policy()
    if hasattr(agent, "policy"):
        return agent.policy
    return np.array([agent.act(decode(s)) for s in range(N_STATES)])


def mean_std(values):
    """Mean and std (ddof=1) over seeds, ignoring NaN (= not available)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ----------------------------------------------------------------------------
# Saving and printing
# ----------------------------------------------------------------------------
METRICS = ["return", "pct_optimal", "agreement", "escaped", "escaped_tunnel",
           "escaped_sack", "drowned", "caught", "timeout", "steps", "lessons",
           "overestimation", "overestimation_visited", "episodes_to_90"]
MIN_VISITS = 100                  # "well visited" state for overestimation_visited


def save_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summarize(per_seed_rows, agent_names):
    """Mean and std over seeds for every agent and metric."""
    summary = []
    for name in agent_names:
        rows = [r for r in per_seed_rows if r["agent"] == name]
        out = {"agent": name}
        for m in METRICS:
            out[m + "_mean"], out[m + "_std"] = mean_std([r[m] for r in rows])
        # how many seeds reached the 90% level at all
        out["episodes_to_90_n"] = int(np.sum(~np.isnan([r["episodes_to_90"] for r in rows])))
        summary.append(out)
    return summary


def print_summary(summary):
    print(f"\n{'agent':18s} {'return':>14s} {'% opt':>7s} {'agree%':>7s} "
          f"{'tunnel%':>8s} {'sack%':>6s} {'drown%':>7s} {'caught%':>8s} "
          f"{'timeout%':>8s} {'steps':>6s} {'lessons':>7s} {'over':>6s} {'over*':>6s} "
          f"{'ep->90% (n)':>17s}")
    for s in summary:
        print(f"{s['agent']:18s} {s['return_mean']:+7.2f}±{s['return_std']:5.2f} "
              f"{s['pct_optimal_mean']:7.1f} {s['agreement_mean']:7.1f} "
              f"{s['escaped_tunnel_mean']:8.1f} {s['escaped_sack_mean']:6.1f} "
              f"{s['drowned_mean']:7.1f} {s['caught_mean']:8.1f} "
              f"{s['timeout_mean']:8.1f} {s['steps_mean']:6.1f} {s['lessons_mean']:7.2f} "
              f"{s['overestimation_mean']:6.1f} {s['overestimation_visited_mean']:6.2f} "
              f"{s['episodes_to_90_mean']:7.0f}±{s['episodes_to_90_std']:5.0f} "
              f"({s['episodes_to_90_n']})")
    print("over = mean max_a Q - V* over all reachable states, over* = only states "
          f"updated >= {MIN_VISITS} times, n = seeds that reached 90% of optimal")


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------
def main_experiment(cfg):
    os.makedirs(os.path.join(RESULTS, "qtables"), exist_ok=True)

    # 1) Ground truth with value iteration.
    env = ChateauEnv(**cfg["env"])
    t0 = time.time()
    V, Q_star, pi_star, sweeps = value_iteration(env, **cfg["vi"])
    save_optimal(V, Q_star, pi_star, RESULTS)
    reach = reachable_states(env)
    print(f"value iteration: {sweeps} sweeps in {time.time() - t0:.1f} s, "
          f"V*(start) = {V[encode(START_STATE)]:.2f}, reachable states = {len(reach)}")

    rows, curves, runtimes = [], {}, {}
    for seed in cfg["seeds"]:
        agents = {name: cls(seed=seed) for name, cls in BASELINES.items()}
        learner_extra = {}                     # name -> overestimation, efficiency
        for name, cls in LEARNERS.items():
            t0 = time.time()
            agent, rets, ckpt = train_learner(cls, seed, cfg, Q_star, reach)
            runtimes.setdefault(name, []).append(time.time() - t0)
            np.save(os.path.join(RESULTS, "qtables", f"{name.replace(' ', '_')}_seed{seed}.npy"),
                    agent.Q)
            curves.setdefault(f"{name}|returns", []).append(rets)
            curves.setdefault(f"{name}|agreement", []).append(ckpt["agreement"])
            curves.setdefault(f"{name}|q_start", []).append(ckpt["q_start"])
            curves["checkpoint_episodes"] = ckpt["episode"]
            agents[name] = agent
            learner_extra[name] = {
                "overestimation": overestimation(agent, V, reach),
                "overestimation_visited": overestimation(agent, V, reach, MIN_VISITS),
                "returns": rets}
        agents["Optimal"] = OptimalAgent(Q_star)

        seed_rows = {}
        for name, agent in agents.items():
            row = evaluate(agent, seed, cfg)
            row["agreement"] = (float("nan") if name == "Random" else
                                policy_agreement(policy_table(agent), Q_star, reach))
            seed_rows[name] = {"agent": name, "seed": seed, **row}
        opt = seed_rows["Optimal"]["return"]
        for name, r in seed_rows.items():
            r["pct_optimal"] = 100.0 * r["return"] / opt
            r["overestimation"] = r["overestimation_visited"] = float("nan")
            r["episodes_to_90"] = float("nan")
            if name in learner_extra:
                r["overestimation"] = learner_extra[name]["overestimation"]
                r["overestimation_visited"] = learner_extra[name]["overestimation_visited"]
                r["episodes_to_90"] = episodes_to_level(
                    learner_extra[name]["returns"], cfg["efficiency_level"] * opt,
                    cfg["efficiency_window"])
            rows.append(r)
        print(f"seed {seed} done: " + ", ".join(
            f"{n} {r['return']:+.1f}" for n, r in seed_rows.items()))

    names = list(BASELINES) + list(LEARNERS) + ["Optimal"]
    summary = summarize(rows, names)
    save_csv(os.path.join(RESULTS, "eval_per_seed.csv"), rows, ["agent", "seed"] + METRICS)
    save_csv(os.path.join(RESULTS, "eval_summary.csv"), summary, list(summary[0]))
    np.savez(os.path.join(RESULTS, "curves.npz"),
             **{k: np.array(v) for k, v in curves.items()},
             v_star_start=V[encode(START_STATE)],
             optimal_return=np.mean([r["return"] for r in rows if r["agent"] == "Optimal"]))
    runtime = {n: {"mean_s": mean_std(t)[0], "total_s": float(np.sum(t))}
               for n, t in runtimes.items()}
    print_summary(summary)
    print("\ntraining time per seed (s): " + ", ".join(
        f"{n} {r['mean_s']:.1f}" for n, r in runtime.items()))
    return runtime


# ----------------------------------------------------------------------------
# Extra experiments (tier B1)
# ----------------------------------------------------------------------------
def extra_experiments(cfg):
    """Q-learning with one setting changed. Every run is compared with the
    optimal policy of ITS OWN environment (noise 0.5 has a different optimum)."""
    rows, curves = [], {}
    optimum = {}                               # env settings -> (Q*, V*, reach)
    for run, (cls, env_kwargs, agent_kwargs) in EXTRA_RUNS.items():
        model_env = {**cfg["env"], **env_kwargs, "faria_bonus": 0.0}  # true reward
        key = json.dumps(model_env, sort_keys=True)
        if key not in optimum:
            V, Q_star, _, _ = value_iteration(ChateauEnv(**model_env), **cfg["vi"])
            optimum[key] = (Q_star, V, reachable_states(ChateauEnv(**model_env)))
        Q_star, V, reach = optimum[key]
        t0 = time.time()
        for seed in cfg["seeds"]:
            agent, rets, ckpt = train_learner(cls, seed, cfg, Q_star, reach,
                                              env_kwargs, agent_kwargs)
            curves.setdefault(f"{run}|returns", []).append(rets)
            curves.setdefault(f"{run}|agreement", []).append(ckpt["agreement"])
            row = evaluate(agent, seed, cfg, env_kwargs)
            opt = evaluate(OptimalAgent(Q_star), seed, cfg, env_kwargs)["return"]
            row.update(agent=run, seed=seed, pct_optimal=100.0 * row["return"] / opt,
                       optimal_return=opt,
                       agreement=policy_agreement(agent.greedy_policy(), Q_star, reach),
                       overestimation=overestimation(agent, V, reach),
                       overestimation_visited=overestimation(agent, V, reach, MIN_VISITS),
                       episodes_to_90=episodes_to_level(
                           rets, cfg["efficiency_level"] * opt, cfg["efficiency_window"]))
            rows.append(row)
        print(f"extra run {run:15s} done in {time.time() - t0:.1f} s")

    names = list(EXTRA_RUNS)
    summary = summarize(rows, names)
    for s in summary:                          # the optimum each run is compared to
        s["optimal_return_mean"] = mean_std(
            [r["optimal_return"] for r in rows if r["agent"] == s["agent"]])[0]
    save_csv(os.path.join(RESULTS, "extra_per_seed.csv"), rows,
             ["agent", "seed"] + METRICS + ["optimal_return"])
    save_csv(os.path.join(RESULTS, "extra_summary.csv"), summary, list(summary[0]))
    np.savez(os.path.join(RESULTS, "extra_curves.npz"),
             **{k: np.array(v) for k, v in curves.items()})
    print_summary(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="few episodes, for a fast test")
    args = parser.parse_args()

    cfg = json.loads(json.dumps(CONFIG))      # deep copy
    if args.quick:
        cfg["train_episodes"], cfg["eval_episodes"] = 2000, 200
    os.makedirs(RESULTS, exist_ok=True)

    t_start = time.time()
    runtime = main_experiment(cfg)
    t_extra = time.time()
    print("\n--- extra experiments (Q-learning) ---")
    extra_experiments(cfg)
    cfg["runtime_seconds"] = {"main_training": runtime,
                              "extra_experiments": time.time() - t_extra,
                              "total": time.time() - t_start}
    with open(os.path.join(RESULTS, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"\ntotal runtime {time.time() - t_start:.1f} s -> results saved in {RESULTS}/")
