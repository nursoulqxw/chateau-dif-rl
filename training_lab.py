"""
The Abbé's School (the training part of the web app): train a learner from
scratch in the browser and look at all of its statistics. Used by server.py
(endpoints /api/lab/...). In the book the Abbé Faria teaches Dantès in the
prison; here the "school" teaches a Dantès by Q-learning, SARSA, ...

Nothing here is new RL code. Training is the same loop as
train.train_learner (same agent classes, same seeding, same epsilon schedule),
and the statistics use the same functions as the report (train.evaluate,
train.overestimation, train.episodes_to_level, agents.policy_agreement).
With the report's settings (Q-learning, 20000 episodes, seed 0, alpha 0.1,
eps_end 0.05, Normal) the lab gives exactly the report's Q-table.

Lab models live only in memory: they never overwrite the report's results in
results/. A server restart forgets them.
"""

import threading
import time
import uuid
from functools import lru_cache

import numpy as np

from agents import (AlwaysDigAgent, CautiousHeuristicAgent, DoubleQLearningAgent,
                    ExpectedSARSAAgent, OptimalAgent, QLearningAgent, RandomAgent,
                    SARSAAgent, policy_agreement, value_iteration)
from env import (UI_ACTION_NAMES as ACTION_NAMES, FARIA_NAMES, GUARD_NAMES, START_STATE, ChateauEnv,
                 encode, reachable_states)
from train import CONFIG, episodes_to_level, evaluate, overestimation

ALGORITHMS = {"qlearning": ("Q-learning", QLearningAgent),
              "sarsa": ("SARSA", SARSAAgent),
              "expected_sarsa": ("Expected SARSA", ExpectedSARSAAgent),
              "double_q": ("Double Q-learning", DoubleQLearningAgent)}
MIN_EPISODES, MAX_EPISODES = 500, 50_000
MIN_VISITS = 100            # "well-visited" states for the value error (as in train.py)
OUTCOMES = ["escaped_tunnel", "escaped_sack", "drowned", "caught", "timeout"]
# Copies of the Q-table kept during training (fraction of the episodes done).
# They let the same Dantès race himself at six moments of his training.
SNAPSHOT_FRACTIONS = [0.0, 0.05, 0.15, 0.30, 0.60, 1.0]

MODELS = {}                 # model id -> dict (Q-table + statistics), in memory
JOBS = {}                   # job id -> TrainJob
LOCK = threading.Lock()     # one training at a time


@lru_cache(maxsize=None)
def ground_truth(p_approach_day):
    """Value iteration for one difficulty: (V*, Q*, reachable states)."""
    env = ChateauEnv(p_approach_day=p_approach_day)
    V, Q, _, _ = value_iteration(env, **CONFIG["vi"])
    return V, Q, np.array(reachable_states(env))


@lru_cache(maxsize=None)
def optimal_eval(p_approach_day, seed, episodes):
    """Greedy evaluation of the optimal policy (the 100% reference)."""
    _, Q, _ = ground_truth(p_approach_day)
    return evaluate(OptimalAgent(Q), seed, eval_cfg(episodes), {"p_approach_day": p_approach_day})


def eval_cfg(episodes=1000):
    return {**CONFIG, "eval_episodes": episodes}


class TrainJob:
    """One training run in a background thread; the browser polls progress()."""

    def __init__(self, algorithm, episodes, seed, alpha, eps_end, difficulty, p_approach_day):
        self.id = uuid.uuid4().hex[:8]
        self.algorithm, self.episodes, self.seed = algorithm, episodes, seed
        self.alpha, self.eps_end = alpha, eps_end
        self.difficulty, self.p = difficulty, p_approach_day
        self.done_episodes = 0
        self.points = []                    # one point per chunk of episodes
        self.status, self.error, self.model_id = "running", None, None
        self.started = time.time()

    def progress(self):
        return {"id": self.id, "status": self.status, "error": self.error,
                "episodes": self.episodes, "done": self.done_episodes,
                "points": self.points, "model_id": self.model_id,
                "elapsed": time.time() - self.started}

    def run(self):
        try:
            with LOCK:
                self.train()
        except Exception as err:            # shown in the browser
            self.status, self.error = "error", f"{type(err).__name__}: {err}"

    def train(self):
        label, cls = ALGORITHMS[self.algorithm]
        V, Q_star, reach = ground_truth(self.p)
        n = self.episodes
        # --- the same steps as train.train_learner ---
        env = ChateauEnv(p_approach_day=self.p)
        env.reset(seed=self.seed)            # seed the env once, then it continues
        agent = cls(n_episodes=n, seed=self.seed, alpha=self.alpha, gamma=0.99,
                    eps_start=1.0, eps_end=self.eps_end, decay_fraction=0.7)
        returns = np.zeros(n)
        chunk = max(50, n // 200)            # about 200 points per curve
        outs, steps = [], []
        s0 = encode(START_STATE)
        checkpoints = sorted({round(f * n) for f in SNAPSHOT_FRACTIONS})
        snapshots = [{"episode": 0, "Q": agent.Q.copy()}]      # before any lesson
        t0 = time.time()
        for ep in range(n):
            agent.set_episode(ep)
            total, info = agent.train_episode(env)
            returns[ep] = total
            outs.append(info["outcome"])
            steps.append(info["steps"])
            if (ep + 1) % chunk == 0 or ep + 1 == n:
                k = len(outs)
                self.points.append({
                    "episode": ep + 1,
                    "return": float(np.mean(returns[ep + 1 - k:ep + 1])),
                    **{o: 100.0 * sum(x == o for x in outs) / k for o in OUTCOMES},
                    "steps": float(np.mean(steps)),
                    "epsilon": float(agent.epsilon),
                    "agreement": float(policy_agreement(agent.greedy_policy(), Q_star, reach)),
                    "q_start": float(agent.Q[s0].max()),
                })
                outs, steps = [], []
            if ep + 1 in checkpoints:        # copying Q does not touch any random generator
                snapshots.append({"episode": ep + 1, "Q": agent.Q.copy()})
            self.done_episodes = ep + 1
        train_time = time.time() - t0

        # --- statistics, the same functions as the report ---
        ev = evaluate(agent, self.seed, eval_cfg(), {"p_approach_day": self.p})
        opt = optimal_eval(self.p, self.seed, 1000)
        # every snapshot on the same 1000 greedy test episodes (how good it was then)
        for snap in snapshots:
            r = evaluate(OptimalAgent(snap["Q"]), self.seed, eval_cfg(), {"p_approach_day": self.p})
            snap["stats"] = {"return": r["return"], "escaped": r["escaped"], "caught": r["caught"],
                             "drowned": r["drowned"], "timeout": r["timeout"],
                             "pct_optimal": 100.0 * r["return"] / opt["return"]}
        window = min(CONFIG["efficiency_window"], max(50, n // 4))
        model_id = f"m{len(MODELS) + 1}"
        MODELS[model_id] = {
            "id": model_id, "algorithm": self.algorithm, "label": label,
            "name": f"{label} · pupil #{len(MODELS) + 1}",
            "episodes": n, "seed": self.seed, "alpha": self.alpha, "eps_end": self.eps_end,
            "difficulty": self.difficulty, "train_time": train_time,
            "Q": agent.Q.copy(), "points": self.points, "snapshots": snapshots,
            "stats": {
                **ev,
                "optimal_return": opt["return"],
                "pct_optimal": 100.0 * ev["return"] / opt["return"],
                "agreement": float(policy_agreement(agent.greedy_policy(), Q_star, reach)),
                "q_start": float(agent.Q[s0].max()),
                "v_start": float(V[s0]),
                "value_error": overestimation(agent, V, reach),
                "value_error_visited": overestimation(agent, V, reach, MIN_VISITS),
                "episodes_to_90": episodes_to_level(returns, 0.9 * opt["return"], window),
                "window": window,
                "states_visited": int((agent.visits[reach] > 0).sum()),
                "states_reachable": int(len(reach)),
                "eval_episodes": 1000,
                "eval_seed": CONFIG["eval_seed_offset"] + self.seed,
            },
        }
        self.model_id, self.status = model_id, "done"


def start_job(algorithm, episodes, seed, alpha, eps_end, difficulty, p_approach_day):
    job = TrainJob(algorithm, episodes, seed, alpha, eps_end, difficulty, p_approach_day)
    JOBS[job.id] = job
    threading.Thread(target=job.run, daemon=True).start()
    return job


def model_json(m, with_points=False):
    """A model without its Q-table (the table stays on the server)."""
    out = {k: v for k, v in m.items() if k not in ("Q", "points", "snapshots")}
    out["snapshot_episodes"] = [snap["episode"] for snap in m["snapshots"]]
    out["snapshot_stats"] = [snap["stats"] for snap in m["snapshots"]]
    out["stats"] = {k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in m["stats"].items()}
    if with_points:
        out["points"] = m["points"]
    return out


def lookup(policy):
    """A lab policy id -> (label, Q-table, model).
    "lab:m1" is the trained model; "lab:m1@k" is its k-th training snapshot.
    Raises KeyError if it does not exist (for example after a restart)."""
    model_id, _, snap = policy[4:].partition("@")
    m = MODELS[model_id]
    if not snap:
        return m["name"], m["Q"], m
    episode = m["snapshots"][int(snap)]["episode"]
    when = "before training" if episode == 0 else f"after {episode:,} ep".replace(",", " ")
    return f"{m['label']} {when}", m["snapshots"][int(snap)]["Q"], m


def policy_map(Q, p_approach_day, suspicion, knowledge, faria, night):
    """Greedy action of a model and of the optimal policy for every
    (tunnel 0..9, guard) with the other state variables fixed."""
    _, Q_star, reach = ground_truth(p_approach_day)
    reach = set(int(s) for s in reach)
    rows = []
    for g in range(3):
        cells = []
        for t in range(10):
            s = encode((t, g, suspicion, knowledge, faria, night))
            best = Q_star[s].max()
            cells.append({
                "tunnel": t,
                "action": ACTION_NAMES[int(np.argmax(Q[s]))] if Q is not None else None,
                "optimal": [ACTION_NAMES[a] for a in range(4) if Q_star[s, a] >= best - 1e-6],
                "reachable": s in reach,
            })
        rows.append({"guard": GUARD_NAMES[g], "cells": cells})
    return {"rows": rows, "faria": FARIA_NAMES[faria]}


def benchmark(players, p_approach_day, seed, episodes):
    """Every player plays the same held-out evaluation episodes
    (env seed 100000 + seed, as in the report). players: list of
    (name, kind, agent)."""
    opt = optimal_eval(p_approach_day, seed, episodes)
    rows = []
    for name, kind, agent in players:
        r = evaluate(agent, seed, eval_cfg(episodes), {"p_approach_day": p_approach_day})
        rows.append({"name": name, "kind": kind, **r,
                     "pct_optimal": 100.0 * r["return"] / opt["return"]})
    rows.sort(key=lambda r: -r["return"])
    return {"rows": rows, "episodes": episodes, "eval_seed": CONFIG["eval_seed_offset"] + seed}


def baseline_players(seed, p_approach_day):
    _, Q_star, _ = ground_truth(p_approach_day)
    return [("Random", "baseline", RandomAgent(seed=seed)),
            ("AlwaysDig", "baseline", AlwaysDigAgent()),
            ("Cautious heuristic", "baseline", CautiousHeuristicAgent()),
            ("Optimal (value iteration)", "optimal", OptimalAgent(Q_star))]
