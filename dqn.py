"""
DQN (Deep Q-Network) for the Chateau d'If game -- the "next step" from the
report's limitations, tried for real.

Instead of a table with one number per (state, action), a small neural
network CALCULATES the 4 Q-values from the state:

    state (6 numbers) -> one-hot, 27 inputs -> 64 ReLU -> 64 ReLU -> 4 Q-values

Plain numpy, no deep-learning library. The usual DQN parts (Mnih et al. 2015):
  * replay buffer: learn from random old transitions, not only the last one
  * target network: a frozen copy of the net gives the target, copied every
    TARGET_EVERY steps, so the target does not move with every update
  * Huber loss, Adam, rewards scaled by 1/100 inside the net (Q * 100 outside)

The experiment is the SAME as for the tabular learners (train.py): seeds
0-4, 20 000 training episodes, the same epsilon schedule (1.0 -> 0.05 over
70% of the episodes), greedy test on 1000 episodes with env seed
100000 + seed. Truncation at 80 steps is handled like in the tables: only a
REAL end cuts the future value.

Writes only NEW files (never touches the report's results):
    results/dqn_per_seed.csv, results/dqn_summary.csv, results/dqn_curves.npz,
    results/qtables/DQN_seed{s}.npy (the net's Q-values for all 3168 states)

    uv run python dqn.py            # all 5 seeds
    uv run python dqn.py --quick    # 1 seed, 3000 episodes (a smoke test)
"""
import csv
import os
import sys
import time

import numpy as np

from agents import policy_agreement, value_iteration
from env import DIMS, N_ACTIONS, N_STATES, START_STATE, ChateauEnv, decode, encode, reachable_states
from train import CONFIG, episodes_to_level, evaluate, mean_std, overestimation, train_learner

RESULTS = "results"
HIDDEN = 64
LR = 5e-4
BATCH = 64
BUFFER = 50_000
WARMUP = 1_000            # transitions before learning starts
TARGET_EVERY = 1_000      # steps between target-network copies
REWARD_SCALE = 100.0      # the net learns Q / 100 (values near 1 train better)
N_INPUT = sum(DIMS)       # 27 one-hot inputs


def one_hot(states):
    """(n, 6) array of state tuples -> (n, 27) one-hot features."""
    states = np.asarray(states)
    out = np.zeros((len(states), N_INPUT))
    offset = 0
    for j, size in enumerate(DIMS):
        out[np.arange(len(states)), offset + states[:, j]] = 1.0
        offset += size
    return out


ALL_X = one_hot([decode(i) for i in range(N_STATES)])   # every state, for the Q "table"


class MLP:
    """27 -> 64 -> 64 -> 4, ReLU, trained with Adam."""

    def __init__(self, rng):
        sizes = [N_INPUT, HIDDEN, HIDDEN, N_ACTIONS]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x, keep=False):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        if keep:
            self._acts = acts
        return x

    def backward(self, grad_out):
        """Gradients for the last forward(keep=True), then one Adam step."""
        acts, gW, gb = self._acts, [], []
        g = grad_out
        for i in reversed(range(len(self.W))):
            gW.insert(0, acts[i].T @ g)
            gb.insert(0, g.sum(axis=0))
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        grads = gW + gb
        norm = np.sqrt(sum((x * x).sum() for x in grads))
        if norm > 10:                                   # gradient clipping
            grads = [x * (10 / norm) for x in grads]
        self.t += 1
        params = self.W + self.b
        for k, (p, gk) in enumerate(zip(params, grads)):
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk
            self.v[k] = 0.999 * self.v[k] + 0.001 * gk * gk
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            p -= LR * mh / (np.sqrt(vh) + 1e-8)

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class DQNAgent:
    """Same interface as the tabular learners in agents.py (set_episode,
    train_episode, act, greedy_policy, Q), so train.py's functions work."""
    name = "DQN"

    def __init__(self, n_episodes, alpha=None, gamma=0.99, eps_start=1.0, eps_end=0.05,
                 decay_fraction=0.7, seed=None):
        self.gamma, self.eps_start, self.eps_end = gamma, eps_start, eps_end
        self.decay_episodes = max(1, int(decay_fraction * n_episodes))
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)
        self.net, self.target = MLP(self.rng), MLP(self.rng)
        self.target.copy_from(self.net)
        self.buf_s = np.zeros((BUFFER, N_INPUT)); self.buf_s2 = np.zeros((BUFFER, N_INPUT))
        self.buf_a = np.zeros(BUFFER, dtype=int); self.buf_r = np.zeros(BUFFER)
        self.buf_done = np.zeros(BUFFER)
        self.size = self.pos = self.steps = 0
        self.visits = np.zeros(N_STATES, dtype=int)   # for train.overestimation(min_visits)
        self._Q = None

    # --- the "Q-table": the net's values for all 3168 states (x 100) ---
    @property
    def Q(self):
        if self._Q is None:
            self._Q = self.net.forward(ALL_X) * REWARD_SCALE
        return self._Q

    def greedy_policy(self):
        return np.argmax(self.Q, axis=1)

    def set_episode(self, episode):
        frac = min(1.0, episode / self.decay_episodes)
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.Q[encode(state)]))

    def learn(self):
        idx = self.rng.integers(self.size, size=BATCH)
        s, a, r = self.buf_s[idx], self.buf_a[idx], self.buf_r[idx]
        s2, done = self.buf_s2[idx], self.buf_done[idx]
        # target: r + gamma * max_a' Q_target(s', a'), no future after a REAL end
        y = r + self.gamma * (1 - done) * self.target.forward(s2).max(axis=1)
        q = self.net.forward(s, keep=True)
        err = q[np.arange(BATCH), a] - y
        grad = np.zeros_like(q)
        grad[np.arange(BATCH), a] = np.clip(err, -1, 1) / BATCH      # Huber loss
        self.net.backward(grad)
        self._Q = None

    def train_episode(self, env, seed=None):
        state = env.reset(seed)
        total = 0.0
        while True:
            action = self.act(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            self.visits[encode(state)] += 1
            p = self.pos
            self.buf_s[p] = one_hot([state])[0]; self.buf_s2[p] = one_hot([next_state])[0]
            self.buf_a[p], self.buf_r[p] = action, reward / REWARD_SCALE
            self.buf_done[p] = float(terminated)     # truncated is NOT an end
            self.pos = (p + 1) % BUFFER; self.size = min(self.size + 1, BUFFER)
            self.steps += 1
            if self.size >= WARMUP:
                self.learn()
            if self.steps % TARGET_EVERY == 0:
                self.target.copy_from(self.net)
            total += reward
            if terminated or truncated:
                return total, info
            state = next_state


def main(quick=False):
    cfg = {**CONFIG}
    seeds = cfg["seeds"]
    if quick:
        cfg = {**cfg, "train_episodes": 3000}
        seeds = [0]
    env = ChateauEnv(**cfg["env"])
    V_star, Q_star, _, _ = value_iteration(env, **cfg["vi"])
    reach = reachable_states(env)
    s0 = encode(START_STATE)

    from agents import OptimalAgent
    opt_ret = {s: evaluate(OptimalAgent(Q_star), s, cfg)["return"] for s in seeds}
    rows, curves = [], []
    os.makedirs(os.path.join(RESULTS, "qtables"), exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        agent, returns, ckpt = train_learner(DQNAgent, seed, cfg, Q_star, reach)
        ev = evaluate(agent, seed, cfg)
        row = {"agent": "DQN", "seed": seed, **ev,
               "pct_optimal": 100 * ev["return"] / opt_ret[seed],
               "agreement": policy_agreement(agent.greedy_policy(), Q_star, reach),
               "q_start": float(agent.Q[s0].max()), "v_start": float(V_star[s0]),
               "overestimation": overestimation(agent, V_star, reach),
               "episodes_to_90": episodes_to_level(returns, cfg["efficiency_level"] * opt_ret[seed],
                                                   cfg["efficiency_window"]),
               "train_seconds": time.time() - t0}
        rows.append(row)
        curves.append(returns)
        if not quick:
            np.save(os.path.join(RESULTS, "qtables", f"DQN_seed{seed}.npy"), agent.Q)
        print(f"seed {seed}: return {ev['return']:.2f} ({row['pct_optimal']:.1f}% of optimal), "
              f"escaped {ev['escaped']:.1f}%, caught {ev['caught']:.2f}%, steps {ev['steps']:.1f}, "
              f"agreement {row['agreement']:.1f}%, Q(start) {row['q_start']:.1f} vs {row['v_start']:.1f}, "
              f"{row['train_seconds']:.0f} s")
    if quick:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(RESULTS, "dqn_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary = {"agent": "DQN"}
    for k in fields[2:]:
        m, s = mean_std([r[k] if r[k] is not None else np.nan for r in rows])
        summary[k + "_mean"], summary[k + "_std"] = m, s
    with open(os.path.join(RESULTS, "dqn_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary)); w.writeheader(); w.writerow(summary)
    np.savez(os.path.join(RESULTS, "dqn_curves.npz"), returns=np.array(curves))
    print(f"\nDQN over 5 seeds: return {summary['return_mean']:.2f} ± {summary['return_std']:.2f}, "
          f"{summary['pct_optimal_mean']:.1f}% of optimal")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
