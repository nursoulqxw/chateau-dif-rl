"""
Agents for the Chateau d'If environment.

Baselines (no learning):
    RandomAgent             - uniform random action
    AlwaysDigAgent          - always DIG
    CautiousHeuristicAgent  - hand-written rule (strong baseline)

Learning agents (tabular, Q-table of shape 3168 x 4):
    QLearningAgent      - off-policy TD control: target uses max_a' Q(s',a')
    SARSAAgent          - on-policy TD control:  target uses Q(s',a') of the
                          action a' the agent really takes next
    ExpectedSARSAAgent  - on-policy TD control:  target uses the EXPECTED
                          value of Q(s',.) under the epsilon-greedy policy
    DoubleQLearningAgent - Q-learning with two tables, against overestimation

Planner (NOT learning, it knows the model):
    value_iteration()   - exact optimal values V*, Q* and policy
    OptimalAgent        - follows the optimal policy (upper-bound reference)

Every agent has act(state, greedy) -> action.
Learning agents also have train_episode(env, seed) which plays one episode
and updates the Q-table after every step.

Terminated vs truncated (important!):
    terminated = a TRUE end of the story (escaped, caught, drowned).
                 Nothing comes after it, so its future value is 0
                 -> target = r                      (no bootstrap)
    truncated  = we only stopped because of the 80-step time limit.
                 The next state is a normal state with a future, the step
                 counter is not part of the state, so the agent cannot even
                 see the limit coming
                 -> target = r + gamma * (value of next state)  (bootstrap)
"""

import os

import numpy as np

from env import (DIG, HIDE, TALK, SACK, N_STATES, N_ACTIONS, FARIA_TUNNEL,
                 START_STATE, encode, decode, reachable_states)


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
class RandomAgent:
    name = "Random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=True):
        return int(self.rng.integers(N_ACTIONS))


class AlwaysDigAgent:
    name = "AlwaysDig"

    def __init__(self, seed=None):
        pass  # deterministic, needs no randomness

    def act(self, state, greedy=True):
        return DIG


class CautiousHeuristicAgent:
    """Human-designed rule, checked from top to bottom:
    1. guard at the door                      -> HIDE (digging = +2 suspicion)
    2. Faria just died and >= 2 lessons       -> SACK (success prob >= 0.7)
    3. can meet Faria, or Faria alive and
       fewer than 2 lessons                   -> TALK (learn to dig faster)
    4. otherwise                              -> DIG
    """
    name = "Heuristic"

    def __init__(self, seed=None):
        pass  # deterministic

    def act(self, state, greedy=True):
        return self.rule(state)[0]

    def rule(self, state):
        """(action, which rule fired) -- the reason is shown in the web lab."""
        tunnel, guard, suspicion, knowledge, faria, night = state
        if guard == 2:
            return HIDE, "Rule 1: the guard is at the door, so HIDE (digging now = +2 suspicion)."
        if faria == 2 and knowledge >= 2:
            return SACK, "Rule 2: Faria just died and I have 2+ lessons, so SACK (escape chance >= 0.7)."
        if faria == 0 and tunnel >= FARIA_TUNNEL:
            return TALK, "Rule 3: the tunnel reached Faria's cell, so TALK to meet him."
        if faria == 1 and knowledge < 2:
            return TALK, "Rule 3: Faria is alive and I have fewer than 2 lessons, so TALK to learn."
        return DIG, "Rule 4: nothing else applies, so DIG."


# ----------------------------------------------------------------------------
# Tabular learning agents
# ----------------------------------------------------------------------------
class TabularAgent:
    """Shared parts of all learners: Q-table, epsilon-greedy policy,
    epsilon schedule. Subclasses only differ in the TD target."""
    name = "Tabular"

    def __init__(self, n_episodes, alpha=0.1, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, decay_fraction=0.7, seed=None):
        self.alpha = alpha                  # learning rate
        self.gamma = gamma                  # discount factor
        self.eps_start = eps_start
        self.eps_end = eps_end
        # Number of episodes over which epsilon goes linearly start -> end.
        self.decay_episodes = max(1, int(decay_fraction * n_episodes))
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)  # exploration + tie-breaking
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.visits = np.zeros(N_STATES, dtype=int)   # updates per state (for analysis)

    def set_episode(self, episode):
        """Linear epsilon decay. For a fixed epsilon use eps_start == eps_end."""
        frac = min(1.0, episode / self.decay_episodes)
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

    def greedy_action(self, s_idx):
        """argmax_a Q(s, a); ties are broken randomly (important at the start,
        when all Q-values are 0)."""
        q = self.Q[s_idx]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def act(self, state, greedy=False):
        """Epsilon-greedy action. greedy=True -> epsilon = 0 (evaluation)."""
        s_idx = encode(state)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))   # explore
        return self.greedy_action(s_idx)                # exploit

    def update(self, s, a, target):
        """The TD update shared by all three algorithms:
            Q(s,a) <- Q(s,a) + alpha * (target - Q(s,a))"""
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.visits[s] += 1

    def greedy_policy(self):
        """Deterministic greedy action for every state (first index on ties).
        Used to compare with the optimal policy."""
        return np.argmax(self.Q, axis=1)


class QLearningAgent(TabularAgent):
    """Q-learning (off-policy):
        target = r + gamma * max_a' Q(s',a')      (r only if terminated)
    It learns the value of the GREEDY policy, while it behaves epsilon-greedy.
    """
    name = "Q-learning"

    def train_episode(self, env, seed=None):
        state = env.reset(seed)
        total = 0.0
        while True:
            action = self.act(state)                       # epsilon-greedy
            next_state, reward, terminated, truncated, info = env.step(action)
            s, s2 = encode(state), encode(next_state)
            if terminated:                                 # true end: no future
                target = reward
            else:                                          # normal OR truncated
                target = reward + self.gamma * self.Q[s2].max()
            self.update(s, action, target)
            total += reward
            if terminated or truncated:
                return total, info
            state = next_state


class SARSAAgent(TabularAgent):
    """SARSA (on-policy):
        target = r + gamma * Q(s',a')             (r only if terminated)
    where a' is the action the agent will REALLY take next (epsilon-greedy).
    Name comes from the tuple (S, A, R, S', A').
    """
    name = "SARSA"

    def train_episode(self, env, seed=None):
        state = env.reset(seed)
        action = self.act(state)
        total = 0.0
        while True:
            next_state, reward, terminated, truncated, info = env.step(action)
            s, s2 = encode(state), encode(next_state)
            if terminated:                                 # true end: no future
                target = reward
            else:                                          # normal OR truncated
                next_action = self.act(next_state)         # choose a' first
                target = reward + self.gamma * self.Q[s2, next_action]
            self.update(s, action, target)
            total += reward
            if terminated or truncated:
                return total, info
            state, action = next_state, next_action


class ExpectedSARSAAgent(TabularAgent):
    """Expected SARSA (on-policy, lower variance than SARSA):
        target = r + gamma * sum_a' pi(a'|s') Q(s',a')   (r only if terminated)
    Under epsilon-greedy, pi gives every action eps/|A| plus (1 - eps) to the
    greedy action, so
        sum_a' pi(a'|s') Q(s',a') = eps * mean_a' Q(s',a') + (1 - eps) * max_a' Q(s',a')
    (With tied best actions the (1 - eps) is split between them, but they
    all have the same value max Q, so the formula is still exact.)
    """
    name = "Expected SARSA"

    def expected_value(self, s2):
        q = self.Q[s2]
        return self.epsilon * q.mean() + (1 - self.epsilon) * q.max()

    def train_episode(self, env, seed=None):
        state = env.reset(seed)
        total = 0.0
        while True:
            action = self.act(state)                       # epsilon-greedy
            next_state, reward, terminated, truncated, info = env.step(action)
            s, s2 = encode(state), encode(next_state)
            if terminated:                                 # true end: no future
                target = reward
            else:                                          # normal OR truncated
                target = reward + self.gamma * self.expected_value(s2)
            self.update(s, action, target)
            total += reward
            if terminated or truncated:
                return total, info
            state = next_state


class DoubleQLearningAgent(TabularAgent):
    """Double Q-learning (van Hasselt, 2010), against overestimation.
    Q-learning's target uses max_a' Q(s',a'): the max of NOISY estimates is
    biased upwards. Double Q keeps two tables, QA and QB. Each step a coin
    flip picks the table to update, e.g. QA:
        a*     = argmax_a' QA(s',a')          (QA chooses the action ...)
        target = r + gamma * QB(s', a*)       (... QB evaluates it)
    The agent acts epsilon-greedy on QA + QB; self.Q = (QA + QB) / 2 is
    used for the greedy policy and for all measurements.
    """
    name = "Double Q-learning"

    def __init__(self, n_episodes, **kwargs):
        super().__init__(n_episodes, **kwargs)
        self.QA = np.zeros((N_STATES, N_ACTIONS))
        self.QB = np.zeros((N_STATES, N_ACTIONS))

    def train_episode(self, env, seed=None):
        state = env.reset(seed)
        total = 0.0
        while True:
            action = self.act(state)              # epsilon-greedy on self.Q
            next_state, reward, terminated, truncated, info = env.step(action)
            s, s2 = encode(state), encode(next_state)
            # coin flip: which table learns this step
            learn, other = (self.QA, self.QB) if self.rng.random() < 0.5 else (self.QB, self.QA)
            if terminated:                                 # true end: no future
                target = reward
            else:                                          # normal OR truncated
                best_next = int(np.argmax(learn[s2]))
                target = reward + self.gamma * other[s2, best_next]
            learn[s, action] += self.alpha * (target - learn[s, action])
            self.visits[s] += 1
            self.Q[s] = (self.QA[s] + self.QB[s]) / 2      # keep the average in sync
            total += reward
            if terminated or truncated:
                return total, info
            state = next_state


# ----------------------------------------------------------------------------
# Value iteration: the exact optimal policy (reference, NOT a learning agent)
# ----------------------------------------------------------------------------
def value_iteration(env, gamma=0.99, theta=1e-8, max_iters=100_000):
    """Dynamic programming with the known model env.transition_probs.
    Repeats the Bellman optimality update until the values stop changing:
        Q*(s,a) = sum_{s'} P(s'|s,a) * [ r + gamma * V*(s') * (1 - terminated) ]
        V*(s)   = max_a Q*(s,a)
    Stops when max_s |V_new(s) - V(s)| < theta.
    The 80-step limit is ignored (it is not in the state) -> see limitations.
    RL agents do NOT get this model; they must learn from experience.
    Returns (V_star, Q_star, policy, n_iterations).
    """
    # 1) Write the whole model as flat arrays, one entry per outcome:
    #    row = s * N_ACTIONS + a, prob, next state, reward, terminated.
    rows, probs, nexts, rewards, terms = [], [], [], [], []
    for s in range(N_STATES):
        state = decode(s)
        for a in range(N_ACTIONS):
            for p, s2, r, term in env.transition_probs(state, a):
                rows.append(s * N_ACTIONS + a)
                probs.append(p)
                nexts.append(encode(s2))
                rewards.append(r)
                terms.append(term)
    rows, probs, nexts = np.array(rows), np.array(probs), np.array(nexts)
    rewards, alive = np.array(rewards), 1.0 - np.array(terms, dtype=float)

    # 2) Bellman optimality updates. np.bincount sums the weighted outcomes of
    #    each (s, a) row: this is the "sum over s'" in the formula above.
    V = np.zeros(N_STATES)
    for it in range(1, max_iters + 1):
        backup = probs * (rewards + gamma * V[nexts] * alive)
        Q = np.bincount(rows, weights=backup, minlength=N_STATES * N_ACTIONS)
        Q = Q.reshape(N_STATES, N_ACTIONS)
        V_new = Q.max(axis=1)
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < theta:
            break
    policy = optimal_actions(Q)
    return V, Q, policy, it


def optimal_actions(Q_star, tol=1e-6):
    """Deterministic optimal policy: among the actions within tol of the best
    value, take the lowest index (DIG < HIDE < TALK < SACK). Ties are real,
    e.g. a TALK that does nothing is exactly as good as HIDE."""
    best = Q_star.max(axis=1, keepdims=True)
    return np.argmax(Q_star >= best - tol, axis=1)   # first True per row


def save_optimal(V, Q, policy, out_dir="results"):
    """Save V*, Q* and the optimal policy as .npy files."""
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "optimal_V.npy"), V)
    np.save(os.path.join(out_dir, "optimal_Q.npy"), Q)
    np.save(os.path.join(out_dir, "optimal_policy.npy"), policy)


class OptimalAgent:
    """Follows the optimal policy from value iteration (upper-bound reference).
    Keeps Q* so the demo can show its action values."""
    name = "Optimal (VI)"

    def __init__(self, Q_star, seed=None):
        self.Q = Q_star
        self.policy = optimal_actions(Q_star)

    def act(self, state, greedy=True):
        return int(self.policy[encode(state)])


def policy_agreement(greedy_policy, Q_star, reachable, tol=1e-6):
    """Percent of reachable states where the agent's greedy action is an
    optimal action. greedy_policy: array state index -> action.
    We count an action as optimal if its Q* value is within tol of the best
    one, so equally good actions (e.g. HIDE vs a useless TALK) both count."""
    acts = greedy_policy[reachable]
    q = Q_star[reachable]
    good = q[np.arange(len(reachable)), acts] >= q.max(axis=1) - tol
    return 100.0 * good.mean()


# ----------------------------------------------------------------------------
# Evaluation helper (used by train.py and demo.py)
# ----------------------------------------------------------------------------
def play_episode(env, agent, seed=None):
    """Play one episode with the GREEDY policy (no learning).
    Returns (total_return, last_info, final_state)."""
    state = env.reset(seed)
    total = 0.0
    while True:
        action = agent.act(state, greedy=True)
        state, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return total, info, state


# ----------------------------------------------------------------------------
# Quick check: uv run python agents.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    from env import ChateauEnv, ACTION_NAMES, describe

    # 1) Tie-breaking: with an all-zero Q-table every action should appear.
    agent = QLearningAgent(n_episodes=100, seed=0)
    picks = [agent.greedy_action(0) for _ in range(400)]
    print("tie-breaking on a zero Q-row, counts per action:",
          np.bincount(picks, minlength=N_ACTIONS))

    # 2) Epsilon schedule: 1.0 -> 0.05 over the first 70% of episodes.
    agent = QLearningAgent(n_episodes=1000, seed=0)
    for ep in (0, 350, 700, 999):
        agent.set_episode(ep)
        print(f"episode {ep:4d}: epsilon = {agent.epsilon:.3f}")

    # 3) Truncation check: max_steps=1 so the FIRST step is truncated.
    #    The update must still bootstrap from the next state.
    env = ChateauEnv(max_steps=1)
    for cls in (QLearningAgent, SARSAAgent, ExpectedSARSAAgent, DoubleQLearningAgent):
        ag = cls(n_episodes=1, seed=0, eps_start=0.0, eps_end=0.0)
        tables = [ag.QA, ag.QB] if hasattr(ag, "QA") else [ag.Q]
        for table in tables + [ag.Q]:
            table[:] = 50.0                  # pretend every state is worth 50
        ag.rng = np.random.default_rng(0)
        _, info = ag.train_episode(env, seed=0)
        # the one value that changed, in the table that learned
        got = [t[encode(START_STATE)] for t in tables
               if np.any(t[encode(START_STATE)] != 50.0)][0]
        got = got[got != 50.0][0]
        want = 50 + 0.1 * (-1 + 0.99 * 50 - 50)   # bootstrapped target
        print(f"{cls.name:17s} truncated step: outcome={info['outcome']}, "
              f"Q = {got:.3f} (bootstrap gives {want:.3f}, no bootstrap "
              f"would give {50 + 0.1 * (-1 - 50):.3f})")
        assert abs(got - want) < 1e-9

    # 4) Value iteration.
    env = ChateauEnv()
    t0 = time.time()
    V, Q, policy, iters = value_iteration(env, gamma=0.99, theta=1e-8)
    save_optimal(V, Q, policy)
    print(f"\nvalue iteration: {iters} sweeps, {time.time() - t0:.1f} s, "
          f"V*(start) = {V[encode(START_STATE)]:.2f}  -> saved to results/")
    reach = reachable_states(env)
    print(f"reachable states: {len(reach)}")

    print("\nOptimal action in some states:")
    for st in [(0, 0, 0, 0, 0, 0), (2, 1, 0, 0, 0, 0), (2, 1, 0, 0, 0, 1),
               (2, 2, 0, 0, 0, 0), (5, 0, 0, 0, 0, 0), (6, 0, 0, 0, 1, 0),
               (6, 0, 0, 2, 2, 0), (6, 0, 0, 3, 2, 0), (9, 1, 2, 0, 1, 0)]:
        q = np.round(Q[encode(st)], 2)
        print(f"  {describe(st)} -> {ACTION_NAMES[policy[encode(st)]]:4s} Q* = {q}")

    # 5) Short training (seed 0) + greedy evaluation of every agent.
    n_train, n_eval = 3000, 1000
    learners = []
    for cls in (QLearningAgent, SARSAAgent, ExpectedSARSAAgent, DoubleQLearningAgent):
        env = ChateauEnv(seed=0)
        ag = cls(n_episodes=n_train, seed=0)
        t0 = time.time()
        for ep in range(n_train):
            ag.set_episode(ep)
            ag.train_episode(env)
        print(f"trained {cls.name:14s} {n_train} episodes in {time.time() - t0:.1f} s")
        learners.append(ag)

    agents = [RandomAgent(seed=0), AlwaysDigAgent(), CautiousHeuristicAgent()] \
        + learners + [OptimalAgent(Q)]
    print(f"\nGreedy evaluation, {n_eval} episodes, env seed 12345 "
          f"(learners trained only {n_train} episodes):")
    for ag in agents:
        env = ChateauEnv()
        env.reset(seed=12345)          # same evaluation seed for everyone
        res = [play_episode(env, ag) for _ in range(n_eval)]
        rets = np.array([r for r, _, _ in res])
        outs = [i["outcome"] for _, i, _ in res]
        rate = {o: np.mean([x == o for x in outs]) for o in
                ("escaped_tunnel", "escaped_sack", "drowned", "caught", "timeout")}
        lessons = np.mean([s[3] for _, _, s in res])
        agree = (policy_agreement(ag.greedy_policy(), Q, reach)
                 if hasattr(ag, "greedy_policy") else float("nan"))
        print(f"  {ag.name:14s} return={rets.mean():+7.2f}  tunnel={rate['escaped_tunnel']:5.1%} "
              f"sack={rate['escaped_sack']:5.1%} drowned={rate['drowned']:5.1%} "
              f"caught={rate['caught']:5.1%} timeout={rate['timeout']:5.1%} "
              f"lessons={lessons:.2f} agreement={agree:5.1f}%")
