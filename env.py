"""
Escape from Chateau d'If -- a small turn-based MDP (Markov Decision Process).

Story: Edmond Dantes digs a tunnel out of his prison cell. A guard patrols the
corridor; digging while the guard is close makes noise and raises suspicion.
When the tunnel reaches Abbe Faria's cell, Dantes can meet him and take
lessons: with 2+ lessons he digs twice as fast. Faria is old and may die.
On the turn he dies, Dantes can hide in Faria's burial sack and be thrown
into the sea: the more lessons he took, the better his chance to survive.

API copies the Gymnasium style (no Gymnasium dependency):
    state = env.reset(seed)
    state, reward, terminated, truncated, info = env.step(action)

State (fully observable) = (tunnel, guard, suspicion, knowledge, faria, night)
    tunnel     0..10  (10 = escaped through the tunnel)
    guard      0 far, 1 near, 2 at the door
    suspicion  0..2   (3 or more = caught)
    knowledge  0..3   lessons learned from Faria
    faria      0 not met, 1 met & alive, 2 just died (sack available THIS turn
               only), 3 dead (chance gone)
    night      0 day, 1 night
Total 11*3*3*4*4*2 = 3168 states (many unreachable, which is fine).

ONE SOURCE OF TRUTH: transition_probs(state, action) lists every possible
outcome with its exact probability. step() samples from that same function,
so the planner (value iteration) and the simulator can never disagree.

COMMON RANDOM NUMBERS (crn=True, used by the web lab and the tournament):
every random event type has its OWN random stream (noise, sack, faria, guard,
night), all made from the episode seed, and every stream is drawn exactly
once per step whether or not its result is used. Two prisoners with the same
seed therefore see the same guard path, the same day/night pattern and the
same Faria-death turn; only their decisions differ. Training (crn=False) uses
one stream, which is what all saved results in results/ were made with.
"""

from collections import deque

import numpy as np

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DIG, HIDE, TALK, SACK = 0, 1, 2, 3
ACTION_NAMES = ["DIG", "HIDE", "TALK", "SACK"]
# Names shown in the web game and the final report: room by room, no sack.
UI_ACTION_NAMES = ["MOVE", "HIDE", "TALK", "JUMP", "BACK"]
# BACK (one room back) exists only for the human player of the web game
# (ChateauEnv(allow_back=True)). The agents, training and all results use
# the 4 actions above; N_ACTIONS stays 4.
BACK = 4
GUARD_NAMES = ["far", "near", "door"]
FARIA_NAMES = ["not met", "alive", "just died", "dead"]

# Size of each state variable, in the order of the state tuple.
DIMS = (11, 3, 3, 4, 4, 2)   # tunnel, guard, suspicion, knowledge, faria, night
N_STATES = int(np.prod(DIMS))  # 3168
N_ACTIONS = 4

TUNNEL_GOAL = 10      # tunnel length needed to escape
FARIA_TUNNEL = 5      # tunnel must reach Faria's cell (>= 5) to meet him
CAUGHT_LEVEL = 3      # suspicion >= 3 means caught
MAX_KNOWLEDGE = 3
FAST_DIG_KNOWLEDGE = 2  # with >= 2 lessons, DIG gives +2
START_STATE = (0, 0, 0, 0, 0, 0)

# Possible values of info["outcome"]. None = the episode goes on.
OUTCOMES = ["escaped_tunnel", "escaped_sack", "drowned", "caught", "timeout"]


# ----------------------------------------------------------------------------
# State <-> integer index (needed for the Q-table rows)
# ----------------------------------------------------------------------------
def encode(state):
    """State tuple -> unique integer 0..3167 (mixed-radix number: each
    'digit' has its own base, given by DIMS)."""
    index = 0
    for value, size in zip(state, DIMS):
        index = index * size + value
    return index


def decode(index):
    """Inverse of encode(): integer -> state tuple."""
    values = []
    for size in reversed(DIMS):
        index, value = divmod(index, size)
        values.append(value)
    return tuple(reversed(values))


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
class ChateauEnv:
    """The Chateau d'If escape environment. All numbers are constructor
    arguments, so experiments can change them."""

    def __init__(self, noise_day=0.2, noise_night=0.1,
                 p_approach_day=0.4, p_approach_night=0.15,
                 p_near_to_door=0.5, p_faria_death=0.05, p_night_flip=0.2,
                 sack_base=0.3, sack_per_lesson=0.2,
                 faria_bonus=0.0, max_steps=80, seed=None, crn=False, allow_back=False,
                 door_suspicion=2, can_be_caught=True):
        self.noise_day = noise_day              # P(noise) digging, guard near, day
        self.noise_night = noise_night          # same at night
        self.p_approach_day = p_approach_day    # P(guard far -> near), day
        self.p_approach_night = p_approach_night
        self.p_near_to_door = p_near_to_door    # P(guard near -> door)
        self.p_faria_death = p_faria_death      # P(Faria dies) per turn while alive
        self.p_night_flip = p_night_flip        # P(day <-> night) per turn
        self.sack_base = sack_base              # sack success = base + per_lesson * knowledge
        self.sack_per_lesson = sack_per_lesson
        self.faria_bonus = faria_bonus          # optional shaping, once when meeting Faria
        self.max_steps = max_steps
        self.allow_back = allow_back            # web game only: the human may go 1 room back
        self.door_suspicion = door_suspicion    # suspicion added by moving with the guard at the door
        self.can_be_caught = can_be_caught      # web game only (your Dantes): False = suspicion stops at 2

        self.step_reward = -1.0
        self.escape_reward = 100.0
        self.fail_reward = -100.0               # caught or drowned

        self.crn = crn                          # common-random-numbers mode
        self._seed_rngs(seed)
        self.state = None
        self.steps = 0
        self.done = True
        self._cache = {}   # (state, action) -> outcomes, filled by step()

    # ------------------------------------------------------------------
    # Gymnasium-style API
    # ------------------------------------------------------------------
    def reset(self, seed=None):
        """Start a new episode. If a seed is given, re-create the generator."""
        if seed is not None:
            self._seed_rngs(seed)
        self.state = START_STATE   # no tunnel, guard far, no suspicion, day
        self.steps = 0
        self.done = False
        return self.state

    # One random stream per event type (only used when crn=True).
    STREAMS = ("noise", "sack", "faria", "guard", "night")

    def _seed_rngs(self, seed):
        """All randomness goes through numpy default_rng(seed). In crn mode
        the generator is split into 5 independent child streams."""
        self.rng = np.random.default_rng(seed)
        self.streams = dict(zip(self.STREAMS, self.rng.spawn(len(self.STREAMS))))

    def step(self, action):
        """Sample one outcome of the exact model (transition_probs)."""
        if self.done:
            raise RuntimeError("Episode is over: call reset() first.")
        if action not in range(N_ACTIONS) and not (action == BACK and self.allow_back):
            raise ValueError(f"Invalid action {action}")

        if self.crn:
            # Draw every stream exactly once, even if its value is not used,
            # so all prisoners with the same seed stay in step.
            u = {name: float(g.random()) for name, g in self.streams.items()}
            next_state, reward, terminated, outcome = self._sample_crn(self.state, action, u)
        else:
            next_state, reward, terminated, outcome = self._sample_single(action)

        self.steps += 1
        truncated = (not terminated) and self.steps >= self.max_steps
        self.done = terminated or truncated
        self.state = next_state

        info = {
            "outcome": "timeout" if truncated else outcome,
            "escaped": outcome in ("escaped_tunnel", "escaped_sack"),
            "caught": outcome == "caught",
            "drowned": outcome == "drowned",
            "timeout": truncated,
            "steps": self.steps,
        }
        return next_state, reward, terminated, truncated, info

    def _sample_single(self, action):
        """Training sampler: ONE uniform number per step picks an outcome of
        transition_probs (all saved results were made with this)."""
        # The outcome list of (state, action) never changes, so we compute it
        # once with transition_probs and remember it (only for speed).
        key = (self.state, action)
        if key not in self._cache:
            outcomes = self.transition_probs(self.state, action, with_outcome=True)
            cum_probs = np.cumsum([o[0] for o in outcomes])
            self._cache[key] = (outcomes, cum_probs)
        outcomes, cum_probs = self._cache[key]
        # Sample outcome i with probability p_i: draw u ~ Uniform(0,1) and take
        # the first i whose cumulative probability is above u.
        u = self.rng.random()
        i = min(int(np.searchsorted(cum_probs, u, side="right")), len(outcomes) - 1)
        _, next_state, reward, terminated, outcome = outcomes[i]
        return next_state, reward, terminated, outcome

    def _sample_crn(self, state, action, u):
        """Lab sampler: each random part of the model uses its own uniform
        number u[stream]. It uses the SAME helper functions as
        transition_probs, so the probabilities are identical."""
        guard, night = state[1], state[5]
        effects, stream = self._action_effects(state, action)
        effect = pick([(e, e[0]) for e in effects], u[stream] if stream else 0.0)
        _, t, s, k, f, rew, sack = effect
        final = self._terminal(guard, night, t, s, k, f, rew, sack)
        if final is not None:
            return final[1], final[2], True, final[4]
        new_f = pick(self._faria_probs(f), u["faria"])
        new_g = pick(self._guard_probs(guard, night), u["guard"])
        new_n = pick(self._night_probs(night), u["night"])
        return (t, new_g, s, k, new_f, new_n), rew, False, None

    # ------------------------------------------------------------------
    # The exact model
    # ------------------------------------------------------------------
    def transition_probs(self, state, action, with_outcome=False):
        """Enumerate ALL outcomes of (state, action) with exact probabilities.

        Returns a list of (prob, next_state, reward, terminated). With
        with_outcome=True each item also has an outcome label (used by step()
        to fill info). The max_steps limit is NOT part of the model: it is not
        in the state, so planning ignores it.
        """
        guard, night = state[1], state[5]
        effects, _ = self._action_effects(state, action)

        results = []
        for p, t, s, k, f, rew, sack in effects:
            if p <= 0:
                continue
            final = self._terminal(guard, night, t, s, k, f, rew, sack)
            if final is not None:
                results.append((p,) + final[1:])
            else:
                # Not terminal: Faria, guard and night change independently.
                for new_f, pf in self._faria_probs(f):
                    for new_g, pg in self._guard_probs(guard, night):
                        for new_n, pn in self._night_probs(night):
                            prob = p * pf * pg * pn
                            if prob > 0:
                                results.append((prob, (t, new_g, s, k, new_f, new_n),
                                                rew, False, None))
        if with_outcome:
            return results
        return [res[:4] for res in results]

    def _action_effects(self, state, action):
        effects, stream = self._raw_effects(state, action)
        if not self.can_be_caught:               # web game only: suspicion stops at 2, never caught
            effects = [(p, t, min(s, CAUGHT_LEVEL - 1), k, f, rew, sack)
                       for p, t, s, k, f, rew, sack in effects]
        return effects, stream

    def _raw_effects(self, state, action):
        """Step 1 of the model: the direct effect of the action, using the
        CURRENT (observed) state. Returns (effects, stream):
          effects = list of (prob, tunnel, suspicion, knowledge, faria, reward, sack)
                    where sack is None, "ok" (survived) or "fail" (drowned);
          stream  = which random stream decides between the effects in crn
                    mode ("noise", "sack" or None if there is only one effect).
        """
        tunnel, guard, suspicion, knowledge, faria, night = state
        r = self.step_reward

        if action == DIG:
            new_t = min(TUNNEL_GOAL, tunnel + (2 if knowledge >= FAST_DIG_KNOWLEDGE else 1))
            if guard == 1:                         # near: noise is random
                p_noise = self.noise_night if night else self.noise_day
                return [(p_noise, new_t, suspicion + 1, knowledge, faria, r, None),
                        (1 - p_noise, new_t, suspicion, knowledge, faria, r, None)], "noise"
            if guard == 2:                         # at the door: surely heard
                return [(1.0, new_t, suspicion + self.door_suspicion, knowledge, faria, r, None)], None
            return [(1.0, new_t, suspicion, knowledge, faria, r, None)], None

        if action == BACK:                         # web game only: 1 room back, same noise
            new_t = max(0, tunnel - 1)               # rules as moving forward
            if guard == 1:
                p_noise = self.noise_night if night else self.noise_day
                return [(p_noise, new_t, suspicion + 1, knowledge, faria, r, None),
                        (1 - p_noise, new_t, suspicion, knowledge, faria, r, None)], "noise"
            if guard == 2:
                return [(1.0, new_t, suspicion + self.door_suspicion, knowledge, faria, r, None)], None
            return [(1.0, new_t, suspicion, knowledge, faria, r, None)], None

        if action == TALK:
            new_f, new_k, new_r = faria, knowledge, r
            if faria == 0 and tunnel >= FARIA_TUNNEL:   # first meeting
                new_f, new_r = 1, r + self.faria_bonus
            elif faria == 1:                            # a lesson
                new_k = min(MAX_KNOWLEDGE, knowledge + 1)
            new_s = suspicion + (1 if guard == 2 else 0)  # talking near the door
            return [(1.0, tunnel, new_s, new_k, new_f, new_r, None)], None

        if action == SACK and faria == 2:               # gamble on the burial sack
            p_ok = self.sack_base + self.sack_per_lesson * knowledge
            return [(p_ok, tunnel, suspicion, knowledge, faria, r, "ok"),
                    (1 - p_ok, tunnel, suspicion, knowledge, faria, r, "fail")], "sack"

        # HIDE, or SACK when there is no burial: nothing happens
        return [(1.0, tunnel, suspicion, knowledge, faria, r, None)], None

    def _terminal(self, guard, night, t, s, k, f, rew, sack):
        """Step 2 of the model: does this effect end the episode? Returns
        (1.0, next_state, reward, True, outcome) or None if the game goes on."""
        if s >= CAUGHT_LEVEL:
            # suspicion is capped at 2 so the terminal state can be encoded
            return (1.0, (t, guard, CAUGHT_LEVEL - 1, k, f, night),
                    rew + self.fail_reward, True, "caught")
        if t >= TUNNEL_GOAL:
            return (1.0, (t, guard, s, k, f, night), rew + self.escape_reward, True, "escaped_tunnel")
        if sack == "ok":
            return (1.0, (t, guard, s, k, f, night), rew + self.escape_reward, True, "escaped_sack")
        if sack == "fail":
            return (1.0, (t, guard, s, k, f, night), rew + self.fail_reward, True, "drowned")
        return None

    def _faria_probs(self, faria):
        """Faria events: a just-died chance is missed after one turn; while
        alive he dies with p_faria_death."""
        if faria == 2:
            return [(3, 1.0)]
        if faria == 1:
            return [(2, self.p_faria_death), (1, 1 - self.p_faria_death)]
        return [(faria, 1.0)]

    def _guard_probs(self, guard, night):
        """Guard patrol: far -> near (less often at night), near -> door (0.5)
        or back to far, door -> far always."""
        if guard == 0:
            p = self.p_approach_night if night else self.p_approach_day
            return [(1, p), (0, 1 - p)]
        if guard == 1:
            return [(2, self.p_near_to_door), (0, 1 - self.p_near_to_door)]
        return [(0, 1.0)]

    def _night_probs(self, night):
        """Day and night swap with probability p_night_flip."""
        return [(1 - night, self.p_night_flip), (night, 1 - self.p_night_flip)]


def pick(options, u):
    """options = list of (value, prob) summing to 1; u ~ Uniform(0,1).
    Returns the value whose cumulative-probability interval contains u, so
    each value is returned with exactly its probability."""
    total = 0.0
    for value, prob in options:
        total += prob
        if u < total:
            return value
    return options[-1][0]   # only reached through rounding (u very close to 1)


def reachable_states(env):
    """All non-terminal states reachable from the start state (breadth-first
    search over transition_probs with every action). Returns sorted indices."""
    seen = {encode(START_STATE)}
    queue = deque([START_STATE])
    while queue:
        state = queue.popleft()
        for a in range(N_ACTIONS):
            for p, s2, r, done in env.transition_probs(state, a):
                idx = encode(s2)
                if not done and idx not in seen:
                    seen.add(idx)
                    queue.append(s2)
    return sorted(seen)


def describe(state):
    """Short human-readable text of a state, for printing."""
    t, g, s, k, f, n = state
    return (f"tunnel={t:2d} guard={GUARD_NAMES[g]:4s} susp={s} know={k} "
            f"faria={FARIA_NAMES[f]:9s} {'night' if n else 'day  '}")


# ----------------------------------------------------------------------------
# Sanity checks: uv run python env.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import itertools

    env = ChateauEnv(seed=0)

    # (a) encode/decode roundtrip for every state
    all_states = list(itertools.product(*[range(d) for d in DIMS]))
    assert len(all_states) == N_STATES
    assert sorted(encode(s) for s in all_states) == list(range(N_STATES))
    assert all(decode(encode(s)) == s for s in all_states)
    print(f"[OK] encode/decode roundtrip for all {N_STATES} states")

    # (b) the model is a valid probability distribution everywhere
    worst = 0.0
    for s in all_states:
        for a in range(N_ACTIONS):
            outs = env.transition_probs(s, a)
            total = sum(p for p, *_ in outs)
            worst = max(worst, abs(total - 1))
            for p, s2, r, d in outs:
                assert 0 < p <= 1 and 0 <= encode(s2) < N_STATES
    assert worst < 1e-12
    print(f"[OK] probabilities sum to 1 for all {N_STATES} x {N_ACTIONS} "
          f"state-action pairs (max error {worst:.1e})")

    # (c) hand-made rule checks on the exact model
    def prob_of(state, action, cond):
        """Total probability of the outcomes where cond(next, reward, done)."""
        return sum(p for p, s2, r, d in env.transition_probs(state, action)
                   if cond(s2, r, d))

    S = (3, 2, 0, 0, 0, 0)                               # DIG at the door: +2 susp
    assert prob_of(S, DIG, lambda s2, r, d: s2[0] == 4 and s2[2] == 2) == 1
    S = (3, 1, 0, 0, 0, 1)                               # DIG near at night: 10% noise
    assert abs(prob_of(S, DIG, lambda s2, r, d: s2[2] == 1) - 0.1) < 1e-12
    S = (3, 1, 0, 0, 0, 0)                               # ... and 20% by day
    assert abs(prob_of(S, DIG, lambda s2, r, d: s2[2] == 1) - 0.2) < 1e-12
    S = (6, 0, 0, 2, 1, 0)                               # 2 lessons: DIG gives +2
    assert prob_of(S, DIG, lambda s2, r, d: s2[0] == 8) == 1
    S = (5, 0, 0, 0, 0, 0)                               # TALK at tunnel 5 meets Faria
    assert prob_of(S, TALK, lambda s2, r, d: s2[4] in (1, 2)) == 1
    S = (4, 0, 0, 0, 0, 0)                               # too early: wasted
    assert prob_of(S, TALK, lambda s2, r, d: s2[4] == 0 and s2[3] == 0) == 1
    S = (5, 0, 0, 1, 1, 0)                               # TALK with Faria: a lesson
    assert prob_of(S, TALK, lambda s2, r, d: s2[3] == 2) == 1
    S = (5, 0, 0, 1, 1, 0)                               # Faria dies with p 0.05
    assert abs(prob_of(S, HIDE, lambda s2, r, d: s2[4] == 2) - 0.05) < 1e-12
    S = (5, 0, 0, 2, 2, 0)                               # sack, 2 lessons: 0.3+0.4
    assert abs(prob_of(S, SACK, lambda s2, r, d: d and r == 99) - 0.7) < 1e-12
    assert abs(prob_of(S, SACK, lambda s2, r, d: d and r == -101) - 0.3) < 1e-12
    assert prob_of(S, HIDE, lambda s2, r, d: s2[4] == 3) == 1   # chance missed
    S = (5, 0, 0, 2, 1, 0)                               # SACK while Faria alive: wasted
    assert prob_of(S, SACK, lambda s2, r, d: not d) == 1
    S = (9, 2, 1, 0, 0, 0)                               # caught beats escape
    assert prob_of(S, DIG, lambda s2, r, d: d and r == -101) == 1
    S = (5, 0, 0, 0, 1, 0)                               # night flips with p 0.2
    assert abs(prob_of(S, HIDE, lambda s2, r, d: s2[5] == 1) - 0.2) < 1e-12
    S = (5, 0, 0, 0, 1, 1)                               # guard approaches at night 0.15
    assert abs(prob_of(S, HIDE, lambda s2, r, d: s2[1] == 1) - 0.15) < 1e-12
    print("[OK] hand-made rule checks passed")

    # (d) step() really samples from transition_probs: compare frequencies
    S, n = (5, 1, 0, 2, 1, 0), 20000
    model = {}
    for p, s2, r, d in env.transition_probs(S, DIG):
        model[(s2, r)] = model.get((s2, r), 0) + p
    counts = {}
    for _ in range(n):
        env.reset()
        env.state = S
        s2, r, *_ = env.step(DIG)
        counts[(s2, r)] = counts.get((s2, r), 0) + 1
    err = max(abs(counts.get(k, 0) / n - p) for k, p in model.items())
    assert set(counts) <= set(model) and err < 0.02
    print(f"[OK] step() frequencies match the model ({len(model)} outcomes, "
          f"max error {err:.3f} over {n} samples)")

    # (d2) crn=True also samples from transition_probs: check several
    # (state, action) pairs where noise, sack, Faria, guard and night matter.
    crn_env = ChateauEnv(seed=0, crn=True)
    n, worst = 20000, 0.0
    cases = [((5, 1, 0, 2, 1, 0), DIG), ((5, 0, 0, 2, 2, 1), SACK),
             ((6, 1, 1, 1, 1, 1), HIDE), ((5, 2, 0, 0, 0, 0), TALK)]
    for S, a in cases:
        model = {}
        for p, s2, r, d in crn_env.transition_probs(S, a):
            model[(s2, r)] = model.get((s2, r), 0) + p
        counts = {}
        for _ in range(n):
            crn_env.reset()
            crn_env.state = S
            s2, r, *_ = crn_env.step(a)
            counts[(s2, r)] = counts.get((s2, r), 0) + 1
        assert set(counts) <= set(model)
        worst = max(worst, max(abs(counts.get(k, 0) / n - p) for k, p in model.items()))
    assert worst < 0.02
    print(f"[OK] crn step() frequencies match the model ({len(cases)} cases, "
          f"max error {worst:.3f} over {n} samples each)")

    # (d3) common random numbers: same seed, DIFFERENT actions -> identical
    # guard path, day/night pattern and Faria-death turn.
    def run(policy, seed=7, turns=40):
        e = ChateauEnv(seed=seed, crn=True, max_steps=200)
        s = e.reset(seed=seed)
        e.state = s = (5, 0, 0, 0, 1, 0)   # Faria already met, so he can die
        path = []
        for _ in range(turns):
            s, r, term, trunc, info = e.step(policy(s))
            path.append((s[1], s[5], s[4] >= 2))
            if term:
                break
        return path
    hider = run(lambda s: HIDE)
    student = run(lambda s: TALK if s[1] != 2 else HIDE)  # takes lessons, never caught
    assert len(hider) == len(student) == 40 and hider == student
    assert any(died for _, _, died in hider)              # Faria died in this run
    print(f"[OK] crn: a hider and a student see the same guard / night / Faria "
          f"path for all {len(hider)} turns")

    # (e) reachable states from the start (BFS)
    reach = reachable_states(env)
    print(f"[OK] {len(reach)} of {N_STATES} states are reachable (non-terminal)")

    # (f) 3 random episodes, printing every step
    for ep in range(3):
        state = env.reset(seed=ep)
        agent_rng = np.random.default_rng(1000 + ep)
        total = 0.0
        print(f"\n=== Random episode {ep} (env seed {ep}) ===")
        print(f"start      {describe(state)}")
        while True:
            action = int(agent_rng.integers(N_ACTIONS))
            state, reward, term, trunc, info = env.step(action)
            total += reward
            print(f"step {info['steps']:2d} {ACTION_NAMES[action]:4s} -> "
                  f"{describe(state)} r={reward:+5.0f}")
            if term or trunc:
                print(f"--> {info['outcome'].upper()} after {info['steps']} steps, "
                      f"return = {total:+.0f}")
                break
