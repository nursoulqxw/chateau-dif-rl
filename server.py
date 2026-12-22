"""
Chateau d'If -- RL Project: a small web server for races between prisoners.

Run:   uv run uvicorn server:app --reload     then open http://127.0.0.1:8000

Several prisoners (RL policies and a human) try to escape the SAME prison
with the SAME random events. Every prisoner has its own copy of ChateauEnv
with crn=True (common random numbers, see env.py) and the same seed, so they
all see the same guard path, day/night pattern and Faria-death turn; only
their decisions differ.

The rules live ONLY in env.py. This file never computes a transition itself:
it calls env.step() and the agents from agents.py, and sends the results to
the browser as JSON. Races are kept in memory (a dict), there is no database.

API
    GET  /api/policies                 -> available policies
    POST /api/race                     -> new race, first state of every lane
    POST /api/race/{id}/step           -> play one turn for every prisoner
    POST /api/tournament               -> many seeds, summary table
    The Abbé's School, training in the browser (see training_lab.py):
    POST /api/lab/train                -> train a learner from scratch (background)
    GET  /api/lab/jobs/{id}            -> training progress (live curves)
    GET  /api/lab/models[/{id}]        -> the model garage / one model with curves
    GET  /api/lab/policy               -> policy map of a model vs the optimal policy
    POST /api/lab/benchmark            -> every model on the same held-out episodes
"""

import os
import threading
import uuid
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents import (AlwaysDigAgent, CautiousHeuristicAgent, OptimalAgent,
                    RandomAgent, value_iteration)
from env import (UI_ACTION_NAMES as ACTION_NAMES, FARIA_NAMES, GUARD_NAMES, HIDE, N_ACTIONS,
                 TUNNEL_GOAL, ChateauEnv, encode)
import training_lab as lab

QTABLE_DIR = os.path.join("results", "qtables")

# Difficulty = how often the guard walks from far to near during the day.
# All agents were trained on "normal" (0.4); easy / hard test robustness.
DIFFICULTY = {"easy": 0.25, "normal": 0.4, "hard": 0.55}
# Web-game races only: Faria dies more often (25% per turn instead of 5%), so
# the jump can be shown in a live demo. Training, all saved results, the
# report and the tournament below keep the original 5%.
GAME_FARIA_DEATH = 0.25
REPORT_FARIA_DEATH = 0.05
# Also races only: a calmer guard (near -> door 25% instead of 50%) and
# every noise is exactly +1 suspicion (at the door too, instead of +2), so
# you are always caught on the 3rd noise.
GAME_RULES = dict(p_faria_death=GAME_FARIA_DEATH, p_near_to_door=0.25, door_suspicion=1)

# Policy id -> (label shown in the browser, kind, Q-table file or None)
POLICIES = {
    "qlearning":      ("Q-learning",            "table", "Q-learning_seed0.npy"),
    "sarsa":          ("SARSA",                 "table", "SARSA_seed0.npy"),
    "expected_sarsa": ("Expected SARSA",        "table", "Expected_SARSA_seed0.npy"),
    "double_q":       ("Double Q-learning",     "table", "Double_Q-learning_seed0.npy"),
    "optimal":        ("Optimal (VI oracle)",   "oracle", None),
    "heuristic":      ("Cautious heuristic",    "rule", None),
    "greedy_digger":  ("Greedy mover",         "rule", None),
    "random":         ("Random",                "rule", None),
    "human":          ("Human",                 "human", None),
}
MISSING_MSG = "Q-table missing: run `uv run python train.py` first"


def policy_info(policy):
    """(label, kind, file) of a policy id. "lab:<id>" = a model trained in
    the Abbé's School, "lab:<id>@k" = its k-th training snapshot (kept in
    memory, greedy w.r.t. its own Q-table)."""
    if policy.startswith("lab:"):
        return lab_lookup(policy)[0], "lab", None
    if policy not in POLICIES:
        raise HTTPException(400, f"Unknown policy {policy!r}")
    return POLICIES[policy]


def lab_lookup(policy):
    """(label, Q-table, model) of a lab policy, or a 400 error."""
    try:
        return lab.lookup(policy)
    except (KeyError, IndexError, ValueError):
        raise HTTPException(400, f"Unknown School model {policy!r} (the server was restarted?)")


# ----------------------------------------------------------------------------
# Loading policies
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_qtable(filename):
    """Saved Q-table (3168 x 4) of training seed 0, or None if missing."""
    path = os.path.join(QTABLE_DIR, filename)
    return np.load(path) if os.path.exists(path) else None


@lru_cache(maxsize=None)
def optimal_Q(difficulty, game=False):
    """Q* of value iteration for this difficulty (computed once, ~1 s).
    The oracle knows the model, so it is re-planned for easy / hard
    and for the game's Faria-death chance."""
    env = ChateauEnv(p_approach_day=DIFFICULTY[difficulty], **(GAME_RULES if game else {}))
    _, Q, _, _ = value_iteration(env)
    return Q


def make_agent(policy, difficulty, seed, game=False):
    """Agent object with act(state), or None for the human."""
    label, kind, filename = policy_info(policy)
    if kind == "lab":
        return OptimalAgent(lab_lookup(policy)[1])
    if kind == "table":
        Q = load_qtable(filename)
        if Q is None:
            raise HTTPException(400, f"{label}: {MISSING_MSG}")
        return OptimalAgent(Q)          # greedy w.r.t. this Q-table
    if kind == "oracle":
        return OptimalAgent(optimal_Q(difficulty, game))
    if policy == "heuristic":
        return CautiousHeuristicAgent()
    if policy == "greedy_digger":
        return AlwaysDigAgent()
    if policy == "random":
        return RandomAgent(seed=seed)   # own generator, separate from the env
    return None                         # human


def action_values(policy, difficulty, state, game=False):
    """Values of the 4 actions for the inspector panel, and their source.
    Policies without their own values show what Q-learning would think."""
    label, kind, filename = policy_info(policy)
    s = encode(state)
    if kind == "lab":
        return lab_lookup(policy)[1][s].tolist(), f"learned Q(s,a) of {label}"
    if kind == "table":
        return load_qtable(filename)[s].tolist(), f"learned Q(s,a) of {label}"
    if kind == "oracle":
        return optimal_Q(difficulty, game)[s].tolist(), "exact Q*(s,a) from value iteration"
    Q = load_qtable(POLICIES["qlearning"][2])
    if Q is None:
        return None, MISSING_MSG
    return Q[s].tolist(), f"what Q-learning would think ({label} has no values)"


# ----------------------------------------------------------------------------
# A race: one lane (prisoner) per policy, all with the same seed
# ----------------------------------------------------------------------------
class Lane:
    def __init__(self, name, policy, seed, difficulty):
        self.name, self.policy = name, policy
        self.agent = make_agent(policy, difficulty, seed, game=True)
        self.env = ChateauEnv(p_approach_day=DIFFICULTY[difficulty], crn=True,
                              allow_back=(policy == "human"),     # only you can go back
                              can_be_caught=(policy != "human"),  # you: suspicion stops at 2
                              **GAME_RULES)   # only you can go back
        self.state = self.env.reset(seed=seed)
        self.total, self.steps = 0.0, 0
        self.last_action, self.last_reward = None, None
        self.outcome = None                 # set when the run ends
        self.history = []                   # (action name, reward) per turn

    def step(self, action):
        self.state, reward, term, trunc, info = self.env.step(action)
        self.total += reward
        self.steps += 1
        self.last_action, self.last_reward = ACTION_NAMES[action], reward
        self.history.append((ACTION_NAMES[action], reward))
        if term or trunc:
            self.outcome = info["outcome"]


class Race:
    def __init__(self, seed, difficulty, prisoners):
        if difficulty not in DIFFICULTY:
            raise HTTPException(400, f"Unknown difficulty {difficulty!r}")
        if not 1 <= len(prisoners) <= 6:
            raise HTTPException(400, "A race needs 1 to 6 prisoners")
        self.seed, self.difficulty = seed, difficulty
        self.lanes = [Lane(p.name, p.policy, seed, difficulty) for p in prisoners]
        # The "world" is one more env with the same seed that always HIDEs.
        # HIDE never ends an episode early and does not change the guard or
        # the night, so it shows the shared guard / day-night state, even
        # after every prisoner has finished.
        self.world = ChateauEnv(p_approach_day=DIFFICULTY[difficulty], crn=True,
                                max_steps=10**9, **GAME_RULES)
        self.world_state = self.world.reset(seed=seed)
        self.turn = 0
        self.max_turns = self.lanes[0].env.max_steps
        self.lock = threading.Lock()

    def active(self):
        return [lane for lane in self.lanes if lane.outcome is None]

    def waiting_for_human(self):
        return any(lane.agent is None for lane in self.active())

    def step(self, human_action):
        """One turn: every active prisoner takes one action."""
        if not self.active():
            raise HTTPException(400, "The race is over")
        if self.waiting_for_human() and human_action is None:
            raise HTTPException(400, "Waiting for your move (D / H / T / S)")
        for lane in self.active():
            action = human_action if lane.agent is None else lane.agent.act(lane.state)
            lane.step(int(action))
        self.world_state, *_ = self.world.step(HIDE)
        self.turn += 1

    def to_json(self):
        _, guard, _, _, _, night = self.world_state
        return {
            "seed": self.seed, "difficulty": self.difficulty,
            "turn": self.turn, "max_turns": self.max_turns,
            "guard": GUARD_NAMES[guard], "night": bool(night),
            "over": not self.active(),
            "waiting_for_human": self.waiting_for_human(),
            "lanes": [lane_json(lane, self.difficulty) for lane in self.lanes],
        }


def ui_text(s):
    """The heuristic's own sentences use the code names; show the game names."""
    for a, b in (("DIG", "MOVE"), ("SACK", "JUMP"), ("digging", "moving"),
                 ("the tunnel reached Faria's cell", "I reached Faria's cell")):
        s = s.replace(a, b)
    return s


def explain(lane, difficulty, values):
    """Plain-English reason for the next action, built from the real values
    or the real rule (shown under "Why this decision?" in the inspector)."""
    label, kind, _ = policy_info(lane.policy)
    if lane.outcome is not None:
        return None
    if lane.policy == "human":
        return "Your decision. The bars show what Q-learning would think in your state."
    if lane.policy == "random":
        return "Random has no values and no rule: each action has probability 1/4."
    if lane.policy == "greedy_digger":
        return "The greedy mover always MOVEs. It never looks at the guard."
    if lane.policy == "heuristic":
        return ui_text(lane.agent.rule(lane.state)[1])
    order = sorted(range(N_ACTIONS), key=lambda a: -values[a])
    best, second = order[0], order[1]
    gap = values[best] - values[second]
    if kind == "oracle":
        return (f"The oracle knows the exact model. Value iteration gives "
                f"Q*({ACTION_NAMES[best]}) = {values[best]:.1f}, the highest; the next best, "
                f"{ACTION_NAMES[second]}, would lose {gap:.2f} in expected return.")
    tie = " (a tie: the lowest action index wins)" if gap < 1e-6 else ""
    if kind == "lab":
        m = lab_lookup(lane.policy)[2]
        return (f"{label} picks the action with the highest learned value: "
                f"Q({ACTION_NAMES[best]}) = {values[best]:.1f}, next best {ACTION_NAMES[second]} = "
                f"{values[second]:.1f}{tie}. Taught in the Abbé's School ({m['name']}, "
                f"{m['episodes']} episodes, seed {m['seed']}); it does not learn while racing.")
    return (f"{label} picks the action with the highest learned value: "
            f"Q({ACTION_NAMES[best]}) = {values[best]:.1f}, next best {ACTION_NAMES[second]} = "
            f"{values[second]:.1f}{tie}. The Q-table was trained before the race "
            f"(training seed 0); the agent does not learn while racing.")


def lane_json(lane, difficulty):
    t, g, s, k, f, n = lane.state
    values, source = action_values(lane.policy, difficulty, lane.state, game=True)
    # The action the policy will choose next (only for deterministic ones).
    label, kind, _ = policy_info(lane.policy)
    next_action = None
    deterministic = kind in ("table", "oracle", "lab") or lane.policy in ("heuristic", "greedy_digger")
    if lane.outcome is None and deterministic:
        next_action = ACTION_NAMES[lane.agent.act(lane.state)]
    return {
        "name": lane.name, "policy": lane.policy, "label": label,
        "state": {"tunnel": t, "guard": GUARD_NAMES[g], "suspicion": s,
                  "knowledge": k, "faria": FARIA_NAMES[f], "night": bool(n)},
        "tunnel_goal": TUNNEL_GOAL,
        "total": lane.total, "steps": lane.steps,
        "last_action": lane.last_action, "last_reward": lane.last_reward,
        "history": lane.history[-6:],
        "outcome": lane.outcome,
        "values": values, "values_source": source, "next_action": next_action,
        "reason": explain(lane, difficulty, values) if values is not None or kind == "rule" or
                  lane.policy == "human" else None,
    }


# ----------------------------------------------------------------------------
# Tournament: the same lineup on many seeds, no human
# ----------------------------------------------------------------------------
def play(policy, seed, difficulty):
    """One full episode of one policy with common random numbers."""
    agent = make_agent(policy, difficulty, seed)
    env = ChateauEnv(p_approach_day=DIFFICULTY[difficulty], crn=True)
    state, total = env.reset(seed=seed), 0.0
    while True:
        state, reward, term, trunc, info = env.step(agent.act(state))
        total += reward
        if term or trunc:
            return total, info["outcome"]


def tournament(prisoners, difficulty, n_seeds, first_seed=0):
    """Every prisoner plays seeds first_seed .. first_seed + n_seeds - 1.
    A win = the highest return on that seed (ties: every tied prisoner wins)."""
    returns = np.zeros((len(prisoners), n_seeds))
    escaped = np.zeros((len(prisoners), n_seeds), dtype=bool)
    for j in range(n_seeds):
        for i, p in enumerate(prisoners):
            total, outcome = play(p.policy, first_seed + j, difficulty)
            returns[i, j] = total
            escaped[i, j] = outcome in ("escaped_tunnel", "escaped_sack")
    wins = (returns == returns.max(axis=0)).sum(axis=1)
    rows = [{"index": i, "name": p.name, "policy": p.policy, "label": policy_info(p.policy)[0],
             "mean": float(returns[i].mean()), "std": float(returns[i].std(ddof=1)),
             "escape_rate": float(escaped[i].mean()), "wins": int(wins[i])}
            for i, p in enumerate(prisoners)]
    rows.sort(key=lambda r: -r["mean"])
    return {"difficulty": difficulty, "n_seeds": n_seeds,
            "seeds": [first_seed, first_seed + n_seeds - 1], "rows": rows}


# ----------------------------------------------------------------------------
# Web API
# ----------------------------------------------------------------------------
app = FastAPI(title="Chateau d'If RL Project")
RACES = {}              # race id -> Race (in memory only)
MAX_RACES = 50          # forget the oldest races after this many


class Prisoner(BaseModel):
    name: str
    policy: str


class RaceRequest(BaseModel):
    seed: int = 0
    difficulty: str = "normal"
    prisoners: list[Prisoner]


class StepRequest(BaseModel):
    human_action: int | None = None     # 0 MOVE, 1 HIDE, 2 TALK, 3 JUMP, 4 BACK (you only)


class TournamentRequest(BaseModel):
    difficulty: str = "normal"
    prisoners: list[Prisoner]
    n_seeds: int = 100
    first_seed: int = 0


@app.get("/api/policies")
def get_policies():
    return {
        "policies": [{"id": pid, "label": label, "kind": kind,
                      "available": filename is None or load_qtable(filename) is not None,
                      "message": None if filename is None or load_qtable(filename) is not None
                      else MISSING_MSG}
                     for pid, (label, kind, filename) in POLICIES.items()]
                    + [{"id": f"lab:{m['id']}", "label": m["name"], "kind": "lab",
                        "available": True, "message": None} for m in lab.MODELS.values()],
        "difficulties": DIFFICULTY,
        "trained_on": "normal",
        "max_turns": ChateauEnv().max_steps,
        "actions": ACTION_NAMES,
        "game_rules": GAME_RULES,   # races only; training and the report use the original rules
    }


@app.post("/api/race")
def new_race(req: RaceRequest):
    race = Race(req.seed, req.difficulty, req.prisoners)
    race_id = uuid.uuid4().hex[:8]
    RACES[race_id] = race
    while len(RACES) > MAX_RACES:
        RACES.pop(next(iter(RACES)))    # dicts keep insertion order
    return {"id": race_id, **race.to_json()}


@app.post("/api/race/{race_id}/step")
def step_race(race_id: str, req: StepRequest):
    race = RACES.get(race_id)
    if race is None:
        raise HTTPException(404, "Race not found (the server was restarted?)")
    if req.human_action is not None and req.human_action not in range(N_ACTIONS + 1):
        raise HTTPException(400, "human_action must be 0..4")
    with race.lock:                     # one turn at a time per race
        race.step(req.human_action)
        return {"id": race_id, **race.to_json()}


@app.post("/api/tournament")
def run_tournament(req: TournamentRequest):
    players = [p for p in req.prisoners if p.policy != "human"]
    if not players:
        raise HTTPException(400, "Add at least one non-human prisoner")
    if not 1 <= req.n_seeds <= 1000:
        raise HTTPException(400, "n_seeds must be 1..1000")
    if req.difficulty not in DIFFICULTY:
        raise HTTPException(400, f"Unknown difficulty {req.difficulty!r}")
    return tournament(players, req.difficulty, req.n_seeds, req.first_seed)


# ----------------------------------------------------------------------------
# The Abbé's School: training (the RL code is in training_lab.py / train.py / agents.py)
# ----------------------------------------------------------------------------
class TrainRequest(BaseModel):
    algorithm: str = "qlearning"
    episodes: int = 20000
    seed: int = 0
    alpha: float = 0.1
    eps_end: float = 0.05
    difficulty: str = "normal"


class BenchmarkRequest(BaseModel):
    difficulty: str = "normal"
    seed: int = 0
    episodes: int = 1000


@app.post("/api/lab/train")
def lab_train(req: TrainRequest):
    if req.algorithm not in lab.ALGORITHMS:
        raise HTTPException(400, f"Unknown algorithm {req.algorithm!r}")
    if not lab.MIN_EPISODES <= req.episodes <= lab.MAX_EPISODES:
        raise HTTPException(400, f"episodes must be {lab.MIN_EPISODES}..{lab.MAX_EPISODES}")
    if not 0 < req.alpha <= 1 or not 0 <= req.eps_end <= 1:
        raise HTTPException(400, "alpha must be in (0, 1] and eps_end in [0, 1]")
    if req.difficulty not in DIFFICULTY:
        raise HTTPException(400, f"Unknown difficulty {req.difficulty!r}")
    if lab.LOCK.locked():
        raise HTTPException(409, "A training is already running; wait for it to finish")
    job = lab.start_job(req.algorithm, req.episodes, req.seed, req.alpha, req.eps_end,
                        req.difficulty, DIFFICULTY[req.difficulty])
    return job.progress()


@app.get("/api/lab/jobs/{job_id}")
def lab_job(job_id: str):
    job = lab.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Training job not found (the server was restarted?)")
    out = job.progress()
    if job.model_id:
        out["model"] = lab.model_json(lab.MODELS[job.model_id])
    return out


@app.get("/api/lab/models")
def lab_models():
    report = [{"id": f"report:{pid}", "name": f"{label} (report, seed 0)", "kind": "report",
               "available": load_qtable(filename) is not None}
              for pid, (label, kind, filename) in POLICIES.items() if kind == "table"]
    return {"report": report, "lab": [lab.model_json(m) for m in lab.MODELS.values()]}


@app.get("/api/lab/models/{model_id}")
def lab_model(model_id: str):
    if model_id not in lab.MODELS:
        raise HTTPException(404, "Model not found (the server was restarted?)")
    return lab.model_json(lab.MODELS[model_id], with_points=True)


def lab_table(model):
    """Q-table of a lab model, a report model or None for the optimal policy."""
    if model.startswith("report:"):
        pid = model[7:]
        if pid not in POLICIES or POLICIES[pid][1] != "table":
            raise HTTPException(400, f"Unknown report model {model!r}")
        Q = load_qtable(POLICIES[pid][2])
        if Q is None:
            raise HTTPException(400, MISSING_MSG)
        return Q
    if model == "optimal":
        return None
    if model not in lab.MODELS:
        raise HTTPException(404, "Model not found (the server was restarted?)")
    return lab.MODELS[model]["Q"]


@app.get("/api/lab/policy")
def lab_policy(model: str, difficulty: str = "normal", suspicion: int = 0, knowledge: int = 0,
               faria: int = 0, night: int = 0):
    if difficulty not in DIFFICULTY:
        raise HTTPException(400, f"Unknown difficulty {difficulty!r}")
    if not (0 <= suspicion <= 2 and 0 <= knowledge <= 3 and 0 <= faria <= 3 and night in (0, 1)):
        raise HTTPException(400, "state values out of range")
    return lab.policy_map(lab_table(model), DIFFICULTY[difficulty], suspicion, knowledge, faria, night)


@app.post("/api/lab/benchmark")
def lab_benchmark(req: BenchmarkRequest):
    if req.difficulty not in DIFFICULTY:
        raise HTTPException(400, f"Unknown difficulty {req.difficulty!r}")
    if not 100 <= req.episodes <= 5000:
        raise HTTPException(400, "episodes must be 100..5000")
    p = DIFFICULTY[req.difficulty]
    players = lab.baseline_players(req.seed, p)
    for pid, (label, kind, filename) in POLICIES.items():
        if kind == "table" and load_qtable(filename) is not None:
            players.append((f"{label} (report, seed 0)", "report", OptimalAgent(load_qtable(filename))))
    for m in lab.MODELS.values():
        players.append((m["name"], "lab", OptimalAgent(m["Q"])))
    return {"difficulty": req.difficulty, **lab.benchmark(players, p, req.seed, req.episodes)}


# The web page itself (plain HTML / JS / CSS, no build step).
@app.middleware("http")
async def no_cache(request, call_next):
    """Tell the browser never to keep an old copy of the page files, so every
    reload shows the newest app.js / style.css (no hard reload needed)."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join("static", "index.html"))


# ----------------------------------------------------------------------------
# Saved tournament for the report:  uv run python server.py
# Every non-human policy, seeds 0..99, all three difficulties.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import csv
    import time

    lineup = [Prisoner(name=label, policy=pid)
              for pid, (label, kind, _) in POLICIES.items() if kind != "human"]
    out = os.path.join("results", "tournament.csv")
    start = time.time()
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["difficulty", "p_approach_day", "policy", "mean_return",
                         "std_return", "escape_rate", "wins", "n_seeds"])
        for difficulty in DIFFICULTY:
            result = tournament(lineup, difficulty, n_seeds=100, first_seed=0)
            print(f"\n{difficulty} (p_approach_day = {DIFFICULTY[difficulty]}), seeds 0-99")
            for r in result["rows"]:
                print(f"  {r['label']:20s} {r['mean']:7.2f} ± {r['std']:6.2f}  "
                      f"escape {r['escape_rate']:5.0%}  wins {r['wins']:3d}")
                writer.writerow([difficulty, DIFFICULTY[difficulty], r["label"],
                                 f"{r['mean']:.4f}", f"{r['std']:.4f}",
                                 f"{r['escape_rate']:.4f}", r["wins"], 100])
    print(f"\nsaved {out} ({time.time() - start:.1f} s)")
