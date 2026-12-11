# Escape from Château d'If — tabular RL vs the exact optimal policy

**RL26 endterm project · solo · Aliyev Nurislam (24B030024)**

Edmond Dantès (*The Count of Monte Cristo*) must escape from his prison cell. Four tabular
reinforcement-learning agents learn to escape from experience alone. They are compared with
three baselines and with the **exact optimal policy**, computed by value iteration on the same
model the simulator samples from. The main experiment uses **5 random seeds**, and every
result is reproducible from the code.

The full report is [`report.md`](report.md).

**Demo video (0:40):** [`demo/demo.mp4`](demo/demo.mp4), a recorded walkthrough of the
web app.

![RL Project web app](results/lab_screenshot.png)

## Contents

1. [Quick start](#quick-start)
2. [The problem in short](#the-problem-in-short)
3. [Algorithms and baselines](#algorithms-and-baselines)
4. [How to reproduce every result](#how-to-reproduce-every-result)
5. [Main results](#main-results)
6. [Extra experiments](#extra-experiments)
7. [Figures](#figures)
8. [The RL Project web app](#the-rl-project-web-app)
9. [The Abbé's School (training in the browser)](#the-abbés-school-training-in-the-browser)
10. [Project structure](#project-structure)
11. [Report, AI use and contribution](#report-ai-use-and-contribution)

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every dependency from
`pyproject.toml` / `uv.lock`.

```bash
uv sync                          # install everything
uv run python train.py           # main experiment: 4 learners x 5 seeds (~2 min)
uv run python plots.py           # figures -> results/*.png
uv run uvicorn server:app        # web app -> open http://127.0.0.1:8000
```

The saved results are already in `results/`. You can open the figures and the web app
without training again.

## The problem in short

Dantès digs a tunnel of 10 tiles out of his cell. A guard patrols the corridor, and digging
while the guard is near can be heard. Suspicion 3 means he is caught. At tile 5 he can meet
Abbé Faria: lessons cost turns, but with 2 lessons he digs twice as fast. Faria can die, and on
that one turn Dantès can hide in the burial sack. That is a gamble: he escapes with probability
0.3 + 0.2 · lessons, and otherwise he drowns.

| | |
|---|---|
| **States** | `(tunnel 0–10, guard far/near/door, suspicion 0–2, lessons 0–3, Faria not met/alive/just died/dead, day/night)` = **3168 states**, 1260 reachable from the start |
| **Actions** | **DIG**, **HIDE**, **TALK**, **SACK** |
| **Rewards** | −1 per step, +100 on escape, −100 when caught or drowned (best possible return +90) |
| **Transitions** | random guard patrol (Markov chain), noise when digging near the guard, day/night switches, Faria's death (p = 0.05 per turn) |
| **Termination** | *terminated*: escaped (tunnel or sack), drowned, caught · *truncated*: 80-step time limit (still bootstrapped) |

**Why RL fits:** the decisions are sequential and random, the big reward comes only at the
end, and the agent must trade speed against risk, a lesson now against faster digging later,
and the sack gamble against continuing. Details are in report sections 1–2.

The environment (`env.py`) has a Gymnasium-style API (`reset(seed)`,
`step(a) → (state, reward, terminated, truncated, info)`) without depending on Gymnasium. One
function, `transition_probs`, holds the exact model. `step()` samples from that same model,
so the simulator and value iteration cannot disagree. `uv run python env.py` runs the sanity
checks.

## Algorithms and baselines

| Kind | Agents |
|---|---|
| **Learners** (tabular, ε-greedy) | Q-learning, SARSA, Expected SARSA, Double Q-learning: α = 0.1, γ = 0.99, ε decays 1.0 → 0.05 over the first 70% of 20000 episodes |
| **Baselines** | Random; AlwaysDig (always DIG); a hand-written Cautious heuristic (hide from the guard, take 2 lessons, take the sack) |
| **Ground truth** | Value iteration on the exact model (γ = 0.99, θ = 10⁻⁸), giving Q\*, V\* and the optimal policy |

## How to reproduce every result

All randomness goes through `numpy.random.default_rng(seed)`; there is no global random state.
Seeds 0–4 are used for training, and evaluation uses seed 100000 + *s*, the same for all
agents. Running the scripts again recreates byte-identical result files; only the measured
runtimes in `results/config.json` change.

| Command | What it does | Time |
|---|---|---|
| `uv run python env.py` | environment sanity checks (probabilities, rules, sampled frequencies) | seconds |
| `uv run python agents.py` | agent checks + value iteration | seconds |
| `uv run python train.py` | main experiment (4 learners × 5 seeds × 20000 episodes, 1000 evaluation episodes per seed) + extra experiments | ~2 min |
| `uv run python train.py --quick` | fast test version (2000 episodes) | seconds |
| `uv run python robustness.py` | Q-learning sensitivity (α × ε<sub>min</sub>) and robustness to a changed guard | ~2 min |
| `uv run python plots.py` | all figures from the saved results | seconds |
| `uv run python server.py` | web-app tournament (every policy, seeds 0–99, 3 difficulties) → `results/tournament.csv` | ~1 s |

## Main results

Greedy policies (ε = 0), 1000 evaluation episodes per seed, **mean ± std over 5 seeds**,
learners trained for 20000 episodes. Source: `results/eval_summary.csv`.

| Agent | Return | % of optimal | Policy agreement | Tunnel escape | Sack escape | Drowned | Caught | Steps | Lessons |
|---|---|---|---|---|---|---|---|---|---|
| Random | −35.59 ± 4.19 | −39.9 | – | 43.2% | 3.4% | 3.5% | 49.9% | 28.7 | 1.08 |
| AlwaysDig | 23.60 ± 3.30 | 26.5 | 62.5% | 66.3% | 0.0% | 0.0% | 33.7% | 9.0 | 0.00 |
| Heuristic | 80.96 ± 1.14 | 90.8 | 63.6% | 87.7% | 8.8% | 3.4% | 0.1% | 12.0 | 1.84 |
| Q-learning | 86.61 ± 0.79 | 97.1 | 68.8 ± 1.0% | 100.0% | 0.0% | 0.0% | 0.0% | 13.4 | 0.01 |
| SARSA | 87.10 ± 0.26 | 97.6 | 67.5 ± 1.5% | 100.0% | 0.0% | 0.0% | 0.0% | 12.9 | 0.00 |
| Expected SARSA | **87.49 ± 0.21** | **98.1** | **70.7 ± 0.2%** | 100.0% | 0.0% | 0.0% | 0.0% | 12.4 | 0.00 |
| Double Q-learning | 86.85 ± 0.31 | 97.4 | 69.6 ± 0.7% | 99.7% | 0.0% | 0.0% | 0.2% | 12.6 | 0.03 |
| Optimal (value iteration) | 89.20 ± 0.03 | 100.0 | 100% | 100.0% | 0.0% | 0.0% | 0.0% | 10.8 | 0.01 |

*Policy agreement* is the % of the 1260 reachable states where the greedy action is optimal
according to value iteration. Only Random ever reached the 80-step limit (once in 5000 episodes).

**Key findings**
- All four learners reach **97–98% of the optimal return** and are almost never caught (at most 0.22%, Double Q); Expected
  SARSA is best and the most stable across seeds.
- The optimal policy almost never takes lessons and **never** uses the sack. In all 360
  reachable "Faria just died" states, SACK is at least 11.3 points worse than the best other
  action.
- The hand-written heuristic loses about 8 points because it takes lessons and gambles on
  the sack (drowning in 3.4% of episodes). The learners found the "don't gamble" strategy
  themselves.
- The learners lose their last 2–3 points by waiting too often (12.4–13.4 steps instead of
  10.8).

## Extra experiments

Q-learning, 5 seeds each unless stated; details in report section 7.

| Experiment | Result |
|---|---|
| Exploration | Fixed ε = 0.05 reaches 90% of the optimal return in training after 2809 ± 1502 episodes, vs 11927 ± 883 with decay. The final greedy return is the same (86.56 vs 86.61), but policy agreement is lower (61.8% vs 68.8%) |
| Difficulty (noise_day 0.5) | The optimal return barely changes (89.03 vs 89.20). Q-learning reaches 97.4% of it |
| Reward shaping (faria_bonus 20) | Not faster (12552 ± 740 vs 11927 ± 883 episodes to 90%), and slightly worse (85.64 vs 86.61), because it pushes the agent to take lessons (1.58 vs 0.01) |
| Overestimation | No learner overestimates; all underestimate (zero initialization). max Q(start) at the end: Q-learning 75.32, Double Q 75.05, true V\* 80.35 |
| Sample efficiency (episodes to 90% of optimal) | Expected SARSA 10980 ± 324, SARSA 11123 ± 460, Double Q 11274 ± 1088, Q-learning 11927 ± 883 |
| Sensitivity (α × ε<sub>min</sub>, 3 seeds) | ε<sub>min</sub> matters little; **α = 0.5 is practically optimal** (89.07–89.19 vs 89.20), while α = 0.1 gives 86.3–86.7 |
| Robustness (trained at guard p = 0.4, tested at 0.2–0.6) | 98.1% → 96.1% of the recomputed optimum, always 5.6–7.0 points above the heuristic |

## Figures

| | |
|---|---|
| ![Learning curves](results/1_learning_curves.png) | ![Policy agreement](results/2_policy_agreement.png) |
| ![Outcomes](results/3_outcomes.png) | ![Policy heatmap](results/4_policy_heatmap.png) |
| ![Extra experiments](results/5_extra_experiments.png) | ![Overestimation](results/6_overestimation.png) |
| ![Sensitivity](results/7_sensitivity.png) | ![Robustness](results/8_robustness.png) |

## The RL Project web app

```bash
uv run uvicorn server:app --reload     # then open http://127.0.0.1:8000
```

Up to six prisoners, all called Dantès, escape from **one prison** at the same time: trained
agents, baselines, the optimal oracle and **you**. The web app needs the Q-tables in
`results/qtables/`; the page says so if they are missing.

The escape tab is laid out like a stream: the map fills the screen, and the **algorithm
settings** panel on the right takes the place of the chat. Its **Lineup** tab chooses the
algorithm of every Dantès and the guard's difficulty; its **Teach a pupil** tab trains a new
one (see below). The seed and **Start escape** sit at the bottom of the panel. Scrolling down
shows the leaderboard, the agent inspector, the chronicle, the map key and the tournament.

- **Fair race:** every prisoner uses `ChateauEnv(crn=True)` with the same seed. Each kind of
  random event has its own random stream (common random numbers), so all prisoners see the
  same guard, nights and Faria's death; only their decisions differ.
- **The map:** a top-down plan of the prison. The progress variable (`tunnel`, 0–10) is drawn
  as a route of 10 numbered rooms from the cells to the sea gate (room 5 = Faria's cell), and
  one DIG = one room further.
  - Every *Start escape* draws a new random building, and the figures walk in real time.
  - This randomness is only in the drawing: the decisions and the random events come from
    `env.py` on the server, so the rules are the ones in the report.
- **Agent inspector:** the state of the selected prisoner, the values of the 4 actions, and
  "Why this decision?" (the Q-value comparison, or the rule the heuristic used). The agents do
  not learn during a race: they use the saved seed-0 Q-tables.
- **Also on the page:** a timeline to replay any turn, an event log (the Chronicle), visual
  effects for real state changes, a parchment / dark theme, and a 100-seed tournament.

| Control | Action |
|---|---|
| **Start escape** | new race (new random building) |
| ▶ Play / ⏸ Pause, or SPACE | run the race in real time (1.2 s per turn at 1x; 2x / 4x / 8x faster) |
| Step, or N | one turn |
| ← / → or the slider | replay earlier turns; ▶ Play on an earlier turn replays automatically |
| **W A S D** | walk your Dantès (marked YOU); going through the glowing door = **DIG** |
| **E / Q / C** | **TALK** to Faria / **SACK** / **HIDE**; a turn without a move counts as HIDE |

The keys work with any keyboard layout. `uv run python check_server.py` tests the API while
the server is running (race, tournament and the Abbé's School). An older pygame demo is still
included (`uv run python demo.py`, keys 1–5 choose the agent, H = play yourself).

## The Abbé's School (training in the browser)

In the book the Abbé Faria teaches Dantès everything in the prison. In the web app the
**Abbé's School** teaches a new Dantès from scratch with Q-learning, SARSA, Expected SARSA or
Double Q-learning. It runs the same training loop and the same evaluation functions as
`train.py` (`training_lab.py` only calls them), so it adds no new RL code.

**On the escape tab (settings panel → "Teach a pupil").** Choose the method and the number
of episodes, then press **Teach & escape**:

1. The map shows a live panel while the pupil learns: the episode, ε, the share of the last
   training episodes that escaped or were caught, and the learning curve.
2. When training ends, the **same Dantès escapes six times at once**, in one prison with one
   guard: with the Q-table he had before training and after 5%, 15%, 30%, 60% and 100% of
   the episodes. Each copy plays greedily with its own snapshot.
3. The card lists the result of each copy in this race, next to a bar with the same snapshot's
   escape rate and return on **1000 test episodes**. One race is one roll of the dice; the
   bars are the reliable measure.

![The Abbé's School on the escape tab](results/abbe_school_race.png)

The training seed and the race seed are random each time and are shown on the page, so a
run can be repeated. Before training the Q-table is all zeros, so that copy only digs (like
AlwaysDig).

**The second tab (📜 The Abbé's School)** is laid out like an open book on the desk:

![The Abbé's School tab](results/abbe_school_screenshot.png)

- **Enrolment, as a sentence:** "Teach a new Dantès with *[algorithm]* for *[episodes]*
  episodes, seed *[ ]*, learning rate α *[ ]* and final ε *[ ]*, against *[an easy / a normal /
  a hard]* guard." γ = 0.99, and ε decays from 1.0 over 70% of the episodes, as in the report.
  20 000 episodes take about 3 s.
- **The register of pupils:** every trained pupil is a cell door with its number, % of
  optimal and settings. **Race** adds it to the race on the escape tab; **Six moments** starts
  the six-snapshot race.
- **The open book:**
  - The left page is the selected pupil's **report card**: greedy return on 1000 held-out
    episodes (env seed 100000 + seed), % of optimal, policy agreement, escape / caught /
    drowned rates, steps, lessons, episodes to reach 90% of optimal, Q(start) vs V\*(start),
    value error (max Q − V\*), states visited and training time.
  - The right page shows **the pupil's progress**, drawn live while training. Bookmark ribbons
    switch between training return (all pupils overlaid, the optimal return dashed), outcomes,
    policy agreement with Q\*, max Q(start) vs V\*(start), ε, and episode length.
- **Appendix A, what the pupil learned:** the greedy action for every (guard, tunnel) cell
  next to the optimal action from value iteration; differences have a red border.
- **Appendix B, the final examination:** baselines, the optimal policy, the report's seed-0
  models and all pupils play the same evaluation episodes, in one table.

Pupils are kept **in memory only**: they never change `results/`, and a server restart
forgets them. With the report's settings (20 000 episodes, α 0.1, final ε 0.05, Normal) a
pupil reproduces the report's seed-0 numbers exactly: `check_server.py` trains one and
compares it with `results/eval_per_seed.csv`. Keeping the snapshots does not change training
(the final Q-table is still identical to `results/qtables/Q-learning_seed0.npy`).

## Project structure

| File | Content |
|---|---|
| `env.py` | The MDP: `ChateauEnv`, state encoding, exact model `transition_probs`, reachable states, sanity checks |
| `agents.py` | Random, AlwaysDig, Heuristic, Q-learning, SARSA, Expected SARSA, Double Q-learning, value iteration, policy agreement |
| `train.py` | Main + extra experiments, greedy evaluation, saves all results |
| `robustness.py` | Sensitivity grid (α × ε<sub>min</sub>) and robustness to the guard's approach probability |
| `plots.py` | All figures from the saved results |
| `server.py` | Web-app server (FastAPI) and the tournament |
| `training_lab.py` | The Abbé's School: trains / evaluates pupils (and their 6 training snapshots) with the functions of `train.py` |
| `static/` | Web page: `index.html`, `app.js` (race, drawing only, no rules), `lab.js` (the Abbé's School: charts, snapshot race), `style.css` |
| `check_server.py` | API test for the web app (race, tournament, the Abbé's School) |
| `demo.py` | Older pygame demo (optional) |
| `report.md` | The report |
| `demo/demo.mp4` | Recorded demonstration (0:40, 720p) |
| `results/eval_per_seed.csv`, `eval_summary.csv` | Evaluation per seed, and mean / std over seeds |
| `results/curves.npz` | Training returns, policy agreement and max Q(start) during training |
| `results/extra_*.csv`, `extra_curves.npz` | Extra experiments |
| `results/sensitivity.csv`, `robustness.csv` | Sensitivity and robustness results |
| `results/tournament.csv` | Web-app tournament |
| `results/qtables/*.npy` | Learned Q-tables (every algorithm and seed) |
| `results/optimal_*.npy` | Value-iteration output (V\*, Q\*, policy) |
| `results/config.json` | Configuration and measured runtimes |
| `results/*.png` | Figures and screenshots (`lab_screenshot.png`, `abbe_school_*.png`) |

## Report, AI use and contribution

- **Report:** [`report.md`](report.md) covers the problem, the MDP, the algorithms, the setup,
  the results, the baselines, the extra experiments, the limitations, and how to reproduce
  everything.
- **AI-use statement:** in the report.
- **Member contribution:** Solo project: Aliyev Nurislam (24B030024)
