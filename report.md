# Escape from Château d'If
### Tabular Q-learning, SARSA, Expected SARSA and Double Q-learning compared with the exact optimal policy

| | |
|---|---|
| **Student** | Aliyev Nurislam |
| **ID** | 24B030024 |
| **Course** | RL26 — Reinforcement Learning, endterm project |
| **Team** | Solo |
| **Date** | December 2026 |
| **Demo video** | [`demo/demo.mp4`](demo/demo.mp4) (0:40) |

---

## 1. Problem and why reinforcement learning fits

The story is inspired by *The Count of Monte Cristo*. The prisoner Edmond Dantès digs a
tunnel (10 tiles) out of his cell in the Château d'If. A guard patrols the corridor.
Digging while the guard is near can make noise, and digging while he is at the door is
always heard. Each noise raises suspicion, and at 3 Dantès is caught. At night the guard
comes less often and digging is quieter. When the tunnel reaches tile 5, Dantès can meet
Abbé Faria and take lessons. With 2 lessons he digs twice as fast, and every lesson
improves his chance to survive in the sea. Faria is old and can die. On the turn he
dies, Dantès can hide in the burial sack and be thrown into the sea. This is a gamble
that ends the episode at once, as an escape or by drowning.

Every turn Dantès chooses **DIG, HIDE, TALK or SACK**. Reinforcement learning fits this
problem for five reasons:

- **Sequential decisions under uncertainty.** The guard, the noise, the day/night
  cycle, Faria's death and the sack are all random. A good action depends on the
  current situation, so the agent needs a policy (state → action), not a fixed plan.
- **Delayed reward.** The large rewards (+100 escape, −100 caught or drowned) only come
  at the end of the episode, and the agent must find out which earlier actions led to them.
- **Speed vs risk.** Every turn costs −1, so waiting is not free. Digging with the guard
  nearby is fast but dangerous.
- **Learning vs acting.** A lesson from Faria costs a turn now and only pays off later.
  Whether it is worth it depends on how much tunnel is left.
- **A risky gamble.** The sack is a one-turn chance that may end the game at once,
  either well or badly. Its value has to be compared with the value of continuing.

The goal is to see whether tabular RL agents can learn a good policy from experience
alone, and to compare them with a hand-written rule and with the exact optimal policy.

## 2. The MDP

### States
The state is fully observable, a tuple `(tunnel, guard, suspicion, knowledge, faria, night)`:

| Variable | Values | Meaning |
|---|---|---|
| `tunnel` | 0 … 10 | Tunnel length; 10 = escaped |
| `guard` | 0, 1, 2 | Guard far / near / at the door |
| `suspicion` | 0, 1, 2 | Suspicion level; 3 = caught |
| `knowledge` | 0 … 3 | Lessons taken from Faria |
| `faria` | 0, 1, 2, 3 | Not met / met & alive / just died (sack available **this turn only**) / dead |
| `night` | 0, 1 | Day / night |

That gives 11 · 3 · 3 · 4 · 4 · 2 = **3168 states**. Each state is encoded as an integer
0–3167 (a mixed-radix number), which is its row in the Q-table. A breadth-first search
from the start state over `transition_probs` with all actions finds **1260 reachable
non-terminal states**. Every episode starts in `(0, far, 0, 0, not met, day)`.

### Actions
| Action | Effect (uses the state the agent observed) |
|---|---|
| 0 DIG | `tunnel += 1`, or `+= 2` if `knowledge ≥ 2` (capped at 10). Guard near: suspicion +1 with prob. `noise_day` = 0.2 (day) or `noise_night` = 0.1 (night). Guard at the door: suspicion +2 |
| 1 HIDE | Nothing happens; always safe |
| 2 TALK | If `faria = 0` and `tunnel ≥ 5`: meet Faria (`faria = 1`). Else if `faria = 1`: `knowledge += 1` (max 3). Otherwise a wasted turn. Guard at the door: suspicion +1 |
| 3 SACK | Only if `faria = 2`: escape with prob. 0.3 + 0.2 · knowledge (+100), otherwise drowned (−100); both end the episode. If `faria ≠ 2`: a wasted turn |

### Transitions
Inside `step(action)` the order is:

1. **Apply the action** using the current, observed state (table above).
2. **Terminal checks**, in this order: caught (`suspicion ≥ 3`, −100), then tunnel escape
   (`tunnel ≥ 10`, +100), then the sack outcome. If Dantès is caught on the step in
   which the tunnel is finished, he is caught.
3. **If not terminal, random events** happen independently:
   - Faria: `just died → dead` always. `alive → just died` with prob. 0.05 (this can
     also happen on the turn he is met).
   - Guard (a Markov chain, using the night value of this turn):

     | from \ to | far | near | door |
     |---|---|---|---|
     | far | 1 − p | p = 0.4 (day) / 0.15 (night) | 0 |
     | near | 0.5 | 0 | 0.5 |
     | door | 1.0 | 0 | 0 |

   - Night: day ↔ night flips with prob. 0.2.

Suspicion never goes down, so the agent has a budget of 2 suspicion points per episode.

**One source of truth.** `transition_probs(state, action)` lists every possible outcome
as `(prob, next_state, reward, terminated)`, with exact probabilities. `step()` samples
from this same list, so value iteration and the simulator cannot disagree. The checks
in `env.py` show that:
- the probabilities sum to 1 for all 3168 × 4 pairs (largest error 2.2 · 10⁻¹⁶);
- 14 hand-made rule checks pass;
- the sampled frequencies of `step()` match the model (largest error 0.005 over 20000 samples).

### Rewards
- −1 every step;
- +100 on escape (tunnel or sack), so the escape step gives **+99**;
- −100 when caught or drowned, so that step gives **−101**;
- optional shaping `faria_bonus` (default 0), given once when Dantès meets Faria.

Digging 10 times without lessons gives the best possible undiscounted return,
−9 + 99 = **+90**.

### Termination
- *terminated* (a true end): escaped through the tunnel, escaped in the sack, drowned,
  or caught;
- *truncated*: the time limit of `max_steps = 80` steps.

When Dantès is caught, the returned state shows suspicion capped at 2 so it can still be
encoded. This does not affect learning, because terminal states are never bootstrapped
from. All parameters are constructor arguments of `ChateauEnv`. The API copies
Gymnasium's style (`reset(seed)`, and `step(a) → (state, reward, terminated, truncated, info)`)
without depending on Gymnasium. `info["outcome"]` is `escaped_tunnel`, `escaped_sack`,
`drowned`, `caught`, `timeout`, or `None` while the episode continues.

## 3. Algorithms

All four learners use a Q-table of shape 3168 × 4, initialized to zeros, with the same
hyperparameters:

| Hyperparameter | Value |
|---|---|
| learning rate α | 0.1 |
| discount γ | 0.99 |
| ε schedule | linear decay from 1.0 to 0.05 over the first 70% of episodes (14000), then 0.05 |
| training episodes | 20000 per seed |

**Exploration** is ε-greedy: with probability ε the agent takes a random action,
otherwise argmax<sub>a</sub> Q(s, a). Ties are broken randomly, which matters at the
start, when all values are 0.

The algorithms share the same update and differ only in the **target**:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\,\text{target} - Q(s,a)\,\big]$$

| Algorithm | Target (non-terminal next state) | Type |
|---|---|---|
| Q-learning | $r + \gamma \max_{a'} Q(s',a')$ | off-policy: learns the value of the greedy policy while it explores |
| SARSA | $r + \gamma\, Q(s',a')$, where *a'* is the action really taken next (ε-greedy) | on-policy: learns the value of the exploring policy it follows |
| Expected SARSA | $r + \gamma \sum_{a'} \pi(a' \mid s')\, Q(s',a') = r + \gamma\,[\,\varepsilon \cdot \text{mean}_{a'} Q(s',a') + (1-\varepsilon) \max_{a'} Q(s',a')\,]$ | on-policy, like SARSA, but it averages over the next action instead of sampling it, so it has lower variance |
| Double Q-learning | two tables $Q_A, Q_B$; a coin flip picks the one to update, e.g. $Q_A$: $r + \gamma\, Q_B\big(s', \arg\max_{a'} Q_A(s',a')\big)$ | off-policy; one table chooses the action, the other evaluates it. This removes the upward bias of "max of noisy estimates". It acts on $Q_A + Q_B$ |

**Terminated vs truncated.** If the step *terminated* (escape, caught, drowned), the
target is just *r*, because nothing comes after a real end. If the episode was only
*truncated* by the 80-step limit, the next state is a normal state with a future, and
the step counter is not part of the state. So the learners still **bootstrap**:
target = r + γ · (value of s'). Treating a time-out as an ending would wrongly teach
the agent that the state is worth about 0. `agents.py` has a check: after one truncated
step with all Q = 50, every learner gives 49.85 (bootstrap), not 44.90 (no bootstrap).

### Value iteration (ground truth, not a learning agent)
The model is small and known exactly, so the optimal policy can be computed with
dynamic programming:

$$Q^*(s,a) = \sum_{s'} P(s' \mid s,a)\,\big[\,r + \gamma\, V^*(s')\,(1-\text{terminated})\,\big],\qquad V^*(s) = \max_a Q^*(s,a)$$

The update is repeated until max<sub>s</sub> |V<sub>new</sub>(s) − V(s)| < θ = 10⁻⁸. It
takes **33 sweeps (0.1 s)**, and V\*(start) = 80.35 (a discounted value). The optimal
policy takes the lowest-index action among the actions within 10⁻⁶ of the best value.
There are real ties: for example, a TALK that does nothing is exactly as good as HIDE.
The RL agents never see this model. Value iteration is only used to measure how good
the learned policies are, and as `OptimalAgent`, an upper-bound reference. V\*, Q\* and
the policy are saved in `results/`.

## 4. Experimental setup

- **Seeds:** 0, 1, 2, 3, 4. Seed *s* is used for the agent's random generator and for the
  training environment. All randomness goes through `numpy.random.default_rng`, with no
  global random state.
- **Training:** 20000 episodes per seed for each learner. Every 500 episodes we record the
  policy agreement of the current greedy policy.
- **Evaluation:** every agent (baselines, learners with ε = 0, optimal) plays 1000
  episodes per seed in a fresh environment with seed 100000 + *s*, the same for all
  agents. Evaluation always uses the true reward (`faria_bonus = 0`).
- **Metrics per seed:**
  - mean return;
  - rates of tunnel escape, sack escape, drowned, caught and timeout;
  - mean steps;
  - mean lessons taken (knowledge at the end of the episode);
  - **% of optimal return** = return / return of OptimalAgent on the same seed;
  - **policy agreement** = % of the 1260 reachable states where the greedy action is an
    optimal action (its Q\* is within 10⁻⁶ of the best). The deterministic baselines
    get an agreement score too; Random does not;
  - for learners: **value error** max<sub>a</sub> Q(s,a) − V\*(s) (section 7b) and
    **episodes to 90% of optimal** (section 7c).
- **Reporting:** mean ± sample standard deviation (ddof = 1) over the 5 seeds.
- **Runtime:** training 20000 episodes takes about 3 s per learner and seed (Q-learning
  2.6 s, SARSA 2.4 s, Expected SARSA 2.9 s, Double Q-learning 3.1 s). The whole
  `train.py`, with the extra experiments, takes 111 s on a MacBook. The step function
  caches the outcome list of each (state, action), which makes it fast.

## 5. Results

### Main comparison

| Agent | Return | % of optimal | Policy agreement | Tunnel escape | Sack escape | Drowned | Caught | Steps | Lessons |
|---|---|---|---|---|---|---|---|---|---|
| Random | −35.59 ± 4.19 | −39.9 ± 4.7 | – | 43.2 ± 2.4% | 3.4 ± 0.3% | 3.5 ± 0.2% | 49.9 ± 2.4% | 28.7 ± 0.6 | 1.08 ± 0.04 |
| AlwaysDig | 23.60 ± 3.30 | 26.5 ± 3.7 | 62.5% | 66.3 ± 1.7% | 0.0% | 0.0% | 33.7 ± 1.7% | 9.0 ± 0.1 | 0.00 |
| Heuristic | 80.96 ± 1.14 | 90.8 ± 1.3 | 63.6% | 87.7 ± 0.7% | 8.8 ± 1.0% | 3.4 ± 0.5% | 0.1 ± 0.1% | 12.0 ± 0.0 | 1.84 ± 0.03 |
| Q-learning | 86.61 ± 0.79 | 97.1 ± 0.9 | 68.8 ± 1.0% | 100.0 ± 0.0% | 0.0% | 0.0% | 0.0% | 13.4 ± 0.7 | 0.01 ± 0.02 |
| SARSA | 87.10 ± 0.26 | 97.6 ± 0.3 | 67.5 ± 1.5% | 100.0 ± 0.0% | 0.0% | 0.0% | 0.0% | 12.9 ± 0.3 | 0.00 |
| Expected SARSA | **87.49 ± 0.21** | **98.1 ± 0.3** | **70.7 ± 0.2%** | 100.0 ± 0.1% | 0.0% | 0.0% | 0.0 ± 0.1% | 12.4 ± 0.1 | 0.00 |
| Double Q-learning | 86.85 ± 0.31 | 97.4 ± 0.4 | 69.6 ± 0.7% | 99.7 ± 0.2% | 0.0% | 0.0% | 0.2 ± 0.2% | 12.6 ± 0.5 | 0.03 ± 0.03 |
| Optimal (VI) | 89.20 ± 0.03 | 100.0 | 100% | 100.0% | 0.0% | 0.0% | 0.0% | 10.8 ± 0.0 | 0.01 ± 0.00 |

Only the Random baseline ever reached the 80-step limit, in 1 of its 5000 evaluation episodes
(0.02%); every other agent had 0.0% timeouts.

![Learning curves](results/1_learning_curves.png)

**Figure 1** shows the learning curves: the ε-greedy training return, as a 500-episode
moving average, mean ± std over 5 seeds. All four learners start near the Random level
and pass the heuristic's greedy evaluation return (81.0) only after about 11500 (SARSA,
Expected SARSA) and 12500 (Q-learning) episodes. That is late, because the training curve still includes the ε-exploration:
the greedy policies are better than these curves suggest. SARSA and Expected SARSA rise
a little faster than Q-learning between episodes 3000 and 12000, and Double Q-learning
lies between them. At the end, all four learners are 1.7–2.6 points below the optimal
policy.

![Policy agreement](results/2_policy_agreement.png)

**Figure 2** shows the policy agreement. It rises quickly in the first 5000 episodes and
then flattens at 67–71%. Expected SARSA has the highest agreement (70.7%), and all four
learners are above the heuristic (63.6%) and AlwaysDig (62.5%). Agreement counts all
1260 reachable states equally, including states that a good policy almost never visits,
where the learner has very little experience. This is why the learners reach 97–98% of
the optimal return but only about 70% agreement.

![Outcomes](results/3_outcomes.png)

**Figure 3** shows how episodes end. The four learners and the optimal policy escape
through the tunnel in (practically) 100% of episodes and never use the sack. The
heuristic escapes through the tunnel in 87.7% and in the sack in 8.8% of episodes, but
it drowns in 3.4%.

![Policy heatmap](results/4_policy_heatmap.png)

**Figure 4** compares the optimal policy with Q-learning (seed 0) for Faria alive,
suspicion 1 and day. Rows are knowledge 0–3, columns are tunnel 5–9, and the three
panels are the guard positions. A black frame marks an action that is not optimal.
- **The optimal policy:** with the guard far it digs (with knowledge 1 at tunnels 5–6 it
  takes one more lesson). With the guard near it mostly digs. With the guard at the door
  it uses TALK at low knowledge and HIDE otherwise.
- **Q-learning** often chooses SACK or TALK where the optimal action is HIDE. Those
  actions do nothing here (Faria is alive), so they are the same as hiding and are not
  framed. The framed cells are real mistakes: for example, TALK instead of DIG with the
  guard far, or SACK with the guard near.

### Why the learners score so high

97–98% of the optimal return can look too good, but it is what we expect for this problem.
- **The problem is small.** There are only 1260 reachable states and 4 actions. With 20000
  training episodes of about 13 steps each, a learner takes roughly 260000 steps, so it
  sees the states that matter many times. Tabular methods are known to converge on
  problems of this size.
- **The task is not trivial.** Random loses on average (−35.6 return, caught in 49.9% of
  episodes). AlwaysDig is caught in 33.7%. The hand-written heuristic reaches only 90.8%
  of the optimum and drowns in 3.4% of episodes.
- **The learners are not perfect.**
  - They stay 1.7–2.6 points below the optimal policy.
  - They agree with it in only 67–71% of states.
  - Double Q-learning is still caught in 0.2% of episodes.
  - They need about 11000–12000 episodes to reach 90% of the optimum (section 7c).
- **We measure against the exact optimum.** Value iteration gives the true optimal return
  (89.20). "% of optimal" is therefore a real gap, not a comparison with another learner.
  Without this ground truth we could not tell whether 87 is a good return or a poor one.

## 6. Baselines, and why RL and not a hand-written rule

**The baselines:**
- **Random** is caught in half of the episodes (49.9%).
- **AlwaysDig** is fast (9 steps) but is caught in 33.7% of episodes, because it digs
  while the guard is at the door.
- **The heuristic** follows a sensible human rule: hide when the guard is at the door,
  take 2 lessons, and use the sack once 2 lessons give a 70% chance. It is clearly the
  best baseline (80.96 ± 1.14, 90.8% of optimal).

**Heuristic vs learned vs optimal.** Each learner beats the heuristic on every seed
(per-seed returns in `results/eval_per_seed.csv`): 86.6–87.5 vs 81.0 on average. The
reason is not better tactics with the guard. It is that the human rule takes **lessons
and the sack** seriously, and the optimal policy shows that, with these parameters, they
are not worth it:

- **Lessons don't save turns.** Faria is only reachable at tile 5, when 5 tiles are left.
  Without lessons that is 5 digs. With lessons it is 1 turn to meet, 2 turns for
  lessons, and 3 fast digs: 6 turns. So the heuristic's 1.84 lessons per episode cost
  time. The optimal policy takes only 0.01 lessons per episode. It chooses TALK in 68 of
  the 1260 reachable states, and 64 of them have Faria alive and the guard near or at
  the door (30 near, 22 at the door, 12 far). There TALK is a *productive wait*: Dantès
  has to wait anyway, and a lesson costs nothing extra. On the usual optimal path these
  states are rare.
- **The sack is never worth it.** In all 360 reachable states with `faria = 2`, the
  optimal SACK value is at least 11.3 points below the best other action. For example,
  at tunnel 6, guard far, day: Q\*(SACK) = 39 with 2 lessons and 79 with 3 lessons,
  while Q\*(DIG) = 97. Even with a 90% chance, the 10% risk of −101 is worse than just
  digging the remaining tiles. The heuristic's sack rule gains 8.8% sack escapes but
  costs 3.4% drowned episodes.
- **Night matters very little.** Night halves the noise and reduces the guard's
  approach probability. Yet the optimal action changes between day and night in only
  **5 of the reachable states** (all at tunnel 5 with the guard at the door), because
  the safe strategy is simply to wait until the guard leaves.

**What the learners still miss.** The learners found the "don't gamble, don't study"
strategy from experience alone, without the model, and never drowned or got caught.
They lose the last 2–3% by **waiting too often**: 12.4–13.4 steps instead of 10.8.
Greedy Q-learning (seed 0) hides 0.87 times per episode with the guard near, against
0.09 for the optimal policy, and it also plays TALK/SACK turns that change nothing (the
same as hiding). Section 7d suggests that the main reason is the learning rate. With α = 0.1 the escape reward
propagates back slowly, so the values stay too low (section 7b), and the small advantage
of digging with the guard near (20% noise risk) over waiting is not yet visible. With
α = 0.5, Q-learning reaches 89.16 ± 0.03, practically the optimal 89.20 (section 7d).

**Why RL, then?** A human designer wrote a plausible rule that uses all the story's
features, and it was 8 points worse than optimal. The value of a feature (lessons, the
sack, night) depends on the numbers of the problem. RL measured it from experience and
found a much simpler and better behaviour than our intuition. When the parameters
change, the learner adapts by retraining, while a hand-written rule has to be redesigned.

## 7. Extra experiments

All extra results are saved in `results/extra_summary.csv`, `extra_per_seed.csv` and
`extra_curves.npz`. Each experiment uses 5 seeds × 20000 episodes and evaluates in the
same way as the main experiment. % of optimal is measured against the optimal policy of
the same environment.

![Extra experiments](results/5_extra_experiments.png)

### 7a. Exploration, difficulty and reward shaping (Q-learning, one setting changed)

| Run | Return | % of optimal | Agreement | Steps | Lessons | Episodes to 90% (seeds that reached it) |
|---|---|---|---|---|---|---|
| Main run: ε decay 1.0 → 0.05, noise_day 0.2, no bonus | 86.61 ± 0.79 | 97.1 ± 0.9 | 68.8 ± 1.0% | 13.4 ± 0.7 | 0.01 ± 0.02 | 11927 ± 883 (5/5) |
| fixed ε = 0.05 | 86.56 ± 0.58 | 97.0 ± 0.6 | 61.8 ± 0.6% | 13.1 ± 0.4 | 0.70 ± 0.68 | 2809 ± 1502 (5/5) |
| fixed ε = 0.2 | 86.56 ± 0.50 | 97.0 ± 0.6 | 64.1 ± 1.0% | 13.3 ± 0.4 | 0.53 ± 0.81 | 5657 ± 1904 (3/5) |
| noise_day = 0.5 | 86.74 ± 0.71 | 97.4 ± 0.8 | 70.7 ± 0.5% | 13.1 ± 0.6 | 0.04 ± 0.07 | 12364 ± 768 (5/5) |
| faria_bonus = 20 | 85.64 ± 0.38 | 96.0 ± 0.4 | 68.0 ± 1.0% | 14.1 ± 0.2 | 1.58 ± 0.55 | 12552 ± 740 (5/5) |

- **Exploration.** With a fixed small ε the training return rises much faster: it reaches
  90% of the optimal return after 2809 ± 1502 episodes instead of 11927 ± 883
  (figure 5, left), because the decaying schedule
  keeps ε high for 14000 episodes. The final greedy return is the same (86.56 vs 86.61).
  However, the fixed-ε agents explore less of the state space, and their policy
  agreement is lower (61.8% and 64.1% vs 68.8%). Their lesson counts vary a lot between
  seeds (std 0.68 and 0.81), so some seeds kept useless lessons. With ε = 0.2 the
  training return itself stays lower, because 20% random actions cost reward, and only
  3 of 5 seeds reached 90% of the optimal return during training.
- **Difficulty.** With twice the noise (noise_day 0.5), the optimal return hardly
  changes (89.03 vs 89.20), because the optimal policy mostly avoids digging while the
  guard is near. Q-learning learns a little more slowly (figure 5, middle) but reaches
  the same % of optimal (97.4%).
- **Reward shaping.** A bonus of +20 for meeting Faria does **not** speed up learning:
  12552 ± 740 episodes to reach 90% vs 11927 ± 883 without it. The final true return is
  a little lower (85.64 vs 86.61), and the agent takes more lessons (1.58 vs 0.01) and
  more steps (14.1 vs 13.4). The bonus rewards meeting Faria, which section 6 showed is
  not useful, so it pushes the agent towards a worse policy. This bonus is not
  potential-based, so it is allowed to change the optimal policy, and here it changes it
  in the wrong direction.

### 7b. Overestimation: Q-learning vs Double Q-learning

![Overestimation](results/6_overestimation.png)

Q-learning's target uses the maximum of noisy estimates, which is known to be biased
upwards. Double Q-learning was designed to remove this bias. We measure the error of the
learned values in three ways:
- max<sub>a</sub> Q(start, a) during training, against the true V\*(start) = 80.35
  (figure 6);
- the mean of max<sub>a</sub> Q(s, a) − V\*(s) at the end of training, over all 1260
  reachable states;
- the same mean over the well-visited states only (updated at least 100 times), because
  states that are almost never visited keep values near 0.

| Learner | max Q(start) at the end | Mean error, all reachable states | Mean error, well-visited states |
|---|---|---|---|
| Q-learning | 75.32 ± 1.04 | −54.6 ± 1.8 | −11.3 ± 1.8 |
| Double Q-learning | 75.05 ± 0.66 | −67.5 ± 1.1 | −26.0 ± 2.7 |
| SARSA | 72.03 ± 0.71 | −65.7 ± 0.5 | −31.5 ± 0.8 |
| Expected SARSA | 72.01 ± 0.82 | −65.6 ± 0.3 | −30.8 ± 0.4 |

The honest result: **in this environment no learner overestimates. All of them
underestimate.** The Q-table starts at 0 while the true values are about +80, and the
+99 escape reward has to travel back about 10 steps with α = 0.1, so the values approach
V\* from below. For example, max Q(start) for Q-learning is still 5 points below V\* after
20000 episodes. Double Q-learning makes the values lower still: it rises more slowly
than Q-learning (figure 6, e.g. 64.1 vs 69.7 at episode 10000), and its error on the
well-visited states is −26.0 vs −11.3. This fits the theory: Double Q removes the upward
maximization bias, and it can introduce a small downward bias. Here the downward
initialization error dominates, so there was no overestimation to remove. SARSA and
Expected SARSA are lower too, as they should be: they learn the value of the ε-greedy
policy, which sometimes takes random, risky actions. The greedy returns of all four are
close (86.6–87.5).

### 7c. Sample efficiency

The number of training episodes until the 500-episode moving average of the training
return reaches 90% of the optimal return of the same seed (all 5 seeds reached it):

| Learner | Episodes to 90% of optimal |
|---|---|
| Expected SARSA | **10980 ± 324** |
| SARSA | 11123 ± 460 |
| Double Q-learning | 11274 ± 1088 |
| Q-learning | 11927 ± 883 |

The differences are small compared with the std, but the order is consistent with
figure 1: the on-policy methods (Expected SARSA, SARSA) reach the level slightly earlier.
The main factor is the ε schedule. With a fixed ε = 0.05 (section 7a), Q-learning needs
only 2809 ± 1502 episodes. This measure uses training returns, so it measures "learning +
exploring" together.

### 7d. Sensitivity of Q-learning to α and ε<sub>min</sub>

![Sensitivity](results/7_sensitivity.png)

`robustness.py` trains Q-learning (20000 episodes, 3 seeds) for every combination of
α ∈ {0.05, 0.1, 0.2, 0.5} and final ε ∈ {0.01, 0.05, 0.1, 0.2}. ε still decays linearly
from 1.0 over 70% of the episodes. The greedy return (1000 episodes per seed) is:

| α \ ε<sub>min</sub> | 0.01 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 0.05 | 86.68 ± 0.79 | 86.94 ± 1.13 | 87.53 ± 0.78 | 87.34 ± 0.53 |
| 0.1 | 86.33 ± 0.44 | 86.65 ± 1.11 | 86.62 ± 0.12 | 86.55 ± 1.29 |
| 0.2 | 86.99 ± 0.12 | 87.30 ± 0.47 | 87.53 ± 0.35 | 87.97 ± 0.65 |
| 0.5 | **89.16 ± 0.03** | **89.15 ± 0.03** | **89.07 ± 0.09** | **89.19 ± 0.03** |

ε<sub>min</sub> matters little (differences within about 1 point, similar to the std).
**The learning rate matters a lot: with α = 0.5, Q-learning is practically optimal**
(89.07–89.19 vs 89.20 for value iteration), for every ε<sub>min</sub>, with a very small
std. This fits section 7b: the main weakness of the default α = 0.1 is slow propagation
of the escape reward back to earlier states, which leaves the values too low. The agent
then cannot see that digging with the guard near is better than waiting. A bigger
step size propagates the reward faster. Large α is usually risky in stochastic
environments, but here the noise is moderate and 20000 episodes are enough. (The main
experiment keeps the α = 0.1 required by the project specification.)

### 7e. Robustness to a changed guard

![Robustness](results/8_robustness.png)

The 5 Q-learning policies trained with p<sub>approach,day</sub> = 0.4 are evaluated,
**without retraining**, in worlds where the guard comes closer by day with probability
0.2 … 0.6. The optimal policy is recomputed with value iteration for every world.

| p_approach_day | 0.2 | 0.3 | 0.4 (training) | 0.5 | 0.6 |
|---|---|---|---|---|---|
| Optimal (recomputed) | 89.59 | 89.39 | 89.20 | 89.05 | 88.91 |
| Q-learning (trained at 0.4) | 87.89 | 87.28 | 86.61 | 86.04 | 85.45 |
| Q-learning, % of optimal | 98.1 | 97.6 | 97.1 | 96.6 | 96.1 |
| Heuristic | 81.33 | 80.23 | 80.96 | 80.02 | 79.64 |

The learned policy degrades smoothly. It loses about 0.5 percentage points of % of
optimal for every 0.1 more guard activity, and it stays 5.6–7.0 points above the
heuristic in every world. A likely reason: the policy reacts to the observed guard
position, and that information stays correct when the probability changes, so a
moderate change of the dynamics does not break it. At p = 0.4 the numbers match the
main experiment (86.61).

### 7f. The web app: a fair race with common random numbers

The demo is a small web app (`server.py` + `static/`, run with
`uv run uvicorn server:app`). Up to six prisoners, including a human player, try to escape
on one shared map of the prison, each in its own copy of the environment, with the same seed. The browser
only draws; every turn is computed by `env.py` on the server, so the rules exist in one
place only.

**Common random numbers for a fair comparison.** In training, `step()` uses one random
number per turn to pick an outcome from `transition_probs`. With the same seed, two
prisoners still get different luck: a different action has a different outcome list, so
the same number leads to a different guard move. For a race this is unfair. With
`ChateauEnv(crn=True)` each random event type has its **own** stream (noise, sack, Faria's
death, guard, night). All five streams come from the episode seed, and each is drawn
**exactly once per turn**, even when its value is not needed. The guard, the night and
Faria's health do not depend on the prisoner's actions, so every prisoner sees the
same guard path, day/night pattern and Faria-death turn; only the decisions differ. This
is the classic variance-reduction idea of *common random numbers*. Both samplers use the
same helper functions as `transition_probs`. The checks in `env.py` confirm two things.
First, the sampled frequencies of the crn sampler match `transition_probs` within 0.004
(4 state–action pairs, 20000 samples each). Second, a prisoner who only hides and one
who takes lessons see an identical guard / night / Faria path over 40 turns. The single-stream
sampler is unchanged: all 12672 outcome lists and 200 test episodes are identical to the
version that produced the results above, so every number in sections 5–7e still
reproduces.

**Tournament** (`uv run python server.py` → `results/tournament.csv`). Every policy plays
seeds 0–99 with common random numbers. The learners are greedy on their **seed-0**
Q-tables, which were trained on Normal. A *win* is the highest return on a seed (ties count
for everyone tied).

| Policy | Easy (p = 0.25) | Normal (p = 0.40) | Hard (p = 0.55) | Escape rate (N) | Wins (N) |
|---|---|---|---|---|---|
| Optimal (VI) | 89.49 ± 0.70 | 89.11 ± 0.85 | 88.98 ± 0.89 | 100% | 63 |
| Double Q-learning | 88.77 ± 1.21 | 88.15 ± 1.48 | 87.58 ± 1.80 | 100% | 23 |
| Expected SARSA | 88.47 ± 1.25 | 87.75 ± 1.51 | 87.20 ± 1.78 | 100% | 11 |
| SARSA | 88.22 ± 1.31 | 87.48 ± 1.49 | 86.89 ± 1.74 | 100% | 7 |
| Q-learning | 86.66 ± 1.66 | 85.79 ± 1.91 | 85.06 ± 2.11 | 100% | 0 |
| Cautious heuristic | 80.30 ± 39.20 | 79.97 ± 39.14 | 75.85 ± 47.41 | 96% | 5 |
| Greedy digger | 52.54 ± 77.74 | 26.80 ± 92.60 | 9.14 ± 97.49 | 68% | 67 |
| Random | −30.00 ± 96.06 | −50.39 ± 94.92 | −57.43 ± 93.25 | 40% | 0 |

Mean return ± std over the 100 seeds (std between episodes, not between training
seeds). N = Normal.

What the tournament shows:

- **Wins reward risk, the mean rewards good decisions.** The greedy digger "wins" the most
  seeds on Normal (67). When the guard happens to stay away, digging straight through is
  the fastest tunnel escape (return +90). This happened on 68 seeds, and the oracle got
  the same +90 on only 33 of them, because it waits when the guard is near: on the
  lucky seeds that wait turns out to be unnecessary. On the other seeds the digger is
  caught, so its mean is only 26.80. Mean return is the right measure; wins only say
  who was best on a lucky day.
- **The learners keep a 100% escape rate on Easy and Hard,** although they were trained only
  on Normal. This agrees with section 7e. The heuristic falls to 94% on Hard.
- **Q-learning (seed 0) never wins a seed.** It waits more than needed (section 6), so
  it is never the fastest, even though it always escapes.
- **100 seeds are too few to see rare failures.** Double Q-learning seed 0 scores 88.15
  here but 86.83 in the main evaluation, where it failed in 0.6% of 1000 episodes. No
  such failure happened in these 100 seeds. The 5-seed × 1000-episode evaluation of
  section 5 stays the main result; the tournament (one training seed) is a demonstration.

**Human mode.** A prisoner with the policy *Human* is walked with W A S D. Walking through
the door to the next room of the route is sent to the environment as DIG; E, Q and C send
TALK, SACK and HIDE, and a turn without a move counts as HIDE. The race runs in real time,
but every turn is still one environment step in which all prisoners act with the same random
events, so the human plays on equal terms. The inspector shows the values
of any prisoner. For policies without their own values (heuristic, greedy digger, random,
human) it shows Q-learning's values as "what Q-learning would think". A timeline (← / →) replays any
earlier turn from the turns the browser has saved, by hand or automatically with ▶ Play.
The map draws the progress variable (tunnel 0–10) as a walk through ten rooms of the prison
instead of a dug tunnel. The building is drawn at random for every race and the figures walk in real
time, but this randomness exists only in the drawing: it is only a different picture of the same
state, and the environment is unchanged.
Nothing is recomputed, so a replay always shows exactly what happened.

**The Abbé's School (training in the browser).** In the book the Abbé Faria teaches
Dantès in the prison; in the web app the "School" teaches a new Dantès from scratch
(`training_lab.py`). It contains no new RL code: it runs the same loop as
`train.train_learner` and the same `evaluate`, `overestimation`, `episodes_to_level` and
`policy_agreement` functions as this report. On the escape tab the map shows the learning
curve live while the pupil trains. Then the same pupil escapes six times at once in one prison
with common random numbers, greedily with the Q-table it had before training and after 5%,
15%, 30%, 60% and 100% of the episodes. Next to each copy the page shows that snapshot's
escape rate on 1000 test episodes, because a single race is too noisy to judge a policy.
A second tab shows all learning curves (return, outcomes, policy agreement, max Q(start)
against V\*(start), ε, episode length), the statistics of the trained pupil, a policy map
against the optimal policy, and a benchmark in which all baselines, the report's seed-0
models and the pupils play the same held-out episodes. Pupils are kept only in memory and
never change `results/`; copying the Q-table for the snapshots uses no random numbers, so
it does not change training. As a check, a pupil trained with the report's settings
(Q-learning, 20 000 episodes, seed 0, α = 0.1, final ε = 0.05, Normal) has exactly the
saved Q-table and the seed-0 row of `eval_per_seed.csv` (return 85.605, 95.9% of optimal,
agreement 67.5%, 11 796 episodes to 90%); `check_server.py` repeats this comparison. The
School is a tool for exploring the method, not a source of results: every number in
sections 5–7e comes from `train.py` and `robustness.py`.

## AI-use statement

I used generative AI tools in this project, and I am responsible for all of its content.

- **Claude Code (Anthropic)** was my main tool. Following my instructions, it wrote and
  refactored most of the code: the environment (`env.py`), the agents (`agents.py`),
  training, robustness tests, plots, the web app (`server.py`, `training_lab.py`,
  `static/`) and the test scripts. It also drafted large parts of this report and the README, ran the experiments
  and checks I asked for, and helped me find and fix bugs.
- **ChatGPT (OpenAI)** was used only to get feedback on the design of the web app. Some
  of its suggestions (a cross-section of the prison instead of a maze, a "Why this
  decision?" panel, an event log and a "shared random events" label) were then built
  with Claude Code.

**How the results were checked.** Every number in this report comes from the saved result
files of real runs (`results/`); none was typed in by hand or invented. The environment has
self-checks (transition probabilities sum to 1, sampled frequencies match the model), and the
full pipeline was re-run from scratch and gave byte-identical result files. The AI tools were
not used to produce or change any result values.

## Member contribution

Solo project: Aliyev Nurislam (24B030024)

## Appendix: how to reproduce

```bash
uv sync
uv run python env.py            # environment sanity checks
uv run python agents.py         # agent checks + value iteration
uv run python train.py          # main + extra experiments (≈ 2 min)
uv run python robustness.py     # tier C: sensitivity grid + robustness (≈ 2 min)
uv run python plots.py          # figures
uv run python server.py         # web-app tournament -> results/tournament.csv
uv run uvicorn server:app       # web app -> http://127.0.0.1:8000
```
