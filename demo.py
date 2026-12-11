"""
Animated demo of the Chateau d'If escape (pygame).

    uv run python demo.py                 # Q-learning agent, seed 0
    uv run python demo.py --agent 3       # start with the heuristic
    uv run python demo.py --seed 7        # other (reproducible) episodes
    uv run python demo.py --screenshot results/demo.png --steps 12
                                          # save one frame and exit (no window)

Controls:
    SPACE   pause / resume
    N       next episode
    1..5    switch agent: 1 Random, 2 AlwaysDig, 3 Heuristic, 4 Q-learning,
            5 Optimal (value iteration). Switching restarts from episode 1
            with the same seed, so agents can be compared on the same luck.
    + / -   faster / slower
    H       human mode: YOU play with D (dig), H (hide), T (talk), S (sack).
            Episode k uses seed + k - 1; after each episode your return is
            compared with the Q-learning agent's return on the same seed.
            Press 1..5 to leave human mode.
    ESC, Q  quit

Side panel: action values of the current decision. For Q-learning these are
its learned Q-values; for every other agent we show the optimal values Q*
from value iteration (for baselines as a reference: you can see when the
rule picks a worse action). Needs results/ from train.py.
All drawing uses simple colored rectangles and circles (no external art).
"""

import argparse
import math
import os
import sys

import numpy as np
import pygame

from env import (ChateauEnv, ACTION_NAMES, GUARD_NAMES, FARIA_NAMES, TUNNEL_GOAL,
                 FARIA_TUNNEL, MAX_KNOWLEDGE, encode)
from agents import (RandomAgent, AlwaysDigAgent, CautiousHeuristicAgent,
                    OptimalAgent, value_iteration, play_episode)

# ----------------------------------------------------------------------------
# Layout and colors
# ----------------------------------------------------------------------------
SCENE_W = 960                   # prison scene; the side panel is to its right
PANEL_W = 250
W, H = SCENE_W + PANEL_W, 640
TILE = 64                       # width of one tunnel tile
TUNNEL_X0 = 140                 # tunnel starts at the center of Dantes's cell
TUNNEL_Y, TUNNEL_H = 352, 56    # tunnel row (underground)
CORRIDOR_Y, CORRIDOR_H = 70, 90
CELL_Y, CELL_H = 190, 130
HUD_TOP = 440
GUARD_X = {0: 820, 1: 470, 2: 140}   # far / near / at Dantes's door
FARIA_X = 470                        # center of Faria's cell
SEA_POINT = (860, TUNNEL_Y + 30)     # where Dantes lands in the sea
SACK_FRAMES = 90                     # length of the sack animation (1.5 s)

C = {
    "bg": (24, 22, 30), "stone": (92, 88, 96), "stone_dark": (64, 60, 70),
    "floor": (128, 120, 110), "corridor": (150, 140, 120), "rock": (88, 64, 44),
    "rock_dark": (70, 50, 34), "tunnel": (36, 26, 20), "sea": (40, 96, 170),
    "sea_light": (90, 150, 210), "text": (235, 232, 224), "muted": (170, 165, 160),
    "red": (220, 60, 60), "green": (80, 200, 110), "yellow": (240, 200, 70),
    "dantes": (230, 190, 150), "shirt": (200, 200, 210), "faria": (150, 120, 200),
    "guard": (60, 70, 140), "door": (110, 70, 40), "hud": (36, 34, 44),
    "sack": (190, 170, 130), "book": (180, 60, 50), "blue": (37, 125, 224),
}
OUTCOME_TEXT = {"escaped_tunnel": ("ESCAPED THROUGH THE TUNNEL", C["green"]),
                "escaped_sack": ("ESCAPED IN THE SACK", C["green"]),
                "drowned": ("DROWNED IN THE SACK", C["red"]),
                "caught": ("CAUGHT", C["red"]),
                "timeout": ("TIMEOUT", C["yellow"])}

AGENT_KEYS = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3, pygame.K_4: 4, pygame.K_5: 5}
AGENT_NAMES = {1: "Random", 2: "AlwaysDig", 3: "Heuristic",
               4: "Q-learning (seed 0)", 5: "Optimal (VI)"}
HUMAN_KEYS = {pygame.K_d: 0, pygame.K_h: 1, pygame.K_t: 2, pygame.K_s: 3}  # D H T S


class GreedyQAgent:
    """Plays greedily with a saved Q-table (ties -> lowest action index)."""
    def __init__(self, Q):
        self.Q = Q

    def act(self, state, greedy=True):
        return int(np.argmax(self.Q[encode(state)]))


def load_q_star():
    """Optimal action values: from results/ if saved, else computed now."""
    path = os.path.join("results", "optimal_Q.npy")
    if os.path.exists(path):
        return np.load(path)
    return value_iteration(ChateauEnv())[1]


def make_agent(number, seed, Q_star):
    """Returns (agent, Q-table shown in the side panel, panel title)."""
    if number == 4:
        path = os.path.join("results", "qtables", "Q-learning_seed0.npy")
        if not os.path.exists(path):
            sys.exit(f"{path} not found: run `uv run python train.py` first.")
        Q = np.load(path)
        return GreedyQAgent(Q), Q, "learned Q(s, a)"
    if number == 5:
        return OptimalAgent(Q_star), Q_star, "optimal Q*(s, a)"
    agent = {1: RandomAgent(seed=seed), 2: AlwaysDigAgent(),
             3: CautiousHeuristicAgent()}[number]
    return agent, Q_star, "optimal Q* (reference)"


# ----------------------------------------------------------------------------
# Drawing helpers (pixel style: rectangles and circles)
# ----------------------------------------------------------------------------
def person(surf, x, y, skin, body, scale=1.0, beard=False):
    """Small pixel person with feet at (x, y)."""
    s = scale
    pygame.draw.rect(surf, body, (x - 9 * s, y - 30 * s, 18 * s, 22 * s))      # body
    pygame.draw.rect(surf, (40, 40, 50), (x - 8 * s, y - 8 * s, 6 * s, 8 * s))  # legs
    pygame.draw.rect(surf, (40, 40, 50), (x + 2 * s, y - 8 * s, 6 * s, 8 * s))
    pygame.draw.rect(surf, skin, (x - 7 * s, y - 44 * s, 14 * s, 14 * s))      # head
    pygame.draw.rect(surf, (20, 20, 20), (x - 4 * s, y - 39 * s, 2 * s, 2 * s))  # eyes
    pygame.draw.rect(surf, (20, 20, 20), (x + 2 * s, y - 39 * s, 2 * s, 2 * s))
    if beard:
        pygame.draw.rect(surf, (225, 225, 225), (x - 7 * s, y - 33 * s, 14 * s, 7 * s))


def sack(surf, x, y, angle=0.0):
    """Burial sack centered at (x, y): a rotated bag with two rope ties."""
    bag = pygame.Surface((70, 26), pygame.SRCALPHA)
    pygame.draw.rect(bag, C["sack"], (0, 0, 70, 26), border_radius=11)
    for rx in (14, 54):
        pygame.draw.rect(bag, (110, 90, 60), (rx, 0, 4, 26))
    bag = pygame.transform.rotate(bag, angle)
    surf.blit(bag, bag.get_rect(center=(x, y)))


def eye_icon(surf, x, y, active):
    """Suspicion 'eye': red and open when active, gray outline otherwise."""
    color = C["red"] if active else (90, 88, 96)
    pygame.draw.ellipse(surf, color, (x, y, 34, 18), 0 if active else 2)
    if active:
        pygame.draw.ellipse(surf, (250, 250, 250), (x + 9, y + 3, 16, 12))
        pygame.draw.rect(surf, (20, 20, 20), (x + 14, y + 5, 6, 8))


def book_icon(surf, x, y, learned):
    """One lesson = one book: colored when learned, outline otherwise."""
    if learned:
        pygame.draw.rect(surf, C["book"], (x, y, 22, 28))
        pygame.draw.rect(surf, (240, 220, 180), (x + 3, y + 4, 16, 3))   # title
        pygame.draw.rect(surf, (110, 30, 25), (x, y, 4, 28))            # spine
    else:
        pygame.draw.rect(surf, (90, 88, 96), (x, y, 22, 28), 2)


def sun_or_moon(surf, x, y, night):
    if night:
        pygame.draw.circle(surf, (230, 230, 200), (x, y), 14)
        pygame.draw.circle(surf, C["bg"], (x + 7, y - 5), 12)            # crescent
    else:
        pygame.draw.circle(surf, C["yellow"], (x, y), 12)
        for k in range(8):                                                 # rays
            a = k * math.pi / 4
            pygame.draw.line(surf, C["yellow"], (x + 16 * math.cos(a), y + 16 * math.sin(a)),
                             (x + 21 * math.cos(a), y + 21 * math.sin(a)), 2)


def draw_scene(surf, fonts, state, outcome, sack_progress):
    """The prison seen from the side: corridor, cells, tunnel, sea.
    sack_progress: None, or 0..1 while the sack flies into the sea."""
    tunnel, guard, suspicion, knowledge, faria, night = state
    small, mid, big = fonts
    pygame.draw.rect(surf, C["bg"], (0, 0, SCENE_W, HUD_TOP))

    # --- Corridor with the patrolling guard
    pygame.draw.rect(surf, C["corridor"], (20, CORRIDOR_Y, SCENE_W - 40, CORRIDOR_H))
    for x in range(20, SCENE_W - 20, 40):                       # floor tiles
        pygame.draw.line(surf, C["floor"], (x, CORRIDOR_Y), (x, CORRIDOR_Y + CORRIDOR_H))
    surf.blit(small.render("CORRIDOR", True, C["stone_dark"]), (30, CORRIDOR_Y + 4))
    for g, gx in GUARD_X.items():                                # 3 guard positions
        mark = C["red"] if g == 2 else C["stone_dark"]
        pygame.draw.rect(surf, mark, (gx - 26, CORRIDOR_Y + CORRIDOR_H - 8, 52, 4))
        label = small.render(GUARD_NAMES[g], True, C["stone_dark"])
        surf.blit(label, (gx - label.get_width() // 2, CORRIDOR_Y + CORRIDOR_H - 24))
    gx = GUARD_X[guard]
    person(surf, gx, CORRIDOR_Y + 64, C["dantes"],
           C["red"] if outcome == "caught" else C["guard"], 1.1)
    pygame.draw.rect(surf, C["yellow"], (gx + 12, CORRIDOR_Y + 30, 8, 10))   # lantern

    # --- Prison block: Dantes's cell, Faria's cell, the sea
    pygame.draw.rect(surf, C["stone"], (20, CELL_Y - 20, 760, CELL_H + 40))
    for x, name in [(60, "Dantes's cell"), (380, "Abbe Faria's cell")]:
        pygame.draw.rect(surf, C["stone_dark"], (x, CELL_Y, 160, CELL_H))
        pygame.draw.rect(surf, C["floor"], (x + 6, CELL_Y + 6, 148, CELL_H - 12))
        surf.blit(small.render(name, True, C["text"]), (x + 8, CELL_Y + 8))
    pygame.draw.rect(surf, C["door"], (120, CELL_Y - 20, 40, 20))    # Dantes's door
    pygame.draw.rect(surf, C["door"], (440, CELL_Y - 20, 40, 20))    # Faria's door
    pygame.draw.rect(surf, C["sea"], (780, CELL_Y - 20, SCENE_W - 800,
                                      TUNNEL_Y + TUNNEL_H + 20 - CELL_Y))
    for y in range(CELL_Y, TUNNEL_Y + TUNNEL_H, 22):
        for x in range(790, SCENE_W - 48, 34):
            pygame.draw.rect(surf, C["sea_light"], (x + (y // 22 % 2) * 14, y, 14, 3))
    surf.blit(small.render("THE SEA", True, C["text"]), (812, CELL_Y - 14))

    # --- Faria: hidden (not met), alive, just died (sack), or dead (grave)
    floor_y = CELL_Y + CELL_H - 12
    if faria == 0:
        dark = pygame.Surface((148, CELL_H - 34), pygame.SRCALPHA)
        dark.fill((0, 0, 0, 120))
        surf.blit(dark, (386, CELL_Y + 28))
    elif faria == 1:
        person(surf, FARIA_X, floor_y, C["dantes"], C["faria"], 1.2, beard=True)
    elif faria == 2 and sack_progress is None:
        sack(surf, FARIA_X, floor_y - 14)
        surf.blit(small.render("sack: THIS turn only!", True, C["yellow"]),
                  (392, CELL_Y + 30))
    elif faria == 3:
        pygame.draw.rect(surf, C["stone_dark"], (FARIA_X - 4, floor_y - 40, 8, 40))  # cross
        pygame.draw.rect(surf, C["stone_dark"], (FARIA_X - 16, floor_y - 30, 32, 8))
        surf.blit(small.render("Faria is dead", True, C["muted"]), (392, CELL_Y + 30))

    # --- Underground rock and the tunnel tiles 1..10
    pygame.draw.rect(surf, C["rock"], (20, TUNNEL_Y - 12, 760, TUNNEL_H + 24))
    for i in range(1, TUNNEL_GOAL + 1):
        x = TUNNEL_X0 + TILE * (i - 1)
        rect = (x + 2, TUNNEL_Y, TILE - 4, TUNNEL_H)
        if i <= tunnel:
            pygame.draw.rect(surf, C["tunnel"], rect)
        else:
            pygame.draw.rect(surf, C["rock_dark"], rect, 2)
        col = C["yellow"] if i == FARIA_TUNNEL else C["muted"]
        surf.blit(small.render(str(i), True, col), (x + TILE // 2 - 4, TUNNEL_Y + TUNNEL_H + 2))
    pygame.draw.rect(surf, C["tunnel"], (TUNNEL_X0 - 14, CELL_Y + CELL_H - 6, 28,
                                         TUNNEL_Y - CELL_Y - CELL_H + 6))   # shaft

    # --- Dantes (or the flying sack)
    if sack_progress is not None:
        p = min(1.0, sack_progress)
        sx = FARIA_X + p * (SEA_POINT[0] - FARIA_X)
        sy = floor_y - 14 + p * (SEA_POINT[1] - floor_y + 14) - 150 * math.sin(math.pi * p)
        if p < 1:
            sack(surf, sx, sy, angle=-360 * p)             # tumbling through the air
        elif outcome == "escaped_sack":
            person(surf, *SEA_POINT, C["dantes"], C["shirt"])  # cut free, swimming
            surf.blit(small.render("free!", True, C["green"]), (SEA_POINT[0] - 18, SEA_POINT[1] - 70))
        else:
            sack(surf, SEA_POINT[0], SEA_POINT[1] + 20, angle=90)  # sinking
            for k in range(3):                                      # bubbles
                pygame.draw.circle(surf, C["sea_light"], (SEA_POINT[0] + 8 * k - 8,
                                                          SEA_POINT[1] - 10 - 14 * k), 4, 1)
    elif outcome == "escaped_tunnel":
        person(surf, *SEA_POINT, C["dantes"], C["shirt"])
    elif tunnel == 0:
        person(surf, TUNNEL_X0, CELL_Y + CELL_H - 12, C["dantes"],
               C["red"] if outcome == "caught" else C["shirt"])
    else:
        person(surf, TUNNEL_X0 + TILE * tunnel - TILE // 2, TUNNEL_Y + TUNNEL_H - 4,
               C["dantes"], C["red"] if outcome == "caught" else C["shirt"])

    # --- Night: darken the whole scene, then the sun or the moon
    if night:
        shade = pygame.Surface((SCENE_W, HUD_TOP), pygame.SRCALPHA)
        shade.fill((5, 5, 35, 120))
        surf.blit(shade, (0, 0))
    sun_or_moon(surf, SCENE_W - 40, 30, night)


def draw_hud(surf, fonts, demo):
    small, mid, big = fonts
    st = demo.state
    pygame.draw.rect(surf, C["hud"], (0, HUD_TOP, SCENE_W, H - HUD_TOP))
    title = ("Player: YOU (human mode)" if demo.human else
             f"Agent [{demo.agent_no}]: {AGENT_NAMES[demo.agent_no]}")
    surf.blit(mid.render(title, True, C["text"]), (20, HUD_TOP + 10))
    steps = demo.info["steps"] if demo.info else 0
    reward = "" if demo.last_reward is None else f"{demo.last_reward:+.0f}"
    lines = [f"Episode {demo.episode}   (seed {demo.seed})",
             f"Step {steps:2d}   action: {demo.last_action or '-':4s}   reward: {reward}",
             f"Return: {demo.total:+.0f}",
             f"Tunnel {st[0]}/10   guard: {GUARD_NAMES[st[1]]}   "
             f"{'night' if st[5] else 'day'}",
             f"Faria: {FARIA_NAMES[st[4]]}"]
    for i, text in enumerate(lines):
        surf.blit(small.render(text, True, C["text"]), (20, HUD_TOP + 42 + 22 * i))

    # Suspicion eyes (all 3 red when caught) and knowledge books
    shown = 3 if demo.outcome == "caught" else st[2]
    surf.blit(small.render("Suspicion:", True, C["text"]), (430, HUD_TOP + 14))
    for i in range(3):
        eye_icon(surf, 545 + 42 * i, HUD_TOP + 12, i < shown)
    surf.blit(small.render("Lessons:", True, C["text"]), (430, HUD_TOP + 50))
    for i in range(MAX_KNOWLEDGE):
        book_icon(surf, 545 + 32 * i, HUD_TOP + 44, i < st[3])
    if st[3] >= 2:
        surf.blit(small.render("digs x2", True, C["green"]), (650, HUD_TOP + 50))

    # Last actions
    surf.blit(small.render("Last actions:", True, C["muted"]), (430, HUD_TOP + 84))
    for i, text in enumerate(demo.log[-4:]):
        surf.blit(small.render(text, True, C["muted"]), (430, HUD_TOP + 104 + 18 * i))

    if demo.human:
        help_text = "YOUR MOVE: D dig  H hide  T talk  S sack   N next   1-5 agents   ESC quit"
    else:
        help_text = (f"SPACE pause  N next  1-5 agent  H play yourself  "
                     f"+/- speed ({demo.speed:.1f}/s)  ESC quit"
                     + ("  [PAUSED]" if demo.paused else ""))
    surf.blit(small.render(help_text, True, C["yellow"] if demo.paused else C["muted"]),
              (20, H - 26))

    # Human mode: compare with Q-learning on the same seed
    if demo.human and demo.compare is not None:
        you, ql = demo.compare
        verdict = "you win!" if you > ql else "draw" if you == ql else "Q-learning wins"
        surf.blit(mid.render(f"You {you:+.0f}  vs  Q-learning {ql:+.0f}: {verdict}",
                             True, C["yellow"]), (20, HUD_TOP + 150))

    # Outcome banner (after the sack animation has finished)
    if demo.outcome and (demo.sack_frame is None or demo.sack_frame >= SACK_FRAMES):
        text, color = OUTCOME_TEXT[demo.outcome]
        img = big.render(text, True, color)
        box = img.get_rect(center=(SCENE_W // 2, 30))
        pygame.draw.rect(surf, C["bg"], box.inflate(30, 8))
        surf.blit(img, box)


def draw_panel(surf, fonts, demo):
    """Bar chart of the 4 action values of the current decision.
    Bars grow right from 0 for positive values, left for negative ones."""
    small, mid, big = fonts
    x0 = SCENE_W
    pygame.draw.rect(surf, (30, 28, 38), (x0, 0, PANEL_W, H))
    surf.blit(mid.render("Action values", True, C["text"]), (x0 + 16, 16))
    surf.blit(small.render(demo.panel_title, True, C["muted"]), (x0 + 16, 42))
    state = demo.decision_state
    surf.blit(small.render(f"state: t={state[0]} g={state[1]} s={state[2]}",
                           True, C["muted"]), (x0 + 16, 66))
    surf.blit(small.render(f"       k={state[3]} f={state[4]} n={state[5]}",
                           True, C["muted"]), (x0 + 16, 84))

    q = demo.panel_Q[encode(state)]
    lo, hi = -110.0, 100.0                      # fixed scale: returns live here
    left, width = x0 + 70, PANEL_W - 90
    zero_x = left + width * (0 - lo) / (hi - lo)
    best = q.max()
    for a in range(4):
        y = 130 + 70 * a
        chosen = demo.chosen_action == a
        surf.blit(mid.render(ACTION_NAMES[a], True,
                             C["yellow"] if chosen else C["text"]), (x0 + 12, y + 6))
        end_x = left + width * (np.clip(q[a], lo, hi) - lo) / (hi - lo)
        bar = pygame.Rect(min(zero_x, end_x), y, max(2, abs(end_x - zero_x)), 30)
        pygame.draw.rect(surf, C["blue"] if q[a] >= best - 1e-6 else (100, 98, 110), bar)
        if chosen:
            pygame.draw.rect(surf, C["yellow"], bar.inflate(6, 6), 2)
        surf.blit(small.render(f"{q[a]:+.1f}", True, C["text"]), (left, y + 34))
    pygame.draw.line(surf, C["muted"], (zero_x, 120), (zero_x, 410), 1)
    notes = ["blue = best value", "yellow = action taken",
             "Q(s,a) = expected", "discounted return after", "action a in state s."]
    for i, text in enumerate(notes):
        surf.blit(small.render(text, True, C["muted"]), (x0 + 16, 440 + 20 * i))


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
class Demo:
    def __init__(self, agent_no, seed, speed):
        self.seed = seed
        self.speed = speed
        self.paused = False
        self.human = False
        self.compare = None                # (your return, Q-learning return)
        self.env = ChateauEnv()
        self.Q_star = load_q_star()
        self.select_agent(agent_no)

    def select_agent(self, agent_no):
        """(Re)start from episode 1 with the same seed -> same luck for every agent."""
        self.human = False
        self.agent_no = agent_no
        self.agent, self.panel_Q, self.panel_title = make_agent(agent_no, self.seed, self.Q_star)
        self.episode = 0
        self.new_episode(first=True)

    def start_human(self):
        """Human mode: you choose the actions. The panel shows what the trained
        Q-learning agent thinks (a hint), and every episode has its own seed so
        the Q-learning agent can replay it for the comparison."""
        self.agent, self.panel_Q, self.panel_title = make_agent(4, self.seed, self.Q_star)
        self.panel_title = "Q-learning's Q (hint)"
        self.human, self.agent_no = True, 0
        self.episode = 0
        self.new_episode()

    def episode_seed(self):
        return self.seed + self.episode - 1

    def new_episode(self, first=False):
        self.episode += 1
        self.compare = None
        if self.human:
            self.state = self.env.reset(seed=self.episode_seed())
        else:
            self.state = self.env.reset(seed=self.seed if first else None)
        self.decision_state, self.chosen_action = self.state, None
        self.info, self.total, self.outcome = None, 0.0, None
        self.last_action, self.last_reward = None, None
        self.log, self.sack_frame = [], None

    def step(self, action=None):
        """Advance one environment step (or start a new episode after the end).
        action=None: the agent chooses; otherwise the human's action is used."""
        if self.outcome:
            self.new_episode()
            return
        if action is None:
            action = self.agent.act(self.state, greedy=True)
        self.decision_state, self.chosen_action = self.state, action
        self.state, reward, term, trunc, self.info = self.env.step(action)
        self.total += reward
        self.last_action, self.last_reward = ACTION_NAMES[action], reward
        self.log.append(f"{self.info['steps']:2d}: {ACTION_NAMES[action]:4s} r={reward:+.0f}")
        if term or trunc:
            self.outcome = self.info["outcome"]
            if self.outcome in ("escaped_sack", "drowned"):
                self.sack_frame = 0                     # start the sack animation
            if self.human:   # Q-learning plays the same seed in its own env
                ql_return, _, _ = play_episode(ChateauEnv(), self.agent,
                                               seed=self.episode_seed())
                self.compare = (self.total, ql_return)

    def animating(self):
        return self.sack_frame is not None and self.sack_frame < SACK_FRAMES

    def draw(self, surf, fonts):
        progress = None if self.sack_frame is None else self.sack_frame / SACK_FRAMES
        draw_scene(surf, fonts, self.state, self.outcome, progress)
        draw_hud(surf, fonts, self)
        draw_panel(surf, fonts, self)


def main():
    parser = argparse.ArgumentParser(description="Chateau d'If escape demo")
    parser.add_argument("--agent", type=int, default=4, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=0, help="environment seed (reproducible)")
    parser.add_argument("--speed", type=float, default=3.0, help="steps per second")
    parser.add_argument("--screenshot", help="save a frame to this file and exit")
    parser.add_argument("--steps", type=int, default=10, help="steps before the screenshot")
    args = parser.parse_args()

    if args.screenshot:                       # headless mode: no window needed
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Escape from Chateau d'If - RL demo")
    fonts = (pygame.font.SysFont("menlo,monaco,couriernew", 15),
             pygame.font.SysFont("menlo,monaco,couriernew", 19, bold=True),
             pygame.font.SysFont("menlo,monaco,couriernew", 30, bold=True))
    demo = Demo(args.agent, args.seed, args.speed)

    if args.screenshot:
        for _ in range(args.steps):
            if demo.outcome:
                break                         # keep the final frame
            demo.step()
        if demo.sack_frame is not None:
            demo.sack_frame = SACK_FRAMES     # show the end of the animation
        demo.draw(screen, fonts)
        pygame.image.save(screen, args.screenshot)
        print(f"saved {args.screenshot}")
        pygame.quit()
        return

    clock = pygame.time.Clock()
    timer = 0.0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit()
                    return
                if demo.human and event.key in HUMAN_KEYS:
                    demo.step(HUMAN_KEYS[event.key])   # your move
                elif event.key == pygame.K_h:
                    demo.start_human()
                elif event.key == pygame.K_SPACE:
                    demo.paused = not demo.paused
                elif event.key == pygame.K_n:
                    demo.new_episode()
                elif event.key in AGENT_KEYS:
                    demo.select_agent(AGENT_KEYS[event.key])
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    demo.speed = min(20.0, demo.speed * 1.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    demo.speed = max(0.5, demo.speed / 1.5)

        dt = clock.tick(60) / 1000.0
        if demo.animating():
            demo.sack_frame += 1                   # the sack flies at 60 fps
        elif not demo.paused and not demo.human:   # humans move with keys
            timer += dt
            # Hold the end-of-episode frame longer so the outcome can be read.
            delay = (1.0 / demo.speed) * (4 if demo.outcome else 1)
            if timer >= delay:
                timer = 0.0
                demo.step()
        demo.draw(screen, fonts)
        pygame.display.flip()


if __name__ == "__main__":
    main()
