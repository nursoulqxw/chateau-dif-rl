// Chateau d'If RL Project -- browser side.
// IMPORTANT: no game rules here. Every turn is computed by the Python server
// (env.py); this file only sends actions and draws the JSON it gets back.

"use strict";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const ACTIONS = ["MOVE", "HIDE", "TALK", "JUMP", "BACK"];   // BACK: only you, in the web game
const KEYS = { d: 0, h: 1, t: 2, s: 3 };                 // human controls
// Prisoner colors, always given out in this order (never cycled by rank).
const PALETTE = ["#5b9cf5", "#f0a53a", "#e86a8a", "#4fc28b", "#b48af2", "#e6d36b"];
// Every prisoner is Edmond Dantès; only the mind (policy) differs.
const DEFAULT_LINEUP = ["qlearning", "sarsa", "expected_sarsa", "double_q", "greedy_digger", "human"];   // the last one is you
const STATUS = {   // outcome -> [icon, text, css class]; icon + word, not color alone
  null:           ["…", "escaping", "neutral"],
  escaped_tunnel: ["✓", "escaped through the sea gate", "good"],
  escaped_sack:   ["✓", "escaped by jumping", "good"],
  drowned:        ["✗", "drowned", "bad"],
  caught:         ["✗", "caught", "bad"],
  timeout:        ["⧗", "timeout", "neutral"],
};
const BASE_DELAY = 1200;  // ms per turn at 1x (time for the figures to walk)

// ---------------------------------------------------------------------------
// Page state
// ---------------------------------------------------------------------------
let policies = [];          // from GET /api/policies
let difficulties = {};
let prisoners = [];         // the editable lineup: {policy, color}
let difficulty = "normal";
let race = null;            // last race JSON from the server (the live turn)
let history = [];           // every turn's JSON, history[k] = after turn k
let view = 0;               // which turn is on screen (← / → move it)
let raceColors = [];        // colors of the prisoners of the running race
let playing = false, speed = 1, busy = false, timer = null;
let inspectIndex = 0;
let pending = null;         // your move for the coming turn (null = HIDE)
const held = new Set();     // W A S D keys that are held down
let vis = [];               // per-prisoner animation info
let worldVis = null;        // guard animation (shared by everybody)

const $ = (id) => document.getElementById(id);

function dantes(policy) {   // display name: all prisoners are Dantès
  return policy === "human" ? "Dantès (you)" : "Dantès";
}
function shown() { return history[view]; }       // the turn on screen
function isLive() { return view === history.length - 1; }

// ---------------------------------------------------------------------------
// Dark / light theme (remembered in the browser)
// ---------------------------------------------------------------------------
function applyTheme(theme) {          // "book" (parchment) or "dark"
  if (theme !== "dark") theme = "book";
  document.body.classList.toggle("dark", theme === "dark");
  $("theme").textContent = theme === "dark" ? "☀ Parchment theme" : "☾ Dark theme";
  localStorage.setItem("theme", theme);
  colors = null;                       // the map re-reads the theme colors
}

// ---------------------------------------------------------------------------
// Server calls
// ---------------------------------------------------------------------------
async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(showError.timer);
  showError.timer = setTimeout(() => { box.hidden = true; }, 7000);
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------------------
// Left column: setup and prisoner list
// ---------------------------------------------------------------------------
function renderPrisoners() {
  const list = $("prisoners");
  list.innerHTML = "";
  const humanTaken = prisoners.some((p) => p.policy === "human");
  prisoners.forEach((p, i) => {
    const li = document.createElement("li");
    // a School snapshot ("lab:m1@2") is not in the list: show it with its own label
    const choices = policies.some((q) => q.id === p.policy) ? policies
      : [...policies, { id: p.policy, label: p.label || p.policy, available: true }];
    const options = choices.map((q) => {
      // only one human per race; missing Q-tables cannot be chosen
      const disabled = !q.available || (q.id === "human" && humanTaken && p.policy !== "human");
      const note = q.available ? "" : " — run train.py first";
      return `<option value="${q.id}" ${q.id === p.policy ? "selected" : ""}
              ${disabled ? "disabled" : ""}>${q.label}${note}</option>`;
    }).join("");
    li.innerHTML = `<span class="swatch" style="background:${p.color}"></span>
      <span class="pname">${dantes(p.policy)}</span>
      <select aria-label="policy">${options}</select>
      <button title="Remove">✕</button>`;
    li.querySelector("select").onchange = (e) => { p.policy = e.target.value; renderPrisoners(); };
    li.querySelector("button").onclick = () => { prisoners.splice(i, 1); renderPrisoners(); };
    list.appendChild(li);
  });
  $("add").disabled = prisoners.length >= 6;
}

function addPrisoner(policy, label) {
  const used = prisoners.map((p) => p.color);
  const color = PALETTE.find((c) => !used.includes(c)) || PALETTE[0];
  prisoners.push({ policy, color, label });
}

function setDifficulty(d) {
  difficulty = d;
  document.querySelectorAll("#difficulty button").forEach((b) =>
    b.classList.toggle("on", b.dataset.d === d));
  const p = difficulties[d];
  $("difficulty-note").innerHTML =
    `By day the guard walks from far to near with p = <b>${p.toFixed(2)}</b>. ` +
    (d === "normal" ? "The agents were trained on Normal."
      : "The agents were trained on Normal (0.40), so this tests robustness. The oracle re-plans for it.");
}

// ---------------------------------------------------------------------------
// Running a race
// ---------------------------------------------------------------------------
async function startRace() {
  stopPlaying();
  if (prisoners.length === 0) { showError("Add at least one prisoner."); return; }
  const body = {
    seed: parseInt($("seed").value, 10) || 0,
    difficulty,
    prisoners: prisoners.map((p) => ({ name: dantes(p.policy), policy: p.policy })),
  };
  try {
    race = await api("/api/race", body);
  } catch (err) { showError(err.message); return; }
  raceColors = prisoners.map((p) => p.color);
  history = [race];
  view = 0;
  inspectIndex = Math.min(inspectIndex, race.lanes.length - 1);
  prison = newPrison();                            // a new random building every Start
  vis = race.lanes.map((lane, i) => newVis(lane, i));
  worldVis = newGuard(race.guard);
  $("map-empty").hidden = true;
  $("inspect").innerHTML = race.lanes.map((l, i) =>
    `<option value="${i}">${dantes(l.policy)} — ${escapeHtml(l.label)}</option>`).join("");
  $("inspect").value = inspectIndex;
  update();
  pending = null;
  startPlaying();                                  // the race runs in real time
}

async function stepRace(humanAction) {
  if (!race || race.over || busy) return;
  busy = true;
  try {
    const wasLive = isLive() || humanAction !== undefined;   // your move = back to live
    const before = shown();
    race = await api(`/api/race/${race.id}/step`,
      humanAction === undefined ? {} : { human_action: humanAction });
    history.push(race);
    if (wasLive) {                       // follow the new turn only if you were live
      view = history.length - 1;
      animateChanges(before, race);
    }
    update();
    const you = race.lanes.find((l) => l.policy === "human" && !l.outcome);
    if (you && you.state.faria === "just died" && playing && isLive()) {
      stopPlaying();                       // the jump chance lasts 1 turn: wait for you
    }
    if (humanAction !== undefined && !race.waiting_for_human && !race.over) {
      setTimeout(() => { if (isLive()) startPlaying(); }, 0);   // your run ended: agents play on
    }
  } catch (err) {
    showError(err.message);
    stopPlaying();
  } finally {
    busy = false;
  }
  if (race.over) stopPlaying();
}

// Timeline: look at any earlier turn (replay). Nothing is changed on the
// server; we only show a saved copy of that turn.
function goTo(k) {
  if (!race) return;
  k = Math.max(0, Math.min(history.length - 1, k));
  if (k === view) return;
  stopPlaying();
  const before = shown();
  view = k;
  animateChanges(before, shown());
  update();
}

function forward() {          // → : next saved turn, or play a new one at live
  if (!race) return;
  if (!isLive()) goTo(view + 1);
  else if (!race.over) { stopPlaying(); stepRace(race.waiting_for_human ? humanMove() : undefined); }
}

// ▶ Play runs by itself. If you are looking at an older turn, it first
// replays the saved turns one by one (no server call), then plays new turns.
function startPlaying() {
  if (!race) return;
  if (isLive() && race.over) return;
  playing = true;
  $("play").textContent = "⏸ Pause";
  clearTimeout(timer);
  const tick = async () => {
    if (!playing) return;
    if (!isLive()) {                                  // replaying saved turns
      const before = shown();
      view += 1;
      animateChanges(before, shown());
      update();
    } else if (!race.over) {
      await stepRace(race.waiting_for_human ? humanMove() : undefined);   // a new turn
    }
    if (!isLive() || !race.over) timer = setTimeout(tick, BASE_DELAY / speed);
    else stopPlaying();
  };
  timer = setTimeout(tick, 250);
}

// Your move (W A S D through a door = DIG, E = TALK, Q = SACK, C = HIDE).
// While the race plays, it is used at the next turn; if you do nothing in
// a turn, your move is HIDE. While paused, it is played at once.
function playerAct(a) {
  if (!race || race.over || !race.waiting_for_human || !isLive()) return false;
  if ((pending === 0 || pending === 4) && a !== pending) return false;   // a door passed is not undone
  if (playing || busy) pending = a;
  else stepRace(a);
  showPending();
  return true;
}
// E / Q / C (and the buttons): check first whether the move can do anything
// in the environment, and say so above your Dantès. The rules are the ones
// of env.py: TALK meets Faria from room 5 on, or gives a lesson while he is
// alive; SACK only works in the ONE turn right after Faria died; HIDE = wait.
function playerKey(a) {
  if (!race || race.over || !isLive()) return;
  const i = race.lanes.findIndex((l) => l.policy === "human" && !l.outcome);
  if (i < 0) return;
  const st = race.lanes[i].state, v = vis[i];
  const say = (msg, color = "#ffd34d") => floatText(v.x, v.y - 30, msg, color);
  if (v.crossed || pending === 0 || pending === 4) { say("you already went through a door this turn", "#ff9b8f"); return; }
  if (a === 2) {
    if (st.faria === "not met" && st.tunnel < 5) say("TALK: nobody to talk to — Faria is in room 5", "#ff9b8f");
    else if (st.faria === "just died" || st.faria === "dead") say("TALK: Faria is dead", "#ff9b8f");
    else if (st.faria === "alive" && st.knowledge >= 3) say("TALK: Faria has nothing more to teach", "#ff9b8f");
    else say(st.faria === "not met" ? "TALK: you will meet Faria" : "TALK: a lesson from Faria");
  } else if (a === 3) {
    if (st.faria !== "just died") { say("JUMP: only in the turn right after Faria dies", "#ff9b8f"); return; }
    say("JUMP: into the sea!");
  } else say("HIDE: you lie low this turn");
  const useful = a !== 2 || (st.faria === "not met" && st.tunnel >= 5) || (st.faria === "alive" && st.knowledge < 3);
  if (useful) playerAct(a);                             // a useless TALK is not sent
}

function humanMove() { const a = pending ?? 1; pending = null; showPending(); return a; }
function showPending() {
  const el = $("pending");
  if (el) el.textContent = `this turn: ${pending === null ? "HIDE (no move)" : ACTIONS[pending]}`;
}

function stopPlaying() {
  playing = false;
  clearTimeout(timer);
  $("play").textContent = "▶ Play";
}

// ---------------------------------------------------------------------------
// Updating all panels after every server answer
// ---------------------------------------------------------------------------
function update() {
  if (!race) return;
  const s = shown();
  $("turn").textContent = `Turn ${s.turn} / ${s.max_turns}`;
  const dn = $("daynight");
  dn.textContent = s.night ? "☾ Night" : "☀ Day";
  dn.classList.toggle("night", s.night);
  $("guard").textContent = `Guard: ${s.guard}`;

  const wait = race.waiting_for_human;   // a human is still playing
  $("human-controls").hidden = !(wait && isLive());
  $("play").disabled = isLive() && race.over;   // a replay can always be played
  $("stepbtn").disabled = race.over;
  showPending();

  const slider = $("timeline");
  slider.disabled = false;
  slider.max = history.length - 1;
  slider.value = view;
  $("first").disabled = $("back").disabled = view === 0;
  $("last").disabled = isLive();
  $("fwd").disabled = isLive() && (race.over || wait);
  $("replay").textContent = isLive() ? "● live" : `replay: turn ${s.turn} of ${race.turn}`;
  $("replay").classList.toggle("on", !isLive());

  renderInspector();
  renderBoard();
  renderChronicle();
  if (typeof onRaceUpdate === "function") onRaceUpdate();   // the Abbé's School (lab.js)
}

function selectLane(i) {
  inspectIndex = i;
  $("inspect").value = i;
  renderInspector();
  renderBoard();
}

// ---------------------------------------------------------------------------
// The map: ONE prison seen from above, with every Dantès walking in it.
//
// The environment counts the escape progress as tunnel = 0..10. Here that
// same number is drawn as a ROUTE through the rooms of the prison:
//   0 = own cell, 1 = corridor, 2..10 = nine rooms, then the sea gate.
//   Room 5 is always Faria's cell. One DIG = one room further.
//
// Every "Start escape" builds a NEW prison: the rooms, their names and the
// route to the sea are random each time, and the figures walk and wander in
// real time. This randomness (Math.random) is ONLY for the drawing: the
// decisions and the random events of the race still come from env.py on the
// server, so the RL results do not change.
// ---------------------------------------------------------------------------
const MW = 1200, MH = 800;                            // drawing size (scaled for sharp lines)
const GRID = { x: 150, y: 100, cw: 180, rh: 112, cols: 5, rows: 3 };
const CORR = { x: 150, y: 436, w: 900, h: 46 };       // the corridor
const CELLS = { x: 150, y: 482, w: 100, h: 168 };     // cell i spans x + i*w
const GUARD_ROOM = { x: 750, y: 482, w: 300, h: 168 };
const GUARD_DOOR = { x: 800, y: 482 };
const GUARD_AREA = {                                  // where the guard stands for each state
  far: { x: 770, y: 505, w: 260, h: 125 },            // guard room
  near: { x: 880, y: 444, w: 160, h: 30 },            // corridor end
  door: { x: 165, y: 444, w: 570, h: 30 },            // in front of the cells
};
const ROOM_NAMES = ["store room", "kitchen", "chapel", "hall", "armoury", "library", "laundry", "bakery",
  "cellar", "infirmary", "archive", "barracks", "pantry", "workshop", "wine cellar"];
const FLOORS = ["planks", "tiles", "stone", "carpet", "straw"];
const SERIF = '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif';
const INK = "#2b2118";
let colors = null;                                    // theme colors, read from the CSS
let shade = null;                                     // off-screen canvas for the night
let prison = null;                                    // the random building of this race
let lastFrame = 0;

const rand = (a, b) => a + Math.random() * (b - a);
const pick = (list) => list[Math.floor(Math.random() * list.length)];
function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function themeColors() {
  const css = getComputedStyle(document.body);
  const v = (name) => css.getPropertyValue(name).trim();
  return { ink: v("--ink"), muted: v("--muted"), page: v("--page"), gold: v("--gold"),
           dark: document.body.classList.contains("dark") };
}

// ---- building a new random prison ------------------------------------------
function gridRect(c, r) { return { x: GRID.x + c * GRID.cw, y: GRID.y + r * GRID.rh, w: GRID.cw, h: GRID.rh }; }

// A random route of 9 rooms (progress 2..10): it starts next to the corridor
// (bottom row) and ends at a room on the outer wall, where the sea gate is.
function randomRoute() {
  const key = (c, r) => r * GRID.cols + c;
  const walk = (path) => {
    if (path.length === 9) {
      const [c, r] = path[8];
      return (r === 0 || c === 0 || c === GRID.cols - 1) ? path : null;
    }
    const [c, r] = path[path.length - 1];
    for (const [dc, dr] of shuffle([[1, 0], [-1, 0], [0, 1], [0, -1]])) {
      const nc = c + dc, nr = r + dr;
      if (nc < 0 || nr < 0 || nc >= GRID.cols || nr >= GRID.rows) continue;
      if (path.some(([pc, pr]) => key(pc, pr) === key(nc, nr))) continue;
      const done = walk([...path, [nc, nr]]);
      if (done) return done;
    }
    return null;
  };
  let route = null;
  while (!route) route = walk([[Math.floor(Math.random() * GRID.cols), GRID.rows - 1]]);
  return route;
}

// A door in the wall between two neighbouring grid rooms, a bit off-center.
function doorBetween([c1, r1], [c2, r2]) {
  if (r1 === r2) {
    const x = GRID.x + Math.max(c1, c2) * GRID.cw, y = GRID.y + r1 * GRID.rh + GRID.rh / 2 + rand(-24, 24);
    return { x, y, vertical: true };
  }
  const x = GRID.x + c1 * GRID.cw + GRID.cw / 2 + rand(-50, 50), y = GRID.y + Math.max(r1, r2) * GRID.rh;
  return { x, y, vertical: false };
}

function newPrison() {
  const route = randomRoute();
  const names = shuffle(ROOM_NAMES);
  const rooms = [];
  for (let r = 0; r < GRID.rows; r++) {
    for (let c = 0; c < GRID.cols; c++) {
      const k = route.findIndex(([rc, rr]) => rc === c && rr === r);
      const rect = gridRect(c, r);
      const furn = [];
      for (let n = 0; n < 1 + Math.floor(Math.random() * 3); n++) {
        furn.push({ x: rand(rect.x + 14, rect.x + rect.w - 50), y: rand(rect.y + 34, rect.y + rect.h - 34),
                    w: rand(18, 36), h: rand(14, 24), kind: pick(["crate", "table", "barrel"]) });
      }
      rooms.push({ c, r, rect, k: k >= 0 ? k + 2 : null, furn,
                   floor: k + 2 === 5 ? "straw" : pick(FLOORS), name: k + 2 === 5 ? "Faria's cell" : names.pop() });
    }
  }
  const doors = [];                                    // doors[j] = between progress j+2 and j+3
  for (let j = 0; j < 8; j++) doors.push(doorBetween(route[j], route[j + 1]));
  const extra = [];                                    // a few dead-end doors, for a real building
  const isRoute = (c, r) => route.some(([rc, rr]) => rc === c && rr === r);
  for (let tries = 0; tries < 40 && extra.length < 4; tries++) {
    const c = Math.floor(Math.random() * GRID.cols), r = Math.floor(Math.random() * GRID.rows);
    const [dc, dr] = pick([[1, 0], [0, 1]]);
    if (c + dc >= GRID.cols || r + dr >= GRID.rows) continue;
    if (isRoute(c, r) && isRoute(c + dc, r + dr)) continue;           // no shortcut on the route
    extra.push(doorBetween([c, r], [c + dc, r + dr]));
  }
  const first = gridRect(...route[0]);
  const corrDoor = { x: rand(first.x + 40, first.x + first.w - 40), y: CORR.y, vertical: false };
  // the sea gate: in the outer wall of room 10
  const [gc, gr] = route[8], g = gridRect(gc, gr);
  const sides = [];
  if (gr === 0) sides.push("top");
  if (gc === 0) sides.push("left");
  if (gc === GRID.cols - 1) sides.push("right");
  const side = pick(sides);
  let gate, sea;
  if (side === "top") { const x = rand(g.x + 40, g.x + g.w - 40); gate = { x, y: 92 }; sea = { x, y: 38 }; }
  else if (side === "left") { const y = rand(g.y + 30, g.y + g.h - 30); gate = { x: 142, y }; sea = { x: 58, y }; }
  else { const y = rand(g.y + 30, g.y + g.h - 30); gate = { x: 1058, y }; sea = { x: 1142, y }; }
  return { route, rooms, doors, extra, corrDoor, gate, sea, side };
}

// ---- where things are -------------------------------------------------------
function cellX(i) { return CELLS.x + i * CELLS.w; }
function routeRect(k) { const [c, r] = prison.route[k - 2]; return gridRect(c, r); }
function inner(i, k) {                                 // the free floor of progress k for prisoner i
  if (k === 0) return { x: cellX(i) + 14, y: CELLS.y + 84, w: 56, h: 66 };
  if (k === 1) return { x: CORR.x + 16, y: CORR.y + 13, w: CORR.w - 32, h: CORR.h - 26 };   // inside roomBox (12 px from the walls)
  const r = routeRect(k);
  return { x: r.x + 22, y: r.y + 34, w: r.w - 44, h: r.h - 52 };
}
function randomIn(r) { return { x: rand(r.x, r.x + r.w), y: rand(r.y, r.y + r.h) }; }
function door(i, k) {                                   // the door between progress k and k+1
  if (k === 0) return { x: cellX(i) + CELLS.w / 2, y: CELLS.y };
  if (k === 1) return prison.corrDoor;
  return prison.doors[k - 2];
}
// Points to walk from progress a to progress b (through the doors).
function walkPoints(i, a, b) {
  const pts = [];
  if (a < b) for (let k = a; k < b; k++) { pts.push({ ...door(i, k), dust: true }); pts.push(randomIn(inner(i, k + 1))); }
  else for (let k = a; k > b; k--) { pts.push({ ...door(i, k - 1), dust: true }); pts.push(randomIn(inner(i, k - 1))); }
  return pts;
}
function seaSwimArea() {
  const s = prison.sea;
  return prison.side === "top" ? { x: s.x - 80, y: 18, w: 160, h: 34 } : { x: s.x - 32, y: s.y - 70, w: 64, h: 140 };
}

// ---- moving figures ---------------------------------------------------------
// Every figure (each Dantès and the guard) is an "actor": a position and a
// queue of points to walk to. Between turns they wander in their room.
function moveTime() { return Math.max(300, Math.min(1500, (BASE_DELAY / speed) * 0.8)); }

function walk(actor, pts, ms) {
  let len = 0, from = actor.q.length ? actor.q[actor.q.length - 1] : actor;
  for (const p of pts) { len += Math.hypot(p.x - from.x, p.y - from.y); from = p; }
  actor.q.push(...pts);
  actor.spd = Math.max(0.04, len / ms);                // pixels per millisecond
}

function newVis(lane, i) {
  const p = randomIn(inner(i, lane.state.tunnel));
  return { x: p.x, y: p.y, q: [], spd: 0.05, k: lane.state.tunnel, wanderAt: 0, trail: [],
           mode: "inside", sack0: 0, sackTo: null,
           room: lane.state.tunnel, crossed: false, splashed: false };      // room/crossed: only for you (W A S D)
}
function newGuard(where) {
  const p = randomIn(GUARD_AREA[where]);
  return { x: p.x, y: p.y, q: [], spd: 0.05, where, wanderAt: 0 };
}

// Called when the turn on screen changes: the figures walk to their new place.
function animateChanges(before, after) {
  const now = performance.now(), ms = moveTime();
  after.lanes.forEach((lane, i) => {
    const old = before.lanes[i], a = vis[i];
    const from = old.state.tunnel, to = lane.state.tunnel;
    effectsFor(old, lane, i);
    if (old.outcome && !lane.outcome) {                // replay went back: stand up again
      Object.assign(a, newVis(lane, i));
      return;
    }
    if (lane.policy === "human") {                    // you walked yourself
      if (a.room < to) walk(a, walkPoints(i, a.room, to), ms);          // e.g. +2 rooms with 2 lessons
      else if (a.room > to) walk(a, [door(i, to), randomIn(inner(i, to))], ms);   // no DIG this turn: back
      a.room = to; a.crossed = false;
    } else if (from !== to) walk(a, walkPoints(i, from, to), ms);
    a.k = to;
    if (!old.outcome && lane.outcome === "escaped_tunnel") {
      walk(a, [{ ...prison.gate, dust: true }, { ...prison.sea, splash: true, cheer: `free!  +${lane.total.toFixed(0)}` }], ms);   // out through the sea gate
      a.mode = "escaping";
    } else if (!old.outcome && (lane.outcome === "escaped_sack" || lane.outcome === "drowned")) {
      a.mode = "sack"; a.sack0 = now; a.sackTo = randomIn(seaSwimArea()); a.q = [];
    } else if (lane.outcome === "caught" || lane.outcome === "timeout") {
      a.mode = "stopped";
    }
  });
  if (before.guard !== after.guard) {
    const g = worldVis, target = randomIn(GUARD_AREA[after.guard]);
    const crossing = (before.guard === "far") !== (after.guard === "far");   // through the guard-room door
    walk(g, crossing ? [GUARD_DOOR, target] : [target], ms);
    g.where = after.guard;
  }
}

// Screenshots: put every figure at the end of its walk at once.
function settleActors() {
  for (const a of [...vis, worldVis]) {
    if (!a) continue;
    if (a.q && a.q.length) { const p = a.q[a.q.length - 1]; a.x = p.x; a.y = p.y; a.q = []; }
    if (a.trail) a.trail = [];                         // no footsteps through walls
    if (a.mode === "escaping") a.mode = "swimming";
    if (a.sack0) a.sack0 = 1;
  }
}

function step(actor, dt) {                             // walk along the queue
  let budget = actor.spd * dt;
  while (budget > 0 && actor.q.length) {
    const p = actor.q[0], d = Math.hypot(p.x - actor.x, p.y - actor.y);
    if (d <= budget) {
      actor.x = p.x; actor.y = p.y; actor.q.shift(); budget -= d;
      if (p.dust) dust(p.x, p.y);                      // through a door: a puff of dust
      if (p.splash) splash(p.x, p.y);                  // into the sea
      if (p.cheer) floatText(p.x, p.y - 26, p.cheer, "#ffffff");
    }
    else { actor.x += ((p.x - actor.x) / d) * budget; actor.y += ((p.y - actor.y) / d) * budget; budget = 0; }
  }
}

function recordTrail(a) {                             // footsteps
  const last = a.trail[a.trail.length - 1];
  if (!last || Math.hypot(last.x - a.x, last.y - a.y) > 6) {
    a.trail.push({ x: a.x, y: a.y });
    if (a.trail.length > 60) a.trail.shift();
  }
}

// ---- you: walking with W A S D ----------------------------------------------
// You can walk anywhere in your room. The door to the NEXT room of the route
// glows; walking through it is your DIG for this turn (the environment only
// knows "one room further"). The door you came in by (dashed) takes you one
// room back (BACK, a web-game-only action). Walls stop you; you slide along them.
const WALK_SPEED = 0.16;                               // pixels per millisecond at 1x (times the race speed)
const DOOR_PULL = 90;                                  // how far beside a door you are still guided into it
function isPlayer(lane) { return lane.policy === "human" && !lane.outcome && isLive(); }
function roomBox(i, k) {                               // floor of progress k, away from the walls
  const r = k === 0 ? { x: cellX(i), y: CELLS.y, w: CELLS.w, h: CELLS.h } : k === 1 ? CORR : routeRect(k);
  return { x: r.x + 12, y: r.y + 12, w: r.w - 24, h: r.h - 24 };
}
function doorBox(i, k) {                               // the opening to progress k+1
  const d = door(i, k);
  // as wide as the drawn opening (40 / 44 px), so where you see a gap you can walk
  if (k === 0) return { x: d.x - 15, y: d.y - 16, w: 30, h: 32 };   // the barred cell door is 32 px
  return d.vertical ? { x: d.x - 16, y: d.y - 19, w: 32, h: 38 } : { x: d.x - 21, y: d.y - 16, w: 42, h: 32 };
}
// Walking into the wall next to the glowing door: slide along the wall
// towards the door instead of standing still, so you do not have to line up
// exactly with W / S or A / D first.
function doorAssist(i, a, dx, dy, d, k) {
  const dr = door(i, k);
  const normal = dr.vertical ? dx : dy;                // your push towards the wall
  const toWall = dr.vertical ? dr.x - a.x : dr.y - a.y;
  const along = dr.vertical ? a.y - dr.y : a.x - dr.x; // how far beside the door you are
  if (!normal || Math.sign(normal) !== Math.sign(toWall) || Math.abs(toWall) > 60) return null;
  if (!along || Math.abs(along) > DOOR_PULL) return null;
  const shift = -Math.sign(along) * Math.min(d, Math.abs(along));
  return dr.vertical ? { x: a.x, y: a.y + shift } : { x: a.x + shift, y: a.y };
}
const inBox = (p, r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;

function playerWalk(i, a, dt) {
  let dx = (held.has("d") ? 1 : 0) - (held.has("a") ? 1 : 0);
  let dy = (held.has("s") ? 1 : 0) - (held.has("w") ? 1 : 0);
  if (!dx && !dy) return;
  const len = Math.hypot(dx, dy); dx /= len; dy /= len;
  const canGo = !a.crossed && a.room < 10 && race.waiting_for_human;
  const canBack = !a.crossed && a.room > 0 && race.waiting_for_human;   // BACK: the door you came in by
  const ok = (p) => inBox(p, roomBox(i, a.room)) ||
    (canGo && (inBox(p, doorBox(i, a.room)) || inBox(p, roomBox(i, a.room + 1)))) ||
    (canBack && (inBox(p, doorBox(i, a.room - 1)) || inBox(p, roomBox(i, a.room - 1))));
  if (!ok(a)) {                                        // put somewhere you cannot walk (e.g. by a turn
    const r = roomBox(i, a.room);                      // animation): step back onto your floor first,
    a.x = Math.min(r.x + r.w, Math.max(r.x, a.x));     // or every move would be refused and you freeze
    a.y = Math.min(r.y + r.h, Math.max(r.y, a.y));
  }
  const d = WALK_SPEED * speed * dt;
  const tries = [{ x: a.x + dx * d, y: a.y + dy * d }];
  if (dx && dy) tries.push({ x: a.x + dx * d, y: a.y }, { x: a.x, y: a.y + dy * d });   // slide along a wall
  if (canGo) { const p = doorAssist(i, a, dx, dy, d, a.room); if (p) tries.push(p); }        // guided to the door
  if (canBack) { const p = doorAssist(i, a, dx, dy, d, a.room - 1); if (p) tries.push(p); }  // ... or the way back
  for (const p of tries) {
    if (!ok(p)) continue;                              // full move, else slide along a wall
    a.x = p.x; a.y = p.y;
    if (canGo && inBox(p, roomBox(i, a.room + 1)) && !inBox(p, roomBox(i, a.room))) {
      a.crossed = true; a.room += 1;                   // through the door: DIG
      dust(a.x, a.y);
      playerAct(0);
    } else if (canBack && inBox(p, roomBox(i, a.room - 1)) && !inBox(p, roomBox(i, a.room))) {
      a.crossed = true; a.room -= 1;                   // back through the door you came in by: BACK
      dust(a.x, a.y);
      playerAct(4);
    }
    return;
  }
}

function updateActors(turn, now, dt) {
  if (!turn || !prison) return;
  turn.lanes.forEach((lane, i) => {
    const a = vis[i];
    if (isPlayer(lane) && !a.q.length) { playerWalk(i, a, dt); recordTrail(a); return; }
    step(a, dt);
    if (a.mode === "escaping" && !a.q.length) a.mode = "swimming";
    if (!a.q.length && now > a.wanderAt && !isPlayer(lane) && (a.mode === "inside" || a.mode === "swimming")) {
      // wander: a new random spot nearby; HIDE = slip into a corner of the room
      const area = a.mode === "swimming" ? seaSwimArea() : inner(i, a.k);
      let target = randomIn(area);
      if (a.mode === "inside" && lane.last_action === "HIDE") {
        target = { x: pick([area.x, area.x + area.w]), y: pick([area.y, area.y + area.h]) };
      }
      a.q.push(target); a.spd = a.mode === "swimming" ? 0.02 : 0.03;
      a.wanderAt = now + rand(1200, 3500);
    }
    recordTrail(a);
  });
  const g = worldVis;
  step(g, dt);
  if (!g.q.length && now > g.wanderAt) {
    g.q.push(randomIn(GUARD_AREA[g.where])); g.spd = 0.035; g.wanderAt = now + rand(1500, 4000);
  }
}

// ---- special effects ----------------------------------------------------------
// Only for the eye. Every effect is started by a REAL change in the state the
// server sent (a door passed = DIG, suspicion +1, a lesson, Faria met or dead,
// an escape, a capture); none of them changes anything in the race.
let fx = [];                                          // particles and floating texts
let shakeUntil = 0, flashUntil = 0, guardAlertUntil = 0;
const CALM = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
const TORCHES = [[300, 106], [660, 106], [1020, 106], [150, 300], [1050, 300], [460, 442], [960, 442]];

function burst(x, y, n, color, { speed = 0.08, life = 700, size = 3, gravity = 0, up = 0 } = {}) {
  if (CALM) n = Math.ceil(n / 3);
  for (let k = 0; k < n; k++) {
    const ang = Math.random() * Math.PI * 2, v = speed * (0.4 + Math.random());
    fx.push({ x, y, vx: Math.cos(ang) * v, vy: Math.sin(ang) * v - up, g: gravity,
              life, age: 0, size: size * (0.6 + Math.random() * 0.8), color });
  }
}
function floatText(x, y, str, color) {
  const near = fx.filter((p) => p.text && p.age < 600 && Math.abs(p.x - x) < 60 && Math.abs(p.y - y) < 40).length;
  y -= near * 20;                                      // stack texts that start at the same place
  fx.push({ x, y, vx: 0, vy: -0.03, g: 0, life: 1400, age: 0, text: str, color });
}
const dust = (x, y) => burst(x, y, 14, "rgba(216,199,164,.9)", { speed: 0.06, life: 650, size: 4 });
const splash = (x, y) => { burst(x, y, 26, "rgba(255,255,255,.95)", { speed: 0.12, life: 900, size: 3, gravity: 0.00035, up: 0.08 }); };

// Suspicion to SHOW: a caught prisoner had 3 (the environment stores 2,
// because the state only goes up to 2), so show 3 / 3.
function susp(lane) { return lane.outcome === "caught" ? 3 : lane.state.suspicion; }

// Compare two turns of one prisoner and start the matching effects.
function effectsFor(before, after, i) {
  const a = vis[i], o = before.state, n = after.state;
  if (susp(after) > susp(before)) {
    burst(a.x, a.y, 12, "rgba(220,50,40,.9)", { speed: 0.07, life: 600 });
    floatText(a.x, a.y - 26, `! +${susp(after) - susp(before)} suspicion`, "#ff6b5e");
  }
  if (n.knowledge > o.knowledge) {
    burst(a.x, a.y, 18, "rgba(255,210,80,.95)", { speed: 0.06, life: 900, size: 2.5, up: 0.03 });
    floatText(a.x, a.y - 26, "+1 lesson", "#ffd34d");
  }
  const fr = routeRect(5), fc = { x: fr.x + 20 + i * 28, y: fr.y + fr.h - 16 };
  if (o.faria === "not met" && n.faria === "alive") {
    burst(fc.x, fc.y, 22, "rgba(255,190,80,.9)", { speed: 0.07, life: 1000, size: 3 });
    floatText(fc.x, fc.y - 22, "meets Faria", "#ffd34d");
  }
  if (o.faria === "alive" && n.faria === "just died") {
    burst(fc.x, fc.y, 16, "rgba(150,150,160,.7)", { speed: 0.025, life: 1600, size: 5, up: 0.03 });
  }
  if (!before.outcome && after.outcome === "caught") {
    shakeUntil = performance.now() + (CALM ? 0 : 380);
    flashUntil = performance.now() + 450;
    guardAlertUntil = performance.now() + 1500;
    burst(a.x, a.y, 20, "rgba(220,50,40,.9)", { speed: 0.1, life: 700 });
  }
}

function updateFx(dt) {
  for (const p of fx) { p.age += dt; p.vy += p.g * dt; p.x += p.vx * dt; p.y += p.vy * dt; }
  fx = fx.filter((p) => p.age < p.life);
}

function drawFx(ctx) {
  for (const p of fx) {
    const f = 1 - p.age / p.life;
    ctx.globalAlpha = Math.max(0, f);
    if (p.text) {
      ctx.font = `italic 700 17px ${SERIF}`; ctx.textAlign = "center";
      ctx.lineWidth = 4; ctx.strokeStyle = "rgba(20,20,30,.8)"; ctx.strokeText(p.text, p.x, p.y);
      ctx.fillStyle = p.color; ctx.fillText(p.text, p.x, p.y);
    } else {
      ctx.fillStyle = p.color; ctx.beginPath(); ctx.arc(p.x, p.y, p.size * (0.5 + f / 2), 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
}

// Torches on the walls: a flickering flame with a warm glow.
function drawTorches(ctx, now) {
  TORCHES.forEach(([x, y], k) => {
    const fl = 0.75 + 0.25 * Math.sin(now / 70 + k * 3) * Math.sin(now / 133 + k);
    const glow = ctx.createRadialGradient(x, y, 1, x, y, 46 * fl);
    glow.addColorStop(0, "rgba(255,190,90,.45)"); glow.addColorStop(1, "rgba(255,190,90,0)");
    ctx.fillStyle = glow; ctx.fillRect(x - 50, y - 50, 100, 100);
    ctx.fillStyle = "#4a3320"; ctx.fillRect(x - 2, y - 2, 4, 9);
    ctx.fillStyle = "#ff8a2a"; ctx.beginPath(); ctx.ellipse(x, y - 5, 3.5 * fl, 6 * fl, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ffe08a"; ctx.beginPath(); ctx.ellipse(x, y - 4, 1.6, 3 * fl, 0, 0, Math.PI * 2); ctx.fill();
  });
}

// Little glints of light on the sea.
function drawGlints(ctx, now, night) {
  ctx.fillStyle = night ? "rgba(220,230,255,.7)" : "rgba(255,255,255,.85)";
  for (let k = 0; k < 26; k++) {
    const phase = (now / 1700 + k * 0.37) % 1;
    const x = (k * 263 + Math.floor(now / 1700 + k * 0.37) * 97) % MW;
    const y = (k * 151 + Math.floor(now / 1700 + k * 0.37) * 59) % MH;
    if (x > 100 && x < 1100 && y > 50 && y < 710) continue;   // only on open water
    const r = Math.sin(phase * Math.PI) * 2.2;
    ctx.fillRect(x - r * 2, y - 0.6, r * 4, 1.2); ctx.fillRect(x - 0.6, y - r, 1.2, r * 2);
  }
}

// ---- drawing -----------------------------------------------------------------
function lerp(a, b, f) { return a + (b - a) * Math.min(1, Math.max(0, f)); }

function text(ctx, str, x, y, { size = 13, italic = false, bold = false, color = INK, align = "left", maxW = 0 } = {}) {
  const font = (s) => `${italic ? "italic " : ""}${bold ? "600 " : ""}${s}px ${SERIF}`;
  ctx.font = font(size);
  while (maxW && size > 9 && ctx.measureText(str).width > maxW) { size -= 1; ctx.font = font(size); }
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(str, x, y);
}

// A person seen from above: shoulders + head (+ hat for the guard).
function person(ctx, x, y, body, { head = "#e2b48c", hat = null, alpha = 1, scale = 1 } = {}) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.translate(x, y); ctx.scale(scale, scale);
  ctx.fillStyle = "rgba(0,0,0,.25)";
  ctx.beginPath(); ctx.ellipse(2, 3, 11, 8, 0, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = INK; ctx.lineWidth = 1.3;
  ctx.fillStyle = body;
  ctx.beginPath(); ctx.ellipse(0, 0, 11, 7.5, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = head;
  ctx.beginPath(); ctx.arc(0, -1, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  if (hat) { ctx.fillStyle = hat; ctx.beginPath(); ctx.ellipse(0, -1, 9, 4, 0, 0, Math.PI * 2); ctx.fill(); }
  ctx.restore();
}

function drawMap(now) {
  const canvas = $("map"), ctx = canvas.getContext("2d");
  const scale = canvas.width / MW;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  if (!colors) colors = themeColors();
  if (!prison) prison = newPrison();
  const turn = race ? shown() : null;
  const dt = lastFrame ? Math.min(100, now - lastFrame) : 16;
  lastFrame = now;
  updateActors(turn, now, dt);
  updateFx(dt);
  if (now < shakeUntil) {                              // a capture shakes the picture a little
    const k = (shakeUntil - now) / 380 * 5;
    ctx.translate(rand(-k, k), rand(-k, k));
  }
  const night = !!(turn && turn.night);

  drawSea(ctx, now);
  drawGlints(ctx, now, night);
  drawIsland(ctx);
  drawBuilding(ctx);
  drawTorches(ctx, now);
  drawRoute(ctx);
  for (let i = 0; i < 6; i++) drawCell(ctx, turn, i);
  drawFarias(ctx, turn, now);
  if (turn) {
    const me = turn.lanes.findIndex(isPlayer);
    if (me >= 0) drawPlayerHelp(ctx, me, now);
    turn.lanes.forEach((lane, i) => drawTrail(ctx, i));
    turn.lanes.forEach((lane, i) => drawDantes(ctx, lane, i, now));
  }
  const g = worldVis || { x: GUARD_AREA.far.x + 120, y: GUARD_AREA.far.y + 60 };
  person(ctx, g.x, g.y, "#2f4f9a", { hat: "#1a1a22" });
  ctx.fillStyle = "#ffd34d"; ctx.beginPath(); ctx.arc(g.x + 12, g.y + 2, 3.2, 0, Math.PI * 2); ctx.fill();
  label(ctx, "guard", g.x, g.y - 16, "#ffffff", "rgba(31,47,92,.85)");
  if (now < guardAlertUntil) label(ctx, "!", g.x + 26, g.y - 18, "#ffffff", "#c8261e");
  if (night) drawNight(ctx, turn, g, now);
  drawFx(ctx);
  if (now < flashUntil) {                              // red flash on a capture
    ctx.fillStyle = `rgba(200,30,20,${0.3 * (flashUntil - now) / 450})`; ctx.fillRect(-20, -20, MW + 40, MH + 40);
  }
}

function drawSea(ctx, now) {
  ctx.fillStyle = "#3f7fa8"; ctx.fillRect(0, 0, MW, MH);
  ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1.2;
  for (let y = 10; y < MH; y += 22) {
    for (let x = (y * 7) % 60; x < MW; x += 60) {
      const dx = Math.sin(now / 900 + x + y) * 4;
      ctx.beginPath(); ctx.arc(x + dx, y, 6, Math.PI * 1.15, Math.PI * 1.85); ctx.stroke();
    }
  }
  text(ctx, "the sea", 600, 752, { size: 24, italic: true, bold: true, align: "center", color: "#eaf4fb" });
}

function drawIsland(ctx) {
  const pts = [[112, 110], [150, 62], [500, 58], [900, 60], [1080, 66], [1092, 200], [1088, 500],
               [1084, 690], [900, 700], [500, 704], [130, 696], [108, 440]];
  for (const [grow, color] of [[8, "#e6d3a3"], [0, "#9c8b70"]]) {
    ctx.fillStyle = color; ctx.beginPath();
    pts.forEach(([x, y], k) => {
      const cx = x + (x < 600 ? -grow : grow), cy = y + (y < 380 ? -grow : grow);
      k ? ctx.lineTo(cx, cy) : ctx.moveTo(cx, cy);
    });
    ctx.closePath(); ctx.fill();
  }
}

function checker(ctx, r, a, b, s) {
  for (let x = r.x; x < r.x + r.w; x += s) {
    for (let y = r.y; y < r.y + r.h; y += s) {
      ctx.fillStyle = (Math.round((x - r.x) / s) + Math.round((y - r.y) / s)) % 2 ? a : b;
      ctx.fillRect(x, y, Math.min(s, r.x + r.w - x), Math.min(s, r.y + r.h - y));
    }
  }
}

function drawFloor(ctx, r, floor) {
  if (floor === "tiles") checker(ctx, r, "#d9d2c3", "#9d9a94", 18);
  else if (floor === "stone") checker(ctx, r, "#a59d90", "#9a9285", 24);
  else if (floor === "straw") { ctx.fillStyle = "#bfa76e"; ctx.fillRect(r.x, r.y, r.w, r.h); }
  else if (floor === "carpet") {
    ctx.fillStyle = "#c9bba3"; ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.fillStyle = "#8f2f2a"; ctx.fillRect(r.x + 26, r.y + 30, r.w - 52, r.h - 48);
  } else {
    ctx.fillStyle = "#a88760"; ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeStyle = "rgba(60,40,20,.25)"; ctx.lineWidth = 1;
    for (let y = r.y + 10; y < r.y + r.h; y += 10) { ctx.beginPath(); ctx.moveTo(r.x, y); ctx.lineTo(r.x + r.w, y); ctx.stroke(); }
  }
}

function drawBuilding(ctx) {
  for (const room of prison.rooms) {
    drawFloor(ctx, room.rect, room.floor);
    for (const f of room.furn) {
      ctx.fillStyle = f.kind === "crate" ? "#8a6a43" : f.kind === "table" ? "#6b4a2b" : "#7a5534";
      ctx.strokeStyle = "#4a3320"; ctx.lineWidth = 1.5;
      if (f.kind === "barrel") { ctx.beginPath(); ctx.arc(f.x + 10, f.y + 10, 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); }
      else { ctx.fillRect(f.x, f.y, f.w, f.h); ctx.strokeRect(f.x, f.y, f.w, f.h); }
    }
  }
  checker(ctx, CORR, "#b9b2a6", "#aaa397", 20);
  drawFloor(ctx, GUARD_ROOM, "planks");
  ctx.fillStyle = "#6b4a2b"; ctx.fillRect(960, 590, 60, 30);
  text(ctx, "guard room", GUARD_ROOM.x + 60, GUARD_ROOM.y + GUARD_ROOM.h - 14, { size: 15, italic: true, color: "#3a2a18" });
  text(ctx, "corridor", CORR.x + CORR.w - 14, CORR.y + 29, { size: 14, italic: true, bold: true, align: "right", color: "#3a2a18" });

  // inner walls, then the door openings
  ctx.strokeStyle = "#4a3d30"; ctx.lineWidth = 6;
  for (const room of prison.rooms) ctx.strokeRect(room.rect.x, room.rect.y, room.rect.w, room.rect.h);
  ctx.strokeRect(GUARD_ROOM.x, GUARD_ROOM.y, GUARD_ROOM.w, GUARD_ROOM.h);
  for (const d of [...prison.doors, ...prison.extra, prison.corrDoor, { ...GUARD_DOOR, vertical: false }]) {
    ctx.fillStyle = "#c9bfae";
    if (d.vertical) ctx.fillRect(d.x - 5, d.y - 20, 10, 40); else ctx.fillRect(d.x - 22, d.y - 5, 44, 10);
  }
  // outer wall with round towers, and the open sea gate
  ctx.strokeStyle = "#3e3328"; ctx.lineWidth = 16;
  ctx.strokeRect(142, 92, 916, 566);
  const gt = prison.gate;
  ctx.fillStyle = "#3f7fa8";
  if (prison.side === "top") ctx.fillRect(gt.x - 24, 82, 48, 20); else ctx.fillRect(gt.x - 10, gt.y - 24, 20, 48);
  for (const [x, y] of [[144, 94], [1056, 94], [144, 656], [1056, 656]]) {
    ctx.fillStyle = "#6e5f4d"; ctx.beginPath(); ctx.arc(x, y, 30, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#3a2f24"; ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = "#857560"; ctx.beginPath(); ctx.arc(x, y, 18, 0, Math.PI * 2); ctx.fill();
  }
}

// This race's escape route (faint dashed line) and the room names; rooms on
// the route carry their progress number (= tunnel in the environment).
function drawRoute(ctx) {
  ctx.strokeStyle = "rgba(140,20,20,.5)"; ctx.lineWidth = 2.5; ctx.setLineDash([8, 7]);
  ctx.beginPath(); ctx.moveTo(prison.corrDoor.x, CORR.y + 23); ctx.lineTo(prison.corrDoor.x, prison.corrDoor.y);
  for (let k = 2; k <= 10; k++) {
    const r = routeRect(k); ctx.lineTo(r.x + r.w / 2, r.y + r.h / 2 + 10);
    if (k < 10) { const d = prison.doors[k - 2]; ctx.lineTo(d.x, d.y); }
  }
  ctx.lineTo(prison.gate.x, prison.gate.y); ctx.lineTo(prison.sea.x, prison.sea.y);
  ctx.stroke(); ctx.setLineDash([]);
  for (const room of prison.rooms) {
    const { x, y } = room.rect;
    if (room.k) {
      roomTag(ctx, String(room.k), x + 18, y + 20);
      text(ctx, room.k === 10 ? "sea gate" : room.name, x + 33, y + 25, { size: 16, italic: true, bold: true, color: "#2b2118", maxW: 140 });
    } else {
      text(ctx, room.name, x + 10, y + 24, { size: 14, italic: true, color: "rgba(43,33,24,.6)", maxW: 160 });
    }
  }
}

function roomTag(ctx, str, x, y) {
  ctx.fillStyle = "#7a1f1a"; ctx.beginPath(); ctx.arc(x, y, 11, 0, Math.PI * 2); ctx.fill();
  text(ctx, str, x, y + 5, { size: 13, bold: true, align: "center", color: "#ffffff" });
}

function drawCell(ctx, turn, i) {
  const x0 = cellX(i), y0 = CELLS.y, W = CELLS.w, H = CELLS.h;
  const lane = turn ? turn.lanes[i] : null;
  ctx.fillStyle = lane ? "#b8a582" : "#a99a7e"; ctx.fillRect(x0, y0, W, H);
  if (lane) { ctx.fillStyle = raceColors[i]; ctx.globalAlpha = 0.22; ctx.fillRect(x0, y0, W, H); ctx.globalAlpha = 1; }
  ctx.strokeStyle = "#4a3d30"; ctx.lineWidth = 6; ctx.strokeRect(x0, y0, W, H);
  ctx.fillStyle = "#c9bfae"; ctx.fillRect(x0 + W / 2 - 16, y0 - 4, 32, 8);           // barred door
  ctx.strokeStyle = "#2b2b2b"; ctx.lineWidth = 1.5;
  for (let k = 0; k < 5; k++) { ctx.beginPath(); ctx.moveTo(x0 + W / 2 - 13 + k * 6.5, y0 - 4); ctx.lineTo(x0 + W / 2 - 13 + k * 6.5, y0 + 4); ctx.stroke(); }
  ctx.fillStyle = "#d9bf6e"; ctx.fillRect(x0 + W - 26, y0 + 96, 18, 60);             // straw bed
  ctx.fillStyle = "#efe6cf"; ctx.fillRect(x0 + W - 24, y0 + 99, 14, 10);
  if (!lane) { text(ctx, "empty cell", x0 + W / 2, y0 + 80, { size: 14, italic: true, align: "center", color: "#4a3a28" }); return; }
  if (i === inspectIndex) { ctx.strokeStyle = "#f2c230"; ctx.lineWidth = 3.5; ctx.strokeRect(x0 + 4, y0 + 4, W - 8, H - 8); }
  ctx.fillStyle = raceColors[i]; ctx.fillRect(x0 + 4, y0 + 8, W - 8, 5);
  text(ctx, dantes(lane.policy), x0 + 8, y0 + 33, { size: 18, bold: true, maxW: W - 14 });
  text(ctx, lane.policy === "human" ? "you play" : lane.label, x0 + 8, y0 + 52, { size: 14, italic: true, color: "#3a2e20", maxW: W - 14 });
  for (let j = 0; j < 3; j++) {                                      // suspicion dots, lesson books
    ctx.beginPath(); ctx.arc(x0 + 14 + j * 12, y0 + 68, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = j < susp(lane) ? "#c83a30" : "rgba(0,0,0,.08)"; ctx.fill();
    ctx.strokeStyle = INK; ctx.lineWidth = 0.8; ctx.stroke();
    ctx.fillStyle = j < lane.state.knowledge ? "#c9952a" : "rgba(0,0,0,.08)";
    ctx.fillRect(x0 + 52 + j * 11, y0 + 62, 8, 12); ctx.strokeRect(x0 + 52 + j * 11, y0 + 62, 8, 12);
  }
}

// Faria's cell: one small Faria per Dantès (each meets his own Faria, like in
// the environment), ringed in that Dantès' color.
function drawFarias(ctx, turn, now) {
  if (!turn) return;
  const r = routeRect(5);
  turn.lanes.forEach((lane, i) => {
    const x = r.x + 20 + i * 28, y = r.y + r.h - 16;
    ctx.strokeStyle = raceColors[i]; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(x, y, 11, 0, Math.PI * 2); ctx.stroke();
    const f = lane.state.faria;
    if (f === "not met") person(ctx, x, y, "#8a6bb8", { head: "#f2f2f2", alpha: 0.3, scale: 0.6 });
    else if (f === "alive") {
      person(ctx, x, y, "#8a6bb8", { head: "#f2f2f2", scale: 0.6 });
      ctx.fillStyle = Math.floor(now / 300 + i) % 2 ? "#ffcf4a" : "#ff9d2e";
      ctx.beginPath(); ctx.arc(x + 8, y - 8, 2.3, 0, Math.PI * 2); ctx.fill();
    } else if (f === "just died") {
      ctx.fillStyle = "#e8e4d8"; ctx.strokeStyle = INK; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.ellipse(x, y, 8, 4, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    } else {
      ctx.strokeStyle = "#4a3a28"; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7); ctx.moveTo(x - 4, y - 2); ctx.lineTo(x + 4, y - 2); ctx.stroke();
    }
  });
}

function drawPlayerHelp(ctx, i, now) {
  const a = vis[i];
  if (!a.crossed && a.room < 10) {                     // the door you should walk through
    const b = doorBox(i, a.room), glow = 0.45 + 0.35 * Math.sin(now / 180);
    ctx.fillStyle = `rgba(242,194,48,${glow})`; ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.strokeStyle = "#f2c230"; ctx.lineWidth = 2; ctx.strokeRect(b.x, b.y, b.w, b.h);
  }
  if (!a.crossed && a.room > 0) {                      // the way back: a dashed outline
    const b = doorBox(i, a.room - 1);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = "rgba(242,194,48,.75)"; ctx.lineWidth = 1.5;
    ctx.strokeRect(b.x, b.y, b.w, b.h); ctx.setLineDash([]);
  }
  const st = race.lanes[i].state;
  let hint = null;
  if (st.faria === "just died") hint = "Faria just died — PAUSED: press Q to jump into the sea (or Space to go on)";
  else if (st.faria === "not met" && st.tunnel >= 5) hint = "You reached Faria — press E to meet him";
  else if (st.faria === "alive" && st.knowledge < 3) hint = "Faria is alive — press E for a lesson";
  if (hint) {
    ctx.font = `italic 700 17px ${SERIF}`;
    const hw = ctx.measureText(hint).width + 24, pulse = 0.75 + 0.25 * Math.sin(now / 160);
    ctx.fillStyle = `rgba(122,31,26,${pulse})`; ctx.beginPath(); ctx.roundRect(600 - hw / 2, 728, hw, 30, 7); ctx.fill();
    text(ctx, hint, 600, 749, { size: 17, italic: true, bold: true, align: "center", color: "#ffffff" });
  }
  ctx.font = `italic 600 15px ${SERIF}`;
  const msg = "YOU: W A S D walk · glowing door = MOVE · dashed door = BACK · E talk · Q jump · C hide";
  const w = ctx.measureText(msg).width + 20;
  ctx.fillStyle = "rgba(20,20,30,.75)"; ctx.beginPath(); ctx.roundRect(600 - w / 2, 768, w, 26, 6); ctx.fill();
  text(ctx, msg, 600, 786, { size: 15, italic: true, bold: true, align: "center", color: "#f2c230" });
}

function drawTrail(ctx, i) {                           // fading footsteps
  const t = vis[i].trail;
  if (vis[i].mode === "sack" || t.length < 2) return;
  ctx.strokeStyle = raceColors[i]; ctx.lineWidth = i === inspectIndex ? 4 : 2.5;
  for (let j = 1; j < t.length; j++) {
    ctx.globalAlpha = (j / t.length) * (i === inspectIndex ? 0.9 : 0.55);
    ctx.beginPath(); ctx.moveTo(t[j - 1].x, t[j - 1].y); ctx.lineTo(t[j].x, t[j].y); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawDantes(ctx, lane, i, now) {
  const a = vis[i], color = raceColors[i], out = lane.outcome;
  if (a.mode === "sack") {                             // JUMP: Dantès leaps over the wall into the sea
    const from = { x: routeRect(5).x + 90, y: routeRect(5).y + 56 }, to = a.sackTo;
    const f = (now - a.sack0) / 1400;
    if (f < 0.6) {
      const g = f / 0.6, s = 1 + Math.sin(g * Math.PI) * 0.9;
      const x = lerp(from.x, to.x, g), y = lerp(from.y, to.y, g);
      ctx.fillStyle = "rgba(0,0,0,.25)"; ctx.beginPath(); ctx.ellipse(x + 8 * s, y + 8 * s, 11, 5, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = color; ctx.strokeStyle = INK; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(x, y, 7 * s, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      return;
    }
    const g = Math.min(1, (f - 0.6) / 0.4);
    if (!a.splashed) {
      a.splashed = true; splash(to.x, to.y);
      if (out === "escaped_sack") floatText(to.x, to.y - 26, `free!  +${lane.total.toFixed(0)}`, "#ffffff");
    }
    if (g < 1) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(to.x, to.y, 4 + g * 22, 0, Math.PI * 2); ctx.stroke(); }
    if (out === "escaped_sack") { a.mode = g >= 1 ? "swimming" : "sack"; a.x = to.x; a.y = to.y; a.q = []; }
    else {
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.2;
      const rise = (now / 40 + i * 9) % 24;
      for (const [dx, off] of [[0, 0], [6, 9], [-5, 15]]) {
        ctx.beginPath(); ctx.arc(to.x + dx, to.y + 10 - ((rise + off) % 24), 2, 0, Math.PI * 2); ctx.stroke();
      }
      a.x = to.x; a.y = to.y;
    }
    return;
  }
  if (i === inspectIndex) {                            // selected: gold ring
    ctx.strokeStyle = "#f2c230"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(a.x, a.y, 17, 0, Math.PI * 2); ctx.stroke();
  }
  if (a.mode === "swimming") {
    ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.ellipse(a.x, a.y + 2, 16, 6, 0, 0, Math.PI * 2); ctx.stroke();
  }
  const grey = out === "caught" || out === "timeout";
  const hiding = a.mode === "inside" && lane.last_action === "HIDE" && !lane.outcome && lane.policy !== "human";
  person(ctx, a.x, a.y, grey ? "#8b8b95" : color, { alpha: hiding ? 0.55 : 1, scale: hiding ? 0.8 : 1 });
  if (lane.policy === "human" && !out) label(ctx, "YOU", a.x, a.y - 16, "#2b2118", "#f2c230");
  if (out === "caught") label(ctx, "caught!", a.x, a.y - 16, "#ffdddd", "#a8261e");
  if (out === "timeout") label(ctx, "out of time", a.x, a.y - 16, "#ffffff", "#555");
  if ((out === "escaped_tunnel" || out === "escaped_sack") && a.mode === "swimming") label(ctx, "free!", a.x, a.y - 16, "#ffffff");
}

function label(ctx, str, x, y, color, box = "rgba(20,20,30,.7)") {
  ctx.font = `italic 600 14px ${SERIF}`;
  const w = ctx.measureText(str).width + 10;
  ctx.fillStyle = box; ctx.beginPath(); ctx.roundRect(x - w / 2, y - 14, w, 19, 4); ctx.fill();
  text(ctx, str, x, y, { size: 14, italic: true, bold: true, align: "center", color });
}

// Night: everything gets dark, except the guard's lantern and the candles
// in Faria's cell.
function drawNight(ctx, turn, g, now) {
  if (!shade) shade = document.createElement("canvas");
  const real = $("map");
  shade.width = real.width; shade.height = real.height;
  const s = shade.getContext("2d");
  s.setTransform(real.width / MW, 0, 0, real.width / MW, 0, 0);
  s.fillStyle = "rgba(8,12,38,.42)"; s.fillRect(0, 0, MW, MH);
  s.globalCompositeOperation = "destination-out";
  const hole = (x, y, r) => {
    const gr = s.createRadialGradient(x, y, 2, x, y, r);
    gr.addColorStop(0, "rgba(0,0,0,1)"); gr.addColorStop(1, "rgba(0,0,0,0)");
    s.fillStyle = gr; s.fillRect(x - r, y - r, 2 * r, 2 * r);
  };
  hole(g.x + 12, g.y, 95 + Math.sin(now / 200) * 4);
  TORCHES.forEach(([x, y], k) => hole(x, y, 40 + Math.sin(now / 90 + k) * 3));
  if (turn.lanes.some((l) => l.state.faria === "alive")) { const r = routeRect(5); hole(r.x + 90, r.y + 70, 90); }
  ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(shade, 0, 0); ctx.restore();
}

// Sharp map: the canvas gets exactly as many pixels as it has on the screen.
function fitCanvas() {
  // The map is as big as its frame allows (like a video player), keeping the
  // 3:2 plan; the drawing buffer follows the screen's pixel density.
  const canvas = $("map"), dpr = window.devicePixelRatio || 1;
  const box = canvas.parentElement;
  const cssW = Math.max(200, Math.min(box.clientWidth, box.clientHeight * MW / MH || box.clientWidth));
  canvas.style.width = cssW + "px";
  canvas.style.height = (cssW * MH / MW) + "px";
  const w = Math.round(cssW * dpr);
  if (canvas.width !== w) { canvas.width = w; canvas.height = Math.round(w * MH / MW); }
}

function drawAll(now) {
  fitCanvas();
  drawMap(now);
  requestAnimationFrame(drawAll);
}

// Click on a Dantès or on his cell = select him.
function mapClick(e) {
  if (!race) return;
  const rect = $("map").getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * MW, y = ((e.clientY - rect.top) / rect.height) * MH;
  let best = -1, bestD = 30;
  vis.forEach((a, i) => { const d = Math.hypot(a.x - x, a.y - y); if (d < bestD) { best = i; bestD = d; } });
  if (best < 0 && y >= CELLS.y && y <= CELLS.y + CELLS.h) best = Math.floor((x - CELLS.x) / CELLS.w);
  if (best >= 0 && best < race.lanes.length) selectLane(best);
}

// ---------------------------------------------------------------------------
// Chronicle: what happened in each turn, compared with the turn before.
// (Only describes the server's snapshots; nothing is computed here.)
// ---------------------------------------------------------------------------
const OUTCOME_TEXT = { escaped_tunnel: "escapes through the sea gate", escaped_sack: "escapes by jumping into the sea",
                       drowned: "drowns after the jump", caught: "is caught", timeout: "runs out of time" };

function chronicleEntry(k) {
  const a = history[k - 1], b = history[k], world = [], notes = [];
  if (a.guard !== b.guard) world.push(`the guard walks ${a.guard} → ${b.guard}`);
  if (a.night !== b.night) world.push(b.night ? "night falls" : "day breaks");
  const chips = b.lanes.map((lane, i) => {
    const old = a.lanes[i];
    if (old.outcome) return "";
    const who = `<b style="color:${raceColors[i]}">${escapeHtml(lane.policy === "human" ? "you" : lane.label)}</b>`;
    if (lane.outcome) notes.push(`${who} ${OUTCOME_TEXT[lane.outcome]}`);
    if (old.state.faria === "not met" && lane.state.faria !== "not met") notes.push(`${who} meets Faria`);
    if (lane.state.knowledge > old.state.knowledge) notes.push(`${who} takes lesson ${lane.state.knowledge}`);
    if (old.state.faria === "alive" && lane.state.faria === "just died") notes.push(`${who}'s Faria dies`);
    if (lane.state.suspicion > old.state.suspicion && !lane.outcome) notes.push(`${who}: suspicion ${lane.state.suspicion}/3`);
    return `<span class="act"><span class="swatch" style="background:${raceColors[i]}"></span>${lane.last_action}</span>`;
  }).join("");
  return `<li><span class="when">Turn ${k}</span>${world.length ? `<span class="world">${world.join("; ")}</span>` : ""}
    <span class="acts">${chips}</span>${notes.length ? `<span class="notes">${notes.join(" · ")}</span>` : ""}</li>`;
}

function renderChronicle() {
  const items = [];
  for (let k = view; k >= Math.max(1, view - 5); k--) items.push(chronicleEntry(k));
  $("chronicle").innerHTML = items.length ? items.join("")
    : `<li class="note">Turn 0: every Dantès is in his cell. The story begins with the first turn.</li>`;
}

// ---------------------------------------------------------------------------
// Right column: agent inspector
// ---------------------------------------------------------------------------
function renderInspector() {
  const box = $("inspector");
  if (!race) return;
  const lane = shown().lanes[inspectIndex], s = lane.state, color = raceColors[inspectIndex];
  const [icon, text] = STATUS[lane.outcome];
  let html = `<dl>
    <dt>Progress</dt><dd>room ${s.tunnel} / ${lane.tunnel_goal}</dd>
    <dt>Guard</dt><dd>${s.guard}</dd>
    <dt>Suspicion</dt><dd>${susp(lane)} / 3</dd>
    <dt>Knowledge</dt><dd>${s.knowledge} lesson${s.knowledge === 1 ? "" : "s"}</dd>
    <dt>Faria</dt><dd>${s.faria}</dd>
    <dt>Time</dt><dd>${s.night ? "night" : "day"}</dd>
    <dt>Return</dt><dd>${lane.total >= 0 ? "+" : ""}${lane.total}</dd>
    <dt>Status</dt><dd>${icon} ${text}</dd>
  </dl>`;

  if (lane.outcome) {
    html += `<p class="note">The run is over, so there is no next decision.</p>`;
  } else if (!lane.values) {
    html += `<p class="note">${escapeHtml(lane.values_source)}</p>`;
  } else {
    // bar chart of the 4 action values, zero baseline, picked action colored
    const lo = Math.min(0, ...lane.values), hi = Math.max(0, ...lane.values);
    const span = hi - lo || 1, zero = ((0 - lo) / span) * 100;
    html += `<p class="note" style="margin:0 0 8px">Action values in this state</p><div class="bars">`;
    lane.values.forEach((value, a) => {
      const left = Math.min(zero, ((value - lo) / span) * 100);
      const width = Math.abs((value / span) * 100);
      const picked = lane.next_action === ACTIONS[a];
      html += `<div class="bar ${picked ? "picked" : ""}" style="--pick:${color}"
          title="${ACTIONS[a]}: ${value.toFixed(2)}">
        <span class="label">${ACTIONS[a]}</span>
        <span class="track"><span class="zero" style="left:${zero}%"></span>
          <span class="fill" style="left:${left}%;width:${Math.max(width, 0.5)}%"></span></span>
        <span class="value">${value >= 0 ? "+" : ""}${value.toFixed(1)}</span></div>`;
    });
    html += `</div>`;
    let pickText;
    if (lane.policy === "human") pickText = "You choose with D / H / T / S.";
    else if (lane.policy === "random") pickText = "Random picks an action uniformly.";
    else pickText = `Next action of this policy: <b>${lane.next_action}</b> (◀).`;
    html += `<p class="note">${pickText}</p>
      <p class="note source">Values: ${escapeHtml(lane.values_source)}.</p>`;
  }
  if (lane.reason) html += `<div class="why"><h3>Why this decision?</h3><p>${escapeHtml(lane.reason)}</p></div>`;
  box.innerHTML = html;
}

// ---------------------------------------------------------------------------
// Bottom: live leaderboard (higher return first). Click a row to select.
// ---------------------------------------------------------------------------
function pips(n, cls) {   // n of 3 filled dots
  return `<span class="pips ${cls}">${"●".repeat(n)}<span class="off">${"●".repeat(3 - n)}</span></span>`;
}

function renderBoard() {
  const rows = shown().lanes.map((lane, i) => ({ lane, i }))
    .sort((a, b) => b.lane.total - a.lane.total);
  $("board").innerHTML = rows.map(({ lane, i }, rank) => {
    const [icon, text, cls] = STATUS[lane.outcome];
    const pct = (lane.state.tunnel / lane.tunnel_goal) * 100;
    const last = lane.last_action ? `${lane.last_action} ${lane.last_reward >= 0 ? "+" : ""}${lane.last_reward}` : "—";
    return `<tr data-i="${i}" class="${i === inspectIndex ? "selected" : ""}">
      <td>${rank + 1}</td>
      <td><span class="who"><span class="swatch" style="background:${raceColors[i]}"></span>
        <b>${dantes(lane.policy)}</b><span class="policy">${lane.policy === "human" ? "" : escapeHtml(lane.label)}</span></span></td>
      <td><div class="progress" title="${lane.state.tunnel}/10">
        <div style="width:${pct}%;background:${raceColors[i]}"></div></div></td>
      <td title="suspicion ${susp(lane)}/3">${pips(susp(lane), "red")}</td>
      <td title="${lane.state.knowledge} lessons">${pips(lane.state.knowledge, "gold")}</td>
      <td><span class="status ${cls}">${icon} ${text}</span></td>
      <td>${last}</td>
      <td class="num">${lane.steps}</td>
      <td class="num">${lane.total >= 0 ? "+" : ""}${lane.total}</td></tr>`;
  }).join("");
  $("board").querySelectorAll("tr[data-i]").forEach((tr) => {
    tr.onclick = () => selectLane(Number(tr.dataset.i));
  });
}

// ---------------------------------------------------------------------------
// Tournament (runs on the server)
// ---------------------------------------------------------------------------
async function runTournament() {
  const players = prisoners.filter((p) => p.policy !== "human");
  if (players.length === 0) { showError("Add at least one non-human prisoner."); return; }
  const first = parseInt($("seed").value, 10) || 0;
  const button = $("tournament"), status = $("tour-status");
  button.disabled = true;
  const t0 = performance.now();
  status.innerHTML = `<span class="spinner"></span>running 100 seeds × ${players.length} prisoners…`;
  try {
    const res = await api("/api/tournament", {
      difficulty, n_seeds: 100, first_seed: first,
      prisoners: players.map((p) => ({ name: "Dantès", policy: p.policy })),
    });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    status.textContent = `done in ${secs} s — ${res.difficulty}, seeds ${res.seeds[0]}–${res.seeds[1]}`;
    $("tour-result").innerHTML = `<table><thead><tr><th>#</th><th>Prisoner</th>
        <th class="num">Mean return ± std</th><th class="num">Escape rate</th>
        <th class="num">Wins</th></tr></thead><tbody>${res.rows.map((r, k) => `<tr>
        <td>${k + 1}</td>
        <td><span class="who"><span class="swatch" style="background:${players[r.index].color}"></span>
          <b>Dantès</b><span class="policy">${escapeHtml(r.label)}</span></span></td>
        <td class="num">${r.mean.toFixed(2)} ± ${r.std.toFixed(2)}</td>
        <td class="num">${(r.escape_rate * 100).toFixed(0)}%</td>
        <td class="num">${r.wins}</td></tr>`).join("")}</tbody></table>`;
  } catch (err) {
    status.textContent = "";
    showError(err.message);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  $("start").onclick = startRace;
  $("theme").onclick = () => applyTheme(document.body.classList.contains("dark") ? "book" : "dark");
  $("dice").onclick = () => { $("seed").value = Math.floor(Math.random() * 100000); };
  $("add").onclick = () => { if (prisoners.length < 6) { addPrisoner("qlearning"); renderPrisoners(); } };
  document.querySelectorAll("#difficulty button").forEach((b) => { b.onclick = () => setDifficulty(b.dataset.d); });
  document.querySelectorAll("#speed button").forEach((b) => {
    b.onclick = () => {
      speed = Number(b.dataset.s);
      document.querySelectorAll("#speed button").forEach((c) => c.classList.toggle("on", c === b));
    };
  });
  $("play").onclick = () => (playing ? stopPlaying() : startPlaying());
  $("stepbtn").onclick = () => { stopPlaying(); if (race && !race.over) stepRace(race.waiting_for_human ? humanMove() : undefined); };
  document.querySelectorAll("#human-controls button").forEach((b) => {
    b.onclick = () => (Number(b.dataset.a) === 0 ? playerAct(0) : playerKey(Number(b.dataset.a)));
  });
  $("inspect").onchange = (e) => selectLane(Number(e.target.value));
  $("tournament").onclick = runTournament;
  $("map").onclick = mapClick;
  $("first").onclick = () => goTo(0);
  $("back").onclick = () => goTo(view - 1);
  $("fwd").onclick = forward;
  $("last").onclick = () => goTo(history.length - 1);
  $("timeline").oninput = (e) => goTo(Number(e.target.value));

  // Keys are read by their POSITION on the keyboard (e.code), so W A S D
  // also work with a Russian (or any other) layout, where they type ц ф ы в.
  const WALK = { KeyW: "w", KeyA: "a", KeyS: "s", KeyD: "d" };
  document.addEventListener("keydown", (e) => {
    const tag = e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;          // typing a seed
    if ($("view-race").hidden) return;                            // the Abbé's School tab is open
    if (WALK[e.code]) { e.preventDefault(); held.add(WALK[e.code]); return; }   // walk
    if (e.code === "KeyE") { e.preventDefault(); playerKey(2); return; }       // TALK
    if (e.code === "KeyQ") { e.preventDefault(); playerKey(3); return; }       // SACK
    if (e.code === "KeyC") { e.preventDefault(); playerKey(1); return; }       // HIDE
    if (tag === "SELECT") return;                                 // arrows move in a list
    if (e.code === "ArrowLeft") { e.preventDefault(); goTo(view - 1); }
    else if (e.code === "ArrowRight") { e.preventDefault(); forward(); }
    else if (e.code === "Space") { e.preventDefault(); playing ? stopPlaying() : startPlaying(); }
    else if (e.code === "KeyN" && race && !race.over) { stopPlaying(); stepRace(race.waiting_for_human ? humanMove() : undefined); }
  });
  document.addEventListener("keyup", (e) => { if (WALK[e.code]) held.delete(WALK[e.code]); });
  // A clicked button keeps the keyboard focus; then SPACE would press it again
  // (e.g. restart the race). So buttons give the focus back after a click.
  document.addEventListener("click", (e) => { if (e.target.closest("button")) e.target.closest("button").blur(); });
  window.addEventListener("blur", () => held.clear());
}

// For screenshots: ?demo=12&moves=DDHT plays 12 turns at once (the human
// uses the given moves, then HIDE); &view=4 shows turn 4; &inspect=i selects;
// &theme=light picks the theme.
async function demoMode() {
  const params = new URLSearchParams(location.search);
  if (params.has("theme")) applyTheme(params.get("theme"));
  if (!params.has("demo")) return;
  if (params.has("seed")) $("seed").value = params.get("seed");
  if (params.has("inspect")) inspectIndex = Number(params.get("inspect"));
  await startRace();
  stopPlaying();
  const moves = (params.get("moves") || "").toLowerCase();
  for (let k = 0; k < Number(params.get("demo")) && !race.over; k++) {
    await stepRace(race.waiting_for_human ? (KEYS[moves[k]] ?? 1) : undefined);
  }
  stopPlaying();
  if (params.has("view")) goTo(Number(params.get("view")));
  if (params.has("play")) startPlaying();   // test the automatic replay
  settleActors();                      // screenshots: no half-done walk
  if (params.has("tournament")) runTournament();
}

async function init() {
  applyTheme(localStorage.getItem("theme") || "book");
  try {
    const info = await api("/api/policies");
    policies = info.policies;
    difficulties = info.difficulties;
    $("max-turns").textContent = info.max_turns;
    const missing = policies.filter((p) => !p.available);
    if (missing.length) showError(`${missing.map((p) => p.label).join(", ")}: ${missing[0].message}`);
  } catch (err) { showError("Cannot reach the server: " + err.message); return; }
  for (const policy of DEFAULT_LINEUP) {
    const ok = policies.find((p) => p.id === policy && p.available);
    addPrisoner(ok ? policy : "heuristic");
  }
  renderPrisoners();
  setDifficulty("normal");
  bindEvents();
  fitCanvas();
  window.addEventListener("resize", fitCanvas);
  requestAnimationFrame(drawAll);
  demoMode();
}

init();
