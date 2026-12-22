// The Abbé's School: training in the browser. In the book the Abbé Faria
// teaches Dantès in the prison; here a new Dantès ("pupil") is taught by an
// RL algorithm. Two places use it:
//   - the second tab (all curves, statistics, policy map, benchmark);
//   - the "Interlude" card on the escape tab: teach a pupil, watch it learn on
//     the map, then race six training snapshots of it in one prison.
//
// The browser only shows what the server sends. Training, evaluation, the
// policy map and the benchmark are all computed by training_lab.py with the
// same functions as the report (train.py / agents.py).
//
// This file uses a few helpers from app.js (loaded first): $, api,
// escapeHtml, showError, PALETTE, STATUS, policies, prisoners, difficulty,
// race, addPrisoner, renderPrisoners, startRace, stopPlaying.

const lab = {
  models: [],          // lab models (without Q-tables) from /api/lab/models
  reportModels: [],    // the report's seed-0 Q-tables (read-only)
  curves: {},          // model id -> learning-curve points
  selected: null,      // id of the selected lab model
  metric: "return",    // which learning curve is shown
  difficulty: "normal",
  job: null,           // the training job that is running (its progress)
  hover: null,         // mouse x on the chart (for the crosshair)
};

const school = {       // the Interlude card on the escape tab
  raceId: null,        // id of the race of the six snapshots
  model: null,         // the pupil of that race
  savedLineup: null,   // the lineup before it, to bring it back
};

// Outcome colours. Each line also gets its own dash pattern and an end label,
// so the outcome never depends on colour alone.
const OUTCOMES = [
  { key: "escaped_tunnel", label: "escaped (sea gate)", short: "sea gate", color: "#3f8f52", dash: [] },
  { key: "escaped_sack", label: "escaped (jump)", short: "jump", color: "#c99a2e", dash: [8, 4] },
  { key: "drowned", label: "drowned", short: "drowned", color: "#3f78c4", dash: [2, 4] },
  { key: "caught", label: "caught", short: "caught", color: "#c0392b", dash: [10, 4, 2, 4] },
  { key: "timeout", label: "timeout", short: "timeout", color: "#8a7a64", dash: [1, 3] },
];

const DIFFICULTY_P = { easy: 0.25, normal: 0.40, hard: 0.55 };

// A model keeps the same colour everywhere (garage, curves): its number.
function modelColor(id) {
  const n = Number(String(id).replace(/\D/g, "")) || 1;
  return PALETTE[(n - 1) % PALETTE.length];
}

function fmt(x, digits = 2) {
  return x === null || x === undefined || Number.isNaN(x) ? "—" : Number(x).toFixed(digits);
}

function cssVar(name) {
  return getComputedStyle(document.body).getPropertyValue(name).trim();
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
function showView(view) {
  document.querySelectorAll("#tabs button").forEach((b) =>
    b.classList.toggle("on", b.dataset.view === view));
  $("view-race").hidden = view !== "race";
  $("view-lab").hidden = view !== "lab";
  $("start").hidden = view !== "race";
  if (view === "lab") {
    drawChart();
    if (!lab.loaded) loadModels();
  } else if (typeof fitCanvas === "function") {
    fitCanvas();               // the map canvas had no size while hidden
  }
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------
async function startTraining(fromSchool = false) {
  const body = fromSchool ? {
    // the Interlude card: report settings, a new random training seed each time
    algorithm: $("sc-algo").value, episodes: Number($("sc-episodes").value),
    seed: Math.floor(Math.random() * 1000), alpha: 0.1, eps_end: 0.05, difficulty,
  } : {
    algorithm: $("lab-algo").value,
    episodes: Number($("lab-episodes").value),
    seed: Number($("lab-seed").value),
    alpha: Number($("lab-alpha").value),
    eps_end: Number($("lab-eps").value),
    difficulty: lab.difficulty,
  };
  try {
    lab.job = await api("/api/lab/train", body);
  } catch (err) { showError(err.message); return; }
  lab.job.request = body;
  lab.job.fromSchool = fromSchool;
  for (const id of ["lab-train", "sc-teach"]) $(id).disabled = true;
  $("lab-train").textContent = $("sc-teach").textContent = "Teaching…";
  lab.selected = null;               // the live curve is shown while training
  if (fromSchool) {
    stopPlaying();
    $("map-empty").hidden = true;
    $("school-overlay").hidden = false;
    $("sc-result").innerHTML = "";
    $("sc-status").innerHTML = `${$("sc-algo").selectedOptions[0].text}, ${body.episodes.toLocaleString()} episodes,
      training seed <b>${body.seed}</b>, ${body.difficulty}.`;
  }
  pollJob();
}

async function pollJob() {
  let job;
  try {
    job = await api(`/api/lab/jobs/${lab.job.id}`);
  } catch (err) { showError(err.message); trainingFinished(); return; }
  lab.job = { ...lab.job, ...job };
  const pct = (100 * job.done) / job.episodes;
  $("lab-bar").style.width = $("sc-bar").style.width = $("so-bar").style.width = pct.toFixed(1) + "%";
  if (job.status === "running") {
    $("lab-status").innerHTML = job.done < job.episodes
      ? `Episode <b>${job.done.toLocaleString()}</b> / ${job.episodes.toLocaleString()} · ${job.elapsed.toFixed(1)} s`
      : `Training done. Evaluating on 1000 held-out episodes…`;
    drawChart();
    if (lab.job.fromSchool) drawOverlay(job);
    setTimeout(pollJob, 250);
  } else if (job.status === "error") {
    showError("Training failed: " + job.error);
    trainingFinished();
  } else {                                     // done
    const m = job.model;
    const fromSchool = lab.job.fromSchool;
    lab.curves[m.id] = job.points;
    $("lab-status").innerHTML = `<b>${escapeHtml(m.name)}</b> is ready: greedy return
      ${fmt(m.stats.return)} (${fmt(m.stats.pct_optimal, 1)}% of optimal), trained in ${fmt(m.train_time, 1)} s.`;
    if (fromSchool) drawOverlay(job, m);
    trainingFinished();
    lab.selected = m.id;
    await loadModels();
    $("pm-model").value = m.id;                // the policy map shows the new model
    loadPolicyMap();
    await refreshPolicies();
    if (fromSchool) setTimeout(() => schoolRace(m), 1600);   // let the final curve be seen
  }
}

function trainingFinished() {
  lab.job = null;
  for (const id of ["lab-train", "sc-teach"]) $(id).disabled = false;
  $("lab-train").textContent = "Teach from scratch";
  $("sc-teach").textContent = "Teach & escape";
}

// The race tab's prisoner dropdowns offer the lab models too.
async function refreshPolicies() {
  try {
    policies = (await api("/api/policies")).policies;
    renderPrisoners();
  } catch (err) { showError(err.message); }
}

// ---------------------------------------------------------------------------
// Model garage
// ---------------------------------------------------------------------------
async function loadModels() {
  try {
    const data = await api("/api/lab/models");
    lab.models = data.lab;
    lab.reportModels = data.report;
    lab.loaded = true;
    for (const m of lab.models) {               // curves of models not seen yet
      if (!lab.curves[m.id]) lab.curves[m.id] = (await api(`/api/lab/models/${m.id}`)).points;
    }
  } catch (err) { showError(err.message); return; }
  if (!lab.models.find((m) => m.id === lab.selected)) {
    lab.selected = lab.models.length ? lab.models[lab.models.length - 1].id : null;
  }
  renderGarage();
  renderStats();
  renderPolicyModels();
  drawChart();
}

function renderGarage() {
  const box = $("lab-garage");
  if (!lab.models.length) {
    box.innerHTML = `<p class="note">No pupils yet. Teach one.</p>`;
  } else {
    // every pupil is a cell door with his number on the arch
    box.innerHTML = lab.models.map((m) => `
      <div class="door ${m.id === lab.selected ? "sel" : ""}" data-id="${m.id}" role="button" tabindex="0"
           style="--pupil:${modelColor(m.id)}">
        <div class="arch"><span>№ ${m.id.replace(/\D/g, "")}</span></div>
        <div class="door-body">
          <b class="name">${escapeHtml(m.label)}</b>
          <span class="pct"><b>${fmt(m.stats.pct_optimal, 1)}%</b> of optimal</span>
          <span class="meta">${m.episodes.toLocaleString()} episodes · seed ${m.seed}<br>
            α ${m.alpha} · ε→${m.eps_end} · ${m.difficulty} · ${fmt(m.train_time, 1)} s</span>
        </div>
        <div class="actions"><button data-race="${m.id}" title="Add this pupil to the race">⚔ Race</button>
          <button data-moments="${m.id}" title="Race this pupil at six moments of its training">⌛ Six moments</button></div>
      </div>`).join("");
  }
  box.querySelectorAll(".door").forEach((el) => {
    el.onclick = (e) => {
      if (e.target.dataset.race) { raceModel(e.target.dataset.race); return; }
      if (e.target.dataset.moments) {
        showView("race");
        schoolRace(lab.models.find((x) => x.id === e.target.dataset.moments));
        return;
      }
      lab.selected = el.dataset.id;
      renderGarage(); renderStats(); drawChart();
      $("pm-model").value = el.dataset.id;
      loadPolicyMap();
    };
  });
  $("lab-report-models").innerHTML = lab.reportModels.map((m) =>
    `<span class="chip">${escapeHtml(m.name.replace(" (report, seed 0)", ""))}${m.available ? "" : " — missing"}</span>`).join(" ");
}

// Add a lab model to the race lineup and go to the race tab.
function raceModel(id) {
  const policy = `lab:${id}`;
  if (!policies.find((p) => p.id === policy)) { showError("Reload the policies first."); return; }
  if (prisoners.length >= 6) {          // full: replace the last computer prisoner, keep "you"
    const i = prisoners.map((p) => p.policy).lastIndexOf(
      prisoners.filter((p) => p.policy !== "human").pop().policy);
    prisoners.splice(i, 1);
  }
  addPrisoner(policy);
  renderPrisoners();
  showView("race");
}

// ---------------------------------------------------------------------------
// Statistics of the selected model
// ---------------------------------------------------------------------------
// One line of the report card: name ........ value, and a small explanation.
function ledgerRow(key, value, sub = "") {
  return `<li><span class="k">${key}</span><span class="dots"></span><span class="v">${value}</span>
    ${sub ? `<span class="s">${sub}</span>` : ""}</li>`;
}

function renderStats() {
  const m = lab.models.find((x) => x.id === lab.selected);
  if (!m) {
    $("lab-stats-title").textContent = "No pupil chosen";
    $("lab-stats").innerHTML = `<p class="note">Choose a door above, or teach a pupil.</p>`;
    return;
  }
  const s = m.stats;
  $("lab-stats-title").textContent = m.name;
  const to90 = s.episodes_to_90 === null ? "never" : Number(s.episodes_to_90).toLocaleString();
  const rows = [
    ledgerRow("Greedy return", fmt(s.return), `optimal policy: ${fmt(s.optimal_return)}`),
    ledgerRow("% of optimal", fmt(s.pct_optimal, 1) + "%", "greedy return / optimal return"),
    ledgerRow("Policy agreement", fmt(s.agreement, 1) + "%", "same action as Q* on reachable states"),
    ledgerRow("Escaped", fmt(s.escaped, 1) + "%", `sea gate ${fmt(s.escaped_tunnel, 1)}% · jump ${fmt(s.escaped_sack, 1)}%`),
    ledgerRow("Caught", fmt(s.caught, 1) + "%", `drowned ${fmt(s.drowned, 1)}% · timeout ${fmt(s.timeout, 1)}%`),
    ledgerRow("Steps per episode", fmt(s.steps, 1), `lessons learned ${fmt(s.lessons, 2)} / 3`),
    ledgerRow("Episodes to 90%", to90, `moving average of ${s.window} episodes`),
    ledgerRow("Q(start) vs V*(start)", `${fmt(s.q_start)} / ${fmt(s.v_start)}`, "learned vs true value of the start"),
    ledgerRow("Value error", fmt(s.value_error_visited, 2), `mean max Q − V*, states visited ≥ 100× (all: ${fmt(s.value_error, 2)})`),
    ledgerRow("States visited", `${s.states_visited} / ${s.states_reachable}`, "reachable states seen in training"),
    ledgerRow("Training time", fmt(m.train_time, 1) + " s", `${m.episodes.toLocaleString()} episodes`),
    ledgerRow("Evaluation", `${s.eval_episodes} ep`, `greedy, env seed ${s.eval_seed}`),
  ].join("");
  // One stacked bar: where the 1000 evaluation episodes ended.
  const parts = OUTCOMES.filter((o) => s[o.key] > 0);
  const bar = parts.map((o) => `<div style="width:${s[o.key]}%;background:${o.color}"
      title="${o.label}: ${fmt(s[o.key], 1)}%"></div>`).join("");
  const legend = OUTCOMES.map((o) =>
    `<span><i style="background:${o.color}"></i>${o.label} ${fmt(s[o.key], 1)}%</span>`).join("");
  $("lab-stats").innerHTML = `<ol class="ledger">${rows}</ol>
    <div class="outbar" role="img" aria-label="outcomes of the evaluation episodes">${bar}</div>
    <div class="lab-legend">${legend}</div>`;
}

// ---------------------------------------------------------------------------
// Learning-curve chart (plain canvas, one y-axis)
// ---------------------------------------------------------------------------
// Returns {series: [{label, color, dash, width, points: [[x, y]]}], refs: [{label, y}], yLabel}
function chartData() {
  const live = lab.job && lab.job.points ? lab.job.points : null;
  const sel = lab.models.find((m) => m.id === lab.selected);
  const pts = live || (sel && lab.curves[sel.id]) || [];
  const line = (key, label, color, extra = {}) =>
    ({ label, color, dash: [], width: 2, points: pts.map((p) => [p.episode, p[key]]), ...extra });
  const name = live ? "training now" : sel ? sel.name : "";
  const color = live ? cssVar("--gold") : sel ? modelColor(sel.id) : "#888";
  const out = { series: [], refs: [], yLabel: "" };

  if (lab.metric === "return") {
    // every lab model on top of each other; the selected / live one thicker
    out.yLabel = "mean return per episode (while exploring)";
    for (const m of lab.models) {
      if (live || m.id !== lab.selected) {
        out.series.push({ label: m.name, color: modelColor(m.id), dash: [], width: 1.2, faint: true,
          points: (lab.curves[m.id] || []).map((p) => [p.episode, p.return]) });
      }
    }
    if (pts.length) out.series.push(line("return", name, color, { width: 2.5 }));
    if (sel && !live) out.refs.push({ label: "optimal policy (greedy eval)", short: "optimal", y: sel.stats.optimal_return });
  } else if (lab.metric === "outcomes") {
    out.yLabel = "% of training episodes";
    for (const o of OUTCOMES) out.series.push(line(o.key, o.label, o.color, { dash: o.dash, short: o.short }));
  } else if (lab.metric === "agreement") {
    out.yLabel = "% of reachable states with an optimal action";
    out.series.push(line("agreement", name, color));
    out.yMin = 0; out.yMax = 100;
  } else if (lab.metric === "q_start") {
    out.yLabel = "max Q(start, a)";
    out.series.push(line("q_start", name, color));
    if (sel && !live) out.refs.push({ label: "V*(start), value iteration", short: "V*(start)", y: sel.stats.v_start });
  } else if (lab.metric === "epsilon") {
    out.yLabel = "exploration rate ε";
    out.series.push(line("epsilon", name, color));
    out.yMin = 0; out.yMax = 1;
  } else {
    out.yLabel = "steps per training episode";
    out.series.push(line("steps", name, color));
    out.yMin = 0;
  }
  return out;
}

const NOTES = {
  return: "Mean training return in each chunk of episodes. It is lower than the greedy return because the agent still explores (ε). Dashed: return of the optimal policy.",
  outcomes: "How the training episodes ended, per chunk. Escapes rise as the agent learns to avoid the guard.",
  agreement: "Share of reachable states where the greedy action is one of the optimal actions (Q* from value iteration).",
  q_start: "The agent's own estimate of the start state's value. Dashed: the true value V*(start). Above the dashed line = overestimation.",
  epsilon: "ε decays linearly from 1.0 to the final ε over the first 70% of the episodes, then stays fixed.",
  steps: "Mean episode length. Episodes end by escape, drowning, capture or the 80-step limit.",
};

function niceTicks(lo, hi, count = 5) {
  const step0 = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= step0);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(v);
  return ticks;
}

function drawChart() {
  const canvas = $("lab-chart");
  if (!canvas || $("view-lab").hidden) return;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const ink = cssVar("--ink"), muted = cssVar("--muted"), rule = cssVar("--rule");
  const data = chartData();
  $("lab-chart-note").textContent = NOTES[lab.metric];

  const all = data.series.flatMap((s) => s.points).filter((p) => p[1] !== null);
  if (!all.length) {
    ctx.fillStyle = muted; ctx.font = "italic 15px Georgia, serif"; ctx.textAlign = "center";
    ctx.fillText("Teach a pupil to see its learning curves.", W / 2, H / 2);
    $("lab-legend").innerHTML = "";
    return;
  }
  // scales
  const L = 56, R = 120, T = 14, B = 40;
  const xMax = Math.max(...all.map((p) => p[0]));
  let yLo = data.yMin ?? Math.min(...all.map((p) => p[1]), ...data.refs.map((r) => r.y));
  let yHi = data.yMax ?? Math.max(...all.map((p) => p[1]), ...data.refs.map((r) => r.y));
  if (lab.metric === "outcomes") { yLo = 0; yHi = 100; }
  if (yHi - yLo < 1e-6) { yHi += 1; yLo -= 1; }
  const pad = data.yMax === undefined && lab.metric !== "outcomes" ? (yHi - yLo) * 0.06 : 0;
  yLo -= data.yMin === undefined ? pad : 0; yHi += pad;
  const X = (x) => L + (x / xMax) * (W - L - R);
  const Y = (y) => T + (1 - (y - yLo) / (yHi - yLo)) * (H - T - B);

  // grid and axes (quiet)
  ctx.font = "12px Georgia, serif"; ctx.lineWidth = 1;
  ctx.strokeStyle = rule; ctx.fillStyle = muted;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of niceTicks(yLo, yHi)) {
    ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke();
    ctx.globalAlpha = 1; ctx.fillText(+v.toFixed(2), L - 6, Y(v));
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const v of niceTicks(0, xMax, 6)) {
    ctx.fillText(v >= 1000 ? `${v / 1000}k` : v, X(v), H - B + 6);
  }
  ctx.fillText("training episode", (L + W - R) / 2, H - 16);
  ctx.save(); ctx.translate(13, (T + H - B) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(data.yLabel, 0, -6); ctx.restore();
  ctx.strokeStyle = muted; ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, H - B); ctx.lineTo(W - R, H - B); ctx.stroke();

  // reference lines (dashed, labelled)
  for (const r of data.refs) {
    ctx.strokeStyle = ink; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(L, Y(r.y)); ctx.lineTo(W - R, Y(r.y)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = ink; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(`${r.short} ${fmt(r.y)}`, W - R + 6, Y(r.y));
  }

  // the lines; faint ones (other models) first
  const order = [...data.series].sort((a, b) => (b.faint ? 1 : 0) - (a.faint ? 1 : 0));
  for (const s of order) {
    const pts = s.points.filter((p) => p[1] !== null);
    if (!pts.length) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width; ctx.setLineDash(s.dash);
    ctx.globalAlpha = s.faint ? 0.45 : 1; ctx.lineJoin = "round";
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
  }
  // direct end labels for the main lines (≤ 5), nudged apart so they never overlap
  const ends = data.series.filter((s) => !s.faint && s.points.length)
    .map((s) => ({ s, y: Y(s.points[s.points.length - 1][1]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);
  for (let i = ends.length - 1; i >= 0; i--) {         // and keep them above the x-axis
    ends[i].y = Math.min(ends[i].y, i === ends.length - 1 ? H - B : ends[i + 1].y - 14);
  }
  ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillStyle = ink;
  if (ends.length > 1 || lab.metric === "outcomes") {
    for (const e of ends) {
      const last = e.s.points[e.s.points.length - 1];
      ctx.fillStyle = e.s.color; ctx.fillRect(W - R + 6, e.y - 1, 8, 2);
      ctx.fillStyle = ink; ctx.fillText(`${e.s.short || e.s.label} ${fmt(last[1], 0)}`, W - R + 18, e.y);
    }
  }

  // hover: crosshair and a tooltip with every main line's value
  if (lab.hover !== null && lab.hover >= L && lab.hover <= W - R) {
    const xVal = ((lab.hover - L) / (W - L - R)) * xMax;
    const main = data.series.filter((s) => !s.faint && s.points.length);
    const nearest = main[0].points.reduce((a, p) => (Math.abs(p[0] - xVal) < Math.abs(a[0] - xVal) ? p : a));
    const x = X(nearest[0]);
    ctx.strokeStyle = muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, H - B); ctx.stroke();
    const rows = main.map((s) => {
      const p = s.points.find((q) => q[0] === nearest[0]);
      return p ? { s, v: p[1] } : null;
    }).filter(Boolean);
    for (const r of rows) {           // a ringed dot on each line
      ctx.fillStyle = cssVar("--page"); ctx.beginPath(); ctx.arc(x, Y(r.v), 5.5, 0, 7); ctx.fill();
      ctx.fillStyle = r.s.color; ctx.beginPath(); ctx.arc(x, Y(r.v), 4, 0, 7); ctx.fill();
    }
    const lines = [`episode ${nearest[0].toLocaleString()}`, ...rows.map((r) => `${r.s.label}: ${fmt(r.v, 2)}`)];
    ctx.font = "12.5px Georgia, serif";
    const bw = Math.max(...lines.map((t) => ctx.measureText(t).width)) + 26, bh = lines.length * 17 + 8;
    const bx = x + bw + 12 > W - R ? x - bw - 10 : x + 10, by = T + 4;
    ctx.fillStyle = cssVar("--page"); ctx.strokeStyle = rule;
    ctx.fillRect(bx, by, bw, bh); ctx.strokeRect(bx, by, bw, bh);
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    lines.forEach((t, i) => {
      if (i) { ctx.fillStyle = rows[i - 1].s.color; ctx.fillRect(bx + 7, by + 6 + i * 17 + 4, 9, 9); }
      ctx.fillStyle = i ? ink : muted;
      ctx.fillText(t, bx + (i ? 21 : 8), by + 5 + i * 17);
    });
  }

  // legend under the chart
  $("lab-legend").innerHTML = data.series.map((s) =>
    `<span style="${s.faint ? "opacity:.6" : ""}"><i style="background:${s.color}"></i>${escapeHtml(s.label)}</span>`
  ).join("") + data.refs.map((r) => `<span>┄ ${escapeHtml(r.label)}</span>`).join("");
}

// ---------------------------------------------------------------------------
// Policy map: greedy action of a model vs the optimal policy
// ---------------------------------------------------------------------------
const ACTION_COLORS = { MOVE: "#c9a86a", HIDE: "#8fb3c9", TALK: "#b9a0d0", JUMP: "#9cc49a" };

function renderPolicyModels() {
  const select = $("pm-model");
  const keep = select.value;
  select.innerHTML =
    lab.models.map((m) => `<option value="${m.id}">${escapeHtml(m.name)}</option>`).join("") +
    lab.reportModels.filter((m) => m.available)
      .map((m) => `<option value="${m.id}">${escapeHtml(m.name)}</option>`).join("") +
    `<option value="optimal">Optimal policy only</option>`;
  select.value = [...select.options].some((o) => o.value === keep) && keep !== "" ? keep
    : (lab.selected || select.options[0].value);
  loadPolicyMap();
}

async function loadPolicyMap() {
  const model = $("pm-model").value;
  if (!model) return;
  const m = lab.models.find((x) => x.id === model);
  const params = new URLSearchParams({
    model, difficulty: m ? m.difficulty : "normal",
    suspicion: $("pm-s").value, knowledge: $("pm-k").value, faria: $("pm-f").value, night: $("pm-n").value,
  });
  let data;
  try { data = await api(`/api/lab/policy?${params}`); } catch (err) { showError(err.message); return; }
  let agree = 0, total = 0;
  const head = `<tr><th>guard \\ room</th>${data.rows[0].cells.map((c) => `<th>${c.tunnel}</th>`).join("")}</tr>`;
  const body = data.rows.map((row) => `<tr><th>${row.guard}</th>${row.cells.map((c) => {
    const act = c.action || c.optimal[0];
    const ok = !c.action || c.optimal.includes(c.action);
    if (c.reachable && c.action) { total++; if (ok) agree++; }
    const cls = !c.reachable ? "unreach" : ok ? "" : "miss";
    const tip = `model: ${c.action || "—"}; optimal: ${c.optimal.join(" / ")}${c.reachable ? "" : " (never reached)"}`;
    return `<td class="${cls}" style="background:${ACTION_COLORS[act]}" title="${tip}">${act}
      ${!ok ? `<small>opt ${c.optimal.join("/")}</small>` : ""}</td>`;
  }).join("")}</tr>`).join("");
  const summary = model === "optimal"
    ? "The optimal policy (value iteration). Where two actions tie, the first one is shown."
    : `${agree} of ${total} reachable cells pick an optimal action. Red border = differs from the optimal policy.`;
  $("pm-grid").innerHTML = `<table class="pm">${head}${body}</table>
    <div class="lab-legend">${Object.entries(ACTION_COLORS).map(([a, c]) =>
      `<span><i style="background:${c}"></i>${a}</span>`).join("")}
      <span>dashed = state never reached</span></div>
    <p class="note">${summary} Faria: ${escapeHtml(data.faria)}.</p>`;
}

// ---------------------------------------------------------------------------
// Held-out benchmark
// ---------------------------------------------------------------------------
async function runBenchmark() {
  const body = {
    difficulty: document.querySelector("#bm-difficulty .on").dataset.d,
    seed: Number($("bm-seed").value), episodes: Number($("bm-episodes").value),
  };
  $("bm-run").disabled = true;
  $("bm-status").textContent = "Running…";
  let data;
  try { data = await api("/api/lab/benchmark", body); } catch (err) {
    showError(err.message); $("bm-run").disabled = false; $("bm-status").textContent = ""; return;
  }
  $("bm-run").disabled = false;
  $("bm-status").textContent = `${data.episodes} episodes, env seed ${data.eval_seed}, ${data.difficulty}`;
  const cols = [["return", "Return", 2], ["pct_optimal", "% optimal", 1], ["escaped", "Escaped %", 1],
    ["caught", "Caught %", 1], ["drowned", "Drowned %", 1], ["timeout", "Timeout %", 1],
    ["steps", "Steps", 1], ["lessons", "Lessons", 2]];
  $("bm-result").innerHTML = `<table>
    <tr><th>#</th><th>Model</th><th>Kind</th>${cols.map((c) => `<th class="num">${c[1]}</th>`).join("")}</tr>
    ${data.rows.map((r, i) => `<tr class="kind-${r.kind}"><td>${i + 1}</td><td>${escapeHtml(r.name)}</td>
      <td>${r.kind === "lab" ? "pupil" : r.kind}</td>${cols.map((c) => `<td class="num">${fmt(r[c[0]], c[2])}</td>`).join("")}</tr>`).join("")}
  </table>`;
}

// ---------------------------------------------------------------------------
// The Abbé's School on the escape tab: learn on the map, then six snapshots race
// ---------------------------------------------------------------------------
// The panel over the map while the pupil learns (always parchment colours).
function drawOverlay(job, model = null) {
  const pts = job.points || [];
  const last = pts[pts.length - 1];
  $("so-title").textContent = model ? "The lessons are over" : "The Abbé Faria is teaching Dantès…";
  $("so-text").innerHTML = `Episode <b>${job.done.toLocaleString()}</b> / ${job.episodes.toLocaleString()}` +
    (last ? ` · ε = ${fmt(last.epsilon, 2)} · last ${pts.length > 1 ? (last.episode - pts[pts.length - 2].episode) : last.episode}
      episodes: escaped <b>${fmt(last.escaped_tunnel + last.escaped_sack, 0)}%</b>, caught ${fmt(last.caught, 0)}%` : "");
  $("so-note").innerHTML = model
    ? `Greedy test on 1000 new episodes: return <b>${fmt(model.stats.return)}</b>
       (${fmt(model.stats.pct_optimal, 1)}% of optimal), escaped ${fmt(model.stats.escaped, 1)}%.
       Now the same Dantès escapes six times at once…`
    : "Mean return per chunk of training episodes. Early on Dantès explores at random and is often caught.";

  const canvas = $("so-curve"), dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!pts.length) return;
  const L = 34, R = 10, T = 8, B = 18;
  const ys = pts.map((p) => p.return).concat(model ? [model.stats.optimal_return] : []);
  const lo = Math.min(-60, ...ys), hi = Math.max(95, ...ys);
  const X = (x) => L + (x / job.episodes) * (W - L - R);
  const Y = (y) => T + (1 - (y - lo) / (hi - lo)) * (H - T - B);
  ctx.font = "11px Georgia, serif"; ctx.fillStyle = "#76664f"; ctx.strokeStyle = "#cdbb98"; ctx.lineWidth = 1;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of [-50, 0, 50]) {
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke();
    ctx.fillText(v, L - 5, Y(v));
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillText("training episodes →", (L + W - R) / 2, H - B + 4);
  if (model) {                                 // the optimal policy's return, dashed
    ctx.setLineDash([5, 4]); ctx.strokeStyle = "#2d2219";
    ctx.beginPath(); ctx.moveTo(L, Y(model.stats.optimal_return)); ctx.lineTo(W - R, Y(model.stats.optimal_return)); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = "#2d2219"; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(`optimal ${fmt(model.stats.optimal_return, 1)}`, W - R, Y(model.stats.optimal_return) - 2);
  }
  ctx.strokeStyle = "#9c7a34"; ctx.lineWidth = 2; ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(X(p.episode), Y(p.return)) : ctx.moveTo(X(p.episode), Y(p.return))));
  ctx.stroke();
  // the snapshot moments as small ticks on the x-axis
  if (model) {
    ctx.fillStyle = "#8b2e22";
    for (const ep of model.snapshot_episodes) ctx.fillRect(X(ep) - 1, H - B - 6, 2, 6);
  }
}

function momentName(m, k) {
  const ep = m.snapshot_episodes[k];
  return ep === 0 ? "before any training" : `after ${ep.toLocaleString()} episodes`;
}

// The pupil at six moments of its training, all in one prison (same seed,
// same guard). Each snapshot plays greedily with the Q-table it had then.
async function schoolRace(m) {
  if (!m) return;
  if (!prisoners.every((p) => p.policy.includes("@"))) {
    school.savedLineup = prisoners.map((p) => ({ ...p }));   // to bring the usual lineup back
  }
  prisoners.splice(0, prisoners.length);
  $("seed").value = Math.floor(Math.random() * 10000);   // a new escape every time (seed shown, so it can be repeated)
  m.snapshot_episodes.forEach((ep, k) => addPrisoner(`lab:${m.id}@${k}`, `${m.label}, ${momentName(m, k)}`));
  renderPrisoners();
  $("school-overlay").hidden = true;
  school.model = m;
  await startRace();
  school.raceId = race ? race.id : null;
  renderSchoolResult();
}

function onRaceUpdate() {                          // called by app.js after every turn
  if (race && race.id === school.raceId) renderSchoolResult();
}

function renderSchoolResult() {
  const m = school.model;
  if (!race || race.id !== school.raceId || !m) return;
  const rows = race.lanes.map((lane, i) => {
    const short = { null: "… escaping", escaped_tunnel: "✓ sea gate", escaped_sack: "✓ jump",
      drowned: "✗ drowned", caught: "✗ caught", timeout: "⧗ timeout" }[lane.outcome];
    const tail = lane.outcome ? ` · ${lane.steps} turns · ${lane.total >= 0 ? "+" : ""}${lane.total}` : "";
    const t = m.snapshot_stats[i];             // the same snapshot on 1000 test episodes
    return `<li><span class="swatch" style="background:${raceColors[i]}"></span>
      <span class="when">${momentName(m, i)}</span><span class="now" title="${STATUS[lane.outcome][1]}">${short}${tail}</span>
      <span class="test" title="greedy, 1000 test episodes: return ${fmt(t.return)}, caught ${fmt(t.caught, 1)}%">
        <span class="bar"><span style="width:${t.escaped}%;background:${raceColors[i]}"></span></span>
        escapes ${fmt(t.escaped, 1)}% · return ${fmt(t.return, 1)}</span></li>`;
  }).join("");
  let summary = `<p class="note">${escapeHtml(m.name)} at six moments of its training, in one prison with
    one guard. Each one plays greedily with the Q-table it had at that moment. The bars: the same
    snapshot on 1000 test episodes.</p>`;
  if (race.over) {
    const escaped = race.lanes.filter((l) => l.outcome && l.outcome.startsWith("escaped"));
    const first = race.lanes.findIndex((l) => l.outcome && l.outcome.startsWith("escaped"));
    summary = `<p class="note"><b>${escaped.length} of 6</b> escaped on race seed ${race.seed}.` +
      (first >= 0 ? ` The first that escaped: <b>${momentName(m, first)}</b>.` : "") +
      ` One race is one roll of the dice: the statistics over 1000 episodes are in the School tab.</p>`;
  }
  $("sc-result").innerHTML = `<ol>${rows}</ol>${summary}
    <div class="row-btns">
      <button id="sc-again">↻ Same pupil, new seed</button>
      <button id="sc-open">Curves &amp; statistics →</button>
      ${school.savedLineup ? `<button id="sc-back">↺ Usual lineup</button>` : ""}
    </div>`;
  $("sc-again").onclick = () => schoolRace(m);
  $("sc-open").onclick = () => {
    lab.selected = m.id;
    showView("lab");
    renderGarage(); renderStats(); drawChart();
    $("view-lab").scrollIntoView({ behavior: "smooth" });
  };
  if (school.savedLineup) {
    $("sc-back").onclick = () => {
      prisoners.splice(0, prisoners.length, ...school.savedLineup);
      school.savedLineup = null;
      $("sc-back").remove();
      renderPrisoners();
      startRace();
    };
  }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------
function segmented(id, onPick) {
  document.querySelectorAll(`#${id} button`).forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(`#${id} button`).forEach((x) => x.classList.toggle("on", x === b));
      b.blur();
      onPick(b.dataset);
    };
  });
}

function bindLab() {
  document.querySelectorAll("#tabs button").forEach((b) => {
    b.onclick = () => { b.blur(); showView(b.dataset.view); };
  });
  $("lab-train").onclick = (e) => { e.target.blur(); startTraining(); };
  $("sc-teach").onclick = (e) => { e.target.blur(); startTraining(true); };
  // the settings panel next to the map: "Lineup" or "Teach a pupil"
  document.querySelectorAll("#panel-tabs button").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#panel-tabs button").forEach((x) => x.classList.toggle("on", x === b));
      $("panel-lineup").hidden = b.dataset.panel !== "lineup";
      $("panel-teach").hidden = b.dataset.panel !== "teach";
    };
  });
  $("lab-reset").onclick = (e) => {
    e.preventDefault();
    $("lab-episodes").value = 20000; $("lab-alpha").value = 0.1; $("lab-eps").value = 0.05;
    document.querySelector('#lab-difficulty [data-d="normal"]').click();
  };
  segmented("lab-difficulty", (d) => { lab.difficulty = d.d; });
  segmented("lab-metric", (d) => { lab.metric = d.m; drawChart(); });
  segmented("bm-difficulty", () => {});
  for (const id of ["pm-model", "pm-s", "pm-k", "pm-f", "pm-n"]) $(id).onchange = loadPolicyMap;
  $("bm-run").onclick = runBenchmark;
  const canvas = $("lab-chart");
  canvas.onmousemove = (e) => { lab.hover = e.offsetX; drawChart(); };
  canvas.onmouseleave = () => { lab.hover = null; drawChart(); };
  window.addEventListener("resize", drawChart);
  if (new URLSearchParams(location.search).get("tab") === "lab") showView("lab");
}

bindLab();
