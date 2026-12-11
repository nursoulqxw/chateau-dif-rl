"""
Quick test of the RL Project API (the server must be running).

    uv run uvicorn server:app          (in one terminal)
    uv run python check_server.py      (in another)
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def call(path, body=None):
    """GET (body None) or POST json; returns (status, parsed json)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


# 1. policies
status, info = call("/api/policies")
assert status == 200
print("policies:", ", ".join(f"{p['id']}{'' if p['available'] else ' (missing)'}"
                             for p in info["policies"]))

# 2. a race with a human: the server must wait for the human's move
lineup = [{"name": "Edmond", "policy": "qlearning"},
          {"name": "Oracle", "policy": "optimal"},
          {"name": "Caderousse", "policy": "greedy_digger"},
          {"name": "You", "policy": "human"}]
status, race = call("/api/race", {"seed": 7, "difficulty": "normal", "prisoners": lineup})
assert status == 200 and race["turn"] == 0 and race["waiting_for_human"]
rid = race["id"]
lane = race["lanes"][0]
print(f"race {rid}: {lane['name']} sees {lane['state']}, values "
      f"{[round(v, 1) for v in lane['values']]} -> next {lane['next_action']}")

status, err = call(f"/api/race/{rid}/step", {})
assert status == 400
print("step without a human move is refused:", err["detail"])

# 3. play until everyone is done; the human always HIDEs (never ends early)
while not race["over"]:
    status, race = call(f"/api/race/{rid}/step", {"human_action": 1})
    assert status == 200
    active = [l for l in race["lanes"] if l["outcome"] is None]
    # common random numbers: every active lane sees the same guard as the world
    assert all(l["state"]["guard"] == race["guard"] for l in active)
    assert all(l["state"]["night"] == race["night"] for l in active)
    if race["turn"] <= 6 or race["over"]:
        print(f"turn {race['turn']:2d} guard {race['guard']:4s} "
              f"{'night' if race['night'] else 'day  '} | "
              + " | ".join(f"{l['name']} {l['last_action']} R={l['total']:+.0f}"
                           f"{' ' + l['outcome'] if l['outcome'] else ''}"
                           for l in race["lanes"]))
print("[OK] all active lanes always shared the guard and day/night state")

# 4. a short tournament
status, tour = call("/api/tournament", {"difficulty": "normal", "n_seeds": 20,
                                        "prisoners": lineup})
assert status == 200 and len(tour["rows"]) == 3   # the human is skipped
for r in tour["rows"]:
    print(f"{r['name']:11s} {r['label']:20s} {r['mean']:+7.2f} ± {r['std']:5.2f} "
          f"escape {r['escape_rate']:.0%} wins {r['wins']}")

# 5. errors
status, err = call("/api/race", {"seed": 1, "prisoners": [{"name": "X", "policy": "nope"}]})
assert status == 400
print("unknown policy is refused:", err["detail"])

# 6. the Abbé's School (training in the browser): with the report's settings a lab model must give exactly
#    the report's seed-0 Q-learning numbers (results/eval_per_seed.csv)

status, job = call("/api/lab/train", {"algorithm": "qlearning", "episodes": 20000, "seed": 0,
                                      "alpha": 0.1, "eps_end": 0.05, "difficulty": "normal"})
assert status == 200, job
while job["status"] == "running":
    time.sleep(0.5)
    status, job = call(f"/api/lab/jobs/{job['id']}")
assert job["status"] == "done", job["error"]
stats = job["model"]["stats"]
with open("results/eval_per_seed.csv") as f:
    saved = next(r for r in csv.DictReader(f) if r["agent"] == "Q-learning" and r["seed"] == "0")
for key, lab_key in [("return", "return"), ("pct_optimal", "pct_optimal"),
                     ("agreement", "agreement"), ("caught", "caught"), ("steps", "steps"),
                     ("overestimation_visited", "value_error_visited"),
                     ("episodes_to_90", "episodes_to_90")]:
    assert abs(float(saved[key]) - stats[lab_key]) < 1e-9, (key, saved[key], stats[lab_key])
print(f"lab model {job['model']['name']}: return {stats['return']:.3f}, "
      f"{stats['pct_optimal']:.1f}% of optimal = the report's seed-0 row")
model = job["model"]["id"]
status, pm = call(f"/api/lab/policy?model={model}&suspicion=0&knowledge=0&faria=0&night=0")
assert status == 200 and len(pm["rows"]) == 3 and len(pm["rows"][0]["cells"]) == 10
status, bm = call("/api/lab/benchmark", {"difficulty": "normal", "seed": 0, "episodes": 200})
assert status == 200 and bm["rows"][0]["kind"] == "optimal"
status, race = call("/api/race", {"seed": 1, "prisoners": [{"name": "Lab", "policy": f"lab:{model}"}]})
assert status == 200
print("[OK] Abbé's School (training) checks passed")
print("[OK] API checks passed")
