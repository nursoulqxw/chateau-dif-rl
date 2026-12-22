# Escape from Chateau d'If -- shortcuts. Type `make` to see them all.
# Everything runs through uv (it installs Python and the dependencies).

.DEFAULT_GOAL := help
.PHONY: dqn help install app demo checks final-checks server-check plots tournament train robustness clean

help:            ## show this list
	@grep -E "^[a-z-]+:.*## " $(MAKEFILE_LIST) | awk -F ":.*## " '{printf "  make %-14s %s\n", $$1, $$2}'

install:         ## install Python and all dependencies (uv sync)
	uv sync

app:             ## start the web app -> open http://127.0.0.1:8000
	uv run uvicorn server:app

demo:            ## play the trained agent in the terminal
	uv run python demo.py

checks:          ## sanity checks of the environment and the agents (seconds)
	uv run python env.py
	uv run python agents.py

final-checks:    ## checks added for the Final (re-evaluation, 80-step DP, failures)
	uv run python final_checks.py

server-check:    ## test the web app API (run `make app` in another terminal first)
	uv run python check_server.py

plots:           ## redraw all figures from the saved results
	uv run python plots.py

tournament:      ## web-app tournament -> results/tournament.csv (~1 s)
	uv run python server.py

train:           ## retrain everything (~2 min). OVERWRITES results/: make train CONFIRM=1
	@test "$(CONFIRM)" = "1" || { echo "This overwrites results/. Run: make train CONFIRM=1"; exit 1; }
	uv run python train.py

robustness:      ## sensitivity + robustness experiments (~2 min). OVERWRITES results/: CONFIRM=1
	@test "$(CONFIRM)" = "1" || { echo "This overwrites results/. Run: make robustness CONFIRM=1"; exit 1; }
	uv run python robustness.py

dqn:             ## train + test DQN, 5 seeds (~30 min) -> results/dqn_*.csv (new files only)
	uv run python dqn.py
	uv run python dqn_figure.py

clean:           ## remove Python caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
