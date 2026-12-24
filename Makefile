# Operator console: builds the React frontend and serves the recorded Q3 replay.

BUNDLE ?= data/demo/q3_replay
SCORES ?=
PORT ?= 8600
HOST ?= 127.0.0.1

.PHONY: demo web-build web-demo

# `make` serves the React operator console.
demo: web-demo

web-build:
	cd web && npm ci && npm run build

# make web-demo SCORES=data/tmp/demo_q3/daily_scores
web-demo:
	@test -f web/dist/index.html || $(MAKE) web-build
	uv run python scripts/run_console.py --bundle $(BUNDLE) --host $(HOST) --port $(PORT) \
		$(if $(SCORES),--scores $(SCORES),)
