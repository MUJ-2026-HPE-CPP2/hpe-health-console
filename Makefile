# Operator console: builds the React frontend and serves the recorded Q3 replay.

BUNDLE ?= data/demo/q3_replay
SCORES ?=
PORT ?= 8600
HOST ?= 127.0.0.1

.PHONY: web-build web-demo

web-build:
	cd web && npm ci && npm run build && npx vite build --config vite.daily.config.ts

# make web-demo SCORES=data/tmp/demo_q3/daily_scores
web-demo:
	@test -f web/dist/index.html -a -f web/dist/daily.html || $(MAKE) web-build
	uv run python scripts/run_console.py --bundle $(BUNDLE) --host $(HOST) --port $(PORT) \
		$(if $(SCORES),--scores $(SCORES),)
