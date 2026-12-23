# Streamlit is the default user-facing application.
.DEFAULT_GOAL := streamlit

BUNDLE ?= data/demo/q3_replay
SCORES ?=
HOST ?= 127.0.0.1
PORT ?= 8600
STREAMLIT_HOST ?= 127.0.0.1
STREAMLIT_PORT ?= 8501
HPE_ENABLE_SYNTHETIC_SCORING ?= 1

.PHONY: streamlit web-build web-demo

# Start the API and Streamlit together. Synthetic SMART scoring is enabled for
# the demo by default and is explicitly labelled in the UI; set it to 0 to disable.
streamlit:
	@set -eu; \
	HPE_ENABLE_SYNTHETIC_SCORING=$(HPE_ENABLE_SYNTHETIC_SCORING) uv run python -m src.dashboards.web_api.app --bundle "$(BUNDLE)" --host "$(HOST)" --port "$(PORT)" --static /tmp/hpe-streamlit-no-static & \
	API_PID=$$!; \
	trap 'kill $$API_PID 2>/dev/null || true' EXIT INT TERM; \
	ready=0; \
	for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do \
		if curl -fsS "http://127.0.0.1:$(PORT)/api/health" >/dev/null 2>&1; then ready=1; break; fi; \
		sleep 1; \
	done; \
	if [ "$$ready" -ne 1 ]; then echo "FastAPI did not become ready on port $(PORT)"; exit 1; fi; \
	HPE_API_URL="http://127.0.0.1:$(PORT)" uv run streamlit run streamlit_app.py --server.address "$(STREAMLIT_HOST)" --server.port "$(STREAMLIT_PORT)"

web-build:
	cd web && npm ci && npm run build && npx vite build --config vite.daily.config.ts

# Explicitly launch the React operator console when needed.
web-demo:
	@test -f web/dist/index.html -a -f web/dist/daily.html || $(MAKE) web-build
	uv run python scripts/run_console.py --bundle $(BUNDLE) --host $(HOST) --port $(PORT) \
		$(if $(SCORES),--scores $(SCORES),)
