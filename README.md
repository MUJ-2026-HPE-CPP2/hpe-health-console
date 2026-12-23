# HPE operator console

This is the operator console for the HPE disk-failure project. It replays recorded Q3 2026 drive histories (1 July to 30 September 2026). It is not a live connection to drives, and nothing here sends an action to hardware.

## Run

Streamlit is the default interactive user interface. Install the Python environment once:

```bash
uv sync
```

Launch both the API and Streamlit with:

```bash
make
```

Open http://127.0.0.1:8501. The API runs on http://127.0.0.1:8600.

The default local demo enables clearly labelled synthetic SMART-heuristic scores. They are not trained-model predictions and do not execute operational actions. Disable this mode with:

```bash
make HPE_ENABLE_SYNTHETIC_SCORING=0
```

The React operator console remains available explicitly with `make web-demo`; it is no longer the default launch target. See [the Streamlit interface guide](docs/streamlit_interface.md) for pages, configuration and data boundaries.

## What is included

- `web/`: the React frontend.
- `src/` and `data_contracts/`: the Python modules the web API imports.
- `configs/`: the settings the console reads.
- `data/demo/q3_replay/`: the recorded Q3 replay.
- `data/tmp/demo_q3/daily_scores/`: the daily scores and SMART counters for each day.
- `frozen_runs/stack_chrono_h30_seed0/`: the frozen model.

## Drive log intake

Scoring an uploaded recorded day on Drive log intake also needs `data/gold/features/part.parquet`, which is not in this repo because it is about 5.7 GB. Without it, the console still shows the recorded quarter, and an uploaded file is accepted and shown but not scored.
