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

The default local demo enables deterministic SMART-heuristic simulation scores and simulated recommendations. They are not trained-model predictions; approval states are illustrative and no operational actions or hardware commands are executed. Disable this mode with:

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

## Daily drive-log intake

The Streamlit intake page accepts one daily Backblaze-format CSV, validates it, and stores an immutable date partition separately from the Q3 replay. With simulation scoring enabled, it builds current/prior-30-day SMART summary features where history is available, creates deterministic heuristic scores, and generates simulated Watch, Stop writes, Move data, and Retire drive recommendations with illustrative approval requirements. Daily-upload dates appear in Operations, Drive logs, Actions, Approvals, Sites, and History without being appended to the Q3 replay. All scores and recommendations are explicitly simulation-only; no trained model is invoked and no operational action or hardware command is executed.

Frozen-model scoring requires the matching prepared feature history and model/reference artifacts. See [the Streamlit interface guide](docs/streamlit_interface.md) for details.
