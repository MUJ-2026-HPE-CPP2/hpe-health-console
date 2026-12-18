# HPE operator console

This is the operator console for the HPE disk-failure project. It replays recorded Q3 2026 drive histories (1 July to 30 September 2026). It is not a live connection to drives, and nothing here sends an action to hardware.

## Run

Install the Python environment once with `uv sync`, and make sure Node and npm are installed for the frontend build.

Backend, which also serves the frontend:

```
make web-demo SCORES=data/tmp/demo_q3/daily_scores
```

The first run builds the frontend into `web/dist`. Then open http://127.0.0.1:8600/operations

Frontend on its own: start the backend first, then

```
cd web && npm run dev
```

and open http://127.0.0.1:5173/operations

## What is included

- `web/`: the React frontend.
- `src/` and `data_contracts/`: the Python modules the web API imports.
- `configs/`: the settings the console reads.
- `data/demo/q3_replay/`: the recorded Q3 replay.
- `data/tmp/demo_q3/daily_scores/`: the daily scores and SMART counters for each day.
- `frozen_runs/stack_chrono_h30_seed0/`: the frozen model.

## Drive log intake

Scoring an uploaded recorded day on Drive log intake also needs `data/gold/features/part.parquet`, which is not in this repo because it is about 5.7 GB. Without it, the console still shows the recorded quarter, and an uploaded file is accepted and shown but not scored.
