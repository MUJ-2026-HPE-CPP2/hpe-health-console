# Streamlit HPE Drive Health interface

Streamlit is the default local user interface. It starts the FastAPI service and the interactive browser app together.

## Run locally

Install dependencies once:

```bash
uv sync
```

Start the application:

```bash
make
```

Then open http://127.0.0.1:8501.

The default `make` target starts:
- FastAPI on `127.0.0.1:8600`
- Streamlit on `127.0.0.1:8501`
- The recorded Q3 replay from `data/demo/q3_replay`

Override ports or the replay bundle if needed:

```bash
make BUNDLE=data/demo/q3_replay PORT=8600 STREAMLIT_PORT=8501
```

To disable the demonstration scorer and use only the frozen-model readiness path:

```bash
make HPE_ENABLE_SYNTHETIC_SCORING=0
```

## Pages

- **Operations:** recorded Q3 replay KPIs, action queue, site risk and outcomes.
- **Drive logs:** searchable and filterable recorded drive logs.
- **Actions:** read-only actions recorded in the Q3 replay.
- **Sites:** site-level replay summary.
- **History:** date-wise replay history and trends.
- **Drive log intake:** upload a single-day CSV, inspect validation and immutable history, request scoring, and inspect per-drive scores.

## Data and safety boundaries

- Daily uploads are stored separately under `data/intake/` and `data/drive_history/`.
- Uploaded dates are shown in the intake workspace. They are not appended to the Q3 replay date axis because replay KPIs, events and drive indexes are tied to the recorded bundle.
- The default local demo enables deterministic SMART-heuristic scoring. The UI labels these results as **simulation-only**; they are not trained-model predictions and do not execute operational actions.
- Set `HPE_ENABLE_SYNTHETIC_SCORING=0` to disable the synthetic demo path.
- Frozen-model scoring still depends on the prepared feature history and matching model/reference assets described by the backend.
- The Q3 replay is read-only. No command is sent to physical drives.
