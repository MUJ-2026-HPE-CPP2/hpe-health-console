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

To disable simulation scoring entirely (daily uploads will remain stored but will not receive scores):

```bash
make HPE_ENABLE_SYNTHETIC_SCORING=0
```

## Pages

- **Operations:** recorded Q3 replay KPIs or daily-upload simulation KPIs, recommendations, and site risk.
- **Drive logs:** searchable and filterable recorded replay logs or daily-upload rows with simulated risk and recommendation fields.
- **Actions:** read-only Q3 actions or simulated daily recommendations.
- **Approvals:** read-only Q3 approval records or illustrative approval-required daily recommendations.
- **Sites:** site-level replay summary or daily-upload simulation summary.
- **History:** combined date list for Q3 replay and separate daily uploads.
- **Drive log intake:** upload a single-day CSV, inspect validation and immutable history, run simulation scoring, and inspect per-drive results.

## Data and safety boundaries

- Daily uploads are stored separately under `data/intake/` and `data/drive_history/`.
- Uploaded dates are surfaced in the operator date selector through separate daily API routes. They are never appended to the Q3 replay date axis because replay KPIs, events and drive indexes are tied to the recorded bundle.
- The simulation scorer blends current SMART counters with per-drive SMART means from available uploads in the preceding 30-day window. It records how many distinct prior upload dates were available; it does not claim missing history exists.
- The deterministic SMART heuristic produces **simulation-only** scores and illustrative Watch, Stop writes, Move data, and Retire drive recommendations. Stop writes, Move data and Retire drive are marked as requiring simulated approval.
- No trained model is invoked, approval does not execute anything, and no operational action or hardware command is sent.
- Set `HPE_ENABLE_SYNTHETIC_SCORING=0` to disable simulation scoring; the application will not fall back to frozen-model scoring.
- The Q3 replay remains read-only and separate from daily uploads.


## Simulation scoring bands

The demonstration scorer normalizes these SMART counters and combines them with the listed weights: smart_5_raw (0.25), smart_197_raw (0.25), smart_198_raw (0.20), smart_196_raw (0.15), smart_187_raw (0.10), and smart_188_raw (0.05). Each counter is clipped to its heuristic scale. Where prior daily uploads exist for a drive, its current counter is blended 70% with the preceding-30-day mean at 30%. The final heuristic score is bounded to 0–0.99.

| Heuristic score | Simulated recommendation | Simulated approval |
|---|---|---|
| Below 0.20 | No action | Not required |
| 0.20–0.34 | Watch | Not required |
| 0.35–0.54 | Stop writes | Required |
| 0.55–0.74 | Move data | Required |
| 0.75 or higher | Retire drive | Required |

These are demonstration thresholds, not calibrated failure probabilities or production policy. They must not be used to make real drive-management decisions.
