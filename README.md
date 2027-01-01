# HPE operator console

This is the operator console for the HPE disk-failure project. It replays recorded Q3 2026 drive histories (1 July to 30 September 2026) and can score one uploaded day at a time. It is not a live connection to drives, and nothing here sends an action to hardware.

## Run

Install the Python environment once, and build the React console:

```bash
uv sync
make
```

`make` builds `web/` if needed and serves the operator console at http://127.0.0.1:8600. The console opens on the recorded Q3 replay for 4 September 2026.

To compare an uploaded day with the recorded Q3 scores, start it with the daily score files:

```bash
make web-demo SCORES=data/tmp/demo_q3/daily_scores
```

Streamlit (`streamlit_app.py`, port 8501) is an older interface. `make` does not start it.

## What is included

- `web/`: the React operator console (Operations, Drive logs, Actions, Approvals, Sites, History, and Drive log intake).
- `src/` and `data_contracts/`: the Python modules the web API imports.
- `configs/`: the settings the console reads.
- `data/demo/q3_replay/`: the recorded Q3 replay.
- `data/tmp/demo_q3/daily_scores/`: the daily scores and SMART counters for each Q3 day.
- `frozen_runs/stack_chrono_h30_seed0/`: the frozen model.

`data/gold/features/part.parquet` is not in this checkout. Daily scoring does not need it.

## Daily drive-log upload

Open Drive log intake and choose one Backblaze-format CSV for a single day. The file is checked, stored under `data/intake/`, and copied into an immutable day under `data/drive_history/`. Uploading the same file again is reported as a duplicate and does not keep a second copy. A different file for a date that is already stored is rejected.

Scoring uses the frozen model `frozen_runs/stack_chrono_h30_seed0` when the 30 calendar days before the upload are already stored, either as earlier uploads or as recorded Q3 daily files. Features for that day are rebuilt from that history. The page says the scorer is the frozen model.

If fewer than 30 prior days are stored, the day is not scored and the page says how many days are missing. It does not fill in a heuristic and call it a model score.

Set `HPE_ENABLE_SYNTHETIC_SCORING=1` only when you want the SMART-counter heuristic for a day the frozen model cannot score. Those numbers are labelled simulation scores. A day the frozen model can score still uses the frozen model when the flag is on.

```bash
HPE_ENABLE_SYNTHETIC_SCORING=1 make web-demo
```

The agent can recommend Watch, Stop writes, Move data, or Retire drive. Stop writes, Move data, and Retire drive wait for approval. Nothing is sent to a drive.

A scored upload shows on Operations, Drive logs, Actions, Approvals, Sites, and History. History labels each row Q3 replay or Daily upload. The Q3 replay itself is unchanged and stays the page that opens by default.

`scripts/export_recorded_day.py` writes a daily CSV from a recorded Q3 day so the same day can be uploaded and compared.

## Live simulation

Live simulation and Pipeline and agent are separate from the Q3 replay and from Drive log intake. They do not write `data/drive_history/` or the recorded replay.

The fleet is one real site: 18 racks chosen with a fixed seed from drives that reported on 30 September 2026. Later days are generated from the previous day. Power-on hours increase. Error counters stay the same or rise, using the real day-to-day changes of those drives. A small seeded share worsens and then stops reporting. The logs do not mark failures. Those dates are kept in a hidden file and are used only by the check against hidden failures, which stays empty until all 30 generated days have been scored.

Run pipeline scores that one-site fleet with the frozen model. It does not score the full fleet. Scores are shown only after that run returns them, then revealed drive by drive. Temperature and UDMA CRC stay empty because the recorded 30 September file does not contain them.

### Agent runs

A run takes the same fleet through the real LangGraph agent for all 30 days. Its actions change the simulated fleet, so each day starts from what the agent did before. Open **Agent run** in the console (`/operations/agent-run`) to step or auto-play the days and to approve or reject actions. The same run works from the terminal:

```bash
uv run python scripts/run_live_agent.py
```

A day without scores is scored first, which takes a few seconds. The scores are kept, so running the script once before a demo makes later runs quick.

| Call | Purpose |
| --- | --- |
| `POST /api/live-sim/runs` | Start a run |
| `GET /api/live-sim/runs` | List runs, newest first |
| `GET /api/live-sim/runs/{id}` | Read the day, drive states, events and waiting approvals |
| `POST /api/live-sim/runs/{id}/step` with `{"day": 1}` | Run the next day. Repeating a finished day changes nothing |
| `POST /api/live-sim/runs/{id}/reviews` with `{"drive", "requested_on", "approved", "operator"}` | Approve or reject a waiting action |

Move data and Retire drive wait for a person; Stop writes and Watch do not. A day runs only when every drive that reported has a score. Runs are stored under `data/live_simulation/runs/` as a log of days and decisions plus copies of their inputs, and are rebuilt from that after a restart. A run is refused if it no longer replays the same way, for example after a change to the agent.

## What a deployment would need

Durable storage and Cloud Run are out of scope for this change. A deployed console would need a durable store for `data/intake/` and `data/drive_history/` (both are local and gitignored), the frozen model, the Q3 replay bundle, and the recorded daily scores available to the process. It would still be a daily upload, not a live drive connection.
