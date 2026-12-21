# Daily upload pipeline: setup, run and safety boundary

The daily-upload implementation is isolated on `feature/daily-upload-frontend-copy`. The original React operator app and its Vite configuration are unchanged.

## Required data artifacts

The console needs three inputs before it can score a new upload:

1. The frozen scorer already tracked at `frozen_runs/stack_chrono_h30_seed0/`.
2. The prior 30 calendar days of Backblaze CSV files under the **console repository** at `data/raw/backblaze/YYYY-MM-DD.csv`, or equivalent daily partitions under `data/drive_history/date=YYYY-MM-DD/`. If your historical CSVs currently live only in the ML repository, copy the required prior-day files into the console repository (or seed the console history by uploading those days). The current day itself is supplied through the upload screen.
3. The fleet-wide feature references produced by the ML repository's `feature/export-daily-feature-reference` branch.

In the ML repository, build Silver and Gold features using the same frozen training cutoff as the scorer:

```bash
make build-silver
make build-features
```

That branch exports:

- `data/gold/feature_reference/v1/manifest.json`
- `data/gold/feature_reference/v1/expected_by_model.parquet`
- `data/gold/feature_reference/v1/model_family_zscore_stats.parquet`
- `data/gold/feature_reference/v1/drive_metadata.parquet`

Copy the entire `data/gold/feature_reference/v1/` directory into the console repository at the same relative path. The runtime deliberately refuses to calculate these fleet-wide reference statistics from the uploaded day.

The feature version in `configs/features.yaml` must match the exported manifest. The manifest fingerprints `configs/features.yaml`, `configs/data.yaml`, and `configs/model.yaml`; the console copies must be byte-identical to the ML repository configs used to build Gold. Copy the matching config files if needed. The upload date must not predate the exported training-statistics cutoff. The frozen model directory must also include `stack.json`, the `stage1/`, `stage2_lightgbm/`, and `stage2_cox/` components, and `agent_thresholds_stack_chrono_h30_seed0.json`.

## Run the console

From the console repository, install Python dependencies and start the API:

```bash
uv sync
make web-demo BUNDLE=data/demo/q3_replay PORT=8600
```

In another terminal, build the original frontend and then the isolated daily entry:

```bash
make web-build
```

Open `http://127.0.0.1:8600/daily.html`. The original operator UI remains available at `/operations`; the copied daily-upload console is served at `/daily.html`.

Upload one Backblaze-shaped daily CSV. The pipeline validates it, stores the raw upload and immutable date partition, builds features from the 30 preceding calendar days plus the uploaded day, applies the exported training references, and scores the frozen model. A date with missing history or missing references remains unscored and can be retried from Drive log intake after the prerequisites are supplied.

## Agent decisions and approvals

The existing MAPE-K graph and guardrail engine are used for above-Watch candidates. The frozen scorer's action thresholds determine the proposed tier:

- `warn` → Watch
- `cordon` → Stop writes
- `migrate` → Move data
- `drain` → Retire drive

Move data and Retire drive are paused for operator approval. Approval resumes the checkpointed graph. Agent memory is checkpointed per drive across upload dates, and a new action for that drive is held while an earlier approval is pending. A hard guardrail violation is not approvable and is never executed. The simulated executor only writes an audit result; it never calls hardware, storage, filesystem, RAID, or datacenter control APIs.

## Tests

The branch CI workflow runs Ruff, targeted backend tests, the original frontend type-check/build, and the separate daily frontend build. Backend coverage includes exact 30-day history selection, missing-day and duplicate-row rejection, frozen model/config/reference readiness, a synthetic 31-day feature-generation run with lifecycle maturity and model-schema checks, duplicate-upload status/site propagation, agent hysteresis across days, pending-approval holds, hard-guardrail non-override, and approval checkpoint resume/audit.

## Deployment caveats

This is a local/single-host reference implementation, not a production multi-instance deployment:

- Daily history's in-process lock is not a distributed transaction. Use object-store conditional writes or a transactional database before running multiple API workers.
- Agent action/checkpoint and guardrail SQLite files assume a shared local filesystem.
- The approval endpoint records an operator label supplied by the browser; wire it to authenticated identity and authorization before production use.
- SMART CSVs do not contain rack/quorum/high-I/O/maintenance topology. Those guardrail context fields are simulation assumptions, not verified operational facts.
- The agent executor is simulation-only. No hardware action is ever performed.
