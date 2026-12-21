# Isolated daily-upload frontend

This is a separate copy of the operator console. It does not replace or edit the original files under `web/src/operator/`, the original app entrypoint, or the normal Vite build config.

## Run locally

From `web/`:

```bash
npm install
npx vite --config vite.daily.config.ts
```

Open `http://localhost:5173/daily.html` for the copied daily-upload console. The normal `npm run dev` and `npm run build` commands remain unchanged.

To build the copied console into the existing `dist/` folder without clearing the original build:

```bash
npx vite build --config vite.daily.config.ts
```

## What the copied console adds

- A date selector that combines recorded replay dates with accepted uploaded-file dates.
- A dedicated summary view when an uploaded date is not part of the recorded Q3 replay.
- Uploaded dates and file/scoring status in History.
- Uploaded-day Operations, Drive logs, Actions, Approvals, Sites, and per-drive Details views.
- Daily action approval/decline controls backed by the checkpointed agent API.
- Feature confidence, maturity, SMART telemetry, and risk context on uploaded Drive Details.
- Automatic refresh of the date list after a file is uploaded or scoring completes, plus retry/polling for scoring or agent failures.
- Hash-based navigation so the standalone `daily.html` page stays inside the copied app.

## Safety boundary

The copied UI shows only values returned by the daily intake, scoring, and agent APIs. Daily agent recommendations reuse the frozen model thresholds and guardrails. Approval decisions are checkpointed and audited. Every executor call is simulation-only; the UI does not perform real drive writes, migrations, or retirements.
