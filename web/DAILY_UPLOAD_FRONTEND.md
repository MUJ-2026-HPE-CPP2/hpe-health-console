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
- Automatic refresh of the date list after a file is uploaded or scoring completes.
- Hash-based navigation so the standalone `daily.html` page stays inside the copied app.

## Important current boundary

The UI shows only values returned by the existing intake API. For uploaded dates that are not part of the replay, the copied console shows upload, history, site, and scoring metadata. It does not fabricate action tiers, approvals, or drive-level decisions. Those require the daily feature-generation/scoring and agent-output APIs to be completed and wired in.
