# Streamlit HPE Drive Health interface

The Streamlit UI is a separate frontend. It does not replace or modify the original React application.

## Run locally

1. Start the existing FastAPI backend/replay API:

   \`\`\`bash
   make web-demo BUNDLE=data/demo/q3_replay PORT=8600
   \`\`\`

2. In another terminal, start Streamlit:

   \`\`\`bash
   HPE_API_URL=http://127.0.0.1:8600 uv run streamlit run streamlit_app.py --server.port 8501
   \`\`\`

3. Open \`http://127.0.0.1:8501\`.

Streamlit calls the existing \`/api/operator/*\` and \`/api/intake/*\` endpoints. Set \`HPE_API_URL\` to the reachable FastAPI origin when the services run on different hosts or containers.

## Included pages

- Operations: KPI cards, approval preview, site risk bars, action queue, drive-log sample and outcomes.
- Drive logs: searchable/filterable replay logs.
- Actions and Approvals: recorded replay actions plus approve/decline controls for daily-upload actions.
- Sites and History: site risk and date-wise replay trends.
- Drive log intake: CSV validation/upload, immutable date history, scoring status, action output and drive logs.

## Important behavior

- Daily upload is sent as raw CSV bytes to the existing FastAPI intake endpoint.
- Scoring and agent decisions are performed by the existing backend; Streamlit does not reimplement the model or agent.
- The daily scoring path still requires the prior 30 calendar days and the frozen model/reference artifacts described in the project README.
- Recorded Q3 replay data is read-only. Actions are simulated; no hardware control is performed.
