# Build both the original operator UI and the isolated daily-upload UI.
FROM node:20-bookworm-slim AS frontend
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build && npx vite build --config vite.daily.config.ts

# Run the FastAPI service and serve the built React applications.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

WORKDIR /app
COPY . .
RUN uv sync --frozen --no-dev
COPY --from=frontend /app/web/dist ./web/dist

# Keep the replay bundle in the image so mounting persistent /app/data does
# not hide the read-only Q3 demo data.
RUN mkdir -p /app/demo \
    && cp -a /app/data/demo/q3_replay /app/demo/q3_replay

EXPOSE 8080
CMD ["sh", "-c", "uv run --no-sync python scripts/run_console.py --bundle /app/demo/q3_replay --host 0.0.0.0 --port ${PORT:-8080}"]
