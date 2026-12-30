"""FastAPI app: the replay bundle as JSON, and the built web frontend (web/dist) as static files.

    uv run python -m src.dashboards.web_api.app --bundle data/demo/q3_replay --port 8600

or `make web-demo` (docs/web_frontend.md). Read-only: GET endpoints only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.dashboards.web_api import intake
from src.dashboards.web_api.flow import flow_day
from src.dashboards.web_api.operator import OperatorService
from src.dashboards.web_api.service import ReplayService
from src.live_sim import service as live_sim
from src.live_sim.run_api import build_router as live_run_router

STATIC_DIR = Path(os.environ.get("WEB_STATIC_DIR", "web/dist"))


def create_app(
    bundle_dir: Path, scores_dir: Path | None = None, static_dir: Path | None = STATIC_DIR
) -> FastAPI:
    svc = ReplayService(bundle_dir, scores_dir)
    app = FastAPI(
        title="Self-healing storage: replay API",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.state.service = svc
    ops = OperatorService(svc)

    def ops_day(i: str) -> int:
        try:
            return ops.day_index(i)
        except (ValueError, IndexError) as e:
            raise HTTPException(404, str(e)) from e

    # --- operator console (read-only, recorded replay) ---------------------------------

    @app.get("/api/operator/meta")
    def operator_meta() -> dict[str, Any]:
        return ops.meta()

    @app.get("/api/operator/day/{i}")
    def operator_day(i: str) -> dict[str, Any]:
        return ops.day(ops_day(i))

    @app.get("/api/operator/logs/{i}")
    def operator_logs(
        i: str,
        q: str = "",
        site: str = "",
        risk: str = "",
        sort: str = "risk",
        page: int = Query(1, ge=1),
        size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        return ops.logs(ops_day(i), q=q, site=site, risk=risk, sort=sort, page=page, size=size)

    @app.get("/api/operator/history")
    def operator_history() -> dict[str, Any]:
        return ops.history()

    @app.get("/api/operator/fleet-layout")
    def operator_fleet_layout() -> dict[str, Any]:
        return ops.fleet_layout()

    @app.get("/api/operator/heatmap/{i}")
    def operator_heatmap(i: str) -> dict[str, Any]:
        return ops.heatmap(ops_day(i))

    @app.get("/api/operator/drive/{drive_id}")
    def operator_drive(drive_id: str, day_: str = Query("0", alias="day")) -> dict[str, Any]:
        try:
            return ops.drive(drive_id, ops_day(day_))
        except KeyError as e:
            raise HTTPException(404, f"no drive {drive_id}") from e

    # --- daily drive-log intake ---------------------------------------------------------
    # Stores uploads under data/intake/ only. Never writes the replay, score cache or audit.

    @app.post("/api/intake/upload")
    async def intake_upload(request: Request, filename: str = "upload.csv") -> dict[str, Any]:
        import io

        body = await request.body()
        if not body:
            raise HTTPException(400, "empty upload")
        return intake.receive(io.BytesIO(body), filename)

    @app.get("/api/intake")
    def intake_list() -> list[dict[str, Any]]:
        return intake.list_imports()

    @app.get("/api/intake/{iid}")
    def intake_get(iid: str) -> dict[str, Any]:
        r = intake.get(iid)
        if r is None:
            raise HTTPException(404, "no such import")
        return r

    @app.post("/api/intake/{iid}/score")
    def intake_score(iid: str) -> dict[str, Any]:
        if intake.get(iid) is None:
            raise HTTPException(404, "no such import")
        return intake.score_import(iid, svc)

    @app.get("/api/intake/{iid}/logs")
    def intake_logs(
        iid: str,
        page: int = Query(1, ge=1),
        size: int = Query(50, ge=1, le=200),
        q: str = "",
        site: str = "",
    ) -> dict[str, Any]:
        if intake.get(iid) is None:
            raise HTTPException(404, "no such import")
        return intake.logs(iid, page=page, size=size, q=q, site=site)

    # --- live simulation (separate from the Q3 replay and from daily uploads) ----------

    @app.get("/api/live-sim/meta")
    def live_sim_meta() -> dict[str, Any]:
        return live_sim.meta()

    @app.get("/api/live-sim/logs")
    def live_sim_logs(day: int = Query(3, ge=1, le=30)) -> dict[str, Any]:
        payload = live_sim.logs(day)
        if payload is None:
            raise HTTPException(404, "That simulated day is not ready.")
        return payload

    @app.get("/api/live-sim/run")
    def live_sim_status(day: int = Query(3, ge=1, le=30)) -> dict[str, Any]:
        return live_sim.status(day)

    @app.post("/api/live-sim/run")
    def live_sim_start(day: int = Query(3, ge=1, le=30)) -> dict[str, Any]:
        return live_sim.start(day)

    @app.post("/api/live-sim/reset")
    def live_sim_reset(day: int = Query(3, ge=1, le=30)) -> dict[str, Any]:
        return live_sim.reset(day)

    app.include_router(live_run_router())  # stateful agent runs (src/live_sim/run.py)

    # --- daily-upload operator views (separate from immutable Q3 replay) ---------------

    @app.get("/api/daily/dates")
    def daily_dates() -> list[dict[str, Any]]:
        return intake.daily_console_dates()

    @app.get("/api/daily/history")
    def daily_history() -> dict[str, Any]:
        return intake.daily_console_history()

    @app.get("/api/daily/heatmap/{day}")
    def daily_heatmap(day: str) -> dict[str, Any]:
        result = intake.daily_console_heatmap(day, svc.drives)
        if result is None:
            raise HTTPException(404, "no accepted daily upload for this date")
        return result

    @app.get("/api/daily/day/{day}")
    def daily_operator_day(day: str) -> dict[str, Any]:
        result = intake.daily_console_day(day)
        if result is None:
            raise HTTPException(404, "no accepted daily upload for this date")
        return result

    @app.get("/api/daily/logs/{day}")
    def daily_operator_logs(
        day: str,
        q: str = "",
        site: str = "",
        page: int = Query(1, ge=1),
        size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        result = intake.daily_console_logs(day, page=page, size=size, q=q, site=site)
        if result is None:
            raise HTTPException(404, "no accepted daily upload for this date")
        return result

    def day(i: str) -> int:
        try:
            return svc.day_index(i)
        except (ValueError, IndexError) as e:
            raise HTTPException(404, str(e)) from e

    def costs(
        failure_cost: float | None,
        p_save: float | None,
        warn: float | None,
        cordon: float | None,
        migrate: float | None,
        drain: float | None,
    ) -> dict[str, Any]:
        return svc.costs(
            {
                "failure_cost": failure_cost,
                "p_save": p_save,
                "warn": warn,
                "cordon": cordon,
                "migrate": migrate,
                "drain": drain,
            }
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "days": len(svc.dates), "drives": svc.drives.height}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return svc.meta_payload()

    @app.get("/api/topology")
    def topology() -> dict[str, Any]:
        return svc.topology()

    @app.get("/api/day/{i}")
    def day_snapshot(i: str) -> dict[str, Any]:
        return svc.day_payload(day(i))

    @app.get("/api/day/{i}/states")
    def day_states(i: str) -> Response:
        """One byte per drive (drive_idx order): the state code of meta.state_codes."""
        return Response(
            svc.states(day(i)),
            media_type="application/octet-stream",
            headers={"Cache-Control": "max-age=3600"},
        )

    @app.get("/api/timeline")
    def timeline(
        failure_cost: float | None = Query(None, ge=0),
        p_save: float | None = Query(None, ge=0, le=1),
        warn: float | None = None,
        cordon: float | None = None,
        migrate: float | None = None,
        drain: float | None = None,
    ) -> dict[str, Any]:
        return svc.timeline(costs(failure_cost, p_save, warn, cordon, migrate, drain))

    @app.get("/api/results/{i}")
    def results(
        i: str,
        failure_cost: float | None = Query(None, ge=0),
        p_save: float | None = Query(None, ge=0, le=1),
        warn: float | None = None,
        cordon: float | None = None,
        migrate: float | None = None,
        drain: float | None = None,
    ) -> dict[str, Any]:
        return svc.results(day(i), costs(failure_cost, p_save, warn, cordon, migrate, drain))

    @app.get("/api/flow/{i}")
    def flow(i: str) -> dict[str, Any]:
        """One day as the workflow canvas plays it (src/dashboards/web_api/flow.py)."""
        return flow_day(svc, day(i))

    @app.get("/api/model")
    def model() -> dict[str, Any]:
        return svc.model_payload()

    @app.get("/api/guardrails/{i}")
    def guardrails(i: str) -> dict[str, Any]:
        return svc.guardrails(day(i))

    @app.get("/api/drive/{drive_id}")
    def drive(drive_id: str, day_: str = Query("0", alias="day")) -> dict[str, Any]:
        try:
            return svc.drive(drive_id, day(day_))
        except KeyError as e:
            raise HTTPException(404, f"no drive {drive_id}") from e

    @app.get("/api/search")
    def search(q: str = "") -> list[str]:
        return svc.search(q)

    if static_dir is not None and (Path(static_dir) / "index.html").exists():
        static = Path(static_dir)
        app.mount("/assets", StaticFiles(directory=static / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            f = static / path
            if path and f.is_file() and static in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(static / "index.html")

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", default=os.environ.get("DEMO_BUNDLE_DIR", "data/demo/q3_replay"))
    p.add_argument(
        "--scores",
        default=os.environ.get("DEMO_SCORES_DIR"),
        help="optional daily score cache: adds SMART counters to every drive's tooltip",
    )
    p.add_argument("--static", default=str(STATIC_DIR))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8600)
    a = p.parse_args(argv)
    app = create_app(Path(a.bundle), Path(a.scores) if a.scores else None, Path(a.static))
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
