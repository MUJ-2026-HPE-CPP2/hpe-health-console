"""FastAPI app: the replay bundle as JSON, and the built web frontend (web/dist) as static files.

    uv run python -m src.dashboards.web_api.app --bundle data/demo/q3_replay --port 8600

or `make web-demo` (docs/web_frontend.md). The recorded replay remains read-only; daily intake
and approvals are isolated.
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

    def daily_upload_for_date(value: str) -> dict[str, Any] | None:
        from src.dashboards.web_api.daily_operator import imports_by_date
        return imports_by_date().get(value)

    def ops_day(i: str) -> int:
        try:
            return ops.day_index(i)
        except (ValueError, IndexError) as e:
            raise HTTPException(404, str(e)) from e

    # --- unified operator console: immutable Q3 replay + daily CSV uploads ---------------

    @app.get("/api/operator/meta")
    def operator_meta() -> dict[str, Any]:
        from src.dashboards.web_api.daily_operator import available_upload_dates
        payload = ops.meta()
        replay_dates = list(payload.get("dates", []))
        upload_dates = available_upload_dates()
        payload["dates"] = sorted(set(replay_dates) | set(upload_dates))
        payload["date_sources"] = {
            **{d: "q3_replay" for d in replay_dates},
            **{d: "daily_upload" for d in upload_dates},
        }
        daily_sites = set()
        for upload_day in upload_dates:
            item = daily_upload_for_date(upload_day)
            if item:
                daily_sites.update(
                    str(site.get("site"))
                    for site in (item.get("site_breakdown") or item.get("sites") or [])
                    if site.get("site")
                )
        payload["sites"] = sorted(set(payload.get("sites", [])) | daily_sites)
        if upload_dates:
            payload["default_date"] = upload_dates[-1]
        return payload

    @app.get("/api/operator/day/{i}")
    def operator_day(i: str) -> dict[str, Any]:
        uploaded = daily_upload_for_date(i)
        if uploaded:
            from src.dashboards.web_api.daily_operator import day_payload
            return day_payload(i, str(uploaded["id"]))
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
        uploaded = daily_upload_for_date(i)
        if uploaded:
            from src.dashboards.web_api.daily_operator import logs_payload
            return logs_payload(i, str(uploaded["id"]), q=q, site=site, risk=risk, sort=sort, page=page, size=size)
        return ops.logs(ops_day(i), q=q, site=site, risk=risk, sort=sort, page=page, size=size)

    @app.get("/api/operator/history")
    def operator_history() -> dict[str, Any]:
        from src.dashboards.web_api.daily_operator import history_rows
        payload = ops.history()
        payload["days"] = sorted(
            list(payload.get("days", [])) + history_rows(),
            key=lambda row: str(row.get("date", "")),
        )
        return payload

    @app.get("/api/operator/fleet-layout")
    def operator_fleet_layout() -> dict[str, Any]:
        return ops.fleet_layout()

    @app.get("/api/operator/heatmap/{i}")
    def operator_heatmap(i: str) -> dict[str, Any]:
        return ops.heatmap(ops_day(i))

    @app.get("/api/operator/drive/{drive_id}")
    def operator_drive(drive_id: str, day_: str = Query("0", alias="day")) -> dict[str, Any]:
        uploaded = daily_upload_for_date(day_)
        try:
            if uploaded:
                from src.dashboards.web_api.daily_operator import drive_payload
                return drive_payload(day_, str(uploaded["id"]), drive_id)
            return ops.drive(drive_id, ops_day(day_))
        except KeyError as e:
            raise HTTPException(404, f"no drive {drive_id}") from e

    # --- daily drive-log intake ---------------------------------------------------------
    # Stores uploads and immutable date partitions separately; never writes the replay bundle.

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

    @app.get("/api/intake/{iid}/actions")
    def intake_actions(iid: str) -> dict[str, Any]:
        if intake.get(iid) is None:
            raise HTTPException(404, "no such import")
        from src.dashboards.web_api.daily_agent import get_actions

        return get_actions(iid)

    @app.post("/api/intake/{iid}/actions/{action_id}/decision")
    async def intake_action_decision(iid: str, action_id: str, request: Request) -> dict[str, Any]:
        if intake.get(iid) is None:
            raise HTTPException(404, "no such import")
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("approve"), bool):
            raise HTTPException(422, "approve must be a boolean")
        if not isinstance(body.get("operator_id"), str) or not isinstance(
            body.get("reason_code"), str
        ):
            raise HTTPException(422, "operator_id and reason_code must be strings")
        comment = body.get("comment")
        if comment is not None and not isinstance(comment, str):
            raise HTTPException(422, "comment must be a string")
        from src.dashboards.web_api.daily_agent import decide_action

        try:
            return decide_action(
                iid,
                action_id,
                approve=body["approve"],
                operator_id=body["operator_id"],
                reason_code=body["reason_code"],
                comment=comment,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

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
