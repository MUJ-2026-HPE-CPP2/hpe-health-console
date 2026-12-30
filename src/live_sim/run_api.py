"""HTTP endpoints for live agent runs (`src/live_sim/run.py`)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.live_sim.run import Conflict, Diverged, LiveRuns, NotFound, NotReady, RunError
from src.live_sim.run_scores import DayScores

STATUS = {NotFound: 404, NotReady: 409, Conflict: 409, Diverged: 500}


class StepRequest(BaseModel):
    day: int = Field(ge=1, description="The day to run. The run's current day plus one.")


class ReviewRequest(BaseModel):
    drive: str
    requested_on: dt.date
    approved: bool
    operator: str = Field(min_length=1)
    reason: str = ""


def build_router(runs: LiveRuns | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/live-sim/runs")
    holder: dict[str, LiveRuns] = {} if runs is None else {"runs": runs}

    def get() -> LiveRuns:
        # Built on first use, so starting the console does not create the run folder.
        if "runs" not in holder:
            holder["runs"] = LiveRuns(scores=DayScores())
        return holder["runs"]

    def call(action: Callable[[LiveRuns], Any]) -> Any:
        try:
            return action(get())
        except RunError as exc:
            raise HTTPException(STATUS[type(exc)], str(exc)) from exc

    @router.get("")
    def list_runs() -> list[dict[str, Any]]:
        return call(lambda r: r.list())

    @router.post("", status_code=201)
    def start() -> dict[str, Any]:
        return call(lambda r: r.start())

    @router.get("/{run_id}")
    def read(run_id: str) -> dict[str, Any]:
        return call(lambda r: r.view(run_id))

    @router.post("/{run_id}/step")
    def step(run_id: str, body: StepRequest) -> dict[str, Any]:
        return call(lambda r: r.step(run_id, body.day))

    @router.post("/{run_id}/reviews")
    def review(run_id: str, body: ReviewRequest) -> dict[str, Any]:
        return call(
            lambda r: r.decide(
                run_id,
                drive_id=body.drive,
                requested_on=body.requested_on,
                approved=body.approved,
                operator_id=body.operator,
                reason_code=body.reason,
            )
        )

    return router
