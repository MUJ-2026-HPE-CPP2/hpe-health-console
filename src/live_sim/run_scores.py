"""Scores for a live agent run, made when a day has none yet.

The live page saves scores only for the days someone started there. A run needs every day,
so a missing one is scored here with the same frozen model and kept for later runs. The
files go under ``runs/scores/``. The live page's own ``scored/`` folder is only read,
because its hidden-failure check counts the days in it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import threading
from pathlib import Path

import polars as pl

from src.dashboards.web_api.frozen_score import score_day
from src.live_sim import generate
from src.live_sim.run import NotReady, _write, fleet_scores

log = logging.getLogger(__name__)


class DayScores:
    """Callable for `LiveRuns(scores=...)`. Scores one day at a time."""

    def __init__(self, root: Path | None = None):
        self.root = root or generate.live_root() / "runs" / "scores"
        self._lock = threading.Lock()

    def _path(self, day: dt.date) -> Path:
        """Named after the day's logs, so a rebuilt fleet does not reuse old scores."""
        logs = generate.fleet_dir() / "history" / f"date={day.isoformat()}" / "drives.parquet"
        if not logs.is_file():
            raise NotReady(f"The simulated logs for {day.isoformat()} are missing.")
        version = hashlib.sha256(logs.read_bytes()).hexdigest()[:12]
        return self.root / f"{day.isoformat()}-{version}.parquet"

    def __call__(self, day: dt.date) -> pl.DataFrame:
        saved = fleet_scores(day)
        if saved is not None:
            return saved
        path = self._path(day)
        with self._lock:
            if path.is_file():
                return pl.read_parquet(path)
            try:
                frame, _ = score_day(
                    day, history_root=generate.fleet_dir() / "history", include_recorded=False
                )
            except Exception as exc:
                log.exception("live run scoring failed for %s", day)
                raise NotReady(f"{day.isoformat()} could not be scored: {exc}") from exc
            _write(frame, path)
            return frame
