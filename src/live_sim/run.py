"""Run the live simulation's fleet through the real agent, day after day.

``service.py`` judges each simulated day on its own. Here one run keeps going: the
LangGraph agent decides, its actions change the simulated fleet, and the next day starts
from that changed fleet. The deciding is done by the existing ``ReplayEngine``
(``src/simulator/replay.py``). This module gives it the live fleet and makes the run
survive a restart.

**Inputs are copied.** Starting a run copies the fleet, and stepping a day copies that
day's scores, into the run's own folder. Resetting or rescoring a day on the live page
cannot change a run that already used it.

**State is rebuilt, not saved.** The engine holds many linked objects in memory. Only the
order of events is saved (``run_store.py``): days stepped and decisions made. After a
restart a new engine repeats them, and a fingerprint is checked at every entry.

**An entry is saved after it is applied.** If the save fails, the engine in memory is
thrown away, so the saved log is always the truth.

The engine needs the hidden failure dates to make drives fail on the right day. They
never go into what the agent reads or what ``view`` returns.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from src.dashboards.web_api.frozen_score import ACTION_LABELS, _thresholds
from src.live_sim import generate
from src.live_sim.run_store import LogConflict, RunStore
from src.simulator.replay import STATE_CODES, ReplayData, ReplayEngine, ReplaySettings

SCORE_COLUMNS = ("drive_id", "date", "p_fail", "feature_confidence", "stale_telemetry_flag")
STATE_NAMES = {code: name for name, code in STATE_CODES.items()}
#: Engines kept in memory. Any other run is rebuilt from its log when asked for.
MAX_LOADED = 4

#: Actions a person approves first. Stopping writes is easy to undo, so it stays automatic.
APPROVAL_TIERS = ("migrate", "drain")

ScoreSource = Callable[[dt.date], "pl.DataFrame | None"]


class RunError(Exception):
    """Base of the errors a caller can act on."""


class NotReady(RunError):
    """The fleet is not built, or the day has no complete scores."""


class NotFound(RunError):
    """No such run, or no such review."""


class Conflict(RunError):
    """The request does not fit where the run is now."""


class Diverged(RunError):
    """Repeating the log gave a different state than when it was saved."""


def fleet_scores(day: dt.date) -> pl.DataFrame | None:
    """The scores the live page saved for `day`, or None if there are none."""
    path = generate.fleet_dir() / "scored" / f"date={day.isoformat()}.parquet"
    if not path.is_file():
        return None
    try:
        return pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError):  # still being written
        return None


def _checked_scores(day: dt.date, source: ScoreSource) -> pl.DataFrame:
    """The day's scores, only if every drive that reported has one.

    The engine reads a missing file, or a missing score, as "no risky drives". That would
    look like a quiet day, so an incomplete day is refused here."""
    frame = source(day)
    if frame is None:
        raise NotReady(f"{day.isoformat()} has no saved scores yet. Score that day first.")
    missing = [name for name in SCORE_COLUMNS if name not in frame.columns]
    if missing:
        raise NotReady(f"The scores for {day.isoformat()} lack {', '.join(missing)}.")
    frame = frame.select(SCORE_COLUMNS)
    history = generate.fleet_dir() / "history" / f"date={day.isoformat()}" / "drives.parquet"
    if not history.is_file():
        raise NotReady(f"The simulated logs for {day.isoformat()} are missing.")
    reported = set(pl.read_parquet(history, columns=["drive_id"])["drive_id"])
    scored = frame.filter(pl.col("p_fail").is_not_null() & pl.col("p_fail").is_not_nan())
    unscored = len(reported - set(scored["drive_id"]))
    if unscored:
        raise NotReady(
            f"{unscored} of {len(reported)} drives that reported on {day.isoformat()} "
            "have no score."
        )
    return frame


def _fleet_frame(meta: dict[str, Any]) -> pl.DataFrame:
    """The run's drives with their real location and their simulated failure date."""
    ids = [drive for rack in meta["racks"] for drive in rack["drives"]]
    truth = generate.read_hidden_truth()
    failures = pl.DataFrame(
        {
            "drive_id": [row["drive_id"] for row in truth],
            "failure_date": [dt.date.fromisoformat(row["failure_date"]) for row in truth],
        },
        schema={"drive_id": pl.String, "failure_date": pl.Date},
    )
    located = (
        pl.scan_parquet(generate.DRIVES_PATH)
        .filter(pl.col("drive_id").is_in(ids))
        .drop("drive_idx", "failure_date")
        .collect()
    )
    if located.height != len(ids):
        raise NotReady(f"Only {located.height} of {len(ids)} drives are in the drive catalog.")
    return (
        located.join(failures, on="drive_id", how="left")
        .sort("drive_id")
        .with_row_index("drive_idx")
        .with_columns(pl.col("drive_idx").cast(pl.Int32))
    )


def _write(frame: pl.DataFrame, path: Path) -> None:
    """Write beside the target and rename, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.write_parquet(partial, compression="zstd")
    partial.replace(path)


def state_digest(engine: ReplayEngine) -> str:
    """A fingerprint of everything the next decision depends on, plus the counts.

    Review ids are left out: the agent makes a new random id each cycle, so they differ
    after a rebuild. A review is identified by its drive and the day it was requested."""
    c = engine.counters
    state = {
        "day": engine.day_index,
        "states": engine.states.tolist(),
        "acted": {d: [str(on), tier] for d, (on, tier) in engine.acted.items()},
        "warned": {d: str(on) for d, on in engine.warned.items()},
        "resolved": sorted(engine.resolved),
        "declined": sorted(engine.declined),
        "pending": sorted(
            [p.drive_id, str(p.requested_on), p.tier, p.p_fail] for p in engine.pending.values()
        ),
        "fleet": {d: drive.state.value for d, drive in engine.sim.drives.items()},
        "draining": sorted(str(on) for on in engine.drain_started.values()),
        "counts": [c.prevented, c.warned_failure, c.surprise, c.late_failure, c.false_alarm],
        "actions": dict(c.actions),
        "reviews": dict(c.reviews),
        "blocks": dict(c.blocks),
    }
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


class _Loaded:
    """One run's engine and how much of the log it holds."""

    def __init__(self, folder: Path, settings: dict[str, Any]):
        self.scores_dir = folder / "scores"
        self.data = ReplayData(
            drives=pl.read_parquet(folder / "drives.parquet"),
            context=pl.DataFrame(
                schema={
                    "drive_id": pl.String,
                    "date": pl.Date,
                    "feature_confidence": pl.Float64,
                    "stale_telemetry_flag": pl.Boolean,
                }
            ),
            scores_dir=self.scores_dir,
            map_height=0,
            map_width=0,
            dc_labels=[],
        )
        self.engine = ReplayEngine(
            self.data,
            ReplaySettings(
                start_date=dt.date.fromisoformat(settings["start_date"]),
                end_date=dt.date.fromisoformat(settings["end_date"]),
                action_thresholds=settings["action_thresholds"],
                actions_per_day=settings["actions_per_day"],
                min_confidence_for_destructive_action=settings["min_confidence"],
                review_policy="manual",
                approval_tiers=tuple(settings["approval_tiers"]),
            ),
        )
        self.length = 0

    def step(self) -> None:
        day = self.engine.today
        assert day is not None
        path = self.scores_dir / f"date={day.isoformat()}.parquet"
        if not path.is_file():
            raise Diverged(f"This run's copy of the {day.isoformat()} scores is missing.")
        self.data.context = pl.read_parquet(
            path, columns=["drive_id", "date", "feature_confidence", "stale_telemetry_flag"]
        )
        self.engine.step()

    def pending(self, drive_id: str, requested_on: dt.date) -> str | None:
        for review_id, p in self.engine.pending.items():
            if p.drive_id == drive_id and p.requested_on == requested_on:
                return review_id
        return None

    def decide(self, payload: dict[str, Any]) -> None:
        requested = dt.date.fromisoformat(payload["requested_on"])
        review_id = self.pending(payload["drive_id"], requested)
        if review_id is None:
            raise Diverged(f"No review for {payload['drive_id']} from {requested} to decide.")
        self.engine.decide_review(
            review_id,
            approved=payload["approved"],
            operator_id=payload["operator_id"],
            reason_code=payload["reason_code"],
        )

    def apply(self, kind: str, payload: dict[str, Any]) -> None:
        self.step() if kind == "step" else self.decide(payload)
        self.length += 1


class LiveRuns:
    """Start, step, decide and read runs. Safe to call from several threads."""

    def __init__(self, root: Path | None = None, *, scores: ScoreSource = fleet_scores):
        self.root = root or generate.live_root() / "runs"
        self.store = RunStore(self.root / "runs.sqlite")
        self.scores = scores
        self._loaded: OrderedDict[str, _Loaded] = OrderedDict()
        self._lock = threading.RLock()

    # --- lifecycle ---------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            for run_id in list(self._loaded):
                self._drop(run_id)

    def _drop(self, run_id: str) -> None:
        loaded = self._loaded.pop(run_id, None)
        if loaded is not None:
            loaded.engine.close()

    def _get(self, run_id: str) -> _Loaded:
        """The run in memory, rebuilt from its log when it is absent or out of date."""
        settings = self.store.settings(run_id)
        if settings is None:
            raise NotFound(f"There is no run {run_id}.")
        loaded = self._loaded.get(run_id)
        if loaded is not None and loaded.length == self.store.length(run_id):
            self._loaded.move_to_end(run_id)
            return loaded
        self._drop(run_id)
        loaded = _Loaded(self.root / run_id, settings)
        try:
            for entry in self.store.entries(run_id):
                loaded.apply(entry["kind"], entry["payload"])
                if state_digest(loaded.engine) != entry["digest"]:
                    raise Diverged(
                        f"Run {run_id} does not replay the same way at entry {entry['seq']} "
                        f"({entry['kind']}). The agent's code or the run's files changed."
                    )
        except BaseException:
            loaded.engine.close()
            raise
        self._loaded[run_id] = loaded
        while len(self._loaded) > MAX_LOADED:
            self._drop(next(iter(self._loaded)))
        return loaded

    def _commit(self, run_id: str, loaded: _Loaded, kind: str, payload: dict[str, Any]) -> None:
        try:
            seq = loaded.length
            loaded.apply(kind, payload)
            self.store.append(run_id, seq, kind, payload, state_digest(loaded.engine))
        except LogConflict as exc:
            self._drop(run_id)
            raise Conflict("Another request changed this run first. Read it again.") from exc
        except BaseException:
            self._drop(run_id)  # memory may be ahead of the log, and the log is the truth
            raise

    # --- actions -------------------------------------------------------------------

    def start(self) -> dict[str, Any]:
        meta = generate.read_meta()
        if meta is None or not (generate.fleet_dir() / "hidden_truth.json").is_file():
            raise NotReady("The one-site fleet is still being built.")
        thresholds, min_confidence, per_day = _thresholds()
        days = generate.simulated_days()
        run_id = uuid.uuid4().hex[:12]
        _write(_fleet_frame(meta), self.root / run_id / "drives.parquet")
        self.store.create(
            run_id,
            {
                "start_date": days[0].isoformat(),
                "end_date": days[-1].isoformat(),
                "site": meta["site"],
                "action_thresholds": thresholds,
                "min_confidence": min_confidence,
                "actions_per_day": per_day,
                "approval_tiers": list(APPROVAL_TIERS),
            },
        )
        return self.view(run_id)

    def step(self, run_id: str, day: int) -> dict[str, Any]:
        """Run simulated day `day` (1 is the first). Asking again for a day that is already
        done changes nothing, so a double click or a retry is safe."""
        date = self._next_date(run_id, day)
        if date is None:
            return self.view(run_id)
        # Scoring a new day takes seconds, so it runs before the lock is taken: other
        # requests can still read their runs.
        frame = _checked_scores(date, self.scores)
        with self._lock:
            if self._next_date(run_id, day) is None:  # another request ran it meanwhile
                return self.view(run_id)
            loaded = self._get(run_id)
            _write(frame, loaded.scores_dir / f"date={date.isoformat()}.parquet")
            self._commit(run_id, loaded, "step", {"day": day})
            return self.view(run_id)

    def _next_date(self, run_id: str, day: int) -> dt.date | None:
        """The date of `day` if it is the run's next day, or None if it is already done."""
        with self._lock:
            engine = self._get(run_id).engine
            done = engine.day_index
            if day < 1 or day > len(engine.dates):
                raise Conflict(f"Day {day} is outside this run.")
            if day <= done:
                return None
            if day != done + 1:
                raise Conflict(f"The next day is {done + 1}, not {day}.")
            return engine.dates[done]

    def decide(
        self,
        run_id: str,
        *,
        drive_id: str,
        requested_on: dt.date,
        approved: bool,
        operator_id: str,
        reason_code: str = "",
    ) -> dict[str, Any]:
        """Approve or reject a waiting action. Repeating the same decision changes nothing;
        reversing one that was already carried out is refused."""
        with self._lock:
            loaded = self._get(run_id)
            if loaded.pending(drive_id, requested_on) is None:
                for entry in self.store.entries(run_id):
                    p = entry["payload"]
                    if (
                        entry["kind"] == "decide"
                        and p["drive_id"] == drive_id
                        and p["requested_on"] == requested_on.isoformat()
                    ):
                        if p["approved"] == approved:
                            return self.view(run_id)
                        was = "approved" if p["approved"] else "rejected"
                        raise Conflict(f"The action on {drive_id} was already {was}.")
                raise NotFound(f"No action on {drive_id} from {requested_on} is waiting.")
            self._commit(
                run_id,
                loaded,
                "decide",
                {
                    "drive_id": drive_id,
                    "requested_on": requested_on.isoformat(),
                    "approved": approved,
                    "operator_id": operator_id,
                    "reason_code": reason_code,
                },
            )
            return self.view(run_id)

    # --- reading ----------------------------------------------------------------------

    def view(self, run_id: str) -> dict[str, Any]:
        """What a page may show: only what has happened up to the run's current day."""
        with self._lock:
            engine = self._get(run_id).engine
            done = engine.day_index
            drives = []
            for drive_id, idx in engine.drive_idx.items():
                state = STATE_NAMES[int(engine.states[idx])]
                if state == "healthy":
                    continue
                acted = engine.acted.get(drive_id)
                drives.append(
                    {
                        "drive": drive_id,
                        "state": state,
                        "action": ACTION_LABELS[acted[1]] if acted else None,
                        "acted_on": acted[0].isoformat() if acted else None,
                    }
                )
            kpis = engine.history[-1].kpis if engine.history else None
            return {
                "run_id": run_id,
                "phase": "done" if engine.done else "running",
                "day": done,
                "days": len(engine.dates),
                "date": engine.dates[done - 1].isoformat() if done else None,
                "drives": drives,
                "reviews": [
                    {
                        "drive": p.drive_id,
                        "requested_on": p.requested_on.isoformat(),
                        "action": ACTION_LABELS.get(p.tier, p.tier),
                        "p_fail": p.p_fail,
                        "rules": p.rules,
                    }
                    for p in engine.pending.values()
                ],
                "events": [
                    {
                        "date": e["date"].isoformat(),
                        "kind": e["kind"],
                        "drive": e["drive_id"],
                        "action": ACTION_LABELS.get(e["tier"]) if e["tier"] else None,
                        "p_fail": e["p_fail"],
                        "lead_days": e["lead_days"],
                        "rules": e["rules"],
                        "detail": e["detail"],
                    }
                    for result in engine.history
                    for e in result.events
                ],
                # Acted drives that have not failed are neither right nor wrong yet: the
                # model predicts 30 days ahead and the run ends before that.
                "results": None
                if kpis is None
                else {
                    "failures": kpis["failures"],
                    "prevented": kpis["prevented"],
                    "not_prevented": kpis["failures"] - kpis["prevented"],
                    # Part of not_prevented: the agent asked, and nobody answered in time.
                    "failed_while_waiting": kpis["reviews_expired"],
                    "acted_outcome_unknown": kpis["in_service_acted"],
                    "waiting_for_capacity": kpis["deferred"],
                },
            }

    def list(self) -> list[dict[str, Any]]:
        return self.store.runs()
