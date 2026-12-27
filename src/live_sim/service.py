"""Serve the live simulation without writing the Q3 replay or the upload history.

Scoring uses the frozen model on this one-site fleet only. A full fleet day is
too slow to pretend it finishes at once, so Run pipeline scores these racks and
then reveals each drive's real score in rack order.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path
from typing import Any

import polars as pl

from src.dashboards.web_api.frozen_score import (
    HISTORY_WINDOW_DAYS,
    model_feature_names,
    score_day,
)
from src.guardrails.adapter import build_guardrail_evaluator
from src.guardrails.operational_state import InMemoryOperationalState
from src.live_sim.generate import (
    ANCHOR,
    HORIZON_DAYS,
    VERSION,
    build_fleet,
    day_label,
    fleet_dir,
    log_rows,
    read_hidden_truth,
    read_meta,
    simulated_days,
)

log = logging.getLogger(__name__)

PROTECTIVE = ("Stop writes", "Move data", "Retire drive")
TIER_BY_LABEL = {
    "No action": "monitor",
    "Watch": "warn",
    "Stop writes": "cordon",
    "Move data": "migrate",
    "Retire drive": "drain",
}
REVEAL_BATCH = 8
REVEAL_PAUSE_S = 0.45
SCORING_SCOPE = (
    "One site, 18 racks. These are the frozen model's scores for this fleet, "
    "shown drive by drive after the run finishes. The full fleet is not scored here."
)

_fleet_lock = threading.Lock()
_job_lock = threading.Lock()
_fleet_state: dict[str, Any] = {"status": "idle", "error": None}
_jobs: dict[str, dict[str, Any]] = {}
_worker: threading.Thread | None = None


def _root() -> Path:
    return fleet_dir()


def _complete(root: Path | None = None) -> bool:
    folder = root or _root()
    meta = read_meta(folder)
    if meta is None:
        return False
    last = simulated_days()[-1]
    return (
        (folder / "hidden_truth.json").is_file()
        and (folder / "history" / f"date={ANCHOR.isoformat()}" / "drives.parquet").is_file()
        and (folder / "history" / f"date={last.isoformat()}" / "drives.parquet").is_file()
    )


def _build_worker() -> None:
    try:
        build_fleet(_root())
        with _fleet_lock:
            _fleet_state["status"] = "ready"
            _fleet_state["error"] = None
    except Exception as exc:
        log.exception("live simulation fleet was not built")
        with _fleet_lock:
            _fleet_state["status"] = "failed"
            _fleet_state["error"] = str(exc)


def ensure_fleet() -> None:
    if _complete():
        with _fleet_lock:
            _fleet_state["status"] = "ready"
            _fleet_state["error"] = None
        return
    with _fleet_lock:
        if _fleet_state["status"] in ("building", "failed"):
            return
        _fleet_state["status"] = "building"
        _fleet_state["error"] = None
        threading.Thread(target=_build_worker, name="live-sim-fleet", daemon=True).start()


def _check_payload(meta: dict[str, Any] | None) -> dict[str, Any]:
    empty = {
        "ready": False,
        "caught": None,
        "missed": None,
        "prevented": None,
        "false_alarms": None,
        "reason": "Shown after 30 simulated days.",
    }
    if meta is None:
        return empty
    return hidden_failure_check(_root(), meta) or empty


def meta() -> dict[str, Any]:
    ensure_fleet()
    stored = read_meta()
    if stored is None or not _complete():
        with _fleet_lock:
            status = _fleet_state["status"]
            error = _fleet_state["error"]
        if status == "failed":
            return {
                "ready": False,
                "message": error or "The one-site fleet could not be built.",
            }
        return {
            "ready": False,
            "message": "Building the one-site fleet from the real 30 Sep 2026 logs.",
        }
    public = {key: value for key, value in stored.items() if key != "order"}
    public["feature_columns"] = len(model_feature_names())
    public["feature_window_days"] = HISTORY_WINDOW_DAYS
    public["default_day"] = 3
    public["scoring_scope"] = SCORING_SCOPE
    public["check"] = _check_payload(stored)
    public["version"] = VERSION
    return public


def _day_from_index(index: int, meta_doc: dict[str, Any]) -> dt.date:
    for item in meta_doc["days"]:
        if int(item["index"]) == index:
            return dt.date.fromisoformat(item["date"])
    raise KeyError(index)


def logs(day_index: int) -> dict[str, Any] | None:
    stored = read_meta()
    if stored is None or not _complete():
        return None
    try:
        day = _day_from_index(day_index, stored)
    except KeyError:
        return None
    item = next(row for row in stored["days"] if int(row["index"]) == day_index)
    return {
        "ready": True,
        "day": day_index,
        "date": day.isoformat(),
        "label": item["label"],
        "site": stored["site"],
        "rows": log_rows(day, stored),
    }


def _scored_path(day: dt.date) -> Path:
    return _root() / "scored" / f"date={day.isoformat()}.parquet"


def _watch_path() -> Path:
    return _root() / "scored" / "watch.json"


def day_hidden_check(day: dt.date, root: Path | None = None) -> dict[str, Any] | None:
    """Compare one scored day with hidden failures that happen after that day."""
    folder = (root or _root()) / "scored"
    path = folder / f"date={day.isoformat()}.parquet"
    watch_file = folder / "watch.json"
    if not path.is_file() or not watch_file.is_file():
        return None
    frame = pl.read_parquet(path)
    watch = float(json.loads(watch_file.read_text())["watch_line"])
    truth = {
        row["drive_id"]: dt.date.fromisoformat(row["failure_date"])
        for row in read_hidden_truth(root or _root())
    }
    caught = missed = prevented = 0
    considered = 0
    for drive_id, failure in truth.items():
        if day >= failure:
            continue
        considered += 1
        match = frame.filter(pl.col("drive_id") == drive_id)
        if match.is_empty():
            missed += 1
            continue
        risk = match["p_fail"][0]
        action = match["action"][0] if "action" in match.columns else None
        saw_risk = risk is not None and float(risk) >= watch
        if saw_risk:
            caught += 1
            if action in PROTECTIVE:
                prevented += 1
        else:
            missed += 1
    protected: set[str] = set()
    if "action" in frame.columns:
        acted = frame.filter(pl.col("action").is_in(list(PROTECTIVE)))
        protected.update(drive for drive in acted["drive_id"].to_list() if drive not in truth)
    return {
        "ready": True,
        "caught": caught,
        "missed": missed,
        "prevented": prevented,
        "false_alarms": len(protected),
        "hidden_failures": considered,
        "reason": (
            "This day's scores compared with hidden failures that happen later. "
            "Nothing was sent to hardware."
        ),
    }


def hidden_failure_check(root: Path, meta_doc: dict[str, Any]) -> dict[str, Any] | None:
    """Compare scored days with the hidden file. Empty until all 30 days are scored."""
    folder = root / "scored"
    found: dict[dt.date, pl.DataFrame] = {}
    for day in simulated_days():
        path = folder / f"date={day.isoformat()}.parquet"
        if path.is_file():
            found[day] = pl.read_parquet(path)
    if len(found) < HORIZON_DAYS:
        return {
            "ready": False,
            "caught": None,
            "missed": None,
            "prevented": None,
            "false_alarms": None,
            "days_scored": len(found),
            "reason": "Shown after 30 simulated days.",
        }
    watch_file = folder / "watch.json"
    if not watch_file.is_file():
        return None
    watch = float(json.loads(watch_file.read_text())["watch_line"])
    truth = {
        row["drive_id"]: dt.date.fromisoformat(row["failure_date"])
        for row in read_hidden_truth(root)
    }
    caught = 0
    missed = 0
    prevented = 0
    protected: set[str] = set()
    for drive_id, failure in truth.items():
        saw_risk = False
        saw_action = False
        for day, frame in found.items():
            if day >= failure or "drive_id" not in frame.columns:
                continue
            match = frame.filter(pl.col("drive_id") == drive_id)
            if match.is_empty():
                continue
            risk = match["p_fail"][0]
            action = match["action"][0] if "action" in match.columns else None
            if risk is not None and float(risk) >= watch:
                saw_risk = True
            if action in PROTECTIVE:
                saw_action = True
        if saw_risk:
            caught += 1
            if saw_action:
                prevented += 1
        else:
            missed += 1
    for frame in found.values():
        if "action" not in frame.columns:
            continue
        acted = frame.filter(pl.col("action").is_in(list(PROTECTIVE)))
        protected.update(drive for drive in acted["drive_id"].to_list() if drive not in truth)
    del meta_doc
    return {
        "ready": True,
        "caught": caught,
        "missed": missed,
        "prevented": prevented,
        "false_alarms": len(protected),
        "days_scored": len(found),
        "reason": (
            "Compared with the hidden failure file for this one-site fleet. "
            "Nothing was sent to hardware."
        ),
    }


def _rack_of(meta_doc: dict[str, Any]) -> dict[str, str]:
    found = {}
    for rack in meta_doc["racks"]:
        label = f"{int(rack['rack']):02d}"
        for drive_id in rack["drives"]:
            found[drive_id] = label
    return found


def _score_rows(frame: pl.DataFrame, meta_doc: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {row["drive_id"]: row for row in frame.iter_rows(named=True)}
    rows = []
    for drive_id in meta_doc["order"]:
        source = by_id.get(drive_id)
        if source is None or source.get("p_fail") is None:
            continue
        rows.append(
            {
                "drive": drive_id,
                "site": meta_doc["site"],
                "p_fail": float(source["p_fail"]),
                "status": "scored",
            }
        )
    return rows


def _actions(frame: pl.DataFrame, meta_doc: dict[str, Any], per_day: int) -> list[dict[str, Any]]:
    racks = _rack_of(meta_doc)
    candidates = [
        row
        for row in frame.iter_rows(named=True)
        if row.get("action") not in (None, "No action") and row.get("p_fail") is not None
    ]
    candidates.sort(key=lambda row: float(row["p_fail"]), reverse=True)
    evaluator = build_guardrail_evaluator(
        operational_state=InMemoryOperationalState(),
        max_actions_per_hour=per_day,
    )
    actions = []
    for row in candidates:
        tier = TIER_BY_LABEL.get(str(row["action"]))
        guardrail = "Not evaluated"
        blocked = False
        if tier is not None:
            maturity = str(row.get("feature_maturity") or "MATURE")
            if maturity not in ("WARMUP", "MATURE", "STALE", "DECOMMISSIONED"):
                maturity = "MATURE"
            result = evaluator(
                {
                    "action_id": f"live-{row['drive_id']}",
                    "drive_id": row["drive_id"],
                    "proposed_action": tier,
                    "p_fail": float(row["p_fail"]),
                    "feature_confidence": float(row.get("feature_confidence") or 0.0),
                    "feature_maturity": maturity,
                    "stale_telemetry": bool(row.get("stale_telemetry_flag") or False),
                }
            )
            violations = result.get("violations") or []
            blocked = not result.get("passed", False)
            guardrail = violations[0]["message"] if violations else "Passed"
        status = "Human review" if blocked else (row.get("approval_status") or "Not required")
        actions.append(
            {
                "drive": row["drive_id"],
                "rack": racks.get(row["drive_id"], ""),
                "p_fail": float(row["p_fail"]),
                "action": row["action"],
                "guardrail": guardrail,
                "status": status,
            }
        )
    return actions


def _job_view(
    job: dict[str, Any] | None, day_index: int, meta_doc: dict[str, Any]
) -> dict[str, Any]:
    day = _day_from_index(day_index, meta_doc)
    base = {
        "ready": True,
        "phase": "idle",
        "day": day_index,
        "date": day.isoformat(),
        "label": day_label(day_index, day),
        "message": "This day's SMART logs are ready.",
        "rows": [],
        "actions": [],
        "revealed": 0,
        "total": 0,
        "pending_drive": None,
        "error": None,
        "watch_line": None,
        "scorer": None,
        "scoring_scope": SCORING_SCOPE,
        "check": _check_payload(meta_doc),
    }
    if job is None:
        return base
    revealed = int(job.get("revealed") or 0)
    rows = list(job.get("rows") or [])
    pending = rows[revealed] if revealed < len(rows) else None
    base.update(
        {
            "phase": job.get("phase") or "idle",
            "message": job.get("message") or base["message"],
            "rows": rows[:revealed],
            "actions": (
                list(job.get("actions") or [])
                if job.get("phase") == "done"
                else list(job.get("pending_actions") or [])
                if job.get("phase") == "scoring"
                else []
            ),
            "revealed": revealed,
            "total": len(rows),
            "pending_drive": None
            if pending is None
            else {"drive": pending["drive"], "site": pending["site"]},
            "error": job.get("error"),
            "watch_line": job.get("watch_line"),
            "scorer": job.get("scorer"),
        }
    )
    if base["phase"] == "done":
        base["day_check"] = day_hidden_check(day)
    else:
        base["day_check"] = None
    return base


def _actions_path(day: dt.date) -> Path:
    return _root() / "scored" / f"date={day.isoformat()}.actions.json"


def _finished_job(day_index: int, meta_doc: dict[str, Any]) -> dict[str, Any] | None:
    day = _day_from_index(day_index, meta_doc)
    path = _scored_path(day)
    if not path.is_file():
        return None
    frame = pl.read_parquet(path)
    watch = None
    per_day = 120
    scorer = "frozen_runs/stack_chrono_h30_seed0"
    if _watch_path().is_file():
        saved = json.loads(_watch_path().read_text())
        watch = float(saved["watch_line"]) if saved.get("watch_line") is not None else None
        per_day = int(saved.get("actions_per_day") or 120)
        scorer = saved.get("scorer") or scorer
    actions_file = _actions_path(day)
    if actions_file.is_file():
        actions = json.loads(actions_file.read_text())
    else:
        actions = _actions(frame, meta_doc, per_day)
        actions_file.write_text(json.dumps(actions))
    rows = _score_rows(frame, meta_doc)
    return {
        "phase": "done",
        "token": 0,
        "message": "Scoring finished for this one-site fleet.",
        "rows": rows,
        "revealed": len(rows),
        "actions": actions,
        "watch_line": watch,
        "scorer": scorer,
        "error": None,
    }


def status(day_index: int) -> dict[str, Any]:
    stored = read_meta()
    if stored is None or not _complete():
        return {
            "ready": False,
            "phase": "idle",
            "message": "The one-site fleet is still being built.",
        }
    with _job_lock:
        job = _jobs.get(str(day_index))
    if job is None:
        job = _finished_job(day_index, stored)
    return _job_view(job, day_index, stored)


def _reveal(day_index: int, token: int) -> None:
    while True:
        with _job_lock:
            job = _jobs.get(str(day_index))
            if job is None or job.get("token") != token or job.get("phase") != "scoring":
                return
            shown = int(job["revealed"])
            total = len(job["rows"])
            if shown >= total:
                job["phase"] = "done"
                job["message"] = "Scoring finished for this one-site fleet."
                job["actions"] = job.get("pending_actions") or []
                return
            job["revealed"] = min(total, shown + REVEAL_BATCH)
        threading.Event().wait(REVEAL_PAUSE_S)


def _score_worker(day_index: int, token: int) -> None:
    global _worker
    stored = read_meta()
    if stored is None:
        return
    try:
        day = _day_from_index(day_index, stored)
        with _job_lock:
            job = _jobs.get(str(day_index))
            if job is None or job.get("token") != token:
                return
            job["phase"] = "features"
            job["message"] = "Building features from this fleet's last 30 days."
        scored, info = score_day(
            day, history_root=_root() / "history", include_recorded=False
        )
        with _job_lock:
            job = _jobs.get(str(day_index))
            if job is None or job.get("token") != token:
                return
        folder = _root() / "scored"
        folder.mkdir(parents=True, exist_ok=True)
        scored.write_parquet(_scored_path(day), compression="zstd")
        watch_payload = {
            "watch_line": info.get("watch_line"),
            "actions_per_day": info.get("actions_per_day") or 120,
            "scorer": info.get("scorer"),
        }
        _watch_path().write_text(json.dumps(watch_payload))
        rows = _score_rows(scored, stored)
        actions = _actions(scored, stored, int(watch_payload["actions_per_day"]))
        _actions_path(day).write_text(json.dumps(actions))
        with _job_lock:
            job = _jobs.get(str(day_index))
            if job is None or job.get("token") != token:
                for stale in (_scored_path(day), _actions_path(day)):
                    if stale.is_file():
                        stale.unlink()
                return
            job["rows"] = rows
            job["pending_actions"] = actions
            job["revealed"] = 0
            job["watch_line"] = info.get("watch_line")
            job["scorer"] = info.get("scorer")
            job["phase"] = "scoring"
            job["message"] = "Collected SMART logs are being scored."
            job["error"] = None
        _reveal(day_index, token)
    except Exception as exc:
        log.exception("live simulation scoring failed")
        with _job_lock:
            job = _jobs.get(str(day_index))
            if job is not None and job.get("token") == token:
                job["phase"] = "failed"
                job["error"] = str(exc)
                job["message"] = "Scoring did not finish."
    finally:
        with _job_lock:
            global_worker = _worker
            if global_worker is threading.current_thread():
                _worker = None


def start(day_index: int) -> dict[str, Any]:
    global _worker
    stored = read_meta()
    if stored is None or not _complete():
        return {
            "ready": False,
            "phase": "idle",
            "message": "The one-site fleet is still being built.",
        }
    with _job_lock:
        current = _jobs.get(str(day_index))
        if current is None:
            finished = _finished_job(day_index, stored)
            if finished is not None:
                _jobs[str(day_index)] = finished
                current = finished
        if current and current.get("phase") in ("features", "scoring", "done"):
            view = _job_view(current, day_index, stored)
        elif _worker is not None and _worker.is_alive():
            active = next(
                (
                    _job_view(job, int(key), stored)
                    for key, job in _jobs.items()
                    if job.get("phase") in ("features", "scoring")
                ),
                None,
            )
            return active or {
                "ready": True,
                "phase": "failed",
                "error": "Another day is still scoring.",
                "message": "Another day is still scoring.",
            }
        else:
            token = int(current["token"]) + 1 if current else 1
            _jobs[str(day_index)] = {
                "phase": "features",
                "token": token,
                "message": "Building features from this fleet's last 30 days.",
                "rows": [],
                "actions": [],
                "pending_actions": [],
                "revealed": 0,
                "watch_line": None,
                "scorer": None,
                "error": None,
            }
            _worker = threading.Thread(
                target=_score_worker, args=(day_index, token), name="live-sim-score", daemon=True
            )
            _worker.start()
            view = _job_view(_jobs[str(day_index)], day_index, stored)
    return view


def reset(day_index: int) -> dict[str, Any]:
    stored = read_meta()
    if stored is None or not _complete():
        return {
            "ready": False,
            "phase": "idle",
            "message": "The one-site fleet is still being built.",
        }
    day = _day_from_index(day_index, stored)
    with _job_lock:
        current = _jobs.get(str(day_index))
        token = int(current["token"]) + 1 if current else 1
        _jobs[str(day_index)] = {
            "phase": "idle",
            "token": token,
            "message": "This day's SMART logs are ready.",
            "rows": [],
            "actions": [],
            "pending_actions": [],
            "revealed": 0,
            "watch_line": None,
            "scorer": None,
            "error": None,
        }
    for path in (_scored_path(day), _actions_path(day)):
        if path.is_file():
            path.unlink()
    return _job_view(_jobs[str(day_index)], day_index, stored)


