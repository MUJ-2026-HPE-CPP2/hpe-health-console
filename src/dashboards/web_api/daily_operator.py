"""Operator-console projections for scored daily CSV uploads.

Daily upload data is read from data/intake and data/drive_history. The Q3 replay
bundle is never modified. Payloads intentionally match the existing operator API.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import polars as pl

from src.dashboards.web_api import intake

ACTION_LABELS = {
    "warn": "Watch",
    "cordon": "Stop writes",
    "migrate": "Move data",
    "drain": "Retire drive",
}
STATUS_LABELS = {
    "pending_approval": "Pending",
    "simulated": "Done",
    "rejected": "Declined",
    "blocked": "Blocked",
    "not_executed": "Not executed",
    "awaiting_prior_approval": "Pending prior approval",
}
SMART_COLS = {
    "smart_5_raw": "reallocated_sectors",
    "smart_197_raw": "pending_sectors",
    "smart_198_raw": "offline_uncorrectable",
    "smart_187_raw": "reported_uncorrectable",
    "smart_9_raw": "power_on_hours",
    "smart_188_raw": "command_timeout",
    "smart_196_raw": "reallocation_events",
}


def imports_by_date() -> dict[str, dict[str, Any]]:
    """Accepted upload indexed by date; prefer the original non-duplicate import."""
    found: dict[str, dict[str, Any]] = {}
    for item in intake.list_imports():
        if not item.get("accepted") or not item.get("date"):
            continue
        day = str(item["date"])
        current = found.get(day)
        if current is None or (current.get("drive_history") or {}).get("status") == "duplicate":
            detail = intake.get(str(item["id"]))
            if detail:
                found[day] = detail
    return found


def available_upload_dates() -> list[str]:
    return sorted(imports_by_date())


def _number(value: Any) -> int | float | None:
    if value is None:
        return None
    try:
        number = float(value)
        return int(number) if number.is_integer() else round(number, 6)
    except (TypeError, ValueError):
        return None


def _frames(iid: str) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    folder = Path("data/intake") / iid
    detail = intake.get(iid) or {}
    logs_path = folder / "logs.parquet"
    scores_path = folder / "scores.parquet"
    logs = pl.read_parquet(logs_path) if logs_path.is_file() else pl.DataFrame()
    scores = pl.read_parquet(scores_path) if scores_path.is_file() else pl.DataFrame()
    if logs.height and "drive_id" in logs.columns:
        logs = logs.with_columns(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
        )
    if scores.height and "drive_id" in scores.columns:
        scores = scores.with_columns(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
        )
    return logs, scores, detail


def _records(iid: str) -> list[dict[str, Any]]:
    from src.dashboards.web_api.daily_agent import get_actions
    payload = get_actions(iid) or {}
    return payload.get("actions", [])


def _joined(iid: str) -> tuple[pl.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    logs, scores, detail = _frames(iid)
    if logs.height and scores.height and "drive_id" in scores.columns:
        selected = [
            c
            for c in (
                "drive_id", "p_fail", "feature_confidence",
                "feature_maturity", "stale_telemetry_flag",
            )
            if c in scores.columns
        ]
        logs = logs.join(scores.select(selected), on="drive_id", how="left")
    actions = _records(iid)
    return logs, detail, actions


def _site_name(row: dict[str, Any]) -> str:
    for key in ("datacenter", "cluster_id", "vault_id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return "unplaced"


def _action_rows(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for a in actions:
        tier = str(a.get("action_tier") or a.get("proposed_tier") or "warn")
        rows.append({
            "drive_id": a.get("drive_id"),
            "site": a.get("site") or "unplaced",
            "model": a.get("model") or a.get("drive_model"),
            "risk": _number(a.get("risk")),
            "kind": tier,
            "action": a.get("action") or ACTION_LABELS.get(tier, "Watch"),
            "status": STATUS_LABELS.get(str(a.get("status")), str(a.get("status") or "Unknown")),
            "hold_reason": a.get("rationale"),
            "requested": a.get("date"),
            "approval_required": bool(a.get("approval_required")),
            "action_id": a.get("action_id"),
        })
    order = {"pending_approval": 0, "drain": 1, "migrate": 2, "cordon": 3, "warn": 4}
    rows.sort(key=lambda r: (order.get(r["kind"], 9), -(r["risk"] or -1)))
    return rows


def day_payload(day: str, iid: str) -> dict[str, Any]:
    logs, detail, actions = _joined(iid)
    rows = logs.to_dicts() if logs.height else []
    scored = bool(logs.height and "p_fail" in logs.columns)
    risk_values = [float(r["p_fail"]) for r in rows if r.get("p_fail") is not None]
    scoring = detail.get("scoring") or {}
    watch = float(scoring.get("watch_line") or 1.1)
    at_risk = sum(value >= watch for value in risk_values)
    action_rows = _action_rows(actions)
    approvals = [
        r for r in action_rows
        if r.get("approval_required") or r.get("status") == "Pending"
    ]
    sites_map: dict[str, dict[str, int]] = {}
    for r in rows:
        site = _site_name(r)
        bucket = sites_map.setdefault(site, {"drive_logs": 0, "at_risk": 0, "scored": 0})
        bucket["drive_logs"] += 1
        if r.get("p_fail") is not None:
            bucket["scored"] += 1
            if float(r["p_fail"]) >= watch:
                bucket["at_risk"] += 1
    sites = [
        {"site": name, **counts, "share": counts["at_risk"] / max(at_risk, 1)}
        for name, counts in sites_map.items()
    ]
    sites.sort(key=lambda r: (-r["at_risk"], r["site"]))
    date_label = dt.date.fromisoformat(day)
    drive_logs = int(detail.get("drive_logs") or logs.height)
    score_status = scoring.get("status", "not_scored")
    kpis = {
        "drive_logs": drive_logs,
        "healthy": max(0, len(risk_values) - at_risk),
        "at_risk": at_risk,
        "actions": len(action_rows),
        "watch": sum(r["kind"] == "warn" for r in action_rows),
        "stop_writes": sum(r["kind"] == "cordon" for r in action_rows),
        "move_data": sum(r["kind"] == "migrate" for r in action_rows),
        "retire": sum(r["kind"] == "drain" for r in action_rows),
        "protective": sum(r["kind"] in ("cordon", "migrate", "drain") for r in action_rows),
        "pending_approval": len(approvals),
        "queued_tomorrow": 0,
    }
    samples = []
    for r in sorted(rows, key=lambda x: float(x.get("p_fail") or -1), reverse=True)[:8]:
        item = {
            "drive_id": r.get("drive_id"),
            "site": _site_name(r),
            "model": r.get("drive_model"),
            "risk": _number(r.get("p_fail")),
        }
        for source, target in SMART_COLS.items():
            if source in r:
                item[target] = _number(r.get(source))
        samples.append(item)
    return {
        "index": None,
        "date": day,
        "source": "daily_upload",
        "upload_id": iid,
        "scoring_status": score_status,
        "scoring_reason": scoring.get("reason"),
        "kpis": kpis,
        "approvals": approvals,
        "sites": sites,
        "queue": action_rows,
        "drive_logs_sample": samples,
        "outcomes": {
            "failures": 0, "prevented": 0, "no_warning": 0,
            "late_failures": 0, "warned_failures": 0, "false_alarms": 0,
        },
        "scores_available": scored,
        "simulation_only": True,
    }


def logs_payload(
    day: str, iid: str, q: str = "", site: str = "", risk: str = "",
    page: int = 1, size: int = 50, sort: str = "risk",
) -> dict[str, Any]:
    logs, detail, _ = _joined(iid)
    if not logs.height:
        return {
            "date": day, "total": 0, "rows": [], "page": page,
            "size": size, "scores_available": False,
        }
    if q.strip():
        logs = logs.filter(pl.col("drive_id").str.contains(q.strip(), literal=True))
    if site:
        logs = logs.filter(pl.col("datacenter").cast(pl.String) == site)
    scoring = detail.get("scoring") or {}
    watch = float(scoring.get("watch_line") or 1.1)
    if "p_fail" in logs.columns:
        if risk == "at_risk":
            logs = logs.filter(pl.col("p_fail") >= watch)
        elif risk == "healthy":
            logs = logs.filter(pl.col("p_fail") < watch)
        if sort == "drive":
            logs = logs.sort("drive_id")
        else:
            logs = logs.sort("p_fail", descending=True, nulls_last=True)
    total = logs.height
    page, size = max(1, page), max(1, min(size, 200))
    result = []
    for row in logs.slice((page - 1) * size, size).to_dicts():
        item = {
            "drive_id": row.get("drive_id"),
            "site": _site_name(row),
            "model": row.get("drive_model"),
            "risk": _number(row.get("p_fail")),
            "feature_confidence": _number(row.get("feature_confidence")),
            "feature_maturity": row.get("feature_maturity"),
            "stale_telemetry": row.get("stale_telemetry_flag"),
        }
        for source, target in SMART_COLS.items():
            if source in row:
                item[target] = _number(row.get(source))
        result.append(item)
    return {
        "date": day, "total": total, "rows": result, "page": page,
        "size": size, "scores_available": "p_fail" in logs.columns,
    }


def drive_payload(day: str, iid: str, drive_id: str) -> dict[str, Any]:
    logs, detail, actions = _joined(iid)
    if not logs.height:
        raise KeyError(drive_id)
    row_frame = logs.filter(pl.col("drive_id") == drive_id.strip().upper())
    if not row_frame.height:
        raise KeyError(drive_id)
    row = row_frame.row(0, named=True)
    action = next(
        (a for a in actions if str(a.get("drive_id", "")).upper() == drive_id.upper()),
        None,
    )
    decision = {
        "action": (action or {}).get("action"),
        "status": STATUS_LABELS.get(
            str((action or {}).get("status")), (action or {}).get("status")
        ),
        "hold_reason": (action or {}).get("rationale"),
        "pending": bool((action or {}).get("approval_required")),
    }
    log = {
        "drive_id": drive_id.upper(),
        "site": _site_name(row),
        "model": row.get("drive_model"),
        "risk": _number(row.get("p_fail")),
    }
    return {
        "drive": {"drive_id": drive_id.upper(), "site": log["site"], "model": log["model"]},
        "date": day,
        "status": (
            "At risk"
            if row.get("p_fail") is not None
            and float(row["p_fail"]) >= float((detail.get("scoring") or {}).get("watch_line") or 1.1)
            else "Healthy"
        ),
        "reported": True,
        "log": log,
        "risk": log["risk"],
        "decision": decision,
        "history": [],
        "simulation_only": True,
    }


def history_rows() -> list[dict[str, Any]]:
    rows = []
    for day, detail in imports_by_date().items():
        payload = day_payload(day, str(detail["id"]))
        k = payload["kpis"]
        scoring = detail.get("scoring") or {}
        rows.append({
            "index": None,
            "date": day,
            "drive_logs": k["drive_logs"],
            "at_risk": k["at_risk"],
            "actions": k["actions"],
            "pending_approval": k["pending_approval"],
            "queued_tomorrow": 0,
            "failures": 0,
            "prevented": 0,
            "source": "daily_upload",
            "scoring_status": scoring.get("status", "not_scored"),
        })
    return rows
