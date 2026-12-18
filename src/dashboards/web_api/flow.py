"""One replayed day as the workflow canvas plays it (web/): what every node received and
emitted, read from the recorded bundle.

The node graph mirrors the code: daily telemetry → features → the frozen scorer → the
risk filter (the watch line) → the agent's MAPE-K cycle (src/agent/graph.py: monitor →
analyze → plan, with the guardrail evaluator inside plan → human_review | execute →
validate), one cycle per drive, highest score first (ReplayEngine._run_agent) → the outcome
ledger. Nothing is recomputed: drives, scores, decisions, guardrail rules, approvals and
outcomes are the engine's recorded events, risk rows and KPIs.

Order and clock. The engine's day: decisions waiting for a person are settled first, then
real failures land and expired actions resolve as false alarms, then the agent decides the
pool. The recording keeps no wall-clock timings. The simulated clock the engine gives the
guardrails (ReplayEngine._run_agent: 00:00 + 12 minutes per action already taken that day)
is reconstructed from the recorded order and labelled as simulated.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

from src.dashboards.demo import components as c
from src.simulator.replay import FAILURE_KINDS

DECISION_KINDS = ("warn", "cordon", "migrate", "drain", "review_requested")
ACTIVE = ("cordon", "migrate", "drain")
SETTLED_KINDS = ("review_approved", "review_rejected", "review_expired")
MINUTES_PER_ACTION = 12  # ReplayEngine._run_agent: ops.now = day + 12 min x actions taken


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _level(p: float | None, thresholds: dict[str, float]) -> str:
    if p is None:
        return "—"
    for name, label in (
        ("drain", "Drain"),
        ("migrate", "Migrate"),
        ("cordon", "Cordon"),
        ("warn", "Watch"),
    ):
        if p >= thresholds[name]:
            return label
    return "below watch line"


def flow_day(svc: Any, i: int, *, limit: int = 300) -> dict[str, Any]:
    from src.dashboards.web_api.service import _clean, smart_attributes

    day: dt.date = svc.dates[i]
    th = svc.thresholds
    kpis = svc.days.row(i, named=True)
    events = svc._day_events(day)
    drives = svc.drives.select("drive_idx", "drive_id", "drive_model", "datacenter", "vault", "pod")
    info = {r["drive_idx"]: r for r in drives.iter_rows(named=True)}

    def where(idx: int | None) -> dict[str, Any]:
        r = info.get(idx, {}) if idx is not None else {}
        return {
            "model": r.get("drive_model"),
            "datacenter": r.get("datacenter"),
            "vault": r.get("vault"),
            "pod": r.get("pod"),
        }

    # --- telemetry and features: the daily score cache if present, else what the recording has
    attrs = smart_attributes()
    smart_names = [a["name"] for a in attrs["error_counters"] + attrs["context"]]
    scores = None
    if svc.scores_dir is not None:
        from src.agent.point_in_time import partition_path

        p = partition_path(svc.scores_dir, day)
        if p.exists():
            scores = pl.read_parquet(p)
    if scores is not None:
        cols = ["drive_id", "drive_model", *[n for n in smart_names if n in scores.columns]]
        telemetry_items = scores.select(cols).head(limit).to_dicts()
        telemetry_note = f"daily score cache ({svc.scores_dir.name}/{p.name})"
        smart_present = [n for n in smart_names if n in scores.columns]
    else:
        telemetry_items = []
        telemetry_note = (
            "The recording keeps no per-drive telemetry; the count is the engine's "
            "(days.parquet `fleet`). Pass --scores to see each drive's SMART counters."
        )
        smart_present = []

    # --- model output and the risk filter: risk.parquet keeps every drive at or above watch
    risk = svc._risk_today(day).sort("p_fail", descending=True)
    at_risk = [
        {
            "drive_id": info[int(a)]["drive_id"] if int(a) in info else str(a),
            "drive_idx": int(a),
            "p_fail": round(float(p), 4) if p is not None else None,
            "level": c.RISK_LEVELS.get(int(b), "—"),
            **where(int(a)),
        }
        for a, b, p in risk.select("drive_idx", "bucket", "p_fail").head(limit).iter_rows()
    ]
    if scores is not None:
        below = (
            scores.filter(pl.col("p_fail") < th["warn"])
            .sort("p_fail", descending=True)
            .select("drive_id", "drive_model", pl.col("p_fail").round(4))
            .head(limit)
            .to_dicts()
        )
        model_items = (
            scores.sort("p_fail", descending=True)
            .select("drive_id", "drive_model", pl.col("p_fail").round(4))
            .head(limit)
            .to_dicts()
        )
        model_note = "every drive's score, from the daily score cache"
    else:
        below = []
        model_items = at_risk
        model_note = (
            "The recording keeps scores only at or above the watch line "
            f"({th['warn']:.3f}); lower scores need the score cache."
        )
    fleet = int(kpis["fleet"])
    above = int(kpis["above"])

    # --- the agent: settled reviews first, then one cycle per decided drive, highest score first
    def ev_rows(kinds: tuple[str, ...]) -> list[dict[str, Any]]:
        f = events.filter(pl.col("kind").is_in(list(kinds)))
        return f.to_dicts()

    settled = ev_rows(SETTLED_KINDS)
    after_approval = {
        r["drive_id"]: r for r in ev_rows(ACTIVE) if "(after approval)" in (r.get("detail") or "")
    }
    cycles: list[dict[str, Any]] = []
    for r in settled:
        executed = after_approval.get(r["drive_id"]) if r["kind"] == "review_approved" else None
        cycles.append(
            {
                "phase": "review",
                "drive_id": r["drive_id"],
                "drive_idx": r["drive_idx"],
                "p_fail": r["p_fail"],
                "tier": r["tier"],
                "route": {
                    "review_approved": "approved",
                    "review_rejected": "rejected",
                    "review_expired": "expired",
                }[r["kind"]],
                "rules": None,
                "detail": r.get("detail"),
                "execute_detail": executed.get("detail") if executed else None,
                "sim_time": "start of day",
                **where(r["drive_idx"]),
            }
        )
    decided = [
        r
        for r in ev_rows(DECISION_KINDS)
        if not (r["kind"] in ACTIVE and "(after approval)" in (r.get("detail") or ""))
    ]
    decided.sort(key=lambda r: -(r.get("p_fail") or 0.0))
    taken = 0
    for r in decided:
        route = (
            "blocked"
            if r["kind"] == "review_requested"
            else ("watch" if r["kind"] == "warn" else "executed")
        )
        cycles.append(
            {
                "phase": "decide",
                "drive_id": r["drive_id"],
                "drive_idx": r["drive_idx"],
                "p_fail": r["p_fail"],
                "level": _level(r.get("p_fail"), th),
                "tier": r["tier"],
                "route": route,
                "rules": r.get("rules"),
                "detail": r.get("detail"),
                "sim_time": _hhmm(MINUTES_PER_ACTION * taken),
                **where(r["drive_idx"]),
            }
        )
        if route == "executed":
            taken += 1
    n_cycles = len(cycles)

    # --- outcomes that landed today (failures, false alarms, pending), and the running ledger
    outcome_kinds = (*FAILURE_KINDS, "false_alarm", "outcome_pending")
    outcomes = [
        {
            "drive_id": r["drive_id"],
            "drive_idx": r["drive_idx"],
            "outcome": c.EVENT_STYLE.get(r["kind"], ("", r["kind"], ""))[1],
            "kind": r["kind"],
            "lead_days": r.get("lead_days"),
            "detail": r.get("detail"),
            **where(r["drive_idx"]),
        }
        for r in ev_rows(outcome_kinds)
    ]
    timeline = c.costs_of(svc.events, svc.dates, svc.costs())
    failures_today = sum(1 for o in outcomes if o["kind"] in FAILURE_KINDS)
    counts = dict(events.group_by("kind").len().iter_rows()) if events.height else {}

    return _clean(
        {
            "index": i,
            "date": day,
            "thresholds": th,
            "counts": {
                "reported": fleet,
                "scored": fleet,
                "at_risk": above,
                "healthy": max(fleet - above, 0),
                "deferred": int(kpis["deferred"]),
                "cycles": n_cycles,
                "settled_reviews": len(settled),
                "executed": sum(int(counts.get(k, 0)) for k in ACTIVE),
                "watch": int(counts.get("warn", 0)),
                "blocked": int(counts.get("review_requested", 0)),
                "approved": int(counts.get("review_approved", 0)),
                "rejected": int(counts.get("review_rejected", 0)),
                "failures_today": failures_today,
                "outcomes_today": len(outcomes),
                "reviews_pending": int(kpis["reviews_pending"]),
            },
            "telemetry": {"items": telemetry_items, "note": telemetry_note},
            "features": {
                "attributes": attrs,
                "present_in_cache": smart_present,
                "note": "The 246 feature values are computed from these counters in the gold "
                "feature table; the recording does not store them"
                + (
                    ", so the raw counters are shown."
                    if smart_present
                    else ", and without the score cache the raw counters are not here either."
                ),
            },
            "model": {"items": model_items, "note": model_note},
            "filter": {"at_risk": at_risk, "below": below, "deferred": int(kpis["deferred"])},
            "cycles": cycles[:limit],
            "outcomes": outcomes[:limit],
            "ledger": {
                "failures": int(kpis["failures"]),
                "prevented": int(kpis["prevented"]),
                "unplanned": c.unplanned_failures(kpis),
                "false_alarms": int(kpis["false_alarm"]),
                "outcome_pending": int(kpis.get("outcome_pending", 0) or 0),
                "avg_lead_days": kpis.get("avg_lead_days"),
                "reviews_approved": int(kpis["reviews_approved"]),
                "net_savings": float(timeline["savings"][i]),
                "reactive_cost": float(timeline["reactive"][i]),
                "agent_cost": float(timeline["agent"][i]),
            },
        }
    )
