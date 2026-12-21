"""Daily-upload MAPE-K orchestration with durable approvals and simulated execution.

The existing MAPE-K graph, action-tier policy and guardrail engine are reused.
Only MIGRATE and DRAIN are approval-gated by default; all executor calls are
explicitly simulated and cannot touch physical storage hardware.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from langgraph.types import Command

from data_contracts.schemas import ActionTier
from src.agent.deps import AgentDependencies, SqliteActionLedger
from src.agent.graph import compiled_agent
from src.config import AgentSettings
from src.guardrails.adapter import build_guardrail_evaluator, build_operational_state

ACTION_LABELS = {
    ActionTier.WARN.value: "Watch",
    ActionTier.CORDON.value: "Stop writes",
    ActionTier.MIGRATE.value: "Move data",
    ActionTier.DRAIN.value: "Retire drive",
}


def _paths(iid: str) -> tuple[Path, Path, Path]:
    folder = Path("data/intake") / iid
    folder.mkdir(parents=True, exist_ok=True)
    audit = Path("data/audit")
    audit.mkdir(parents=True, exist_ok=True)
    agent_state = Path("data/agent")
    agent_state.mkdir(parents=True, exist_ok=True)
    return (
        folder,
        agent_state / "daily_agent_checkpoints.sqlite",
        audit / "daily_action_ledger.sqlite",
    )


def _load_thresholds() -> dict[str, float]:
    model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
    tier_rule = model_cfg.get("threshold", {}).get("tier_rule", "lift")
    artifact = Path(
        "frozen_runs/stack_chrono_h30_seed0/agent_thresholds_stack_chrono_h30_seed0.json"
    )
    if not artifact.is_file():
        raise FileNotFoundError(f"Frozen action thresholds not found: {artifact}")
    raw = json.loads(artifact.read_text())
    key = "action_tiers_cost" if tier_rule == "cost" else "action_tiers"
    thresholds = raw.get(key)
    if not thresholds or set(thresholds) != {"warn", "cordon", "migrate", "drain"}:
        raise ValueError(f"{artifact} has no complete {key} threshold set.")
    return {name: float(value) for name, value in thresholds.items()}


def _dependencies(candidate: dict[str, Any], snapshot_id: str, ledger: SqliteActionLedger):
    def fleet_state_provider() -> dict[str, Any]:
        return {"fleet_snapshot_id": snapshot_id, "drives": [candidate]}

    def predictor(snapshot: dict[str, Any]) -> dict[str, Any]:
        return {"drives": snapshot["drives"]}

    def execute(action: dict[str, Any]) -> dict[str, Any]:
        # Simulation only: no device, filesystem, RAID, or datacenter API is called.
        return {
            "action_id": action["action_id"],
            "drive_id": action["drive_id"],
            "proposed_action": action["proposed_action"],
            "p_fail": action.get("p_fail"),
            "success": True,
            "simulated": True,
        }

    def validate(_result: dict[str, Any]) -> dict[str, Any]:
        return {
            "data_integrity_ok": True,
            "service_continuity_ok": True,
            "quorum_ok": True,
            "simulated": True,
        }

    return AgentDependencies(
        fleet_state_provider=fleet_state_provider,
        predictor=predictor,
        guardrail_evaluator=build_guardrail_evaluator(),
        executor=execute,
        validator=validate,
        action_ledger=ledger,
    )


def _read_records(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"upload_id": path.parent.name, "actions": []}
    return json.loads(path.read_text())


def _write_records(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str))
    temp.replace(path)


def _pending_action_for_drive(drive_id: str, current_upload_id: str) -> dict[str, Any] | None:
    intake_root = Path("data/intake")
    if not intake_root.is_dir():
        return None
    for actions_path in intake_root.glob("*/actions.json"):
        if actions_path.parent.name == current_upload_id:
            continue
        try:
            payload = json.loads(actions_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for action in payload.get("actions", []):
            if action.get("drive_id") == drive_id and action.get("status") == "pending_approval":
                return action
    return None


def run_daily_agent(iid: str, scored: pl.DataFrame) -> dict[str, Any]:
    """Run one MAPE-K cycle per above-WATCH drive and persist action/approval state."""
    folder, checkpoint_path, ledger_path = _paths(iid)
    result_path = folder / "actions.json"
    existing = _read_records(result_path)
    if existing.get("actions"):
        return {
            "status": "already_run",
            "actions": len(existing["actions"]),
            "pending_approval": sum(a["status"] == "pending_approval" for a in existing["actions"]),
        }

    thresholds = _load_thresholds()
    candidates = scored.filter(pl.col("p_fail") >= thresholds["warn"]).sort(
        "p_fail", descending=True
    )
    if candidates.is_empty():
        payload = {
            "upload_id": iid,
            "date": str(scored["date"][0]) if scored.height else None,
            "model_version": "stack_chrono_h30_seed0",
            "feature_version": int(
                yaml.safe_load(Path("configs/features.yaml").read_text())["version"]
            ),
            "simulation_only": True,
            "actions": [],
        }
        _write_records(result_path, payload)
        return {"status": "done", "actions": 0, "pending_approval": 0}

    log_path = folder / "logs.parquet"
    if log_path.is_file():
        sites = pl.read_parquet(log_path)
        if "datacenter" in sites.columns:
            sites = sites.with_columns(
                pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
            ).select("drive_id", pl.col("datacenter").alias("site")).unique("drive_id")
            candidates = candidates.join(sites, on="drive_id", how="left")

    settings = AgentSettings.load()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = SqliteActionLedger(str(ledger_path))
    records: list[dict[str, Any]] = []
    snapshot_id = f"daily-upload-{iid}"
    try:
        for row in candidates.to_dicts():
            candidate = {
                "drive_id": str(row["drive_id"]),
                "site": row.get("site"),
                "p_fail": float(row["p_fail"]),
                "feature_confidence": float(row.get("feature_confidence") or 0.0),
                "feature_maturity": str(row.get("feature_maturity") or "WARMUP"),
                "stale_telemetry": bool(row.get("stale_telemetry_flag") or False),
                "as_of": str(row.get("date")),
                # Topology and workload are not present in a daily SMART CSV.
                # These are simulation assumptions only, never real control inputs.
                "is_last_healthy_node_in_domain": False,
                "quorum_ok_after_action": True,
                "high_io_period": False,
                "maintenance_window_active": False,
            }
            prior_pending = _pending_action_for_drive(candidate["drive_id"], iid)
            if prior_pending:
                prior_tier = str(prior_pending.get("action_tier", ActionTier.WARN.value))
                records.append(
                    {
                        "action_id": f"held-{iid}-{candidate['drive_id']}",
                        "upload_id": iid,
                        "date": str(row.get("date")),
                        "drive_id": candidate["drive_id"],
                        "site": row.get("site"),
                        "risk": candidate["p_fail"],
                        "feature_confidence": candidate["feature_confidence"],
                        "feature_maturity": candidate["feature_maturity"],
                        "action_tier": prior_tier,
                        "action": prior_pending.get(
                            "action", ACTION_LABELS.get(prior_tier, "Watch")
                        ),
                        "status": "awaiting_prior_approval",
                        "approval_required": False,
                        "previous_upload_id": prior_pending.get("upload_id"),
                        "previous_action_id": prior_pending.get("action_id"),
                        "previous_action_date": prior_pending.get("date"),
                        "rationale": (
                            "A previous daily action for this drive is still awaiting approval."
                        ),
                        "simulated": True,
                    }
                )
                continue

            deps = _dependencies(candidate, snapshot_id, ledger)
            thread_id = f"daily-drive:{candidate['drive_id']}"
            with compiled_agent(
                deps,
                checkpoint_path=str(checkpoint_path),
                plan_kwargs={
                    "action_thresholds": thresholds,
                    "min_confidence_for_destructive_action": (
                        settings.min_confidence_for_destructive_action
                    ),
                    "human_review_tiers": {ActionTier.MIGRATE.value, ActionTier.DRAIN.value},
                },
            ) as app:
                config = {"configurable": {"thread_id": thread_id}}
                app.invoke({"run_id": str(uuid.uuid4())}, config=config)
                snapshot = app.get_state(config)
                state = snapshot.values
                proposal = state.get("proposed_action") or {}
                if not proposal:
                    continue
                guardrails = state.get("guardrail_result") or {}
                hard_block = any(
                    v.get("severity") == "hard" for v in guardrails.get("violations", [])
                )
                paused = bool(snapshot.next) and bool(state.get("human_review_required"))
                if paused and hard_block:
                    status = "blocked"
                elif paused:
                    status = "pending_approval"
                elif state.get("execution_result"):
                    status = "simulated"
                elif state.get("human_decision") == "rejected":
                    status = "rejected"
                elif not guardrails.get("passed", True):
                    status = "blocked"
                else:
                    status = "not_executed"
                tier = str(proposal.get("proposed_action", "monitor"))
                execution = state.get("execution_result")
                executed_tier = str(execution.get("proposed_action", tier)) if execution else tier
                if execution and executed_tier == ActionTier.DRAIN.value:
                    build_operational_state().complete_drain(str(proposal.get("action_id")))
                records.append(
                    {
                        "action_id": proposal.get("action_id"),
                        "upload_id": iid,
                        "date": str(proposal.get("as_of") or row.get("date")),
                        "drive_id": candidate["drive_id"],
                        "site": row.get("site"),
                        "risk": candidate["p_fail"],
                        "feature_confidence": candidate["feature_confidence"],
                        "feature_maturity": candidate["feature_maturity"],
                        "proposed_tier": tier,
                        "action_tier": executed_tier,
                        "action": ACTION_LABELS.get(executed_tier, "Watch"),
                        "status": status,
                        "approval_required": status == "pending_approval",
                        "guardrails": guardrails,
                        "rationale": (
                            f"Frozen 30-day model score {candidate['p_fail']:.6f}; "
                            f"feature confidence {candidate['feature_confidence']:.3f}; "
                            f"maturity {candidate['feature_maturity']}."
                        ),
                        "simulated": True,
                        "thread_id": thread_id,
                        "candidate": candidate,
                        "run_id": state.get("run_id"),
                        "execution": execution,
                        "validation": state.get("validation_result"),
                    }
                )
        payload = {
            "upload_id": iid,
            "date": str(scored["date"][0]) if scored.height else None,
            "model_version": "stack_chrono_h30_seed0",
            "feature_version": int(
                yaml.safe_load(Path("configs/features.yaml").read_text())["version"]
            ),
            "simulation_only": True,
            "actions": records,
        }
        _write_records(result_path, payload)
    finally:
        ledger.close()

    return {
        "status": "done",
        "actions": len(records),
        "pending_approval": sum(a["status"] == "pending_approval" for a in records),
        "blocked": sum(a["status"] == "blocked" for a in records),
    }


def _resolve_original_upload(iid: str) -> str:
    result_path = Path("data/intake") / iid / "result.json"
    if not result_path.is_file():
        return iid
    result = json.loads(result_path.read_text())
    history = result.get("drive_history") or {}
    if history.get("status") == "duplicate" and history.get("original_upload_id"):
        return str(history["original_upload_id"])
    return iid


def get_actions(iid: str) -> dict[str, Any]:
    original_id = _resolve_original_upload(iid)
    folder = Path("data/intake") / original_id
    return _read_records(folder / "actions.json")


def decide_action(
    iid: str,
    action_id: str,
    *,
    approve: bool,
    operator_id: str,
    reason_code: str,
    comment: str | None = None,
) -> dict[str, Any]:
    iid = _resolve_original_upload(iid)
    folder, checkpoint_path, ledger_path = _paths(iid)
    path = folder / "actions.json"
    payload = _read_records(path)
    action = next((a for a in payload.get("actions", []) if a.get("action_id") == action_id), None)
    if action is None:
        raise KeyError(f"Unknown daily action: {action_id}")
    if action.get("status") != "pending_approval":
        raise ValueError(f"Action is not awaiting approval (status={action.get('status')}).")
    if any(v.get("severity") == "hard" for v in action.get("guardrails", {}).get("violations", [])):
        raise ValueError("A hard guardrail violation cannot be overridden by approval.")
    if not operator_id.strip() or not reason_code.strip():
        raise ValueError("operator_id and reason_code are required.")

    ledger = SqliteActionLedger(str(ledger_path))
    try:
        deps = _dependencies(action["candidate"], f"daily-upload-{iid}", ledger)
        settings = AgentSettings.load()
        thresholds = _load_thresholds()
        with compiled_agent(
            deps,
            checkpoint_path=str(checkpoint_path),
            plan_kwargs={
                "action_thresholds": thresholds,
                "min_confidence_for_destructive_action": (
                    settings.min_confidence_for_destructive_action
                ),
                "human_review_tiers": {ActionTier.MIGRATE.value, ActionTier.DRAIN.value},
            },
        ) as app:
            config = {"configurable": {"thread_id": action["thread_id"]}}
            effective_approval = approve
            fresh_guardrails = action.get("guardrails", {})
            if approve:
                # Release the reservation made when the proposal was created,
                # then re-check live guardrail counters before resuming.
                build_operational_state().release(action_id)
                candidate = action["candidate"]
                proposal = {
                    "action_id": action_id,
                    "drive_id": candidate["drive_id"],
                    "site": candidate.get("site"),
                    "proposed_action": action["action_tier"],
                    "p_fail": candidate["p_fail"],
                    "feature_confidence": candidate["feature_confidence"],
                    "feature_maturity": candidate["feature_maturity"],
                    "stale_telemetry": candidate["stale_telemetry"],
                    "is_last_healthy_node_in_domain": candidate.get(
                        "is_last_healthy_node_in_domain", False
                    ),
                    "quorum_ok_after_action": candidate.get("quorum_ok_after_action", True),
                    "high_io_period": candidate.get("high_io_period", False),
                    "maintenance_window_active": candidate.get(
                        "maintenance_window_active", False
                    ),
                    "control_arm": False,
                    "withheld_action": None,
                    "knowledge_context": None,
                    "as_of": candidate.get("as_of"),
                }
                fresh_guardrails = deps.guardrail_evaluator(proposal)
                app.update_state(config, {"guardrail_result": fresh_guardrails})
                hard_block = any(
                    violation.get("severity") == "hard"
                    for violation in fresh_guardrails.get("violations", [])
                )
                if hard_block:
                    effective_approval = False
                    reason_code = "hard_guardrail_recheck"
                    comment = "Approval request blocked by a hard guardrail re-check."
            app.invoke(
                Command(
                    resume={
                        "approved": effective_approval,
                        "operator_id": operator_id,
                        "reason_code": reason_code,
                        "comment": comment,
                    }
                ),
                config=config,
            )
            state = app.get_state(config).values
        execution = state.get("execution_result")
        action["status"] = (
            "blocked"
            if approve and not effective_approval
            else "simulated"
            if approve and execution
            else "rejected"
        )
        action["approval_required"] = False
        action["guardrails"] = fresh_guardrails
        action["decision"] = {
            "approved": effective_approval,
            "requested_approval": approve,
            "operator_id": operator_id,
            "reason_code": reason_code,
            "comment": comment,
        }
        action["execution"] = execution
        action["validation"] = state.get("validation_result")
        if execution:
            executed_tier = str(execution.get("proposed_action", action["action_tier"]))
            action["action_tier"] = executed_tier
            action["action"] = ACTION_LABELS.get(executed_tier, action["action"])
            if executed_tier == ActionTier.DRAIN.value:
                build_operational_state().complete_drain(action_id)
    finally:
        ledger.close()

    if not approve or action["status"] == "blocked":
        build_operational_state().release(action_id)
    _write_records(path, payload)
    return action
