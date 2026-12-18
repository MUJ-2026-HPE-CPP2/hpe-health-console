"""Adapts the GuardrailEngine to the agent's dict-based GuardrailEvaluator
seam (src/agent/deps.py), so Plan nodes can call it uniformly regardless of
whether guardrails or the fleet simulator are in play yet.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from data_contracts.schemas import ActionTier, FeatureMaturity
from src.config import GuardrailSettings
from src.guardrails.context import PostActionContext, RuleContext
from src.guardrails.engine import GuardrailEngine
from src.guardrails.operational_state import InMemoryOperationalState, OperationalState
from src.guardrails.redis_operational_state import RedisOperationalState
from src.guardrails.sqlite_operational_state import SqliteOperationalState

REQUIRED_PROPOSAL_KEYS = (
    "action_id",
    "drive_id",
    "proposed_action",
    "p_fail",
    "feature_confidence",
    "feature_maturity",
    "stale_telemetry",
)


def build_operational_state(settings: GuardrailSettings | None = None) -> OperationalState:
    """The backend `configs/guardrails.yaml` `operational_state.backend` names.
    Build it once per process and pass it to every evaluator, so they share it."""
    settings = settings or GuardrailSettings.load()
    backend = settings.operational_state_backend
    if backend == "redis":
        return RedisOperationalState(
            settings.redis_url, drain_lease_hours=settings.drain_lease_hours
        )
    if backend == "sqlite":
        return SqliteOperationalState(
            settings.sqlite_path, drain_lease_hours=settings.drain_lease_hours
        )
    if backend == "in_memory":
        return InMemoryOperationalState()
    raise ValueError(f"unknown operational_state backend {backend!r}")


def build_guardrail_evaluator(
    *,
    engine: GuardrailEngine | None = None,
    operational_state: OperationalState | None = None,
    prediction_threshold: float | None = None,
    min_feature_confidence: float | None = None,
    max_concurrent_drains: int | None = None,
    max_actions_per_hour: int | None = None,
):
    """Thresholds default to configs/guardrails.yaml + configs/agent.yaml
    (via GuardrailSettings.load()) rather than hardcoded literals, resolved
    lazily at call time so callers/tests can override individual values
    without needing the config files present.

    With no `operational_state`, the configured backend is built. A passing
    action is recorded with `reserve`, atomically; if another caller took the
    last drain slot or moved the hourly count between the rule check and the
    reservation, the rules run again on the counts the reservation saw, so the
    result reflects them (and a lost drain slot blocks)."""
    engine = engine or GuardrailEngine()
    # A config-file read is cheap; always loading it (rather than only when
    # some argument is None) keeps the fallback resolution below simple and
    # fully type-safe, with no Optional narrowing across the closure below
    # (mypy cannot carry an `if x is None: x = ...` narrowing of an outer-
    # scope variable across a nested function boundary).
    defaults = GuardrailSettings.load()
    resolved_operational_state: OperationalState = (
        operational_state if operational_state is not None else build_operational_state(defaults)
    )
    resolved_prediction_threshold: float = (
        prediction_threshold if prediction_threshold is not None else defaults.prediction_threshold
    )
    resolved_min_feature_confidence: float = (
        min_feature_confidence
        if min_feature_confidence is not None
        else defaults.min_feature_confidence
    )
    resolved_max_concurrent_drains: int = (
        max_concurrent_drains
        if max_concurrent_drains is not None
        else defaults.max_concurrent_drains
    )
    resolved_max_actions_per_hour: int = (
        max_actions_per_hour if max_actions_per_hour is not None else defaults.max_actions_per_hour
    )

    def evaluate(proposal: dict[str, Any]) -> dict[str, Any]:
        missing = [k for k in REQUIRED_PROPOSAL_KEYS if k not in proposal]
        if missing:
            raise ValueError(f"Guardrail proposal missing required keys: {missing}")

        ctx = RuleContext(
            action_id=proposal["action_id"],
            drive_id=proposal["drive_id"],
            proposed_action=ActionTier(proposal["proposed_action"]),
            p_fail=proposal["p_fail"],
            feature_confidence=proposal["feature_confidence"],
            feature_maturity=FeatureMaturity(proposal["feature_maturity"]),
            stale_telemetry=proposal["stale_telemetry"],
            is_last_healthy_node_in_domain=proposal.get("is_last_healthy_node_in_domain", False),
            quorum_ok_after_action=proposal.get("quorum_ok_after_action", True),
            concurrent_drains=resolved_operational_state.concurrent_drains(),
            high_io_period=proposal.get("high_io_period", False),
            maintenance_window_active=proposal.get("maintenance_window_active", False),
            actions_in_last_hour=resolved_operational_state.actions_in_last_hour(),
            prediction_threshold=resolved_prediction_threshold,
            min_feature_confidence=resolved_min_feature_confidence,
            max_concurrent_drains=resolved_max_concurrent_drains,
            max_actions_per_hour=resolved_max_actions_per_hour,
        )

        result = engine.evaluate(ctx)
        if result.passed:
            reservation = resolved_operational_state.reserve(
                ctx.action_id,
                ctx.proposed_action,
                max_concurrent_drains=resolved_max_concurrent_drains,
            )
            if (reservation.concurrent_drains, reservation.actions_in_last_hour) != (
                ctx.concurrent_drains,
                ctx.actions_in_last_hour,
            ):
                result = engine.evaluate(
                    replace(
                        ctx,
                        concurrent_drains=reservation.concurrent_drains,
                        actions_in_last_hour=reservation.actions_in_last_hour,
                    )
                )
                if reservation.ok and not result.passed:
                    resolved_operational_state.release(ctx.action_id)

        return _guardrail_result_to_dict(result)

    return evaluate


def build_post_action_guardrail_evaluator(*, engine: GuardrailEngine | None = None):
    """Adapts GuardrailEngine.evaluate_post_action to the agent's
    PostActionGuardrailEvaluator seam (src/agent/deps.py), called from the
    Validate node after execution."""
    engine = engine or GuardrailEngine()

    def evaluate(
        execution_result: dict[str, Any], validation_result: dict[str, Any]
    ) -> dict[str, Any]:
        ctx = PostActionContext(
            action_id=execution_result.get("action_id", ""),
            proposed_action=ActionTier(execution_result["proposed_action"]),
            data_integrity_ok=validation_result.get("data_integrity_ok", True),
            service_continuity_ok=validation_result.get("service_continuity_ok", True),
        )
        result = engine.evaluate_post_action(ctx)
        return _guardrail_result_to_dict(result)

    return evaluate


def _guardrail_result_to_dict(result) -> dict[str, Any]:
    return {
        "action_id": result.action_id,
        "passed": result.passed,
        # mode="json" so GuardrailSeverity comes out as "hard"/"soft" rather
        # than the enum instance. This dict lands in AgentState, which
        # LangGraph checkpoints with msgpack - an unregistered enum logs
        # "Deserializing unregistered type ... will be blocked in a future
        # version" and would eventually fail to load. GuardrailSeverity is a
        # str Enum, so every existing `== GuardrailSeverity.HARD` comparison
        # still holds against the plain string.
        "violations": [v.model_dump(mode="json") for v in result.violations],
        "final_action": result.final_action.value,
        "evaluation_latency_ms": result.evaluation_latency_ms,
    }
