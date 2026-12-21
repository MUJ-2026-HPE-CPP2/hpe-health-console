from __future__ import annotations

from data_contracts.schemas import ActionTier
from src.dashboards.web_api.daily_agent import ACTION_LABELS, _load_thresholds


def test_daily_action_labels_match_operator_language() -> None:
    assert ACTION_LABELS == {
        ActionTier.WARN.value: "Watch",
        ActionTier.CORDON.value: "Stop writes",
        ActionTier.MIGRATE.value: "Move data",
        ActionTier.DRAIN.value: "Retire drive",
    }


def test_frozen_daily_thresholds_are_complete_and_ordered() -> None:
    thresholds = _load_thresholds()
    assert set(thresholds) == {"warn", "cordon", "migrate", "drain"}
    assert thresholds["warn"] < thresholds["cordon"] < thresholds["migrate"] < thresholds["drain"]


def test_daily_agent_approval_resumes_only_after_operator_decision(tmp_path) -> None:
    from langgraph.types import Command

    from src.agent.deps import AgentDependencies, InMemoryActionLedger
    from src.agent.graph import compiled_agent

    calls = []

    def guardrail(proposal):
        return {
            "action_id": proposal["action_id"],
            "passed": True,
            "violations": [],
            "final_action": proposal["proposed_action"],
        }

    def execute(action):
        calls.append(action["drive_id"])
        return {"action_id": action["action_id"], "success": True, "simulated": True}

    deps = AgentDependencies(
        fleet_state_provider=lambda: {
            "fleet_snapshot_id": "daily-test",
            "drives": [
                {
                    "drive_id": "D-1",
                    "p_fail": 0.95,
                    "feature_confidence": 0.95,
                    "feature_maturity": "MATURE",
                    "stale_telemetry": False,
                    "as_of": "2026-12-21",
                }
            ],
        },
        predictor=lambda snapshot: {"drives": snapshot["drives"]},
        guardrail_evaluator=guardrail,
        executor=execute,
        validator=lambda _result: {
            "data_integrity_ok": True,
            "service_continuity_ok": True,
            "quorum_ok": True,
        },
        action_ledger=InMemoryActionLedger(),
        post_action_guardrail_evaluator=lambda *_args: {"passed": True, "violations": []},
    )
    plan_kwargs = {
        "action_thresholds": {"warn": 0.3, "cordon": 0.6, "migrate": 0.8, "drain": 0.9},
        "min_confidence_for_destructive_action": 0.8,
        "human_review_tiers": {ActionTier.MIGRATE.value, ActionTier.DRAIN.value},
    }

    with compiled_agent(
        deps,
        checkpoint_path=str(tmp_path / "approval.sqlite"),
        plan_kwargs=plan_kwargs,
    ) as app:
        config = {"configurable": {"thread_id": "daily-approval-test"}}
        app.invoke({}, config=config)
        paused = app.get_state(config)
        assert paused.values["human_review_required"] is True
        assert paused.values["proposed_action"]["proposed_action"] == ActionTier.DRAIN.value
        assert calls == []

        app.invoke(
            Command(
                resume={
                    "approved": True,
                    "operator_id": "test-operator",
                    "reason_code": "test-approved",
                    "comment": "simulation test",
                }
            ),
            config=config,
        )
        completed = app.get_state(config).values
        assert completed["human_decision"] == "approved"
        assert completed["execution_result"]["simulated"] is True
        assert calls == ["D-1"]


def test_hard_guardrail_blocks_without_an_approval_override(tmp_path) -> None:
    from src.agent.deps import AgentDependencies, InMemoryActionLedger
    from src.agent.graph import compiled_agent

    calls = []

    def guardrail(proposal):
        return {
            "action_id": proposal["action_id"],
            "passed": False,
            "violations": [
                {"rule_id": "HARD_QUORUM", "severity": "hard", "message": "quorum would be lost"}
            ],
            "final_action": proposal["proposed_action"],
        }

    deps = AgentDependencies(
        fleet_state_provider=lambda: {
            "fleet_snapshot_id": "daily-hard-block-test",
            "drives": [
                {
                    "drive_id": "D-2",
                    "p_fail": 0.95,
                    "feature_confidence": 0.95,
                    "feature_maturity": "MATURE",
                    "stale_telemetry": False,
                    "as_of": "2026-12-21",
                }
            ],
        },
        predictor=lambda snapshot: {"drives": snapshot["drives"]},
        guardrail_evaluator=guardrail,
        executor=lambda action: calls.append(action["drive_id"]),
        validator=lambda _result: {
            "data_integrity_ok": True,
            "service_continuity_ok": True,
            "quorum_ok": True,
        },
        action_ledger=InMemoryActionLedger(),
        post_action_guardrail_evaluator=lambda *_args: {"passed": True, "violations": []},
    )
    with compiled_agent(
        deps,
        checkpoint_path=str(tmp_path / "hard-block.sqlite"),
        plan_kwargs={
            "action_thresholds": {"warn": 0.3, "cordon": 0.6, "migrate": 0.8, "drain": 0.9},
            "min_confidence_for_destructive_action": 0.8,
            "human_review_tiers": {ActionTier.MIGRATE.value, ActionTier.DRAIN.value},
        },
    ) as app:
        config = {"configurable": {"thread_id": "daily-hard-block-test"}}
        app.invoke({"run_id": "hard-block-run"}, config=config)
        state = app.get_state(config).values
        assert state["guardrail_result"]["passed"] is False
        assert state["human_review_required"] is False
        assert state["execution_result"] is None
        assert calls == []


def test_pending_approval_is_carried_forward_to_next_daily_upload(tmp_path, monkeypatch) -> None:
    import json

    from src.dashboards.web_api.daily_agent import _pending_action_for_drive

    intake = tmp_path / "data" / "intake"
    prior = intake / "upload-previous"
    current = intake / "upload-current"
    prior.mkdir(parents=True)
    current.mkdir(parents=True)
    (prior / "actions.json").write_text(
        json.dumps(
            {
                "actions": [
                    {
                        "action_id": "act-1",
                        "upload_id": "upload-previous",
                        "drive_id": "D-1",
                        "status": "pending_approval",
                    }
                ]
            }
        )
    )
    monkeypatch.chdir(tmp_path)

    pending = _pending_action_for_drive("D-1", "upload-current")

    assert pending is not None
    assert pending["action_id"] == "act-1"


def test_drive_risk_state_persists_across_daily_cycles(tmp_path) -> None:
    from src.agent.deps import AgentDependencies, InMemoryActionLedger
    from src.agent.graph import compiled_agent

    calls = []
    drives = [
        {
            "drive_id": "D-3",
            "p_fail": 0.95,
            "feature_confidence": 0.95,
            "feature_maturity": "MATURE",
            "stale_telemetry": False,
            "as_of": "2026-12-21",
        }
    ]
    deps = AgentDependencies(
        fleet_state_provider=lambda: {"fleet_snapshot_id": "daily-cycle-test", "drives": drives},
        predictor=lambda snapshot: {"drives": snapshot["drives"]},
        guardrail_evaluator=lambda proposal: {
            "action_id": proposal["action_id"],
            "passed": True,
            "violations": [],
            "final_action": proposal["proposed_action"],
        },
        executor=lambda action: calls.append(action["proposed_action"])
        or {"action_id": action["action_id"], "success": True, "simulated": True},
        validator=lambda _result: {
            "data_integrity_ok": True,
            "service_continuity_ok": True,
            "quorum_ok": True,
        },
        action_ledger=InMemoryActionLedger(),
        post_action_guardrail_evaluator=lambda *_args: {"passed": True, "violations": []},
    )
    with compiled_agent(
        deps,
        checkpoint_path=str(tmp_path / "cycles.sqlite"),
        plan_kwargs={
            "action_thresholds": {"warn": 0.3, "cordon": 0.6, "migrate": 0.8, "drain": 0.9},
            "min_confidence_for_destructive_action": 0.8,
            "hysteresis_cycles_required": 2,
            "human_review_tiers": {ActionTier.MIGRATE.value, ActionTier.DRAIN.value},
        },
    ) as app:
        config = {"configurable": {"thread_id": "daily-drive:D-3"}}
        app.invoke({"run_id": "cycle-1"}, config=config)
        first = app.get_state(config).values
        assert first["proposed_action"]["proposed_action"] == ActionTier.WARN.value
        assert calls == [ActionTier.WARN.value]

        app.invoke({"run_id": "cycle-2"}, config=config)
        second = app.get_state(config).values
        assert second["proposed_action"]["proposed_action"] == ActionTier.DRAIN.value
        assert second["human_review_required"] is True
        assert calls == [ActionTier.WARN.value]


def test_duplicate_upload_reads_original_action_audit(tmp_path, monkeypatch) -> None:
    import json

    from src.dashboards.web_api.daily_agent import get_actions

    intake = tmp_path / "data" / "intake"
    original = intake / "upload-original"
    duplicate = intake / "upload-duplicate"
    original.mkdir(parents=True)
    duplicate.mkdir(parents=True)
    (original / "actions.json").write_text(
        json.dumps({"upload_id": "upload-original", "actions": [{"action_id": "act-2"}]})
    )
    (duplicate / "result.json").write_text(
        json.dumps(
            {
                "drive_history": {
                    "status": "duplicate",
                    "original_upload_id": "upload-original",
                }
            }
        )
    )
    monkeypatch.chdir(tmp_path)

    assert get_actions("upload-duplicate")["actions"][0]["action_id"] == "act-2"
