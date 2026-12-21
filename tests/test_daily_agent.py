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
