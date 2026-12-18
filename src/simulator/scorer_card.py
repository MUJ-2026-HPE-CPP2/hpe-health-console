"""What the replay demo says about its model: a small, JSON-safe description of a frozen
stacked scorer (`frozen_runs/stack_*`), written next to the recorded replay as
`model.json` (pipelines/replay_quarter.py) and shown on the app's model panel.

Everything here is read from the frozen folder and the configs: the stack's members,
weights and tree counts (`stack.json`, `freeze_report.json`), the action tiers
(`agent_thresholds_*.json`), the training and validation windows (`configs/model.yaml`
`splits`) and Stage 1's feature importance (gain share), which is what decides which drives
the model looks at closely. No data is scored, so writing it reads no test data.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np


def split_windows(splits: dict[str, Any], horizon_days: int) -> dict[str, str]:
    """Training and validation date ranges of the chronological split. The last training
    row is `train_end` minus the label horizon: its label must resolve before the gap."""
    train_end = dt.date.fromisoformat(str(splits["train_end"]))
    return {
        "train_start": str(splits["train_start"]),
        "train_end": str(train_end - dt.timedelta(days=horizon_days)),
        "validation_start": str(train_end + dt.timedelta(days=1)),
        "validation_end": str(splits["validation_end"]),
    }


def top_features(names: list[str], gain: np.ndarray, n: int = 10) -> list[dict[str, Any]]:
    """The `n` features with the largest share of Stage 1's total gain."""
    total = float(gain.sum()) or 1.0
    order = np.argsort(gain)[::-1][:n]
    return [{"name": names[i], "share": float(gain[i]) / total} for i in order]


def describe_scorer(
    model_dir: Path,
    thresholds_path: Path,
    feature_columns: list[str],
    splits: dict[str, Any],
    *,
    tier_key: str = "action_tiers",
    horizon_days: int = 30,
    top_n: int = 10,
) -> dict[str, Any]:
    stack = json.loads((model_dir / "stack.json").read_text())
    report_path = model_dir / "freeze_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    tiers = json.loads(thresholds_path.read_text())

    from src.models.stacking import load_stacked_two_stage

    model = load_stacked_two_stage(model_dir)
    booster = model.stage1.booster_
    gain = np.asarray(booster.feature_importance("gain"), dtype=float)
    if len(feature_columns) != len(gain):
        raise ValueError(
            f"{len(feature_columns)} feature columns for a Stage 1 model of {len(gain)} features"
        )
    reports = report.get("reports", {})
    trees = {kind: reports.get(kind, {}).get("stage2_trees") for kind in stack["weights"]}
    stage1_trees = next(
        (
            r["stage1_trees"]
            for r in reports.values()
            if isinstance(r, dict) and "stage1_trees" in r
        ),
        int(booster.num_trees()),
    )
    validation_ap = reports.get("stack", {}).get("stack", {}).get("validation_drive_ap", {})
    return {
        "name": "Stacked two-stage scorer",
        "folder": model_dir.name,
        "horizon_days": horizon_days,
        "windows": split_windows(splits, horizon_days),
        "features": len(feature_columns),
        "stage1": {
            "kind": "LightGBM",
            "trees": stage1_trees,
            "candidate_threshold": float(stack["candidate_threshold"]),
            "candidate_recall": reports.get("lightgbm", {}).get("candidate_recall"),
        },
        "stage2": [
            {"kind": kind, "weight": float(w), "trees": trees.get(kind)}
            for kind, w in stack["weights"].items()
        ],
        "validation_drive_ap": validation_ap.get("stack"),
        "tiers": {k: float(v) for k, v in tiers[tier_key].items()},
        "top_features": top_features(feature_columns, gain, top_n),
    }
