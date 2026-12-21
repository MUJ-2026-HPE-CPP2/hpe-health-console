from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from src.dashboards.web_api.daily_history import persist_daily_history
from src.dashboards.web_api.daily_scoring import _history_frame


def _store_day(root: Path, day: dt.date, drive_id: str = "d1") -> None:
    mapped = root.parent / f"mapped-{day.isoformat()}.parquet"
    raw = root.parent / f"raw-{day.isoformat()}.csv"
    pl.DataFrame(
        {
            "drive_id": [drive_id],
            "date": [day],
            "drive_model": ["ST1000DM0001"],
            "capacity_bytes": [1_000_000_000],
            "failure": [0],
            "smart_5_raw": [0.0],
            "smart_197_raw": [0.0],
            "smart_198_raw": [0.0],
            "smart_187_raw": [0.0],
            "smart_188_raw": [0.0],
        }
    ).write_parquet(mapped)
    raw.write_text(f"raw-{day.isoformat()}")
    persist_daily_history(
        date=day.isoformat(),
        mapped_path=mapped,
        raw_path=raw,
        upload_id=f"upload-{day.isoformat()}",
        root=root,
    )


def test_daily_history_window_reads_exactly_30_prior_dates(tmp_path: Path) -> None:
    day = dt.date(2026, 1, 31)
    root = tmp_path / "drive_history"
    for offset in range(30, -1, -1):
        _store_day(root, day - dt.timedelta(days=offset))

    history, prior_dates = _history_frame(day, ["D1"], history_root=root)

    assert len(prior_dates) == 30
    assert history.height == 31
    assert history["date"].min() == day - dt.timedelta(days=30)
    assert history["date"].max() == day
    assert set(history["drive_id"].to_list()) == {"D1"}


def test_daily_history_window_fails_closed_when_a_prior_day_is_missing(tmp_path: Path) -> None:
    day = dt.date(2026, 1, 31)
    root = tmp_path / "drive_history"
    for offset in range(29, -1, -1):
        _store_day(root, day - dt.timedelta(days=offset))

    with pytest.raises(ValueError, match="all 30 preceding calendar days"):
        _history_frame(day, ["D1"], history_root=root)


def test_daily_history_rejects_duplicate_drive_rows(tmp_path: Path) -> None:
    day = dt.date(2026, 1, 31)
    root = tmp_path / "drive_history"
    for offset in range(30, -1, -1):
        _store_day(root, day - dt.timedelta(days=offset))

    current_partition = root / f"date={day.isoformat()}" / "drives.parquet"
    duplicate = pl.DataFrame(
        {
            "drive_id": ["D1", "D1"],
            "date": [day, day],
            "drive_model": ["ST1000DM0001", "ST1000DM0001"],
            "capacity_bytes": [1_000_000_000, 1_000_000_000],
            "failure": [0, 0],
            "smart_5_raw": [0.0, 0.0],
        }
    )
    duplicate.write_parquet(current_partition)

    with pytest.raises(ValueError, match="duplicate drive rows"):
        _history_frame(day, ["D1"], history_root=root)


def test_scoring_plan_requires_matching_frozen_feature_references(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib
    import json

    from src.dashboards.web_api.intake import scoring_plan

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "configs"
    config.mkdir()
    (config / "features.yaml").write_text("version: 1\n")
    (config / "data.yaml").write_text("feature_maturity:\n  min_history_days: 30\n")
    (config / "model.yaml").write_text("threshold:\n  tier_rule: cost\n")
    model = tmp_path / "frozen_runs" / "stack_chrono_h30_seed0"
    model.mkdir(parents=True)
    (model / "stack.json").write_text("{}")
    for component in ("stage1", "stage2_lightgbm", "stage2_cox"):
        (model / component).mkdir()
    (model / "agent_thresholds_stack_chrono_h30_seed0.json").write_text("{}")
    reference = tmp_path / "data" / "gold" / "feature_reference" / "v1"
    reference.mkdir(parents=True)
    reference_files = (
        "expected_by_model.parquet",
        "model_family_zscore_stats.parquet",
        "drive_metadata.parquet",
    )
    for name in reference_files:
        (reference / name).write_bytes(b"fixture")
    (reference / "manifest.json").write_text(
        json.dumps(
            {
                "feature_version": 1,
                "features_config_sha256": hashlib.sha256(
                    (config / "features.yaml").read_bytes()
                ).hexdigest(),
                "data_config_sha256": hashlib.sha256(
                    (config / "data.yaml").read_bytes()
                ).hexdigest(),
                "model_config_sha256": hashlib.sha256(
                    (config / "model.yaml").read_bytes()
                ).hexdigest(),
                "canonical_attribute_names": ["reallocated_sector_count"],
                "model_feature_columns": ["drive_age_days"],
            }
        )
    )

    assert scoring_plan(dt.date(2026, 12, 21), 30, 30)["status"] == "ready"

    (reference / "drive_metadata.parquet").unlink()
    assert scoring_plan(dt.date(2026, 12, 21), 30, 30)["status"] == "not_scored"

    (reference / "drive_metadata.parquet").write_bytes(b"fixture")
    (model / "agent_thresholds_stack_chrono_h30_seed0.json").unlink()
    assert scoring_plan(dt.date(2026, 12, 21), 30, 30)["status"] == "not_scored"

    (model / "agent_thresholds_stack_chrono_h30_seed0.json").write_text("{}")
    (config / "model.yaml").write_text("threshold:\\n  tier_rule: default\\n")
    assert scoring_plan(dt.date(2026, 12, 21), 30, 30)["status"] == "not_scored"


def test_uploaded_drive_logs_include_frozen_score_context(tmp_path: Path, monkeypatch) -> None:
    from src.dashboards.web_api import intake

    folder = tmp_path / "upload-1"
    folder.mkdir()
    pl.DataFrame(
        {
            "drive_id": ["D1"],
            "drive_model": ["ST1000DM0001"],
            "datacenter": ["site-a"],
            "smart_5_raw": [3.0],
        }
    ).write_parquet(folder / "logs.parquet")
    pl.DataFrame(
        {
            "drive_id": ["D1"],
            "p_fail": [0.42],
            "feature_confidence": [0.91],
            "feature_maturity": ["MATURE"],
            "stale_telemetry_flag": [False],
        }
    ).write_parquet(folder / "scores.parquet")
    monkeypatch.setattr(intake, "INTAKE_ROOT", tmp_path)

    result = intake.logs("upload-1", q="D1")

    assert result["total"] == 1
    assert result["rows"][0]["p_fail"] == pytest.approx(0.42)
    assert result["rows"][0]["feature_confidence"] == pytest.approx(0.91)
    assert result["rows"][0]["feature_maturity"] == "MATURE"
