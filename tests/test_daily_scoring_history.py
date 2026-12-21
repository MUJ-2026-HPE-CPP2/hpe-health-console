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
