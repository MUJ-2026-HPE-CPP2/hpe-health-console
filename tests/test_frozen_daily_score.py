"""Frozen-model daily scoring from stored history, without the gold feature table."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import polars as pl

from src.dashboards.web_api.frozen_score import (
    RECORDED_SCORES,
    model_feature_names,
    score_day,
)
from src.repo_paths import REPO_ROOT


class FrozenFeatureOrderTests(unittest.TestCase):
    def test_feature_names_match_the_frozen_matrix(self) -> None:
        names = model_feature_names()
        self.assertEqual(len(names), 246)
        # Gold feature table order, which the recorded pipeline feeds the model.
        self.assertEqual(names[0], "reported_uncorrectable_errors")
        self.assertEqual(names[2], "power_on_hours")
        self.assertEqual(names[3], "seek_error_rate")
        self.assertEqual(names[167], "active_defect_total")
        self.assertEqual(names[171], "active_defect_velocity_30d")
        self.assertEqual(names[174], "current_pending_sector_count_days_since_last_increase")
        self.assertEqual(names[200], "reallocated_sector_count_30d_positive_count")
        self.assertEqual(names[218], "drive_age_days")
        card = REPO_ROOT / "frozen_runs" / "stack_chrono_h30_seed0" / "stack.json"
        self.assertTrue(card.is_file())


class FrozenScoreSmokeTests(unittest.TestCase):
    def test_scores_a_small_fleet_once_thirty_prior_days_exist(self) -> None:
        day = dt.date(2024, 3, 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for offset in range(0, 31):
                current = day - dt.timedelta(days=offset)
                frame = pl.DataFrame(
                    {
                        "date": [current, current],
                        "drive_id": ["DRIVE-A", "DRIVE-B"],
                        "drive_model": ["ST8000NM0055", "ST8000NM0055"],
                        "capacity_bytes": [16_000_000_000_000, 16_000_000_000_000],
                        "smart_9_raw": [10000 + offset, 20000 + offset],
                        "smart_5_raw": [0, offset],
                        "smart_197_raw": [0, 1 if offset < 3 else 0],
                        "smart_198_raw": [0, 0],
                        "smart_187_raw": [0, 0],
                        "smart_188_raw": [0, 0],
                        "smart_194_raw": [30, 35],
                        "smart_7_raw": [0, 0],
                        "smart_196_raw": [0, 0],
                        "smart_199_raw": [0, 0],
                    }
                )
                folder = root / f"date={current.isoformat()}"
                folder.mkdir()
                frame.write_parquet(folder / "drives.parquet")
                (folder / "manifest.json").write_text(json.dumps({"date": current.isoformat()}))
            scored, info = score_day(day, history_root=root)
        self.assertEqual(scored.height, 2)
        self.assertTrue(scored["p_fail"].is_between(0, 1).all())
        self.assertEqual(info["scorer"], "frozen_runs/stack_chrono_h30_seed0")
        self.assertFalse(info["simulation_only"])
        self.assertIn(
            scored["action"].to_list()[0],
            {"No action", "Watch", "Stop writes", "Move data", "Retire drive"},
        )


class FrozenScoreComparisonTests(unittest.TestCase):
    def test_uploaded_slice_tracks_recorded_q3_scores(self) -> None:
        day = dt.date(2026, 8, 16)
        recorded = RECORDED_SCORES / f"date={day.isoformat()}.parquet"
        if not recorded.is_file():
            self.skipTest("recorded Q3 daily scores are not in this checkout")
        truth = pl.read_parquet(recorded)
        top = truth.sort("p_fail", descending=True).head(150)
        rest = truth.sample(n=150, seed=0)
        chosen = pl.concat([top, rest]).unique(subset=["drive_id"])
        bronze = chosen.select(
            "date",
            "drive_id",
            "drive_model",
            "model_family",
            (pl.col("capacity_gb") * 1_000_000_000).alias("capacity_bytes"),
            pl.col("power_on_hours").alias("smart_9_raw"),
            pl.col("reallocated_sector_count").alias("smart_5_raw"),
            pl.col("current_pending_sector_count").alias("smart_197_raw"),
            pl.col("offline_uncorrectable").alias("smart_198_raw"),
            pl.col("reported_uncorrectable_errors").alias("smart_187_raw"),
            pl.col("command_timeout").alias("smart_188_raw"),
            pl.col("reallocation_event_count").alias("smart_196_raw"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / f"date={day.isoformat()}"
            folder.mkdir()
            bronze.write_parquet(folder / "drives.parquet")
            (folder / "manifest.json").write_text(json.dumps({"date": day.isoformat()}))
            scored, info = score_day(day, history_root=root)
        both = scored.select("drive_id", "p_fail").join(
            chosen.select("drive_id", pl.col("p_fail").alias("recorded")),
            on="drive_id",
            how="inner",
        )
        correlation = both.select(pl.corr("p_fail", "recorded")).item()
        self.assertGreater(both.height, 200)
        self.assertGreater(float(correlation), 0.8)
        self.assertFalse(info["simulation_only"])
        self.assertIsNotNone(info.get("recorded_check"))
