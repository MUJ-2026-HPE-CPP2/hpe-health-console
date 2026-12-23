from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from src.dashboards.web_api import intake


class DailySimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)
        self.addCleanup(self._restore_cwd)
        self.addCleanup(self.temp_dir.cleanup)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def _restore_cwd(self) -> None:
        os.chdir(self.previous_cwd)

    def test_simulation_is_the_only_daily_scoring_mode(self) -> None:
        day = dt.date(2026, 12, 1)
        disabled = intake.scoring_plan(day, recorded=False, prior=0, need=30)
        self.assertEqual(disabled["status"], "not_scored")
        self.assertEqual(disabled["mode"], "synthetic_demo")
        self.assertIn("Simulation scoring is disabled", disabled["reason"])

        os.environ["HPE_ENABLE_SYNTHETIC_SCORING"] = "1"
        enabled = intake.scoring_plan(day, recorded=False, prior=3, need=30)
        self.assertEqual(enabled["status"], "ready")
        self.assertEqual(enabled["mode"], "synthetic_demo")
        self.assertEqual(enabled["feature_window_days"], 30)
        self.assertEqual(enabled["prior_history_days_available"], 3)

    def test_simulation_builds_rolling_features_and_recommendations(self) -> None:
        day = dt.date(2026, 12, 1)
        mapped = Path(self.temp_dir.name) / "mapped.parquet"
        frame = pl.DataFrame(
            {
                "date": [day, day, day, day],
                "drive_id": ["HEALTHY", "WATCH", "MOVE", "RETIRE"],
                "drive_model": ["M"] * 4,
                "smart_5_raw": [0.0, 100.0, 100.0, 100.0],
                "smart_197_raw": [0.0, 0.0, 50.0, 50.0],
                "smart_198_raw": [0.0, 0.0, 25.0, 50.0],
                "smart_196_raw": [0.0, 0.0, 0.0, 50.0],
                "smart_187_raw": [0.0, 0.0, 0.0, 50.0],
                "smart_188_raw": [0.0, 0.0, 0.0, 50.0],
            }
        )
        frame.write_parquet(mapped)
        prior = frame.with_columns(pl.lit(day - dt.timedelta(days=1)).alias("date"))
        with mock.patch.object(intake, "read_history", return_value=prior):
            scored, info = intake._score_synthetic_demo(
                day, {"mapped_file": str(mapped)}
            )

        rows = {row["drive_id"]: row for row in scored.to_dicts()}
        self.assertEqual(rows["HEALTHY"]["action"], "No action")
        self.assertEqual(rows["WATCH"]["action"], "Watch")
        self.assertEqual(rows["MOVE"]["action"], "Move data")
        self.assertEqual(rows["RETIRE"]["action"], "Retire drive")
        self.assertFalse(rows["WATCH"]["approval_required"])
        self.assertTrue(rows["MOVE"]["approval_required"])
        self.assertTrue(rows["RETIRE"]["approval_required"])
        self.assertTrue(all(row["result_type"] == "SIMULATION ONLY" for row in rows.values()))
        self.assertTrue(all(row["execution_status"] == "Not executed" for row in rows.values()))
        self.assertTrue(info["simulation_only"])
        self.assertEqual(info["feature_window_days"], 30)
        self.assertEqual(info["prior_history_days_available"], 1)
        self.assertTrue(Path(info["features_file"]).is_file())
        saved_features = pl.read_parquet(info["features_file"])
        self.assertIn("smart_5_raw_simulation_feature", saved_features.columns)

    def test_stop_writes_band_requires_simulated_approval(self) -> None:
        result = pl.DataFrame({"p_fail": [0.40]}).with_columns(
            intake._simulation_decision_expr().alias("action")
        ).with_columns(
            pl.col("action").is_in(["Stop writes", "Move data", "Retire drive"]).alias("approval_required")
        )
        self.assertEqual(result["action"].item(), "Stop writes")
        self.assertTrue(result["approval_required"].item())


if __name__ == "__main__":
    unittest.main()
