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

    def test_frozen_model_is_the_default_when_thirty_days_are_stored(self) -> None:
        day = dt.date(2026, 8, 16)
        missing = intake.scoring_plan(day, recorded=False, prior=14, need=30)
        self.assertEqual(missing["status"], "not_scored")
        self.assertEqual(missing["mode"], "frozen_model")
        self.assertIn("14 of 30", missing["reason"])
        self.assertNotIn("synthetic_smart_heuristic", missing.get("scorer", ""))

        ready = intake.scoring_plan(day, recorded=False, prior=30, need=30)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["mode"], "frozen_model")
        self.assertEqual(ready["scorer"], "frozen_runs/stack_chrono_h30_seed0")
        self.assertFalse(ready["simulation_only"])

        os.environ["HPE_ENABLE_SYNTHETIC_SCORING"] = "1"
        still_frozen = intake.scoring_plan(day, recorded=False, prior=30, need=30)
        self.assertEqual(still_frozen["mode"], "frozen_model")
        fallback = intake.scoring_plan(day, recorded=False, prior=3, need=30)
        self.assertEqual(fallback["status"], "ready")
        self.assertEqual(fallback["mode"], "synthetic_demo")
        self.assertTrue(fallback["simulation_only"])
        self.assertIn("not model scores", fallback["reason"])

    def test_duplicate_upload_does_not_keep_a_second_copy(self) -> None:
        csv_path = Path(self.temp_dir.name) / "day.csv"
        csv_path.write_text(
            "date,serial_number,model,capacity_bytes,datacenter,"
            "smart_5_raw,smart_197_raw,smart_198_raw,smart_187_raw,smart_188_raw\n"
            "2026-08-16,S1,ST8000NM0055,16000000000000,site-a,0,0,0,0,0\n"
        )
        with csv_path.open("rb") as handle:
            first = intake.receive(handle, "day.csv")
        self.assertTrue(first["accepted"])
        with csv_path.open("rb") as handle:
            second = intake.receive(handle, "day.csv")
        self.assertTrue(second.get("duplicate"))
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(len(list(Path("data/intake").glob("*/result.json"))), 1)
        self.assertTrue(any("already uploaded" in warning for warning in second.get("warnings") or []))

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

    def test_daily_console_exposes_all_simulated_actions_and_approvals(self) -> None:
        day = "2026-12-01"
        root = Path(self.temp_dir.name) / "intake"
        folder = root / "upload-1"
        folder.mkdir(parents=True)
        pl.DataFrame(
            {
                "drive_id": ["WATCH", "STOP", "MOVE", "RETIRE", "HEALTHY"],
                "drive_model": ["M"] * 5,
                "datacenter": ["site-a"] * 5,
                "smart_5_raw": [1, 2, 3, 4, 0],
                "smart_197_raw": [0, 1, 2, 3, 0],
            }
        ).write_parquet(folder / "logs.parquet")
        pl.DataFrame(
            {
                "drive_id": ["WATCH", "STOP", "MOVE", "RETIRE", "HEALTHY"],
                "p_fail": [0.30, 0.40, 0.60, 0.80, 0.05],
                "action": ["Watch", "Stop writes", "Move data", "Retire drive", "No action"],
                "approval_required": [False, True, True, True, False],
                "approval_status": ["Not required", "Pending (simulation)", "Pending (simulation)", "Pending (simulation)", "Not required"],
            }
        ).write_parquet(folder / "scores.parquet")
        result = {
            "id": "upload-1",
            "accepted": True,
            "drive_logs": 5,
            "scoring": {
                "status": "done",
                "simulation_only": True,
                "scoring_notice": "SIMULATION ONLY",
                "actions": 4,
                "watch": 1,
                "protective": 3,
                "pending_approval": 3,
                "healthy_scored": 1,
                "at_risk": 4,
                "scored_drives": 5,
                "feature_window_days": 30,
                "prior_history_days_available": 2,
            },
        }
        with (
            mock.patch.object(intake, "INTAKE_ROOT", root),
            mock.patch.object(intake, "daily_console_dates", return_value=[{"date": day, "upload_id": "upload-1"}]),
            mock.patch.object(intake, "get", return_value=result),
            mock.patch.object(intake, "site_breakdown", return_value=[{"site": "site-a", "drive_logs": 5, "at_risk": 4}]),
        ):
            console = intake.daily_console_day(day)

        self.assertIsNotNone(console)
        self.assertEqual(console["source"], "daily_upload")
        self.assertTrue(console["simulation_only"])
        self.assertEqual(console["kpis"]["drive_logs"], 5)
        self.assertEqual(len(console["queue"]), 4)
        self.assertEqual(len(console["approvals"]), 3)
        self.assertEqual(
            {row["action"] for row in console["approvals"]},
            {"Stop writes", "Move data", "Retire drive"},
        )
        self.assertEqual(console["drive_logs_sample"][0]["execution_status"], "Not executed")
        self.assertEqual(console["feature_window"]["prior_history_days_available"], 2)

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
