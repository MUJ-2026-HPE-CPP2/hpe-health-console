from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import yaml

from src.dashboards.web_api.intake import _sha256, scoring_plan


class DailyScoringPlanTests(unittest.TestCase):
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

    def _create_assets(self) -> None:
        configs = Path("configs")
        configs.mkdir()
        feature_config = {
            "version": 1,
            "priority_smart_attributes": ["reallocated_sector_count", "current_pending_sector_count"],
            "secondary_smart_attributes": ["power_on_hours", "temperature_celsius"],
        }
        (configs / "features.yaml").write_text(yaml.safe_dump(feature_config))
        (configs / "data.yaml").write_text(
            yaml.safe_dump({"feature_maturity": {"min_history_days": 30}})
        )
        (configs / "model.yaml").write_text(
            yaml.safe_dump({"primary_horizon_days": 30, "model": {"type": "lightgbm"}})
        )

        Path("data/gold/features").mkdir(parents=True)
        Path("data/gold/features/part.parquet").write_bytes(b"prepared-gold-features")
        reference = Path("data/gold/feature_reference/v1")
        reference.mkdir(parents=True)
        for name in (
            "expected_by_model.parquet",
            "model_family_zscore_stats.parquet",
            "drive_metadata.parquet",
        ):
            (reference / name).write_bytes(b"reference-artifact")
        manifest = {
            "feature_version": 1,
            "config_sha256": {
                name: _sha256(configs / name)
                for name in ("features.yaml", "data.yaml", "model.yaml")
            },
            "canonical_attribute_names": (
                feature_config["priority_smart_attributes"]
                + feature_config["secondary_smart_attributes"]
            ),
            "model_feature_columns": ["reallocated_sector_count__mean_30d", "power_on_hours"],
        }
        (reference / "manifest.json").write_text(json.dumps(manifest))

        model = Path("frozen_runs/stack_chrono_h30_seed0")
        for name in (
            "stage1/MLmodel",
            "stage1/model.skops",
            "stage2_lightgbm/MLmodel",
            "stage2_lightgbm/model.skops",
            "stage2_cox/cox.json",
            "stage2_cox/cox_meta.json",
        ):
            path = model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        (model / "references.npz").write_bytes(b"npz-reference")
        (model / "stack.json").write_text(
            json.dumps(
                {
                    "members": {"lightgbm": "lightgbm", "cox": "cox"},
                    "weights": {"lightgbm": 0.6, "cox": 0.4},
                }
            )
        )

    def test_matching_assets_are_ready_for_frozen_scoring(self) -> None:
        self._create_assets()
        result = scoring_plan(dt.date(2026, 9, 30), recorded=True, prior=30, need=30)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["mode"], "frozen_model")
        self.assertIsNone(result["reason"])

    def test_missing_feature_reference_artifact_fails_closed(self) -> None:
        self._create_assets()
        (Path("data/gold/feature_reference/v1") / "drive_metadata.parquet").unlink()
        result = scoring_plan(dt.date(2026, 9, 30), recorded=True, prior=30, need=30)
        self.assertEqual(result["status"], "not_scored")
        self.assertIn("drive_metadata.parquet", result["reason"])

    def test_config_drift_fails_closed(self) -> None:
        self._create_assets()
        (Path("configs/features.yaml")).write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "priority_smart_attributes": ["changed_attribute"],
                    "secondary_smart_attributes": ["power_on_hours", "temperature_celsius"],
                }
            )
        )
        result = scoring_plan(dt.date(2026, 9, 30), recorded=True, prior=30, need=30)
        self.assertEqual(result["status"], "not_scored")
        self.assertIn("configuration hash mismatch", result["reason"])

    def test_incomplete_frozen_model_fails_closed(self) -> None:
        self._create_assets()
        (Path("frozen_runs/stack_chrono_h30_seed0/stage2_lightgbm/model.skops")).unlink()
        result = scoring_plan(dt.date(2026, 9, 30), recorded=True, prior=30, need=30)
        self.assertEqual(result["status"], "not_scored")
        self.assertIn("stage2_lightgbm/model.skops", result["reason"])

    def test_recorded_day_and_history_are_required(self) -> None:
        self._create_assets()
        too_little_history = scoring_plan(
            dt.date(2026, 9, 30), recorded=True, prior=29, need=30
        )
        self.assertEqual(too_little_history["status"], "not_scored")
        self.assertIn("29 of 30", too_little_history["reason"])

        unrecorded = scoring_plan(
            dt.date(2026, 9, 30), recorded=False, prior=30, need=30
        )
        self.assertEqual(unrecorded["status"], "not_scored")
        self.assertIn("not a recorded Backblaze day", unrecorded["reason"])

    def test_synthetic_demo_override_is_explicit_and_independent_of_assets(self) -> None:
        os.environ["HPE_ENABLE_SYNTHETIC_SCORING"] = "1"
        result = scoring_plan(dt.date(2026, 9, 30), recorded=False, prior=0, need=30)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["mode"], "synthetic_demo")
        self.assertIn("not a trained-model prediction", result["reason"])


if __name__ == "__main__":
    unittest.main()
