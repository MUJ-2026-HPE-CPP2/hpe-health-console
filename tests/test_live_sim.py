"""The live simulation stays off the Q3 replay and does not invent scores."""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import polars as pl

from src.dashboards.web_api.frozen_score import RECORDED_SCORES, _source_dates, score_day
from src.live_sim.generate import (
    ANCHOR,
    ERROR_COUNTERS,
    FORBIDDEN_LOG_COLUMNS,
    RACK_COUNT,
    SLOTS_PER_RACK,
    choose_worsening,
    delta_pools,
    generate_horizon,
    log_rows,
    select_fleet,
    step_states,
)
from src.live_sim.service import hidden_failure_check


def _state(drive_id: str, hours: float, realloc: float = 0.0) -> dict:
    row = {
        "drive_id": drive_id,
        "drive_model": "ST8000NM0055",
        "model_family": "seagate",
        "capacity_gb": 8000.0,
        "power_on_hours": hours,
    }
    for name in ERROR_COUNTERS:
        row[name] = realloc if name == "reallocated_sector_count" else 0.0
    return row


class LiveSimGenerationTests(unittest.TestCase):
    def test_selected_serials_are_on_the_real_anchor_day(self) -> None:
        recorded = RECORDED_SCORES / f"date={ANCHOR.isoformat()}.parquet"
        if not recorded.is_file():
            self.skipTest("recorded Q3 daily scores are not in this checkout")
        fleet = select_fleet()
        ids = [drive["drive_id"] for rack in fleet["racks"] for drive in rack["drives"]]
        self.assertEqual(len(fleet["racks"]), RACK_COUNT)
        self.assertEqual(len(ids), RACK_COUNT * SLOTS_PER_RACK)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertNotEqual(fleet["site"], "unplaced")
        found = (
            pl.scan_parquet(recorded)
            .filter(pl.col("drive_id").is_in(ids))
            .select("drive_id")
            .unique()
            .collect()
        )
        self.assertEqual(found.height, len(ids))
        truth = choose_worsening(ids)
        self.assertLess(len(truth), len(ids) * 0.05)
        self.assertTrue(set(truth).issubset(ids))
        for failure in truth.values():
            self.assertGreaterEqual(failure, dt.date(2026, 10, 8))
            self.assertLessEqual(failure, dt.date(2026, 10, 30))

    def test_next_day_moves_forward_and_hides_the_failure(self) -> None:
        history = pl.DataFrame(
            {
                "drive_id": ["A", "A", "B", "B"],
                "date": [dt.date(2026, 9, 29), dt.date(2026, 9, 30)] * 2,
                "power_on_hours": [100.0, 130.0, 50.0, 80.0],
                "reallocated_sector_count": [1.0, 1.0, 4.0, 6.0],
                "reported_uncorrectable_errors": [0.0, 0.0, 0.0, 0.0],
                "command_timeout": [0.0, 0.0, 0.0, 0.0],
                "reallocation_event_count": [0.0, 0.0, 0.0, 0.0],
                "current_pending_sector_count": [0.0, 0.0, 0.0, 0.0],
                "offline_uncorrectable": [0.0, 0.0, 0.0, 0.0],
            }
        )
        pools = delta_pools(history)
        self.assertEqual(pools["per_drive"]["A"]["power_on_hours"], [30.0])
        self.assertIn(0.0, pools["per_drive"]["A"]["reallocated_sector_count"])
        self.assertIn(2.0, pools["per_drive"]["B"]["reallocated_sector_count"])
        states = [_state("A", 130.0, 1.0), _state("B", 80.0, 6.0)]
        nxt = step_states(
            states,
            pools,
            {"B": dt.date(2026, 10, 2)},
            dt.date(2026, 10, 1),
            random.Random(1),
        )
        by_id = {row["drive_id"]: row for row in nxt}
        self.assertGreater(by_id["A"]["power_on_hours"], 130.0)
        self.assertGreaterEqual(by_id["A"]["reallocated_sector_count"], 1.0)
        self.assertGreaterEqual(by_id["B"]["reallocated_sector_count"], 6.0)
        hidden = step_states(
            states, pools, {"A": dt.date(2026, 10, 1)}, dt.date(2026, 10, 1), random.Random(1)
        )
        self.assertNotIn("A", {row["drive_id"] for row in hidden})
        generated = generate_horizon(states, pools, {"A": dt.date(2026, 10, 8)})
        october_first = generated[dt.date(2026, 10, 1)]
        self.assertIn("A", {row["drive_id"] for row in october_first})
        self.assertNotIn("A", {row["drive_id"] for row in generated[dt.date(2026, 10, 8)]})
        for row in october_first:
            for name in FORBIDDEN_LOG_COLUMNS:
                self.assertNotIn(name, row)

    def test_log_rows_do_not_carry_a_failure_date(self) -> None:
        meta = {
            "site": "sac0",
            "order": ["DRIVE-A"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "history" / "date=2026-10-03"
            folder.mkdir(parents=True)
            pl.DataFrame(
                {
                    "date": [dt.date(2026, 10, 3)],
                    "drive_id": ["DRIVE-A"],
                    "power_on_hours": [120.0],
                    "reallocated_sector_count": [0.0],
                    "reported_uncorrectable_errors": [None],
                    "command_timeout": [0.0],
                    "reallocation_event_count": [0.0],
                    "current_pending_sector_count": [0.0],
                    "offline_uncorrectable": [0.0],
                }
            ).write_parquet(folder / "drives.parquet")
            rows = log_rows(dt.date(2026, 10, 3), meta, root)
        blob = json.dumps(rows)
        self.assertNotIn("failure", blob)
        self.assertEqual(rows[0]["drive"], "DRIVE-A")
        self.assertEqual(rows[0]["s9_hours"], 120)
        self.assertIsNone(rows[0]["s194_temp"])
        self.assertIsNone(rows[0]["s199_crc"])
        self.assertIsNone(rows[0]["s187_uncorr"])


class LiveSimScoreScopeTests(unittest.TestCase):
    def test_history_only_does_not_pull_the_recorded_fleet(self) -> None:
        day = dt.date(2026, 10, 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for offset in range(0, 31):
                current = day - dt.timedelta(days=offset)
                frame = pl.DataFrame(
                    {
                        "date": [current],
                        "drive_id": ["DRIVE-A"],
                        "drive_model": ["ST8000NM0055"],
                        "capacity_bytes": [8_000_000_000_000],
                        "smart_9_raw": [1000 + offset],
                        "smart_5_raw": [0],
                        "smart_197_raw": [0],
                        "smart_198_raw": [0],
                        "smart_187_raw": [0],
                        "smart_188_raw": [0],
                        "smart_194_raw": [30],
                        "smart_7_raw": [0],
                        "smart_196_raw": [0],
                        "smart_199_raw": [0],
                    }
                )
                folder = root / f"date={current.isoformat()}"
                folder.mkdir()
                frame.write_parquet(folder / "drives.parquet")
                (folder / "manifest.json").write_text(json.dumps({"date": current.isoformat()}))
            dates = _source_dates(day, root, include_recorded=False)
            self.assertEqual(len(dates), 31)
            # September days written into this run's history are used.
            # Recorded Q3 fleet days that were not written here are not.
            self.assertIn(dt.date(2026, 9, 4), dates)
            self.assertNotIn(dt.date(2026, 7, 1), dates)
            scored, info = score_day(day, history_root=root, include_recorded=False)
        self.assertEqual(scored.height, 1)
        self.assertEqual(scored["drive_id"][0], "DRIVE-A")
        self.assertTrue(scored["p_fail"].is_between(0, 1).all())
        self.assertEqual(info["scorer"], "frozen_runs/stack_chrono_h30_seed0")
        self.assertFalse(info["simulation_only"])


class HiddenFailureCheckTests(unittest.TestCase):
    def test_check_stays_empty_until_every_simulated_day_is_scored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hidden_truth.json").write_text(
                json.dumps({"drives": [{"drive_id": "A", "failure_date": "2026-10-10"}]})
            )
            early = hidden_failure_check(root, {})
            self.assertFalse(early["ready"])
            self.assertIsNone(early["caught"])
            self.assertIsNone(early["missed"])
            self.assertIsNone(early["false_alarms"])
            scored = root / "scored"
            scored.mkdir()
            (scored / "watch.json").write_text(json.dumps({"watch_line": 0.9}))
            for offset in range(1, 31):
                day = dt.date(2026, 10, offset)
                pl.DataFrame(
                    {
                        "drive_id": ["A", "B", "C"],
                        "p_fail": [0.99 if day < dt.date(2026, 10, 10) else 0.1, 0.01, 0.2],
                        "action": [
                            "Retire drive" if day == dt.date(2026, 10, 9) else "Watch",
                            "No action",
                            "Stop writes" if day == dt.date(2026, 10, 1) else "No action",
                        ],
                    }
                ).write_parquet(scored / f"date={day.isoformat()}.parquet")
            (root / "hidden_truth.json").write_text(
                json.dumps(
                    {
                        "drives": [
                            {"drive_id": "A", "failure_date": "2026-10-10"},
                            {"drive_id": "B", "failure_date": "2026-10-20"},
                        ]
                    }
                )
            )
            done = hidden_failure_check(root, {})
        self.assertTrue(done["ready"])
        self.assertEqual(done["caught"], 1)
        self.assertEqual(done["missed"], 1)
        self.assertEqual(done["prevented"], 1)
        self.assertEqual(done["false_alarms"], 1)
        self.assertNotIn(os.environ.get("HPE_LIVE_SIM_ROOT", "data/drive_history"), str(root))
