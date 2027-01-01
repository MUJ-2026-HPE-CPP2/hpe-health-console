"""The realistic fleet replays real failures, and leaks nothing about them into the logs."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import polars as pl

from src.live_sim import generate
from src.live_sim.recorded_failures import (
    build_recorded_fleet,
    load_donors,
    match_failures,
    replayed_rows,
)

DAY8 = dt.date(2026, 10, 8)
NEED = 8 + generate.HISTORY_DAYS - 1


def _donor(name: str, days_left: list[int], model: str = "M1") -> pl.DataFrame:
    fails = dt.date(2026, 9, 20)
    return pl.DataFrame(
        {
            "drive_id": [name] * len(days_left),
            "date": [fails - dt.timedelta(days=k) for k in days_left],
            "drive_model": [model] * len(days_left),
            "capacity_gb": [8000.0] * len(days_left),
            **{c: [float(1000 - k) for k in days_left] for c in generate.SMART_COLUMNS},
            "failure_date": [fails] * len(days_left),
            "days_left": days_left,
        }
    )


class MatchingTests(unittest.TestCase):
    def test_donor_has_the_same_model_and_nothing_is_used_twice(self) -> None:
        full = list(range(1, NEED + 1))
        donors = pl.concat([_donor("D1", full), _donor("D2", full), _donor("D3", full, "M2")])
        fleet = {"A": "M1", "B": "M1", "C": "M3"}
        matches = match_failures([DAY8, DAY8], fleet, donors, seed=1)
        self.assertEqual({m["drive_id"] for m in matches}, {"A", "B"})
        self.assertEqual({m["donor"] for m in matches}, {"D1", "D2"})
        with self.assertRaises(RuntimeError):
            match_failures([DAY8] * 3, fleet, donors, seed=1)

    def test_broken_or_short_records_are_refused_unless_gaps_are_allowed(self) -> None:
        silent = _donor("D1", list(range(5, NEED + 1)))
        short = _donor("D1", list(range(1, NEED)))
        with self.assertRaises(RuntimeError):
            match_failures([DAY8], {"A": "M1"}, silent, seed=1)
        self.assertEqual(
            match_failures([DAY8], {"A": "M1"}, silent, seed=1, allow_gaps=True)[0]["donor"], "D1"
        )
        with self.assertRaises(RuntimeError):
            match_failures([DAY8], {"A": "M1"}, short, seed=1, allow_gaps=True)

    def test_readings_land_the_same_number_of_days_before_failure(self) -> None:
        donors = _donor("D1", [1, 2, 3])
        rows = replayed_rows([{"drive_id": "A", "failure_date": DAY8, "donor": "D1"}], donors)
        self.assertEqual(set(rows["drive_id"]), {"A"})
        last = rows.filter(pl.col("date") == dt.date(2026, 10, 7))
        self.assertEqual(last["reallocated_sector_count"].to_list(), [999.0])
        self.assertLess(rows["date"].max(), DAY8)


@unittest.skipUnless(
    (generate.RECORDED_SCORES / f"date={generate.ANCHOR.isoformat()}.parquet").is_file(),
    "recorded Q3 daily scores are not in this checkout",
)
class BuiltFleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        base = Path(cls.tmp.name)
        generate.build_fleet(base / "default" / "fleet")
        build_recorded_fleet(base / "a")
        build_recorded_fleet(base / "b")
        cls.default = base / "default" / "fleet"
        cls.fleet, cls.again = base / "a" / "fleet", base / "b" / "fleet"
        cls.truth = json.loads((cls.fleet / "hidden_truth.json").read_text())["drives"]

    @staticmethod
    def _logs(fleet: Path) -> pl.DataFrame:
        files = sorted((fleet / "history").glob("date=*/drives.parquet"))
        frames = [pl.read_parquet(f) for f in files]
        return pl.concat(frames, how="vertical_relaxed").sort("drive_id", "date")

    def test_logs_hold_no_label_no_donor_and_no_day_after_failure(self) -> None:
        default, logs = self._logs(self.default), self._logs(self.fleet)
        self.assertEqual(logs.schema, default.schema)
        for name in generate.FORBIDDEN_LOG_COLUMNS:
            self.assertNotIn(name, logs.columns)
        self.assertEqual(set(logs["drive_id"]), set(default["drive_id"]))
        public = [p for p in self.fleet.rglob("*.json") if p.name != "hidden_truth.json"]
        text = "".join(p.read_text() for p in public)
        for row in self.truth:
            self.assertNotIn(row["donor"], set(logs["drive_id"]))
            self.assertNotIn(row["donor"], text)
            seen = logs.filter(pl.col("drive_id") == row["drive_id"])["date"]
            self.assertEqual(
                seen.max(), dt.date.fromisoformat(row["failure_date"]) - dt.timedelta(days=1)
            )

    def test_readings_equal_the_real_record(self) -> None:
        logs = self._logs(self.fleet)
        fleet_ids = set(logs["drive_id"])
        donors = load_donors(set(logs["drive_model"].drop_nulls()), fleet_ids)
        for row in self.truth:
            fails = dt.date.fromisoformat(row["failure_date"])
            mine = logs.filter(pl.col("drive_id") == row["drive_id"]).with_columns(
                (pl.lit(fails) - pl.col("date")).dt.total_days().alias("days_left")
            )
            real = donors.filter(pl.col("drive_id") == row["donor"])
            both = mine.join(real, on="days_left", suffix="_real")
            self.assertEqual(both.height, mine.height)
            self.assertEqual(both["drive_model"].to_list(), both["drive_model_real"].to_list())
            for name in generate.SMART_COLUMNS:
                self.assertTrue(both[name].eq_missing(both[f"{name}_real"]).all(), name)

    def test_only_failing_drives_differ_from_the_default_fleet(self) -> None:
        old = {row["drive_id"] for row in generate.read_hidden_truth(self.default)}
        new = {row["drive_id"] for row in self.truth}
        self.assertEqual(
            sorted(row["failure_date"] for row in generate.read_hidden_truth(self.default)),
            sorted(row["failure_date"] for row in self.truth),
        )
        same = ~pl.col("drive_id").is_in(sorted(old | new))
        default, logs = self._logs(self.default), self._logs(self.fleet)
        self.assertTrue(default.filter(same).equals(logs.filter(same)))
        for drive_id in old - new:  # healthy here, so it reports to the end
            self.assertEqual(
                logs.filter(pl.col("drive_id") == drive_id)["date"].max(),
                generate.simulated_days()[-1],
            )

    def test_the_same_draw_gives_the_same_fleet(self) -> None:
        self.assertTrue(self._logs(self.fleet).equals(self._logs(self.again)))


if __name__ == "__main__":
    unittest.main()
