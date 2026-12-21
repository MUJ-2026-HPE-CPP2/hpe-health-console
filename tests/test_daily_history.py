from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import polars as pl

from src.dashboards.web_api.daily_history import (
    HistoryConflict,
    available_dates,
    persist_daily_history,
    read_history,
)


class DailyHistoryTests(unittest.TestCase):
    def test_same_upload_is_idempotent_and_history_is_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "history"
            raw = Path(tmp) / "daily.csv"
            raw.write_text("date,drive_id,drive_model\n2026-12-01,abc,MODEL\n")
            mapped = Path(tmp) / "mapped.parquet"
            pl.DataFrame(
                {
                    "date": [__import__("datetime").date(2026, 12, 1)],
                    "drive_id": ["ABC"],
                    "drive_model": ["MODEL"],
                }
            ).write_parquet(mapped)

            first = persist_daily_history(
                date="2026-12-01", mapped_path=mapped, raw_path=raw,
                upload_id="upload-1", root=root,
            )
            second = persist_daily_history(
                date="2026-12-01", mapped_path=mapped, raw_path=raw,
                upload_id="upload-2", root=root,
            )

            self.assertEqual(first["status"], "stored")
            self.assertEqual(second["status"], "duplicate")
            self.assertEqual(available_dates(root), [__import__("datetime").date(2026, 12, 1)])
            history = read_history(
                through=__import__("datetime").date(2026, 12, 1), root=root
            )
            self.assertEqual(history.height, 1)

    def test_different_upload_for_existing_date_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "history"
            raw = Path(tmp) / "daily.csv"
            raw.write_text("original")
            mapped = Path(tmp) / "mapped.parquet"
            pl.DataFrame({"drive_id": ["ABC"]}).write_parquet(mapped)
            persist_daily_history(
                date="2026-12-01", mapped_path=mapped, raw_path=raw,
                upload_id="upload-1", root=root,
            )
            raw.write_text("corrected")
            with self.assertRaises(HistoryConflict):
                persist_daily_history(
                    date="2026-12-01", mapped_path=mapped, raw_path=raw,
                    upload_id="upload-2", root=root,
                )


if __name__ == "__main__":
    unittest.main()
