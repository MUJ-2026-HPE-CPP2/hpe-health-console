"""Write one Backblaze-shaped daily CSV from a recorded Q3 score file.

The recorded files are not raw Backblaze extracts. This rebuilds the columns
Drive log intake accepts, so a recorded day can be uploaded and scored again.
Seek error rate, temperature and UDMA CRC are not in the recorded files and
are left empty.

Example:
    uv run python scripts/export_recorded_day.py 2026-08-16 -o /tmp/2026-08-16.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.repo_paths import REPO_ROOT

SCORES = REPO_ROOT / "data" / "tmp" / "demo_q3" / "daily_scores"
CATALOG = REPO_ROOT / "data" / "demo" / "q3_replay" / "drives.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", help="YYYY-MM-DD")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    source = SCORES / f"date={args.day}.parquet"
    if not source.is_file():
        raise SystemExit(f"No recorded day at {source}")
    frame = pl.read_parquet(source)
    catalog = pl.read_parquet(CATALOG).select("drive_id", "datacenter")
    frame = frame.join(catalog, on="drive_id", how="left")
    out = frame.select(
        pl.col("date").cast(pl.Utf8),
        pl.col("drive_id").alias("serial_number"),
        pl.col("drive_model").alias("model"),
        (pl.col("capacity_gb").cast(pl.Float64) * 1_000_000_000)
        .cast(pl.Int64)
        .alias("capacity_bytes"),
        pl.col("datacenter"),
        pl.lit(0).alias("failure"),
        pl.col("reallocated_sector_count").alias("smart_5_raw"),
        pl.col("power_on_hours").alias("smart_9_raw"),
        pl.col("reported_uncorrectable_errors").alias("smart_187_raw"),
        pl.col("command_timeout").alias("smart_188_raw"),
        pl.col("reallocation_event_count").alias("smart_196_raw"),
        pl.col("current_pending_sector_count").alias("smart_197_raw"),
        pl.col("offline_uncorrectable").alias("smart_198_raw"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(args.output)
    print(f"Wrote {out.height} drives to {args.output}")


if __name__ == "__main__":
    main()
