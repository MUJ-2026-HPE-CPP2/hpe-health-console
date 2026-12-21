"""Idempotent, date-partitioned storage for accepted daily drive uploads.

The intake area preserves each original upload. This module maintains a second,
canonical daily history copy used by later feature-building/scoring stages.
A date is immutable by default: byte-identical re-uploads are idempotent, while
different content for an already-ingested date is rejected as a correction
conflict rather than silently replacing history.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import polars as pl

DEFAULT_HISTORY_ROOT = Path("data/drive_history")
_history_lock = threading.Lock()


class HistoryConflict(ValueError):
    """A different upload already owns this date partition."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def persist_daily_history(
    *,
    date: str,
    mapped_path: Path,
    raw_path: Path,
    upload_id: str,
    root: Path = DEFAULT_HISTORY_ROOT,
) -> dict[str, Any]:
    """Atomically persist a mapped day, preserving one immutable version/date."""
    day = dt.date.fromisoformat(date)
    source_hash = sha256_file(raw_path)
    partition = root / f"date={day.isoformat()}"
    manifest_path = partition / "manifest.json"
    with _history_lock:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("source_sha256") == source_hash:
                return {
                    "status": "duplicate",
                    "date": day.isoformat(),
                    "path": str(partition / "drives.parquet"),
                    "original_upload_id": manifest.get("upload_id"),
                }
            raise HistoryConflict(
                f"A different daily file is already stored for {day.isoformat()}. "
                "Corrections require an explicit, audited replacement workflow."
            )

        partition.mkdir(parents=True, exist_ok=True)
        target = partition / "drives.parquet"
        temporary = partition / ".drives.parquet.tmp"
        shutil.copyfile(mapped_path, temporary)
        # Validate the completed temporary object before making it visible.
        rows = pl.scan_parquet(temporary).select(pl.len()).collect().item()
        os.replace(temporary, target)
        manifest = {
            "date": day.isoformat(),
            "upload_id": upload_id,
            "source_sha256": source_hash,
            "mapped_sha256": sha256_file(target),
            "rows": int(rows),
            "stored_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "format": "parquet",
            "schema_version": 1,
        }
        temp_manifest = partition / ".manifest.json.tmp"
        temp_manifest.write_text(json.dumps(manifest, indent=2))
        os.replace(temp_manifest, manifest_path)
        return {
            "status": "stored",
            "date": day.isoformat(),
            "path": str(target),
            "rows": int(rows),
        }


def available_dates(root: Path = DEFAULT_HISTORY_ROOT) -> list[dt.date]:
    """Return committed daily partitions only (manifest is the commit marker)."""
    if not root.exists():
        return []
    dates: list[dt.date] = []
    for manifest_path in root.glob("date=*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text())
            day = dt.date.fromisoformat(manifest["date"])
            if (manifest_path.parent / "drives.parquet").is_file():
                dates.append(day)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return sorted(set(dates))


def read_history(
    *,
    through: dt.date,
    root: Path = DEFAULT_HISTORY_ROOT,
    drive_ids: list[str] | None = None,
) -> pl.DataFrame:
    """Read stored history through a date; optionally restrict to uploaded drives."""
    paths = [
        root / f"date={day.isoformat()}" / "drives.parquet"
        for day in available_dates(root)
        if day <= through
    ]
    if not paths:
        return pl.DataFrame()
    frame = pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
    if drive_ids is not None:
        frame = frame.filter(pl.col("drive_id").is_in(drive_ids))
    return frame.sort("date")


def history_summary(root: Path = DEFAULT_HISTORY_ROOT) -> dict[str, Any]:
    dates = available_dates(root)
    return {
        "days": len(dates),
        "from": dates[0].isoformat() if dates else None,
        "to": dates[-1].isoformat() if dates else None,
        "dates": [day.isoformat() for day in dates],
    }
