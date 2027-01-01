"""Write, merge and check the daily drive-log CSV that the operator console accepts.

One file is one day: a ``date`` column holding a single date, one row per drive, the
identity columns, then ``smart_<id>_raw`` columns. This is the layout of the Backblaze
daily files, which is what Drive log intake reads (``src.dashboards.web_api.intake``).
"""

from __future__ import annotations

import csv
import datetime as dt
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.collector.smartctl import SMART_COLUMNS, DriveRecord

IDENTITY_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
#: Optional site columns the console shows on its Sites page. Same names as Backblaze.
LOCATION_COLUMNS = ["datacenter", "cluster_id", "vault_id", "pod_id"]
#: Columns intake refuses a file without, and those it only warns about.
REQUIRED_SMART = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw"]
OPTIONAL_SMART = [c for c in SMART_COLUMNS if c not in REQUIRED_SMART]


def column_order(extra_location: Iterable[str] = ()) -> list[str]:
    wanted = set(extra_location)
    return [*IDENTITY_COLUMNS, *[c for c in LOCATION_COLUMNS if c in wanted], *SMART_COLUMNS]


def build_rows(
    records: Sequence[DriveRecord],
    day: dt.date,
    *,
    failed: Iterable[str] = (),
    location: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, object]], list[str]]:
    """Rows for one day, sorted by serial number so the same readings give the same file.

    ``failed`` lists serial numbers to write with ``failure = 1``; every other drive gets 0.
    Returns the rows and a list of warnings.
    """
    location = dict(location or {})
    failed_set = {s.strip() for s in failed if s.strip()}
    warnings: list[str] = []
    present = {r.serial_number for r in records}
    for serial in sorted(failed_set - present):
        warnings.append(
            f"--failed {serial}: no drive with that serial number was read, so nothing was marked"
        )
    rows: list[dict[str, object]] = []
    for record in sorted(records, key=lambda r: r.serial_number):
        row: dict[str, object] = {
            "date": day.isoformat(),
            "serial_number": record.serial_number,
            "model": record.model,
            "capacity_bytes": record.capacity_bytes,
            "failure": 1 if record.serial_number in failed_set else 0,
            **location,
            **record.smart,
        }
        rows.append(row)
    return rows, warnings


def _cell(value: object) -> str:
    return "" if value is None else str(value)


def write_day_csv(
    rows: Sequence[Mapping[str, object]],
    path: Path,
    *,
    location_columns: Iterable[str] = (),
    force: bool = False,
) -> Path:
    """Write the file in one step (to a temporary name, then renamed).

    A day that already exists is not overwritten unless ``force`` is set: the console
    treats a stored day as final and rejects a different file for the same date.
    """
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists. A stored day should not change; use --force to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = column_order(location_columns)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            for row in rows:
                writer.writerow([_cell(row.get(c)) for c in columns])
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def read_day_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        return header, [{k: (v or "") for k, v in row.items() if k is not None} for row in reader]


@dataclass
class MergeSummary:
    date: str
    rows: int
    files: int
    duplicates_dropped: int


def _ordered_union(headers: Iterable[Sequence[str]]) -> list[str]:
    known = [*IDENTITY_COLUMNS, *LOCATION_COLUMNS, *SMART_COLUMNS]
    seen: list[str] = []
    for header in headers:
        for column in header:
            if column not in seen:
                seen.append(column)
    first = [c for c in known if c in seen]
    return [*first, *[c for c in seen if c not in known]]


def merge_day_files(paths: Sequence[Path], out: Path, *, force: bool = False) -> MergeSummary:
    """Join the day files of several hosts into the single file the console takes.

    All files must be for the same date. A drive in more than one file must have the same
    values in each, and is then written once; different values are an error.
    """
    if len(paths) < 2:
        raise ValueError("merge needs at least two files")
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists. Use --force to replace it.")
    headers: list[list[str]] = []
    tables: list[list[dict[str, str]]] = []
    for path in paths:
        header, rows = read_day_csv(path)
        for needed in ("date", "serial_number"):
            if needed not in header:
                raise ValueError(f"{path}: missing the {needed} column")
        headers.append(header)
        tables.append(rows)
    columns = _ordered_union(headers)

    dates = {row["date"].strip() for rows in tables for row in rows if row["date"].strip()}
    if len(dates) != 1:
        raise ValueError(
            "the files are not for one day: " + (", ".join(sorted(dates)) or "no dates found")
        )
    merged: dict[str, dict[str, str]] = {}
    dropped = 0
    for path, rows in zip(paths, tables, strict=True):
        for row in rows:
            serial = row["serial_number"].strip()
            if not serial:
                raise ValueError(f"{path}: a row has no serial number")
            full = {c: row.get(c, "").strip() for c in columns}
            if serial in merged:
                if merged[serial] != full:
                    differing = [c for c in columns if merged[serial][c] != full[c]]
                    raise ValueError(
                        f"drive {serial} is in more than one file with different values "
                        f"({', '.join(differing)})"
                    )
                dropped += 1
                continue
            merged[serial] = full

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            for serial in sorted(merged):
                writer.writerow([merged[serial][c] for c in columns])
        os.replace(temporary, out)
    finally:
        if temporary.exists():
            temporary.unlink()
    return MergeSummary(
        date=next(iter(dates)), rows=len(merged), files=len(paths), duplicates_dropped=dropped
    )


@dataclass
class CheckReport:
    path: str
    rows: int = 0
    drives: int = 0
    date: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_day_csv(path: Path) -> CheckReport:
    """Check a day file against what Drive log intake requires, without starting the console.

    Errors are what intake rejects; warnings are what it accepts and reports.
    """
    report = CheckReport(str(path))
    try:
        header, rows = read_day_csv(path)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        report.errors.append(f"the file could not be read as a CSV: {exc}")
        return report
    report.rows = len(rows)
    missing_id = [c for c in ("date", "serial_number", "model") if c not in header]
    if missing_id:
        report.errors.append(f"missing columns: {', '.join(missing_id)}")
    missing_core = [c for c in REQUIRED_SMART if c not in header]
    if missing_core:
        report.errors.append(f"missing core SMART columns: {', '.join(missing_core)}")
    if report.errors:
        return report

    dates: set[str] = set()
    for row in rows:
        value = row["date"].strip()
        if not value:
            continue
        try:
            dt.date.fromisoformat(value)
        except ValueError:
            report.errors.append(f"not a date (expected YYYY-MM-DD): {value!r}")
            return report
        dates.add(value)
    if len(dates) != 1:
        report.errors.append(
            f"expected one daily file with a single date, found {len(dates)} dates"
        )
        return report
    report.date = next(iter(dates))

    serials = [row["serial_number"].strip() for row in rows if row["date"].strip()]
    blank = sum(1 for s in serials if not s)
    if blank:
        report.warnings.append(f"{blank} rows without a serial number would be skipped")
    named = [s for s in serials if s]
    report.drives = len(set(named))
    if len(named) != report.drives:
        report.warnings.append(f"{len(named) - report.drives} duplicate drive rows on the same day")

    smart_present = [c for c in SMART_COLUMNS if c in header]
    for column in smart_present:
        filled = 0
        for row in rows:
            text = row[column].strip()
            if not text:
                continue
            try:
                number = float(text)
            except ValueError:
                report.errors.append(f"{column}: {text!r} is not a number")
                return report
            filled += 1
            if number < 0:
                report.warnings.append(f"{column}: negative value {text}")
        report.coverage[column] = round(filled / max(len(rows), 1), 4)
    for column in OPTIONAL_SMART:
        if column not in header:
            report.warnings.append(f"{column} is not in the file")
    if "capacity_bytes" not in header:
        report.warnings.append("capacity_bytes is not in the file; it would be left empty")
    if "failure" in header:
        odd = {row["failure"].strip() for row in rows} - {"", "0", "1"}
        if odd:
            report.warnings.append(f"failure holds values other than 0 and 1: {sorted(odd)}")
    return report
