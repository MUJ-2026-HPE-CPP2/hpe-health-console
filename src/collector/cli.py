"""Command line for the SMART collector.

    collect   read the drives on this machine with smartctl and write the day file
    convert   make the day file from saved ``smartctl --json`` output
    merge     join the day files of several machines into one
    check     test a day file against what Drive log intake requires

Run it as ``uv run python scripts/collect_smart.py <command> --help``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from src.collector.dayfile import (
    LOCATION_COLUMNS,
    build_rows,
    check_day_csv,
    merge_day_files,
    write_day_csv,
)
from src.collector.smartctl import (
    CollectResult,
    Device,
    Runner,
    SmartctlError,
    SmartctlNotFound,
    check_device_type,
    collect_drives,
    find_smartctl,
    make_runner,
    parse_device_spec,
    read_saved_json,
    scan_devices,
)

DEFAULT_OUT_DIR = Path("smart_daily")
NEXT_STEP = (
    "Next: open the console, choose Drive log intake and upload this file. "
    "The console scores a day only when the 30 days before it are already stored."
)


def _parse_date(text: str) -> dt.date:
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a date (use YYYY-MM-DD): {text!r}") from exc


def _add_day_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--date", type=_parse_date, help="the day of the readings (default: today)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("-o", "--out", type=Path, help="the file to write")
    where.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"folder for YYYY-MM-DD.csv (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument("--force", action="store_true", help="replace a file that already exists")
    parser.add_argument(
        "--dry-run", action="store_true", help="show what would be written; write nothing"
    )
    parser.add_argument(
        "--failed",
        action="append",
        default=[],
        metavar="SERIAL",
        help="write failure=1 for this serial number (repeat for more); all others get 0",
    )
    parser.add_argument(
        "--failed-file", type=Path, help="a file with one failed serial number per line"
    )
    for column in LOCATION_COLUMNS:
        parser.add_argument(
            "--" + column.replace("_", "-"),
            dest=column,
            help=f"value for the {column} column on every row (shown on the console's Sites page)",
        )
    parser.add_argument(
        "--include-nvme",
        action="store_true",
        help="also write NVMe drives, with only power-on hours and temperature",
    )
    parser.add_argument(
        "--keep-model-suffix",
        action="store_true",
        help="keep smartctl's -<code> ending on model names (Backblaze names do not have it)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="collect_smart.py",
        description="Make the daily drive-log CSV for the operator console from real drives.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="read drives with smartctl")
    _add_day_options(collect)
    collect.add_argument("--smartctl", help="path to smartctl (default: the one on PATH)")
    collect.add_argument(
        "--device",
        action="append",
        default=[],
        metavar="NAME[:TYPE]",
        help="a drive to read, for example /dev/sda or /dev/sda:sat (default: scan)",
    )
    collect.add_argument(
        "--device-type",
        metavar="TYPE",
        help="smartctl -d type for every drive, for example sat for a USB case",
    )
    collect.add_argument("--timeout", type=float, default=60.0, help="seconds to wait per drive")

    convert = commands.add_parser("convert", help="use saved smartctl --json output")
    _add_day_options(convert)
    convert.add_argument("paths", nargs="+", type=Path, help="JSON files, or folders of them")

    merge = commands.add_parser("merge", help="join day files from several machines")
    merge.add_argument("files", nargs="+", type=Path, help="two or more day files, one date")
    merge.add_argument("-o", "--out", type=Path, required=True)
    merge.add_argument("--force", action="store_true")

    check = commands.add_parser("check", help="test a day file against the console's rules")
    check.add_argument("file", type=Path)
    return parser


def _failed_serials(args: argparse.Namespace) -> list[str]:
    serials = list(args.failed)
    if args.failed_file:
        for line in args.failed_file.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if text and not text.startswith("#"):
                serials.append(text)
    return serials


def _output_path(args: argparse.Namespace, day: dt.date) -> Path:
    return args.out if args.out else args.out_dir / f"{day.isoformat()}.csv"


def _print_collect(result: CollectResult, day: dt.date, tried: int | None) -> None:
    attempted = f" from {tried} devices" if tried is not None else ""
    print(f"Read {len(result.records)} drives{attempted} for {day.isoformat()}")
    for record in result.records:
        health = {True: "passed", False: "FAILED", None: "not reported"}[record.smart_passed]
        print(f"  {record.device}: {record.model} {record.serial_number}  (SMART health {health})")
    for item in result.skipped:
        print(f"  skipped {item.device}: {item.reason}")
    if result.records:
        total = len(result.records)
        counted = {
            column: sum(1 for r in result.records if r.smart[column] is not None)
            for column in result.records[0].smart
        }
        shown = ", ".join(
            f"{c.removeprefix('smart_').removesuffix('_raw')}:{n}/{total}"
            for c, n in counted.items()
        )
        print(f"  attributes read (id:drives with a value): {shown}")
    failing = [r.serial_number for r in result.records if r.smart_passed is False]
    if failing:
        print(f"  drives whose own SMART health check says FAILED: {', '.join(failing)}")


def _finish_day(
    args: argparse.Namespace, result: CollectResult, day: dt.date, tried: int | None
) -> int:
    _print_collect(result, day, tried)
    if not result.records:
        print("No drives could be read, so no file was written.", file=sys.stderr)
        return 1
    location = {c: getattr(args, c) for c in LOCATION_COLUMNS if getattr(args, c)}
    rows, warnings = build_rows(
        result.records, day, failed=_failed_serials(args), location=location
    )
    for warning in warnings:
        print(f"  warning: {warning}")
    path = _output_path(args, day)
    if args.dry_run:
        print(f"Dry run: {len(rows)} rows would be written to {path}")
        return 0
    try:
        write_day_csv(rows, path, location_columns=location, force=args.force)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Wrote {path} ({len(rows)} rows)")
    print(NEXT_STEP)
    return 0


def _run_collect(args: argparse.Namespace, runner: Runner | None, today: dt.date) -> int:
    try:
        smartctl = find_smartctl(args.smartctl)
        run = runner or make_runner(args.timeout)
        if args.device_type:
            check_device_type(args.device_type)
        if args.device:
            devices = [parse_device_spec(spec) for spec in args.device]
        else:
            devices = scan_devices(smartctl, run)
        if args.device_type:
            devices = [Device(d.name, args.device_type) for d in devices]
        if not devices:
            print(
                "smartctl --scan found no drives. Try running with sudo, or pass --device.",
                file=sys.stderr,
            )
            return 1
        result = collect_drives(
            smartctl,
            devices,
            run,
            include_nvme=args.include_nvme,
            keep_model_suffix=args.keep_model_suffix,
        )
    except (SmartctlNotFound, SmartctlError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return _finish_day(args, result, args.date or today, len(devices))


def _run_convert(args: argparse.Namespace, today: dt.date) -> int:
    missing = [str(p) for p in args.paths if not p.exists()]
    if missing:
        print("not found: " + ", ".join(missing), file=sys.stderr)
        return 1
    result = read_saved_json(
        args.paths, include_nvme=args.include_nvme, keep_model_suffix=args.keep_model_suffix
    )
    return _finish_day(args, result, args.date or today, None)


def _run_merge(args: argparse.Namespace) -> int:
    try:
        summary = merge_day_files(args.files, args.out, force=args.force)
    except (FileExistsError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"Merged {summary.files} files into {args.out}: {summary.rows} drives for {summary.date}"
        + (
            f" ({summary.duplicates_dropped} repeated rows dropped)"
            if summary.duplicates_dropped
            else ""
        )
    )
    return 0


def _run_check(args: argparse.Namespace) -> int:
    report = check_day_csv(args.file)
    print(f"{report.path}: {report.rows} rows, {report.drives} drives, date {report.date or '?'}")
    for error in report.errors:
        print(f"  error: {error}")
    for warning in report.warnings:
        print(f"  warning: {warning}")
    if report.ok:
        print("The console's Drive log intake should accept this file.")
        return 0
    print("The console's Drive log intake would reject this file.")
    return 1


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Runner | None = None,
    today: Callable[[], dt.date] = dt.date.today,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        return _run_collect(args, runner, today())
    if args.command == "convert":
        return _run_convert(args, today())
    if args.command == "merge":
        return _run_merge(args)
    return _run_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
