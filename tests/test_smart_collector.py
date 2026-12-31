"""Tests for the SMART collector (src/collector, scripts/collect_smart.py).

Except the two files named real_smartctl_*, which are real smartctl 7.4 output,
the JSON files in tests/fixtures/smartctl are hand-written to follow smartctl's documented
``--json`` layout (keys ``model_name``, ``serial_number``, ``user_capacity.bytes``,
``ata_smart_attributes.table[].raw.value`` and so on). They are not captured from a real
drive; the serial numbers are made up.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from src.collector import cli
from src.collector.dayfile import (
    build_rows,
    check_day_csv,
    merge_day_files,
    read_day_csv,
    write_day_csv,
)
from src.collector.smartctl import (
    SMART_COLUMNS,
    Device,
    RunResult,
    SkipDrive,
    collect_drives,
    normalize_model,
    parse_device_spec,
    parse_drive,
    read_saved_json,
    scan_devices,
)

FIXTURES = Path(__file__).parent / "fixtures" / "smartctl"
DAY = dt.date(2026, 12, 1)


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def fake_runner(by_device: dict[str, str], scan: str = "scan.json"):
    """A runner that answers like smartctl, from the fixture files."""
    calls: list[list[str]] = []

    def run(argv: Sequence[str]) -> RunResult:
        calls.append(list(argv))
        if "--scan" in argv:
            return RunResult(0, (FIXTURES / scan).read_text(encoding="utf-8"))
        name = argv[-1]
        return RunResult(0, (FIXTURES / by_device[name]).read_text(encoding="utf-8"))

    run.calls = calls  # type: ignore[attr-defined]
    return run


class ParseDriveTests(unittest.TestCase):
    def test_seagate_model_suffix_removed_and_raw_values_kept(self) -> None:
        rec = parse_drive(load("seagate_healthy.json"), device="/dev/sda")
        self.assertEqual(rec.model, "ST8000NM0055")
        self.assertEqual(rec.serial_number, "TESTSEAG0001")
        self.assertEqual(rec.capacity_bytes, 8001563222016)
        self.assertEqual(rec.smart["smart_5_raw"], 0)
        self.assertEqual(rec.smart["smart_9_raw"], 41532)
        # packed 48-bit raw values are passed through exactly as smartctl reports them
        self.assertEqual(rec.smart["smart_188_raw"], 4295032833)
        self.assertEqual(rec.smart["smart_194_raw"], 94489280546)
        self.assertIs(rec.smart_passed, True)

    def test_failing_drive_values_and_health(self) -> None:
        rec = parse_drive(load("seagate_failing.json"), device="/dev/sdb")
        self.assertEqual(rec.smart["smart_5_raw"], 1840)
        self.assertEqual(rec.smart["smart_187_raw"], 212)
        self.assertEqual(rec.smart["smart_197_raw"], 56)
        self.assertEqual(rec.smart["smart_198_raw"], 56)
        self.assertIs(rec.smart_passed, False)

    def test_missing_attributes_stay_empty(self) -> None:
        rec = parse_drive(load("toshiba_healthy.json"), device="/dev/sdc")
        self.assertEqual(rec.model, "TOSHIBA MG08ACA16TA")
        for column in ("smart_187_raw", "smart_188_raw", "smart_196_raw"):
            self.assertIsNone(rec.smart[column])
        self.assertEqual(rec.smart["smart_199_raw"], 0)

    def test_attributes_outside_the_ingested_set_are_ignored(self) -> None:
        rec = parse_drive(load("seagate_healthy.json"), device="x")
        self.assertEqual(set(rec.smart), set(SMART_COLUMNS))

    def test_keep_model_suffix(self) -> None:
        rec = parse_drive(load("seagate_healthy.json"), device="x", keep_model_suffix=True)
        self.assertEqual(rec.model, "ST8000NM0055-1RM112")

    def test_nvme_skipped_by_default_and_optional(self) -> None:
        with self.assertRaises(SkipDrive) as ctx:
            parse_drive(load("nvme_ssd.json"), device="/dev/nvme0")
        self.assertIn("NVMe", str(ctx.exception))
        rec = parse_drive(load("nvme_ssd.json"), device="/dev/nvme0", include_nvme=True)
        self.assertEqual(rec.smart["smart_9_raw"], 1200)
        self.assertEqual(rec.smart["smart_194_raw"], 41)
        self.assertIsNone(rec.smart["smart_5_raw"])

    def test_scsi_skipped_with_hint(self) -> None:
        with self.assertRaises(SkipDrive) as ctx:
            parse_drive(load("sas_scsi.json"), device="/dev/sdd")
        self.assertIn("--device-type", str(ctx.exception))

    def test_permission_denied_is_explained(self) -> None:
        with self.assertRaises(SkipDrive) as ctx:
            parse_drive(load("permission_denied.json"), device="/dev/sde")
        self.assertIn("sudo", str(ctx.exception))

    def test_real_smartctl_output_for_a_missing_device(self) -> None:
        # Captured from smartctl 7.4 (a real run), not hand-written.
        with self.assertRaises(SkipDrive) as ctx:
            parse_drive(load("real_smartctl_no_such_device.json"), device="/dev/sdz")
        self.assertIn("No such device", str(ctx.exception))

    def test_real_smartctl_empty_scan(self) -> None:
        run = fake_runner({}, scan="real_smartctl_scan_empty.json")
        self.assertEqual(scan_devices("smartctl", run), [])

    def test_no_serial_number(self) -> None:
        doc = load("seagate_healthy.json")
        doc["serial_number"] = "  "
        with self.assertRaises(SkipDrive):
            parse_drive(doc, device="x")

    def test_model_normalising(self) -> None:
        self.assertEqual(normalize_model("ST16000NM001G-2KK103"), "ST16000NM001G")
        self.assertEqual(normalize_model("WDC  WUH722222ALE6L4"), "WDC WUH722222ALE6L4")
        self.assertEqual(normalize_model("HGST HUH721212ALE600"), "HGST HUH721212ALE600")
        self.assertEqual(
            normalize_model("ST8000NM0055-1RM112", keep_suffix=True), "ST8000NM0055-1RM112"
        )


class DeviceTests(unittest.TestCase):
    def test_device_specs(self) -> None:
        self.assertEqual(parse_device_spec("/dev/sda"), Device("/dev/sda"))
        self.assertEqual(parse_device_spec("/dev/sda:sat"), Device("/dev/sda", "sat"))
        self.assertEqual(parse_device_spec("/dev/sda:cciss,0"), Device("/dev/sda", "cciss,0"))
        with self.assertRaises(ValueError):
            parse_device_spec("/dev/sda:--bad")
        with self.assertRaises(ValueError):
            parse_device_spec("-x")

    def test_scan_keeps_special_types_only(self) -> None:
        devices = scan_devices("smartctl", fake_runner({}))
        self.assertEqual(
            devices,
            [
                Device("/dev/sda"),
                Device("/dev/sdb"),
                Device("/dev/sdc", "sat"),
                Device("/dev/bus/0", "megaraid,0"),
                Device("/dev/nvme0", "nvme"),
            ],
        )

    def test_collect_passes_type_and_skips_unreadable(self) -> None:
        run = fake_runner(
            {
                "/dev/sda": "seagate_healthy.json",
                "/dev/sdc": "toshiba_healthy.json",
                "/dev/sde": "permission_denied.json",
            }
        )
        result = collect_drives(
            "smartctl", [Device("/dev/sda"), Device("/dev/sdc", "sat"), Device("/dev/sde")], run
        )
        self.assertEqual(
            [r.serial_number for r in result.records], ["TESTSEAG0001", "TESTTOSH0001"]
        )
        self.assertEqual(len(result.skipped), 1)
        self.assertEqual(result.skipped[0].device, "/dev/sde")
        sda, sdc, _ = run.calls
        self.assertNotIn("-d", sda)
        self.assertEqual(sdc[sdc.index("-d") + 1], "sat")
        # only read-only options are ever sent
        for call in run.calls:
            self.assertEqual(call[:2], ["smartctl", "--json"])
            self.assertTrue(
                set(call[2:])
                <= {
                    "--info",
                    "--attributes",
                    "--health",
                    "-d",
                    "sat",
                    "/dev/sda",
                    "/dev/sdc",
                    "/dev/sde",
                }
            )

    def test_same_serial_twice_is_kept_once(self) -> None:
        run = fake_runner({"/dev/a": "seagate_healthy.json", "/dev/b": "seagate_healthy.json"})
        result = collect_drives("smartctl", [Device("/dev/a"), Device("/dev/b")], run)
        self.assertEqual(len(result.records), 1)
        self.assertIn("already read", result.skipped[0].reason)

    def test_non_json_output_is_a_skip_not_a_crash(self) -> None:
        def run(argv: Sequence[str]) -> RunResult:
            return RunResult(0, "smartctl 6.6 (old) text output")

        result = collect_drives("smartctl", [Device("/dev/sda")], run)
        self.assertEqual(result.records, [])
        self.assertIn("7.0", result.skipped[0].reason)

    def test_saved_json_folder(self) -> None:
        result = read_saved_json([FIXTURES])
        serials = sorted(r.serial_number for r in result.records)
        self.assertEqual(serials, ["TESTSEAG0001", "TESTSEAG0002", "TESTTOSH0001", "TESTWDC00001"])
        skipped = {s.device for s in result.skipped}
        self.assertTrue(
            {"nvme_ssd.json", "sas_scsi.json", "permission_denied.json", "scan.json"} <= skipped
        )


class DayFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.records = [
            parse_drive(load("seagate_failing.json"), device="b"),
            parse_drive(load("seagate_healthy.json"), device="a"),
            parse_drive(load("toshiba_healthy.json"), device="c"),
        ]

    def test_rows_sorted_with_failure_flag(self) -> None:
        rows, warnings = build_rows(self.records, DAY, failed=["TESTSEAG0002", "NOPE"])
        self.assertEqual(
            [r["serial_number"] for r in rows], ["TESTSEAG0001", "TESTSEAG0002", "TESTTOSH0001"]
        )
        self.assertEqual([r["failure"] for r in rows], [0, 1, 0])
        self.assertEqual(len(warnings), 1)
        self.assertIn("NOPE", warnings[0])

    def test_csv_layout(self) -> None:
        rows, _ = build_rows(self.records, DAY, location={"datacenter": "lab"})
        path = write_day_csv(rows, self.dir / "d.csv", location_columns=["datacenter"])
        header, data = read_day_csv(path)
        self.assertEqual(
            header[:6],
            ["date", "serial_number", "model", "capacity_bytes", "failure", "datacenter"],
        )
        self.assertEqual(header[6:], SMART_COLUMNS)
        self.assertEqual(data[0]["date"], "2026-12-01")
        self.assertEqual(data[0]["datacenter"], "lab")
        toshiba = next(r for r in data if r["serial_number"] == "TESTTOSH0001")
        self.assertEqual(toshiba["smart_187_raw"], "")  # missing stays empty, not 0
        self.assertEqual(toshiba["smart_9_raw"], "23940")
        self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_same_input_gives_same_bytes(self) -> None:
        rows, _ = build_rows(self.records, DAY)
        a = write_day_csv(rows, self.dir / "a.csv")
        rows2, _ = build_rows(list(reversed(self.records)), DAY)
        b = write_day_csv(rows2, self.dir / "b.csv")
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_no_overwrite_without_force(self) -> None:
        rows, _ = build_rows(self.records, DAY)
        path = write_day_csv(rows, self.dir / "d.csv")
        with self.assertRaises(FileExistsError):
            write_day_csv(rows, path)
        write_day_csv(rows, path, force=True)

    def test_merge_ok_and_duplicates(self) -> None:
        one, _ = build_rows(self.records[:2], DAY)
        two, _ = build_rows(self.records[1:], DAY)  # healthy seagate is in both, same values
        p1 = write_day_csv(one, self.dir / "h1.csv")
        p2 = write_day_csv(two, self.dir / "h2.csv")
        summary = merge_day_files([p1, p2], self.dir / "all.csv")
        self.assertEqual(
            (summary.rows, summary.duplicates_dropped, summary.date), (3, 1, "2026-12-01")
        )
        self.assertEqual(len(read_day_csv(self.dir / "all.csv")[1]), 3)

    def test_merge_conflict_and_other_dates_are_errors(self) -> None:
        one, _ = build_rows(self.records[:2], DAY)
        p1 = write_day_csv(one, self.dir / "h1.csv")
        changed = parse_drive(load("seagate_healthy.json"), device="a")
        changed.smart["smart_5_raw"] = 7
        two, _ = build_rows([changed], DAY)
        p2 = write_day_csv(two, self.dir / "h2.csv")
        with self.assertRaises(ValueError) as ctx:
            merge_day_files([p1, p2], self.dir / "x.csv")
        self.assertIn("smart_5_raw", str(ctx.exception))
        other, _ = build_rows(self.records[2:], DAY + dt.timedelta(days=1))
        p3 = write_day_csv(other, self.dir / "h3.csv")
        with self.assertRaises(ValueError):
            merge_day_files([p1, p3], self.dir / "y.csv")
        self.assertFalse((self.dir / "x.csv").exists())

    def test_check_rejects_bad_files(self) -> None:
        path = self.dir / "bad.csv"
        path.write_text("date,serial_number\n2026-12-01,A\n")
        self.assertFalse(check_day_csv(path).ok)
        path.write_text(
            "date,serial_number,model,smart_5_raw,smart_187_raw,smart_188_raw,smart_197_raw,smart_198_raw\n"
            "2026-12-01,A,M,0,0,0,0,0\n2026-12-02,B,M,0,0,0,0,0\n"
        )
        report = check_day_csv(path)
        self.assertFalse(report.ok)
        self.assertIn("single date", report.errors[0])


class ConsoleCompatibilityTests(unittest.TestCase):
    """The collector's file is accepted by the console's own intake code."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)  # intake and history use paths relative to the working folder
        self.addCleanup(os.chdir, self.old_cwd)

    def test_intake_accepts_the_file(self) -> None:
        from src.dashboards.web_api import intake

        records = read_saved_json([FIXTURES]).records
        rows, _ = build_rows(records, DAY, location={"datacenter": "lab"}, failed=["TESTSEAG0002"])
        raw = write_day_csv(rows, Path("day.csv"), location_columns=["datacenter"])
        folder = Path("intake_1")
        folder.mkdir()
        result = intake.validate_and_map(raw, folder, "day.csv")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["date"], "2026-12-01")
        self.assertEqual(result["drives"], 4)
        self.assertEqual(result["models"], 4)
        self.assertEqual(result["sites"], [{"site": "lab", "drive_logs": 4}])
        self.assertEqual(result["warnings"], [])
        for column in (
            "smart_5_raw",
            "smart_187_raw",
            "smart_188_raw",
            "smart_197_raw",
            "smart_198_raw",
        ):
            self.assertIn(column, result["core_smart_present"])
        self.assertEqual(result["drive_history"]["status"], "stored")
        # not enough earlier days stored, so the console says "not scored" rather than guessing
        self.assertEqual(result["history"]["prior_days_on_disk"], 0)

    def test_check_command_agrees_with_intake(self) -> None:
        records = read_saved_json([FIXTURES]).records
        rows, _ = build_rows(records, DAY)
        raw = write_day_csv(rows, Path("day.csv"))
        report = check_day_csv(raw)
        self.assertTrue(report.ok)
        self.assertEqual(report.drives, 4)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def run_cli(self, *argv: str, runner=None) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv), runner=runner, today=lambda: DAY)
        return code, out.getvalue(), err.getvalue()

    def test_convert_end_to_end(self) -> None:
        code, out, _ = self.run_cli(
            "convert",
            str(FIXTURES),
            "--out-dir",
            str(self.dir),
            "--failed",
            "TESTSEAG0002",
            "--datacenter",
            "lab",
        )
        self.assertEqual(code, 0)
        path = self.dir / "2026-12-01.csv"
        self.assertTrue(path.exists())
        self.assertIn("Read 4 drives", out)
        self.assertIn("skipped nvme_ssd.json", out)
        self.assertIn("FAILED", out)
        _, rows = read_day_csv(path)
        self.assertEqual(
            {r["failure"] for r in rows if r["serial_number"] == "TESTSEAG0002"}, {"1"}
        )

    def test_dry_run_writes_nothing_and_second_run_refuses(self) -> None:
        code, out, _ = self.run_cli(
            "convert", str(FIXTURES), "--out-dir", str(self.dir), "--dry-run"
        )
        self.assertEqual(code, 0)
        self.assertEqual(list(self.dir.iterdir()), [])
        self.assertIn("Dry run", out)
        self.run_cli("convert", str(FIXTURES), "--out-dir", str(self.dir))
        code, _, err = self.run_cli("convert", str(FIXTURES), "--out-dir", str(self.dir))
        self.assertEqual(code, 1)
        self.assertIn("--force", err)
        code, _, _ = self.run_cli("convert", str(FIXTURES), "--out-dir", str(self.dir), "--force")
        self.assertEqual(code, 0)

    def test_no_drives_means_no_file(self) -> None:
        code, _, err = self.run_cli(
            "convert", str(FIXTURES / "scan.json"), "--out-dir", str(self.dir)
        )
        self.assertEqual(code, 1)
        self.assertEqual(list(self.dir.iterdir()), [])
        self.assertIn("No drives", err)

    def test_collect_with_injected_runner(self) -> None:
        run = fake_runner({"/dev/sda": "seagate_healthy.json", "/dev/sdc": "toshiba_healthy.json"})
        fake = self.dir / "smartctl"
        fake.write_text("")
        code, out, _ = self.run_cli(
            "collect",
            "--smartctl",
            str(fake),
            "--device",
            "/dev/sda",
            "--device",
            "/dev/sdc:sat",
            "--out-dir",
            str(self.dir / "o"),
            runner=run,
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(len(read_day_csv(self.dir / "o" / "2026-12-01.csv")[1]), 2)

    def test_collect_without_smartctl_explains(self) -> None:
        code, _, err = self.run_cli("collect", "--smartctl", str(self.dir / "missing"))
        self.assertEqual(code, 1)
        self.assertIn("not found", err)

    @unittest.skipIf(sys.platform == "win32", "uses a shell script as a fake smartctl")
    def test_collect_with_a_fake_smartctl_program(self) -> None:
        fixtures = FIXTURES
        script = self.dir / "smartctl"
        script.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            f'  *--scan*) cat "{fixtures}/scan.json" ;;\n'
            f'  */dev/sda) cat "{fixtures}/seagate_healthy.json" ;;\n'
            f'  */dev/sdb) cat "{fixtures}/seagate_failing.json"; exit 8 ;;\n'
            f'  */dev/sdc) cat "{fixtures}/toshiba_healthy.json" ;;\n'
            f'  */dev/nvme0) cat "{fixtures}/nvme_ssd.json" ;;\n'
            f'  *) cat "{fixtures}/permission_denied.json"; exit 2 ;;\n'
            "esac\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        code, out, _ = self.run_cli(
            "collect", "--smartctl", str(script), "--out-dir", str(self.dir / "o")
        )
        self.assertEqual(code, 0, out)
        _, rows = read_day_csv(self.dir / "o" / "2026-12-01.csv")
        self.assertEqual(
            sorted(r["serial_number"] for r in rows),
            ["TESTSEAG0001", "TESTSEAG0002", "TESTTOSH0001"],
        )
        self.assertIn("skipped /dev/bus/0", out)

    def test_merge_and_check_commands(self) -> None:
        self.run_cli(
            "convert", str(FIXTURES / "seagate_healthy.json"), "-o", str(self.dir / "a.csv")
        )
        self.run_cli(
            "convert", str(FIXTURES / "toshiba_healthy.json"), "-o", str(self.dir / "b.csv")
        )
        code, out, _ = self.run_cli(
            "merge", str(self.dir / "a.csv"), str(self.dir / "b.csv"), "-o", str(self.dir / "m.csv")
        )
        self.assertEqual(code, 0, out)
        code, out, _ = self.run_cli("check", str(self.dir / "m.csv"))
        self.assertEqual(code, 0)
        self.assertIn("should accept", out)
        (self.dir / "bad.csv").write_text("a,b\n1,2\n")
        code, out, _ = self.run_cli("check", str(self.dir / "bad.csv"))
        self.assertEqual(code, 1)
        self.assertIn("would reject", out)

    def test_bad_date_is_a_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cli.main(["convert", str(FIXTURES), "--date", "01/12/2026"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
