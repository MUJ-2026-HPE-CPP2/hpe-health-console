"""Read SMART data with smartmontools' ``smartctl`` and describe each drive in the
column layout of the daily drive-log file.

``smartctl`` is only asked to print information (``--info``, ``--attributes`` and
``--health``). Its JSON output (smartmontools 7.0 or newer) is parsed here; a drive that
cannot be used is reported with a reason and skipped, never guessed.

What goes into a row, and why it matches the Backblaze files the model was trained on:

* ``smart_<id>_raw`` is smartctl's ``raw.value`` for that attribute, unchanged. Backblaze
  publishes the same raw number, including the packed 48-bit form some drives use.
* The columns are the ones ``src.ingest.backblaze`` ingests, read from that module so the
  two cannot drift apart. An attribute a drive does not report is left empty, as in the
  Backblaze files.
* The model name has smartctl's trailing ``-<code>`` removed (``ST8000NM0055-1RM112``
  becomes ``ST8000NM0055``). Backblaze model names carry no such suffix, and the
  per-model statistics in the features group drives by that name.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ingest.backblaze import OPTIONAL_SMART_COLUMNS, REQUIRED_COLUMNS

#: Every SMART column the console ingests, ordered by attribute number.
SMART_COLUMNS: list[str] = sorted(
    {c for c in [*REQUIRED_COLUMNS, *OPTIONAL_SMART_COLUMNS] if c.startswith("smart_")},
    key=lambda c: int(c.split("_")[1]),
)
#: Attribute number -> column name, for example ``5 -> "smart_5_raw"``.
SMART_IDS: dict[int, str] = {int(c.split("_")[1]): c for c in SMART_COLUMNS}

#: Device types from ``smartctl --scan`` that mean "let smartctl detect the drive".
#: On Linux a SATA disk is listed as ``scsi``; passing that back with ``-d`` would hide
#: the ATA attributes, so those entries are read without ``-d``.
_AUTODETECT_TYPES = {"", "auto", "ata", "scsi"}
_DEVICE_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9,+/._-]*$")
_MODEL_SUFFIX_RE = re.compile(r"^(?P<model>.{4,}?)-[A-Za-z0-9]+$")

# Bits of smartctl's exit status that mean "no data was read" (the other bits report
# what a drive says about itself, which is exactly what is wanted here).
_EXIT_COMMAND_LINE = 1 << 0
_EXIT_DEVICE_OPEN = 1 << 1


class SmartctlNotFound(RuntimeError):
    """smartctl is not installed or not at the given path."""


class SmartctlError(RuntimeError):
    """smartctl ran but did not give a usable answer."""


class SkipDrive(Exception):
    """One drive cannot be turned into a row. The message says why."""


@dataclass(frozen=True)
class Device:
    name: str
    type: str | None = None  # value for ``smartctl -d``; None lets smartctl detect it

    def label(self) -> str:
        return f"{self.name} (-d {self.type})" if self.type else self.name


@dataclass
class DriveRecord:
    serial_number: str
    model: str
    capacity_bytes: int | None
    smart: dict[str, int | None]
    device: str
    smart_passed: bool | None = None


@dataclass
class Skipped:
    device: str
    reason: str


@dataclass
class CollectResult:
    records: list[DriveRecord] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str = ""


Runner = Callable[[Sequence[str]], RunResult]


def make_runner(timeout: float = 60.0) -> Runner:
    """A runner that executes the command without a shell and with a time limit."""

    def run(argv: Sequence[str]) -> RunResult:
        try:
            done = subprocess.run(
                list(argv), capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise SmartctlError(f"smartctl did not answer within {timeout:g} seconds") from exc
        except OSError as exc:
            raise SmartctlError(f"could not run smartctl: {exc}") from exc
        return RunResult(done.returncode, done.stdout, done.stderr)

    return run


def find_smartctl(explicit: str | None = None) -> str:
    """The smartctl program to use: the given path, else the one on PATH."""
    if explicit:
        path = shutil.which(explicit) or (explicit if Path(explicit).is_file() else None)
        if path is None:
            raise SmartctlNotFound(f"smartctl not found at {explicit}")
        return path
    found = shutil.which("smartctl")
    if found is None and sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidate = Path(program_files) / "smartmontools" / "bin" / "smartctl.exe"
        found = str(candidate) if candidate.is_file() else None
    if found is None:
        raise SmartctlNotFound(
            "smartctl was not found. Install smartmontools (macOS: brew install smartmontools; "
            "Debian/Ubuntu: sudo apt install smartmontools; Windows: the installer from "
            "smartmontools.org), or pass its location with --smartctl."
        )
    return found


def check_device_type(device_type: str) -> str:
    """Reject a ``-d`` value that could be read as another option."""
    if not _DEVICE_TYPE_RE.match(device_type):
        raise ValueError(f"not a valid smartctl device type: {device_type!r}")
    return device_type


def check_device_name(name: str) -> str:
    if not name or name.startswith("-"):
        raise ValueError(f"not a valid device name: {name!r}")
    return name


def parse_device_spec(spec: str) -> Device:
    """``/dev/sda`` or ``/dev/sda:sat`` or ``/dev/sda:cciss,0``."""
    name, sep, dev_type = spec.rpartition(":")
    if not sep:
        return Device(check_device_name(spec))
    return Device(check_device_name(name), check_device_type(dev_type))


def _loads(text: str, what: str) -> dict[str, Any]:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SmartctlError(
            f"smartctl did not return JSON for {what}. JSON output needs smartmontools 7.0 "
            "or newer."
        ) from exc
    if not isinstance(doc, dict):
        raise SmartctlError(f"unexpected smartctl output for {what}")
    return doc


def scan_devices(smartctl: str, run: Runner) -> list[Device]:
    """The drives ``smartctl --scan`` lists. Entries that smartctl auto-detects are
    returned without a type."""
    done = run([smartctl, "--scan", "--json"])
    doc = _loads(done.stdout, "--scan")
    devices: list[Device] = []
    for entry in doc.get("devices", []):
        name = entry.get("name")
        if not isinstance(name, str):
            continue
        scanned_type = str(entry.get("type") or "")
        try:
            devices.append(
                Device(
                    check_device_name(name),
                    None
                    if scanned_type.lower() in _AUTODETECT_TYPES
                    else check_device_type(scanned_type),
                )
            )
        except ValueError:
            continue
    return devices


def read_device_json(smartctl: str, device: Device, run: Runner) -> dict[str, Any]:
    argv = [smartctl, "--json", "--info", "--attributes", "--health"]
    if device.type:
        argv += ["-d", device.type]
    argv.append(device.name)
    done = run(argv)
    return _loads(done.stdout, device.name)


def normalize_model(name: str, *, keep_suffix: bool = False) -> str:
    """Collapse spaces and drop smartctl's trailing ``-<code>``, as Backblaze names do."""
    cleaned = " ".join(str(name).split())
    if keep_suffix:
        return cleaned
    match = _MODEL_SUFFIX_RE.match(cleaned)
    return match.group("model") if match else cleaned


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _error_text(doc: dict[str, Any]) -> str | None:
    messages = (doc.get("smartctl") or {}).get("messages") or []
    for item in messages:
        if (
            isinstance(item, dict)
            and item.get("severity") in ("error", None)
            and item.get("string")
        ):
            return str(item["string"]).strip()
    return None


def parse_drive(
    doc: dict[str, Any],
    *,
    device: str,
    include_nvme: bool = False,
    keep_model_suffix: bool = False,
) -> DriveRecord:
    """Turn one ``smartctl --json`` document into a row, or raise ``SkipDrive``."""
    info = doc.get("smartctl") or {}
    exit_status = info.get("exit_status")
    exit_status = exit_status if isinstance(exit_status, int) else 0
    serial = str(doc.get("serial_number") or "").strip()
    if not serial:
        if exit_status & (_EXIT_COMMAND_LINE | _EXIT_DEVICE_OPEN):
            reason = (
                _error_text(doc) or f"smartctl could not read the drive (exit status {exit_status})"
            )
            if "permission denied" in reason.lower():
                reason += ". Run with sudo (Linux/macOS) or as Administrator (Windows)"
            raise SkipDrive(reason)
        raise SkipDrive("the drive does not report a serial number")

    protocol = str((doc.get("device") or {}).get("protocol") or "").upper()
    table = (doc.get("ata_smart_attributes") or {}).get("table")
    nvme_log = doc.get("nvme_smart_health_information_log")

    smart: dict[str, int | None] = dict.fromkeys(SMART_COLUMNS)
    if isinstance(table, list):
        for item in table:
            if not isinstance(item, dict):
                continue
            attr_id = _as_int(item.get("id"))
            column = SMART_IDS.get(attr_id) if attr_id is not None else None
            if column is None or smart[column] is not None:
                continue
            smart[column] = _as_int((item.get("raw") or {}).get("value"))
    elif isinstance(nvme_log, dict) or protocol == "NVME":
        if not include_nvme:
            raise SkipDrive(
                "NVMe drive: it has no ATA error counters, and the model was trained on ATA "
                "drives (use --include-nvme to write only power-on hours and temperature)"
            )
        log = nvme_log if isinstance(nvme_log, dict) else {}
        smart["smart_9_raw"] = _as_int(log.get("power_on_hours"))
        smart["smart_194_raw"] = _as_int(log.get("temperature"))
    elif protocol == "SCSI":
        raise SkipDrive(
            "SCSI/SAS output: it has no ATA attribute table. If this is a SATA drive behind "
            "a USB or RAID adapter, name its type, for example --device-type sat"
        )
    else:
        support = doc.get("smart_support") or {}
        if support.get("enabled") is False:
            raise SkipDrive("SMART is switched off on this drive")
        raise SkipDrive("the output has no SMART attribute table")

    raw_model = doc.get("model_name") or doc.get("model_family") or ""
    model = normalize_model(str(raw_model), keep_suffix=keep_model_suffix)
    if not model:
        raise SkipDrive("the drive does not report a model name")
    capacity = _as_int((doc.get("user_capacity") or {}).get("bytes"))
    passed = (doc.get("smart_status") or {}).get("passed")
    return DriveRecord(
        serial_number=serial,
        model=model,
        capacity_bytes=capacity,
        smart=smart,
        device=device,
        smart_passed=passed if isinstance(passed, bool) else None,
    )


def add_record(result: CollectResult, record: DriveRecord) -> None:
    """Add a drive unless the same serial number was already read."""
    for seen in result.records:
        if seen.serial_number == record.serial_number:
            result.skipped.append(
                Skipped(
                    record.device,
                    f"serial number {record.serial_number} was already read from {seen.device}",
                )
            )
            return
    result.records.append(record)


def collect_drives(
    smartctl: str,
    devices: Sequence[Device],
    run: Runner,
    *,
    include_nvme: bool = False,
    keep_model_suffix: bool = False,
) -> CollectResult:
    """Read every device. A device that fails is listed as skipped; the rest are kept."""
    result = CollectResult()
    for device in devices:
        try:
            doc = read_device_json(smartctl, device, run)
            record = parse_drive(
                doc,
                device=device.label(),
                include_nvme=include_nvme,
                keep_model_suffix=keep_model_suffix,
            )
        except (SkipDrive, SmartctlError) as exc:
            result.skipped.append(Skipped(device.label(), str(exc)))
            continue
        add_record(result, record)
    return result


def read_saved_json(
    paths: Sequence[Path],
    *,
    include_nvme: bool = False,
    keep_model_suffix: bool = False,
) -> CollectResult:
    """Read saved ``smartctl --json`` output. A folder stands for the ``*.json`` inside it.

    For hosts where the collector cannot run smartctl itself: save the output with
    ``smartctl --json --info --attributes --health /dev/sda > sda.json`` and convert later.
    """
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])
    result = CollectResult()
    for file in files:
        try:
            doc = _loads(file.read_text(encoding="utf-8"), file.name)
            record = parse_drive(
                doc,
                device=file.name,
                include_nvme=include_nvme,
                keep_model_suffix=keep_model_suffix,
            )
        except (SkipDrive, SmartctlError, OSError, UnicodeDecodeError) as exc:
            result.skipped.append(Skipped(file.name, str(exc)))
            continue
        add_record(result, record)
    return result
