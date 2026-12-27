"""Build a one-site fleet forward from the real 30 September 2026 day.

The recorded daily scores for that day supply the serial numbers and the SMART
counters. Each later day starts from the previous day. Power-on hours increase.
Error counters stay the same or rise, using the non-negative day-to-day changes
observed for these drives across 1-30 September 2026. A small seeded share
worsens and then drops out of the log. Nothing in the log marks a failure.
Those dates live only in ``hidden_truth.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any

import polars as pl

from src.repo_paths import REPO_ROOT

SEED = 20260930
VERSION = 1
ANCHOR = dt.date(2026, 9, 30)
HORIZON_DAYS = 30
HISTORY_DAYS = 30
RACK_COUNT = 18
SLOT_ROWS = 4
SLOT_COLS = 10
SLOTS_PER_RACK = SLOT_ROWS * SLOT_COLS
WORSEN_FRACTION = 0.02
WORSEN_PROBABILITY = 0.4
FAILURE_MIN_OFFSET = 8
# A day-to-day jump above this is a counter glitch, not a change to replay.
GLITCH_DELTA = 1_000_000.0
CLOCK_START = 9 * 3600
CLOCK_STEP_S = 4

RECORDED_SCORES = REPO_ROOT / "data" / "tmp" / "demo_q3" / "daily_scores"
DRIVES_PATH = REPO_ROOT / "data" / "demo" / "q3_replay" / "drives.parquet"

ERROR_COUNTERS = (
    "reallocated_sector_count",
    "reported_uncorrectable_errors",
    "command_timeout",
    "reallocation_event_count",
    "current_pending_sector_count",
    "offline_uncorrectable",
)
SMART_COLUMNS = ("power_on_hours", *ERROR_COUNTERS)
# Present in the terminal. The recorded daily file does not carry the last two.
TERMINAL_FIELDS = (
    ("reallocated_sector_count", "s5_realloc"),
    ("power_on_hours", "s9_hours"),
    ("reported_uncorrectable_errors", "s187_uncorr"),
    ("command_timeout", "s188_timeout"),
    ("temperature_celsius", "s194_temp"),
    ("reallocation_event_count", "s196_realloc_ev"),
    ("current_pending_sector_count", "s197_pending"),
    ("offline_uncorrectable", "s198_offline"),
    ("udma_crc_error_count", "s199_crc"),
)
MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
FORBIDDEN_LOG_COLUMNS = ("label", "failure", "failure_date", "p_fail", "failed")


def live_root() -> Path:
    override = os.environ.get("HPE_LIVE_SIM_ROOT", "").strip()
    if override:
        return Path(override)
    return REPO_ROOT / "data" / "live_simulation"


def fleet_dir() -> Path:
    return live_root() / "fleet"


def day_label(index: int, day: dt.date) -> str:
    return f"Day {index} · {day.day} {MONTHS[day.month - 1]} {day.year}"


def simulated_days() -> list[dt.date]:
    return [ANCHOR + dt.timedelta(days=offset) for offset in range(1, HORIZON_DAYS + 1)]


def history_days() -> list[dt.date]:
    return [ANCHOR - dt.timedelta(days=offset) for offset in range(HISTORY_DAYS - 1, -1, -1)]


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _cell(value: Any) -> int | float | None:
    number = _number(value)
    if number is None:
        return None
    if number.is_integer() and abs(number) < 1e15:
        return int(number)
    return round(number, 3)


def clock_for(seq: int) -> str:
    total = CLOCK_START + seq * CLOCK_STEP_S
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def select_fleet(anchor: pl.DataFrame | None = None) -> dict[str, Any]:
    """Pick one real site and 18 racks from drives that reported on the anchor day."""
    if anchor is None:
        anchor = _load_anchor()
    counts = anchor.group_by(["datacenter", "vault"]).len()
    big = counts.filter(pl.col("len") >= SLOTS_PER_RACK)
    site_counts = big.group_by("datacenter").len().filter(pl.col("len") >= RACK_COUNT)
    sites = sorted(site_counts["datacenter"].to_list())
    if not sites:
        raise RuntimeError("No site has 18 vaults with enough drives on 30 Sep 2026.")
    picker = random.Random(SEED)
    site = picker.choice(sites)
    vaults = sorted(big.filter(pl.col("datacenter") == site)["vault"].to_list())
    chosen = picker.sample(vaults, RACK_COUNT)
    chosen.sort()
    racks = []
    for index, vault in enumerate(chosen, start=1):
        part = anchor.filter((pl.col("datacenter") == site) & (pl.col("vault") == vault)).sort(
            ["pod", "slot", "drive_id"], nulls_last=True
        )
        drives = []
        for slot, row in enumerate(part.head(SLOTS_PER_RACK).iter_rows(named=True)):
            drives.append(
                {
                    "drive_id": row["drive_id"],
                    "slot": slot,
                    "model": row.get("drive_model"),
                    "model_family": row.get("model_family"),
                    "capacity_gb": _number(row.get("capacity_gb")),
                    "power_on_hours": _number(row.get("power_on_hours")),
                    **{name: _number(row.get(name)) for name in ERROR_COUNTERS},
                }
            )
        if len(drives) < SLOTS_PER_RACK:
            raise RuntimeError(f"Vault {vault} did not keep {SLOTS_PER_RACK} drives.")
        racks.append({"rack": index, "vault": str(vault), "drives": drives})
    order = [
        racks[rack]["drives"][slot]["drive_id"]
        for slot in range(SLOTS_PER_RACK)
        for rack in range(RACK_COUNT)
    ]
    return {"site": site, "racks": racks, "order": order}


def _load_anchor() -> pl.DataFrame:
    scores = pl.scan_parquet(RECORDED_SCORES / f"date={ANCHOR.isoformat()}.parquet").select(
        "drive_id",
        "drive_model",
        "model_family",
        "capacity_gb",
        *SMART_COLUMNS,
    )
    located = pl.scan_parquet(DRIVES_PATH).select("drive_id", "datacenter", "vault", "pod", "slot")
    frame = (
        scores.join(located, on="drive_id", how="inner")
        .filter(
            pl.col("datacenter").is_not_null()
            & (pl.col("datacenter") != "unplaced")
            & pl.col("vault").is_not_null()
        )
        .collect()
    )
    if frame.is_empty():
        raise RuntimeError("The 30 Sep 2026 daily scores could not be joined to the drive catalog.")
    return frame


def choose_worsening(drive_ids: list[str]) -> dict[str, dt.date]:
    """A fixed-seed minority. Failure dates are not written into the logs."""
    picker = random.Random(SEED + 1)
    ordered = sorted(set(drive_ids))
    picker.shuffle(ordered)
    count = max(1, int(round(len(ordered) * WORSEN_FRACTION)))
    truth: dict[str, dt.date] = {}
    for drive_id in sorted(ordered[:count]):
        offset = picker.randint(FAILURE_MIN_OFFSET, HORIZON_DAYS)
        truth[drive_id] = ANCHOR + dt.timedelta(days=offset)
    return truth


def delta_pools(history: pl.DataFrame) -> dict[str, Any]:
    """Non-negative day-to-day changes observed in the real September window."""
    frame = history.sort(["drive_id", "date"])
    shifts = [
        (pl.col(name) - pl.col(name).shift(1).over("drive_id")).alias(f"d_{name}")
        for name in SMART_COLUMNS
        if name in frame.columns
    ]
    changed = frame.with_columns(shifts)
    per_drive: dict[str, dict[str, list[float]]] = {}
    fleet_positive: dict[str, list[float]] = {name: [] for name in ERROR_COUNTERS}
    poh_positive: list[float] = []
    for row in changed.iter_rows(named=True):
        pools = per_drive.setdefault(row["drive_id"], {name: [] for name in SMART_COLUMNS})
        for name in SMART_COLUMNS:
            delta = _number(row.get(f"d_{name}"))
            if delta is None or delta < 0 or delta >= GLITCH_DELTA:
                continue
            pools[name].append(delta)
            if delta > 0 and name == "power_on_hours":
                poh_positive.append(delta)
            elif delta > 0 and name in fleet_positive:
                fleet_positive[name].append(delta)
    fallback = float(pl.Series(poh_positive).median()) if poh_positive else 24.0
    return {
        "per_drive": per_drive,
        "fleet_positive": fleet_positive,
        "poh_fallback": fallback,
    }


def step_states(
    states: list[dict[str, Any]],
    pools: dict[str, Any],
    worsening: dict[str, dt.date],
    day: dt.date,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """One generated day. Drives on or after their hidden failure date are omitted."""
    per_drive: dict[str, dict[str, list[float]]] = pools["per_drive"]
    fleet_positive: dict[str, list[float]] = pools["fleet_positive"]
    fallback = float(pools["poh_fallback"])
    out: list[dict[str, Any]] = []
    for state in states:
        drive_id = state["drive_id"]
        if drive_id in worsening and day >= worsening[drive_id]:
            continue
        nxt = dict(state)
        own = per_drive.get(drive_id, {})
        hours = _number(state.get("power_on_hours"))
        if hours is not None:
            choices = own.get("power_on_hours") or []
            positive = [item for item in choices if item > 0]
            increase = rng.choice(positive) if positive else fallback
            nxt["power_on_hours"] = hours + increase
        failing = drive_id in worsening
        for name in ERROR_COUNTERS:
            current = _number(state.get(name))
            if current is None:
                continue
            choices = [item for item in own.get(name, []) if 0 <= item < GLITCH_DELTA]
            increase = rng.choice(choices) if choices else 0.0
            if failing and rng.random() < WORSEN_PROBABILITY:
                boosts = fleet_positive.get(name) or []
                increase += rng.choice(boosts) if boosts else 1.0
            nxt[name] = current + increase
        out.append(nxt)
    return out


def generate_horizon(
    initial: list[dict[str, Any]],
    pools: dict[str, Any],
    worsening: dict[str, dt.date],
) -> dict[dt.date, list[dict[str, Any]]]:
    rng = random.Random(SEED + 2)
    states = [dict(row) for row in initial]
    generated: dict[dt.date, list[dict[str, Any]]] = {}
    for day in simulated_days():
        states = step_states(states, pools, worsening, day, rng)
        generated[day] = [dict(row) for row in states]
    return generated


def _history_frame(rows: list[dict[str, Any]] | pl.DataFrame, day: dt.date) -> pl.DataFrame:
    if isinstance(rows, pl.DataFrame):
        frame = rows
    else:
        frame = pl.DataFrame(rows)
    drop = [name for name in FORBIDDEN_LOG_COLUMNS if name in frame.columns]
    if drop:
        frame = frame.drop(drop)
    if "capacity_bytes" not in frame.columns and "capacity_gb" in frame.columns:
        frame = frame.with_columns(
            (pl.col("capacity_gb").cast(pl.Float64) * 1_000_000_000).alias("capacity_bytes")
        )
    frame = frame.with_columns(pl.lit(day).cast(pl.Date).alias("date"))
    keep = [
        "date",
        "drive_id",
        "drive_model",
        "model_family",
        "capacity_bytes",
        "capacity_gb",
        *SMART_COLUMNS,
    ]
    missing = [name for name in keep if name not in frame.columns and name != "date"]
    for name in missing:
        if name in ("drive_model", "model_family"):
            frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias(name))
        else:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
    if "drive_model" not in frame.columns and "model" in frame.columns:
        frame = frame.rename({"model": "drive_model"})
    return frame.select([name for name in keep if name in frame.columns])


def _write_partition(root: Path, day: dt.date, frame: pl.DataFrame) -> None:
    folder = root / f"date={day.isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(folder / "drives.parquet", compression="zstd")
    manifest = {
        "date": day.isoformat(),
        "rows": frame.height,
        "source": "live_simulation",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _states_from_rack(rack_drive: dict[str, Any], site: str) -> dict[str, Any]:
    return {
        "drive_id": rack_drive["drive_id"],
        "drive_model": rack_drive.get("model"),
        "model_family": rack_drive.get("model_family"),
        "capacity_gb": rack_drive.get("capacity_gb"),
        "datacenter": site,
        "power_on_hours": rack_drive.get("power_on_hours"),
        **{name: rack_drive.get(name) for name in ERROR_COUNTERS},
    }


def load_real_history(drive_ids: list[str]) -> pl.DataFrame:
    """The real September rows for this fleet. Scores and failure labels are dropped."""
    columns = [
        "drive_id",
        "date",
        "drive_model",
        "model_family",
        "capacity_gb",
        *SMART_COLUMNS,
    ]
    frames = []
    for day in history_days():
        path = RECORDED_SCORES / f"date={day.isoformat()}.parquet"
        scan = pl.scan_parquet(path)
        present = [name for name in columns if name in scan.collect_schema().names()]
        frames.append(
            scan.select(present).filter(pl.col("drive_id").is_in(drive_ids)).collect()
        )
    if not frames:
        raise RuntimeError("No September history was found for the live-simulation fleet.")
    return pl.concat(frames, how="diagonal_relaxed")


def build_fleet(root: Path | None = None) -> dict[str, Any]:
    """Write the fleet under ``root``. Does not touch drive history or the Q3 replay."""
    destination = root or fleet_dir()
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    history = destination / "history"
    history.mkdir()
    selected = select_fleet()
    drive_ids = [drive["drive_id"] for rack in selected["racks"] for drive in rack["drives"]]
    real = load_real_history(drive_ids)
    for day in history_days():
        part = real.filter(pl.col("date") == day)
        _write_partition(history, day, _history_frame(part, day))
    pools = delta_pools(real)
    worsening = choose_worsening(drive_ids)
    initial = [
        _states_from_rack(drive, selected["site"])
        for rack in selected["racks"]
        for drive in rack["drives"]
    ]
    generated = generate_horizon(initial, pools, worsening)
    for day, rows in generated.items():
        _write_partition(history, day, _history_frame(rows, day))
    truth = {
        "version": VERSION,
        "seed": SEED,
        "anchor": ANCHOR.isoformat(),
        "note": "Failure dates for generated days. Not part of the drive logs.",
        "drives": [
            {"drive_id": drive_id, "failure_date": failure.isoformat()}
            for drive_id, failure in sorted(worsening.items())
        ],
    }
    (destination / "hidden_truth.json").write_text(json.dumps(truth, indent=2))
    public_racks = [
        {
            "rack": rack["rack"],
            "vault": rack["vault"],
            "drives": [drive["drive_id"] for drive in rack["drives"]],
        }
        for rack in selected["racks"]
    ]
    meta = {
        "version": VERSION,
        "ready": True,
        "seed": SEED,
        "anchor": ANCHOR.isoformat(),
        "site": selected["site"],
        "rack_count": RACK_COUNT,
        "slot_rows": SLOT_ROWS,
        "slot_cols": SLOT_COLS,
        "drives": len(drive_ids),
        "racks": public_racks,
        "order": selected["order"],
        "days": [
            {"index": index, "date": day.isoformat(), "label": day_label(index, day)}
            for index, day in enumerate(simulated_days(), start=1)
        ],
        "scope": (
            "One site, 18 racks, sampled with a fixed seed from drives that reported "
            "on 30 Sep 2026. This is not the full fleet."
        ),
        "missing_smart_reason": (
            "Temperature and UDMA CRC are empty because the recorded 30 Sep 2026 "
            "daily file does not contain them."
        ),
    }
    (destination / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def read_meta(root: Path | None = None) -> dict[str, Any] | None:
    path = (root or fleet_dir()) / "meta.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    if meta.get("version") != VERSION:
        return None
    return meta


def read_hidden_truth(root: Path | None = None) -> list[dict[str, str]]:
    path = (root or fleet_dir()) / "hidden_truth.json"
    if not path.is_file():
        return []
    return list(json.loads(path.read_text()).get("drives") or [])


def log_rows(day: dt.date, meta: dict[str, Any], root: Path | None = None) -> list[dict[str, Any]]:
    path = (root or fleet_dir()) / "history" / f"date={day.isoformat()}" / "drives.parquet"
    if not path.is_file():
        return []
    frame = pl.read_parquet(path)
    by_id = {row["drive_id"]: row for row in frame.iter_rows(named=True)}
    site = meta["site"]
    rows = []
    seq = 0
    for drive_id in meta["order"]:
        source = by_id.get(drive_id)
        if source is None:
            continue
        row: dict[str, Any] = {
            "seq": seq,
            "time": clock_for(seq),
            "drive": drive_id,
            "site": site,
        }
        for column, key in TERMINAL_FIELDS:
            row[key] = _cell(source.get(column)) if column in source else None
        rows.append(row)
        seq += 1
    return rows
