"""A second live-simulation fleet whose failing drives behave like real ones.

The default fleet (`generate.build_fleet`) makes every failing drive's error counters climb.
Real drives often give little or no warning. Here each failing drive replays the recorded
readings of a real drive of the same model that failed between 31 July and 30 September 2026,
shifted so that the real failure lands on the simulated failure date. Those readings are later
than the rows the frozen model was trained and tuned on (January to 16 June 2026).

What stays the same as the default fleet: the site, the racks, the failure dates and every
healthy drive's readings. The failing drives are different ones, drawn so that the mix of
models follows the real failures. A failing drive keeps its own serial number and rack slot,
but its readings, including September, are those of the real failed drive.

The fleet is written beside the default one, never over it. Nothing in `generate.py` changes.
Which real drive was replayed is recorded only in `hidden_truth.json`.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import shutil
from pathlib import Path
from typing import Any

import polars as pl

from src.live_sim import generate

DONOR_FIRST_FAILURE = dt.date(2026, 7, 31)
RECORDED_FROM = dt.date(2026, 7, 1)


def recorded_root(draw: int = 0, allow_gaps: bool = False) -> Path:
    """Where a draw lives. Set HPE_LIVE_SIM_ROOT to this folder to show it in the console."""
    name = f"recorded_failures{'_gaps' if allow_gaps else ''}_{draw}"
    return generate.REPO_ROOT / "data" / "live_simulation" / name


def load_donors(models: set[str], exclude: set[str]) -> pl.DataFrame:
    """Every recorded day before failure for real failed drives of `models`.

    `days_left` counts down to the failure, and is at least 1: the failure day itself is left
    out, as the simulation also drops a drive on its failure date. Drives in `exclude` (the
    simulated fleet) are never used as donors."""
    failed = (
        pl.scan_parquet(generate.DRIVES_PATH)
        .filter(pl.col("failure_date").is_between(DONOR_FIRST_FAILURE, generate.ANCHOR))
        .filter(pl.col("drive_model").is_in(sorted(models)))
        .filter(~pl.col("drive_id").is_in(sorted(exclude)))
        .select("drive_id", "failure_date")
        .collect()
    )
    days = (generate.ANCHOR - RECORDED_FROM).days + 1
    frames = [
        pl.scan_parquet(generate.RECORDED_SCORES / f"date={day.isoformat()}.parquet")
        .select("drive_id", "date", "drive_model", "capacity_gb", *generate.SMART_COLUMNS)
        .filter(pl.col("drive_id").is_in(failed["drive_id"].to_list()))
        for day in (RECORDED_FROM + dt.timedelta(days=i) for i in range(days))
    ]
    return (
        pl.concat(pl.collect_all(frames), how="diagonal_relaxed")
        .join(failed, on="drive_id")
        .with_columns(
            (pl.col("failure_date") - pl.col("date")).dt.total_days().alias("days_left")
        )
        .filter(pl.col("days_left") >= 1)
        .sort("drive_id", "date")
    )


def match_failures(
    failure_dates: list[dt.date],
    fleet_models: dict[str, str],
    donors: pl.DataFrame,
    *,
    seed: int,
    allow_gaps: bool = False,
) -> list[dict[str, Any]]:
    """For each failure date, draw a real failure, then a fleet drive of the same model.

    A donor must cover the simulated days and the 30 days of history before them. By default
    its record must be unbroken. `allow_gaps` also accepts records with missing days, such as
    drives that went silent before they failed. No donor or fleet drive is used twice."""
    picker = random.Random(seed)
    left = {
        key[0]: set(part["days_left"].to_list())
        for key, part in donors.group_by("drive_id")
    }
    model = dict(donors.select("drive_id", "drive_model").unique("drive_id").iter_rows())
    free: dict[str, list[str]] = {}
    for drive_id in sorted(fleet_models):
        free.setdefault(fleet_models[drive_id], []).append(drive_id)
    used: set[str] = set()
    matches = []
    for failure in failure_dates:
        # Days from the first day of history (HISTORY_DAYS - 1 before the anchor) to failure.
        need = (failure - generate.ANCHOR).days + generate.HISTORY_DAYS - 1
        choices = [
            donor
            for donor in sorted(left)
            if donor not in used
            and free.get(model[donor])
            and (max(left[donor]) >= need if allow_gaps else left[donor] >= set(range(1, need + 1)))
        ]
        if not choices:
            raise RuntimeError(f"No real failure has enough history for {failure.isoformat()}.")
        donor = picker.choice(choices)
        used.add(donor)
        hosts = free[model[donor]]
        drive_id = hosts.pop(picker.randrange(len(hosts)))
        matches.append({"drive_id": drive_id, "failure_date": failure, "donor": donor})
    return matches


def replayed_rows(matches: list[dict[str, Any]], donors: pl.DataFrame) -> pl.DataFrame:
    """The donors' readings under the fleet drives' serials, moved to the simulated dates."""
    plan = pl.DataFrame(
        {
            "donor": [m["donor"] for m in matches],
            "host": [m["drive_id"] for m in matches],
            "fails": [m["failure_date"] for m in matches],
        },
        schema={"donor": pl.String, "host": pl.String, "fails": pl.Date},
    )
    return (
        donors.join(plan, left_on="drive_id", right_on="donor")
        .with_columns(
            (pl.col("fails") - pl.duration(days=pl.col("days_left"))).alias("date"),
            pl.col("host").alias("drive_id"),
        )
        .drop("host", "fails", "failure_date", "days_left")
    )


def build_recorded_fleet(
    root: Path | None = None, *, draw: int = 0, allow_gaps: bool = False
) -> dict[str, Any]:
    """Write the fleet under `root` (default: this draw's own folder). Each `draw` picks
    different real failures. The finished folder appears in one step."""
    destination = (root or recorded_root(draw, allow_gaps)) / "fleet"
    partial = destination.with_name("fleet.partial")
    meta = generate.build_fleet(partial)
    history = partial / "history"
    original = {
        row["drive_id"]: dt.date.fromisoformat(row["failure_date"])
        for row in generate.read_hidden_truth(partial)
    }
    anchor = pl.read_parquet(history / f"date={generate.ANCHOR.isoformat()}" / "drives.parquet")
    models = dict(anchor.select("drive_id", "drive_model").iter_rows())
    donors = load_donors({m for m in models.values() if m}, set(models))
    matches = match_failures(
        sorted(original.values()),
        {drive: m for drive, m in models.items() if m},
        donors,
        seed=generate.SEED + 100 + draw,
        allow_gaps=allow_gaps,
    )
    hosts = {m["drive_id"] for m in matches}
    replayed = replayed_rows(matches, donors)
    family = anchor.select("drive_id", "model_family")
    replayed = replayed.join(family, on="drive_id", how="left")

    # Drives that failed in the default fleet but not here follow the same healthy rule as
    # every other drive.
    recovered = sorted(set(original) - hosts)
    pools = generate.delta_pools(generate.load_real_history(recovered))
    states = anchor.filter(pl.col("drive_id").is_in(recovered)).sort("drive_id").to_dicts()
    healthy = generate.generate_horizon(states, pools, {})

    for day in [*generate.history_days(), *generate.simulated_days()]:
        path = history / f"date={day.isoformat()}" / "drives.parquet"
        kept = pl.read_parquet(path)
        layout = kept.schema
        replaced = hosts | (set(recovered) if day in healthy else set())
        parts = [kept.filter(~pl.col("drive_id").is_in(sorted(replaced)))]
        today = replayed.filter(pl.col("date") == day)
        if today.height:
            parts.append(generate._history_frame(today, day))
        if healthy.get(day):
            parts.append(generate._history_frame(healthy[day], day))
        frame = pl.concat([p.select(layout.names()).cast(dict(layout)) for p in parts])
        generate._write_partition(history, day, frame.sort("drive_id"))

    truth = {
        "version": generate.VERSION,
        "seed": generate.SEED,
        "draw": draw,
        "allow_gaps": allow_gaps,
        "anchor": generate.ANCHOR.isoformat(),
        "note": (
            "Failure dates for generated days, and the real failed drive each one replays. "
            "Not part of the drive logs."
        ),
        "drives": [
            {**m, "failure_date": m["failure_date"].isoformat()}
            for m in sorted(matches, key=lambda m: m["drive_id"])
        ],
    }
    (partial / "hidden_truth.json").write_text(json.dumps(truth, indent=2))
    meta["scope"] += " Failing drives replay the readings of real drives that failed."
    (partial / "meta.json").write_text(json.dumps(meta, indent=2))
    if destination.exists():
        shutil.rmtree(destination)
    partial.replace(destination)
    return meta
