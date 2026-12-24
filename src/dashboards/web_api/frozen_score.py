"""Score one uploaded day with the frozen stack, without the gold feature table.

The frozen scorer (`frozen_runs/stack_chrono_h30_seed0`) reads 246 numeric columns
in a fixed order. Those columns are the same feature functions the training
pipeline applies to a drive's daily SMART history. This module rebuilds that
vector from:

- the uploaded day in `data/drive_history/`
- earlier uploaded days in that history
- recorded Q3 daily files in `data/tmp/demo_q3/daily_scores/` when an uploaded
  day does not already cover that date

It does not read `data/gold/features/part.parquet`. A day is not scored when any
of the 30 calendar days before it is missing. Fleet-wide training references
(the original model-family z-score table and the per-model attribute expectations)
are not in this repo, so those two inputs are computed from the history used for
the day. Seek error rate, temperature and UDMA CRC are absent from the recorded
daily files; they stay empty unless the upload itself contains them.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from data_contracts.schemas import FeatureMaturity
from src.features.confidence import add_feature_confidence
from src.features.cross_vendor import (
    add_attribute_ratios,
    add_model_family_zscores_from_stats,
    model_expected_attributes,
    model_family_zscore_stats,
)
from src.features.derivatives import add_acceleration, add_deltas, add_secondary_deltas
from src.features.events import add_positive_day_counts, add_spike_counts, add_zero_to_nonzero_flags
from src.features.lifecycle import add_lifecycle_features
from src.features.velocity import (
    add_days_since_last_increase,
    add_defect_velocity,
    add_temperature_spike,
)
from src.features.windows import add_rolling_aggregates
from src.models.action_tiers import determine_action_tier
from src.models.stacking import load_stacked_two_stage
from src.models.training import predict_proba_positive
from src.preprocess.identifiers import infer_model_family
from src.preprocess.smart_mapping import STANDARD_SMART_ID_TO_CANONICAL
from src.preprocess.telemetry_gaps import compute_telemetry_gaps
from src.repo_paths import REPO_ROOT

MODEL_DIR = REPO_ROOT / "frozen_runs" / "stack_chrono_h30_seed0"
RECORDED_SCORES = REPO_ROOT / "data" / "tmp" / "demo_q3" / "daily_scores"
DRIVE_CATALOG = REPO_ROOT / "data" / "demo" / "q3_replay" / "drives.parquet"
HISTORY_WINDOW_DAYS = 30
BATCH_DRIVES = 20_000

PRIORITY = [
    "reallocated_sector_count",
    "current_pending_sector_count",
    "offline_uncorrectable",
    "reported_uncorrectable_errors",
    "command_timeout",
    "reallocation_event_count",
]
SECONDARY = [
    "seek_error_rate",
    "power_on_hours",
    "temperature_celsius",
    "udma_crc_error_count",
]
WINDOWS = (7, 14, 30)
# Column order of the ten raw attributes in the frozen matrix. Confirmed against
# the model's split thresholds and against recorded Q3 scores for the same day.
RAW_ATTRIBUTE_ORDER = [
    "power_on_hours",
    "reallocated_sector_count",
    "current_pending_sector_count",
    "offline_uncorrectable",
    "reported_uncorrectable_errors",
    "command_timeout",
    "temperature_celsius",
    "seek_error_rate",
    "reallocation_event_count",
    "udma_crc_error_count",
]
SMART_ID_BY_NAME = {name: smart_id for smart_id, name in STANDARD_SMART_ID_TO_CANONICAL.items()}
ACTION_LABELS = {
    "monitor": "No action",
    "warn": "Watch",
    "cordon": "Stop writes",
    "migrate": "Move data",
    "drain": "Retire drive",
}
PROTECTIVE = ("Stop writes", "Move data", "Retire drive")

_MODEL: Any = None


def model_feature_names() -> list[str]:
    """The 246 inputs, in the order the frozen stack was trained on."""
    names = list(RAW_ATTRIBUTE_ORDER) + [
        "capacity_bytes",
        "schema_version",
        "capacity_gb",
        "days_since_last_telemetry",
        "telemetry_gap_flag",
        "stale_telemetry_flag",
        "telemetry_coverage_30d",
    ]
    for window in WINDOWS:
        for attr in PRIORITY:
            for stat in ("mean", "median", "min", "max", "std"):
                names.append(f"{attr}_{window}d_{stat}")
        for attr in PRIORITY:
            names.append(f"{attr}_{window}d_range")
    for kind in ("delta", "slope"):
        for attr in PRIORITY:
            for window in WINDOWS:
                names.append(f"{attr}_{window}d_{kind}")
    for attr in PRIORITY:
        names.append(f"{attr}_acceleration_7d_vs_30d")
    names.append("active_defect_total")
    for window in (3, 7, 14, 30):
        names.append(f"active_defect_velocity_{window}d")
    names.append("active_defect_acceleration_7d_vs_30d")
    for attr in PRIORITY:
        names.append(f"{attr}_days_since_last_increase")
    for attr in SECONDARY:
        for window in (7, 30):
            names.append(f"{attr}_{window}d_delta")
    names.append("temperature_spike")
    for window in WINDOWS:
        for attr in PRIORITY:
            names.append(f"{attr}_{window}d_positive_count")
    for window in WINDOWS:
        for attr in ("current_pending_sector_count", "reallocated_sector_count"):
            names.append(f"{attr}_{window}d_spike_count")
    for attr in PRIORITY:
        names.append(f"{attr}_zero_to_nonzero")
    names += [
        "drive_age_days",
        "drive_age_days_squared",
        "power_on_days",
        "pending_to_reallocated_ratio",
        "uncorrectable_per_power_on_hour",
        "reallocated_per_capacity",
        "hours_since_last_telemetry",
        "recency_factor",
        "attribute_coverage_factor",
        "feature_confidence",
    ]
    for attr in PRIORITY:
        for window in WINDOWS:
            names.append(f"{attr}_{window}d_model_zscore")
    if len(names) != 246:
        raise RuntimeError(f"frozen feature list has {len(names)} columns, the model has 246")
    landmarks = {
        0: "power_on_hours",
        6: "temperature_celsius",
        10: "capacity_bytes",
        12: "capacity_gb",
        16: "telemetry_coverage_30d",
        167: "active_defect_total",
        170: "active_defect_velocity_14d",
        171: "active_defect_velocity_30d",
        174: "current_pending_sector_count_days_since_last_increase",
        200: "reallocated_sector_count_30d_positive_count",
        218: "drive_age_days",
    }
    drifted = {
        index: names[index] for index, expected in landmarks.items() if names[index] != expected
    }
    if drifted:
        raise RuntimeError(f"frozen feature order drifted: {drifted}")
    return names


def model_available() -> bool:
    return (MODEL_DIR / "stack.json").is_file()


def _recorded_day(day: dt.date) -> Path | None:
    path = RECORDED_SCORES / f"date={day.isoformat()}.parquet"
    return path if path.is_file() else None


def _history_day(day: dt.date, history_root: Path) -> Path | None:
    path = history_root / f"date={day.isoformat()}" / "drives.parquet"
    return path if path.is_file() else None


def day_is_available(day: dt.date, history_root: Path) -> bool:
    return _history_day(day, history_root) is not None or _recorded_day(day) is not None


def prior_dates(
    day: dt.date, history_root: Path, *, need: int = HISTORY_WINDOW_DAYS
) -> list[dt.date]:
    """Calendar days before `day` that are on disk, walking back `need` days."""
    found = []
    for offset in range(1, need + 1):
        previous = day - dt.timedelta(days=offset)
        if day_is_available(previous, history_root):
            found.append(previous)
    return found


def eligibility(
    day: dt.date, history_root: Path, *, need: int = HISTORY_WINDOW_DAYS
) -> dict[str, Any]:
    """Whether the frozen model can score `day` from stored history."""
    if not model_available():
        return {
            "ok": False,
            "prior": 0,
            "reason": "The frozen model folder is not in this checkout.",
        }
    found = prior_dates(day, history_root, need=need)
    if len(found) < need:
        missing = need - len(found)
        return {
            "ok": False,
            "prior": len(found),
            "reason": (
                f"Not scored. The frozen model needs the prior {need} days of drive history "
                f"to build this day's features. {len(found)} of {need} are stored"
                + (f" ({missing} still missing)." if missing else ".")
            ),
        }
    return {
        "ok": True,
        "prior": len(found),
        "reason": (
            f"Scored with the frozen model {MODEL_DIR.name} "
            f"from this upload and the prior {need} days."
        ),
    }


def _empty_wide() -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "date": pl.Date,
        "drive_id": pl.String,
        "drive_model": pl.String,
        "model_family": pl.String,
        "capacity_bytes": pl.Float64,
        "capacity_gb": pl.Float64,
        "schema_version": pl.Int64,
    }
    for name in RAW_ATTRIBUTE_ORDER:
        schema[name] = pl.Float64
    return pl.DataFrame(schema=schema)


def _with_model_family(frame: pl.DataFrame) -> pl.DataFrame:
    if "model_family" in frame.columns and frame["model_family"].null_count() < frame.height:
        return frame
    return infer_model_family(frame.lazy()).collect()


def bronze_to_wide(frame: pl.DataFrame) -> pl.DataFrame:
    """Mapped daily parquet (Backblaze SMART columns) to the canonical wide shape."""
    if frame.is_empty():
        return _empty_wide()
    rename = {"serial_number": "drive_id", "model": "drive_model"}
    frame = frame.rename({old: new for old, new in rename.items() if old in frame.columns})
    for name, smart_id in SMART_ID_BY_NAME.items():
        raw = f"smart_{smart_id}_raw"
        if raw in frame.columns and name not in frame.columns:
            frame = frame.rename({raw: name})
    if "capacity_gb" not in frame.columns and "capacity_bytes" in frame.columns:
        frame = frame.with_columns(
            (pl.col("capacity_bytes").cast(pl.Float64) / 1_000_000_000).alias("capacity_gb")
        )
    if "capacity_bytes" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("capacity_bytes"))
    frame = frame.with_columns(
        pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("date").cast(pl.Date),
        pl.lit(1).alias("schema_version"),
    )
    for name in RAW_ATTRIBUTE_ORDER:
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
    frame = _with_model_family(frame)
    keep = [
        "date",
        "drive_id",
        "drive_model",
        "model_family",
        "capacity_bytes",
        "capacity_gb",
        "schema_version",
        *RAW_ATTRIBUTE_ORDER,
    ]
    return frame.select([c for c in keep if c in frame.columns])


def recorded_to_wide(frame: pl.DataFrame) -> pl.DataFrame:
    """One recorded daily-score file, kept for its SMART counters, not its p_fail."""
    if frame.is_empty():
        return _empty_wide()
    frame = frame.with_columns(
        pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("date").cast(pl.Date),
        (pl.col("capacity_gb").cast(pl.Float64) * 1_000_000_000).alias("capacity_bytes"),
        pl.lit(1).alias("schema_version"),
    )
    for name in RAW_ATTRIBUTE_ORDER:
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
    if "drive_model" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias("drive_model"))
    frame = _with_model_family(frame)
    keep = [
        "date",
        "drive_id",
        "drive_model",
        "model_family",
        "capacity_bytes",
        "capacity_gb",
        "schema_version",
        *RAW_ATTRIBUTE_ORDER,
    ]
    return frame.select(keep)


def _read_day_wide(day: dt.date, history_root: Path) -> pl.DataFrame | None:
    """Every drive stored for one calendar day. An upload wins over the recorded file."""
    history = _history_day(day, history_root)
    recorded = _recorded_day(day)
    if history is None and recorded is None:
        return None
    path = history if history is not None else recorded
    assert path is not None
    frame = pl.read_parquet(path)
    if "drive_id" in frame.columns:
        frame = frame.with_columns(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
        )
    wide = bronze_to_wide(frame) if history is not None else recorded_to_wide(frame)
    if wide.is_empty():
        return None
    return wide.unique(subset=["drive_id", "date"], keep="last")


def _source_dates(day: dt.date, history_root: Path) -> list[dt.date]:
    """Every stored day up to `day`, so counters that moved before the 30-day window still count."""
    dates: set[dt.date] = set()
    if history_root.exists():
        for manifest in history_root.glob("date=*/manifest.json"):
            try:
                dates.add(dt.date.fromisoformat(json.loads(manifest.read_text())["date"]))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
    if RECORDED_SCORES.exists():
        for path in RECORDED_SCORES.glob("date=*.parquet"):
            try:
                dates.add(dt.date.fromisoformat(path.stem.split("=", 1)[1]))
            except ValueError:
                continue
    return sorted(d for d in dates if d <= day)


def _load_catalog() -> pl.DataFrame:
    if not DRIVE_CATALOG.is_file():
        return pl.DataFrame(
            schema={"drive_id": pl.String, "first_seen_date": pl.Date, "datacenter": pl.String}
        )
    return (
        pl.scan_parquet(DRIVE_CATALOG)
        .select(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("first_seen_date").cast(pl.Date),
            pl.col("datacenter"),
        )
        .collect()
    )


def _build_features(
    history: pl.DataFrame, catalog: pl.DataFrame, expected: pl.DataFrame | None
) -> pl.DataFrame:
    frame = compute_telemetry_gaps(history.sort("date"))
    gold = add_rolling_aggregates(frame, PRIORITY, windows_days=WINDOWS)
    gold = add_deltas(gold, PRIORITY, windows_days=WINDOWS)
    gold = add_acceleration(gold, PRIORITY, short_window_days=7, long_window_days=30)
    gold = add_defect_velocity(gold, windows_days=(3, 7, 14, 30), acceleration_short_days=7)
    gold = add_days_since_last_increase(gold, PRIORITY)
    gold = add_secondary_deltas(gold, SECONDARY, windows_days=(7, 30))
    gold = add_temperature_spike(gold)
    gold = add_positive_day_counts(gold, PRIORITY, windows_days=WINDOWS)
    gold = add_spike_counts(
        gold,
        {"current_pending_sector_count": 10.0, "reallocated_sector_count": 5.0},
        windows_days=WINDOWS,
    )
    gold = add_zero_to_nonzero_flags(gold, PRIORITY)
    gold = add_lifecycle_features(gold)
    if catalog.height:
        gold = gold.join(catalog.select("drive_id", "first_seen_date"), on="drive_id", how="left")
        known_age = (pl.col("date") - pl.col("first_seen_date")).dt.total_days()
        gold = gold.with_columns(
            pl.when(
                pl.col("first_seen_date").is_not_null()
                & (pl.col("first_seen_date") <= pl.col("date"))
            )
            .then(known_age)
            .otherwise(pl.col("drive_age_days"))
            .alias("drive_age_days")
        ).drop("first_seen_date")
        gold = gold.with_columns((pl.col("drive_age_days") ** 2).alias("drive_age_days_squared"))
    gold = add_attribute_ratios(gold)
    gold = add_feature_confidence(
        gold,
        PRIORITY,
        recency_tau_hours=48.0,
        expected_cadence_days=1,
        expected_by_model=expected,
    )
    return gold


def _matrix(gold: pl.DataFrame, names: list[str]) -> np.ndarray:
    missing = [name for name in names if name not in gold.columns]
    if missing:
        raise ValueError(f"Daily features are missing model inputs: {missing[:12]}")
    return gold.select([pl.col(name).cast(pl.Float32) for name in names]).fill_null(0.0).to_numpy()


def _load_model() -> Any:
    global _MODEL
    if _MODEL is None:
        _MODEL = load_stacked_two_stage(MODEL_DIR)
    return _MODEL


def _thresholds() -> tuple[dict[str, float], float, int]:
    meta = json.loads((MODEL_DIR / "agent_thresholds_stack_chrono_h30_seed0.json").read_text())
    model_cfg = yaml.safe_load((REPO_ROOT / "configs" / "model.yaml").read_text())
    key = (
        "action_tiers_cost"
        if model_cfg.get("threshold", {}).get("tier_rule") == "cost"
        else "action_tiers"
    )
    agent_cfg = yaml.safe_load((REPO_ROOT / "configs" / "agent.yaml").read_text())
    demo_cfg = yaml.safe_load((REPO_ROOT / "configs" / "demo.yaml").read_text())
    return (
        {name: float(value) for name, value in meta[key].items()},
        float(agent_cfg["feature_confidence"]["min_confidence_for_destructive_action"]),
        int(demo_cfg["replay"]["actions_per_day"]),
    )


def _decide(gold: pl.DataFrame) -> pl.DataFrame:
    thresholds, min_confidence, _per_day = _thresholds()
    rows = gold.select(
        "drive_id",
        "p_fail",
        pl.col("feature_confidence").fill_null(0.0),
        pl.col("stale_telemetry_flag").fill_null(False),
        pl.col("drive_age_days").fill_null(0),
    ).to_dicts()
    actions: list[str] = []
    maturities: list[str] = []
    for row in rows:
        stale = bool(row["stale_telemetry_flag"])
        age = int(row["drive_age_days"] or 0)
        if stale:
            maturity = FeatureMaturity.STALE
        elif age + 1 >= HISTORY_WINDOW_DAYS:
            maturity = FeatureMaturity.MATURE
        else:
            maturity = FeatureMaturity.WARMUP
        tier = determine_action_tier(
            p_fail=float(row["p_fail"]),
            feature_confidence=float(row["feature_confidence"]),
            feature_maturity=maturity,
            stale_telemetry=stale,
            action_thresholds=thresholds,
            min_confidence_for_destructive_action=min_confidence,
        )
        actions.append(ACTION_LABELS[tier.value])
        maturities.append(maturity.value)
    return gold.with_columns(
        pl.Series("action", actions),
        pl.Series("feature_maturity", maturities),
        pl.lit("Not executed").alias("execution_status"),
        pl.lit("frozen model").alias("result_type"),
    )


def apply_action_cap(scored: pl.DataFrame) -> pl.DataFrame:
    """Keep the fleet-wide protective-action cap, not one cap per scoring batch."""
    _, _, per_day = _thresholds()
    protective = scored.filter(pl.col("action").is_in(list(PROTECTIVE))).sort(
        "p_fail", descending=True
    )
    allowed = protective.head(per_day)["drive_id"].to_list()
    queued = protective.slice(per_day)["drive_id"].to_list()
    return scored.with_columns(
        pl.when(pl.col("drive_id").is_in(queued))
        .then(pl.lit("Queued for tomorrow"))
        .when(pl.col("action").is_in(list(PROTECTIVE)))
        .then(pl.lit("Pending"))
        .when(pl.col("action") == "Watch")
        .then(pl.lit("Watching"))
        .otherwise(pl.lit("Not required"))
        .alias("approval_status"),
        pl.col("drive_id").is_in(allowed).alias("approval_required"),
    )


def _compare(scored: pl.DataFrame, day: dt.date) -> dict[str, Any] | None:
    recorded = _recorded_day(day)
    if recorded is None or scored.is_empty():
        return None
    truth = (
        pl.scan_parquet(recorded)
        .select(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("p_fail").alias("recorded"),
        )
        .collect()
    )
    both = scored.select("drive_id", "p_fail").join(truth, on="drive_id", how="inner")
    if both.is_empty():
        return None
    diff = (both["p_fail"] - both["recorded"]).abs()
    pred = both["p_fail"].to_numpy()
    rec = both["recorded"].to_numpy()
    correlation = float(np.corrcoef(pred, rec)[0, 1]) if both.height > 1 else None
    warn = _thresholds()[0]["warn"]
    return {
        "recorded_drives": int(truth.height),
        "matched_drives": int(both.height),
        "max_abs_difference": float(diff.max()),
        "median_abs_difference": float(diff.median()),
        "correlation": correlation,
        "same": bool(both.height == truth.height == scored.height and float(diff.max()) == 0.0),
        "recorded_at_risk": int((both["recorded"] >= warn).sum()),
        "scored_at_risk": int((both["p_fail"] >= warn).sum()),
        "note": (
            "Compared with the recorded Q3 scores for this day. "
            "They are not identical: the recorded daily files omit seek error rate, temperature "
            "and UDMA CRC, and the training-time fleet statistics are not in this checkout."
        ),
    }


def score_day(day: dt.date, *, history_root: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build features and score every drive stored for `day`."""
    check = eligibility(day, history_root)
    if not check["ok"]:
        raise ValueError(check["reason"])
    current = _history_day(day, history_root)
    if current is None:
        raise ValueError(f"No uploaded drive history is stored for {day.isoformat()}.")
    ids = (
        pl.scan_parquet(current)
        .select(pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase())
        .collect()["drive_id"]
        .unique()
        .to_list()
    )
    if not ids:
        raise ValueError(f"The upload for {day.isoformat()} has no drives.")
    dates = _source_dates(day, history_root)
    catalog = _load_catalog()
    # Attribute expectations from the uploaded day itself (one row per drive).
    uploaded = bronze_to_wide(pl.read_parquet(current))
    expected = model_expected_attributes(uploaded.lazy(), PRIORITY) if uploaded.height else None
    names = model_feature_names()
    # The z-score inputs are the rolling means, which are not themselves named in a
    # way `model_family_zscore_plan` can see until a frame exists. The plan is fixed.
    plan = [
        (f"{attr}_{window}d_mean", f"{attr}_{window}d_model_zscore")
        for attr in PRIORITY
        for window in WINDOWS
    ]
    mean_cols = [column for column, _ in plan]

    import tempfile

    scored_parts: list[pl.DataFrame] = []
    mean_parts: list[pl.DataFrame] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Read each stored day once, then split it across drive batches.
        batch_files: dict[int, list[Path]] = {}
        for source_day in dates:
            wide = _read_day_wide(source_day, history_root)
            if wide is None or wide.is_empty():
                continue
            wide = wide.filter(pl.col("drive_id").is_in(ids))
            for index in range(0, len(ids), BATCH_DRIVES):
                batch = ids[index : index + BATCH_DRIVES]
                part = wide.filter(pl.col("drive_id").is_in(batch))
                if part.is_empty():
                    continue
                path = tmp_dir / f"day_{source_day.isoformat()}_{index}.parquet"
                part.write_parquet(path, compression="zstd")
                batch_files.setdefault(index, []).append(path)
        paths: list[Path] = []
        for index, day_paths in batch_files.items():
            history = pl.concat(
                [pl.read_parquet(path) for path in day_paths], how="diagonal_relaxed"
            ).sort("date")
            gold = _build_features(history, catalog, expected).filter(pl.col("date") == day)
            if gold.is_empty():
                continue
            path = tmp_dir / f"batch_{index}.parquet"
            gold.write_parquet(path, compression="zstd")
            paths.append(path)
            present = [column for column in mean_cols if column in gold.columns]
            mean_parts.append(gold.select(["model_family", *present]))
        if not paths:
            raise ValueError(f"No drive rows could be built for {day.isoformat()}.")
        stats = model_family_zscore_stats(
            pl.concat(mean_parts, how="diagonal_relaxed").lazy(), plan
        )
        model = _load_model()
        for path in paths:
            gold = pl.read_parquet(path)
            gold = add_model_family_zscores_from_stats(gold, stats, plan)
            scores = predict_proba_positive(model, _matrix(gold, names))
            gold = gold.with_columns(pl.Series("p_fail", scores).cast(pl.Float64))
            scored_parts.append(_decide(gold))

    scored = apply_action_cap(pl.concat(scored_parts, how="diagonal_relaxed"))
    thresholds, _, per_day = _thresholds()
    info: dict[str, Any] = {
        "scorer": "frozen_runs/stack_chrono_h30_seed0",
        "mode": "frozen_model",
        "features": "Rebuilt from the upload and stored daily history (prior 30 days required)",
        "feature_rows": int(scored.height),
        "feature_columns": 246,
        "feature_window_days": HISTORY_WINDOW_DAYS,
        "prior_history_days_available": check["prior"],
        "watch_line": thresholds["warn"],
        "action_thresholds": thresholds,
        "actions_per_day": per_day,
        "simulation_only": False,
        "recommendations_are_simulated": False,
        "actions_executed": False,
        "scoring_notice": (
            f"Frozen model {MODEL_DIR.name}. Features were built from this upload and the prior "
            f"{HISTORY_WINDOW_DAYS} days. Nothing here is sent to hardware."
        ),
        "limitations": [
            "Seek error rate, temperature and UDMA CRC are not in the recorded daily files, "
            "so those inputs are empty unless the upload contains them.",
            "Model-family z-scores and per-model attribute expectations are computed from "
            "the history used for this day, not from the original training-cutoff tables.",
            "How long since a counter last increased only sees history stored in this checkout. "
            "Recorded daily files start on 1 July 2026.",
        ],
    }
    compared = _compare(scored, day)
    if compared is not None:
        info["recorded_check"] = compared
    keep = [
        "drive_id",
        "date",
        "p_fail",
        "action",
        "approval_required",
        "approval_status",
        "execution_status",
        "result_type",
        "feature_confidence",
        "feature_maturity",
    ]
    return scored.select([column for column in keep if column in scored.columns]), info
