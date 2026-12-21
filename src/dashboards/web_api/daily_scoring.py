"""Point-in-time feature generation and frozen-model scoring for daily uploads.

Uses the same feature functions as the training pipeline, but only reads the
30 preceding uploaded days plus the current upload. Fleet-wide feature
statistics are loaded from the immutable training-cutoff reference exported
by the ML repository; they are never recomputed from the uploaded fleet.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.dashboards.web_api.daily_history import DEFAULT_HISTORY_ROOT
from src.features.confidence import add_feature_confidence
from src.features.cross_vendor import (
    add_attribute_ratios,
    add_model_family_zscores_from_stats,
    model_family_zscore_plan,
)
from src.features.derivatives import add_acceleration, add_deltas, add_secondary_deltas
from src.features.events import add_positive_day_counts, add_spike_counts, add_zero_to_nonzero_flags
from src.features.lifecycle import add_lifecycle_features
from src.features.pivot import pivot_badness_wide
from src.features.velocity import (
    add_days_since_last_increase,
    add_defect_velocity,
    add_temperature_spike,
)
from src.features.windows import add_rolling_aggregates
from src.ingest.backblaze import OPTIONAL_SMART_COLUMNS, REQUIRED_COLUMNS
from src.models.features import feature_matrix
from src.models.stacking import load_stacked_two_stage
from src.models.training import predict_proba_positive
from src.preprocess.failure_events import derive_failure_date
from src.preprocess.identifiers import normalize_identifiers
from src.preprocess.smart_mapping import melt_smart_attributes
from src.preprocess.telemetry_gaps import compute_telemetry_gaps


def _load_yaml(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _feature_plan(columns: list[str], config: dict[str, Any]):
    attributes = [a for a in config["priority_smart_attributes"] if a in columns]
    windows = tuple(int(x) for x in config["windows_days"])
    spikes = {a: float(t) for a, t in config["spike_thresholds"].items() if a in attributes}
    secondary = [a for a in config.get("secondary_smart_attributes", []) if a in columns]
    secondary_windows = tuple(config.get("secondary_delta_windows_days", (7, 30)))
    return attributes, windows, spikes, secondary, secondary_windows


def _read_raw_day(path: Path, day: dt.date) -> pl.DataFrame:
    header = pl.scan_csv(path, n_rows=0).collect_schema().names()
    smart_columns = [c for c in header if c.startswith("smart_")]
    raw = pl.read_csv(
        path,
        infer_schema_length=10_000,
        try_parse_dates=True,
        schema_overrides={c: pl.Float64 for c in smart_columns},
    )
    if raw["date"].dtype == pl.String:
        raw = raw.with_columns(pl.col("date").str.to_date(strict=False))
    if "capacity_bytes" not in raw.columns:
        raw = raw.with_columns(pl.lit(None, dtype=pl.Int64).alias("capacity_bytes"))
    if "failure" not in raw.columns:
        raw = raw.with_columns(pl.lit(None, dtype=pl.Int64).alias("failure"))
    columns = [c for c in REQUIRED_COLUMNS if c in raw.columns and c != "failure"]
    columns += [c for c in OPTIONAL_SMART_COLUMNS if c in raw.columns]
    columns.append("failure")
    if "capacity_bytes" not in columns:
        columns.insert(3, "capacity_bytes")
    return (
        raw.select(columns)
        .rename({"serial_number": "drive_id", "model": "drive_model"})
        .with_columns(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("date").cast(pl.Date),
        )
        .filter(pl.col("date") == day)
    )


def _history_frame(
    day: dt.date, drive_ids: list[str], *, history_root: Path
) -> tuple[pl.DataFrame, list[str]]:
    raw_root = Path(_load_yaml("configs/data.yaml")["sources"]["backblaze"]["raw_glob"]).parent
    frames: list[pl.DataFrame] = []
    prior_dates: list[str] = []
    missing_dates: list[str] = []
    for offset in range(30, 0, -1):
        history_day = day - dt.timedelta(days=offset)
        partition = history_root / f"date={history_day.isoformat()}" / "drives.parquet"
        raw_path = raw_root / f"{history_day.isoformat()}.csv"
        if partition.is_file():
            part = pl.read_parquet(partition)
        elif raw_path.is_file():
            part = _read_raw_day(raw_path, history_day)
        else:
            missing_dates.append(history_day.isoformat())
            continue
        part = part.with_columns(
            pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
        ).filter(pl.col("drive_id").is_in(drive_ids))
        if part.height and part["drive_id"].n_unique() != part.height:
            raise ValueError(f"Historical partition {history_day} contains duplicate drive rows.")
        if part.height:
            frames.append(part)
        prior_dates.append(history_day.isoformat())

    current_path = history_root / f"date={day.isoformat()}" / "drives.parquet"
    if not current_path.is_file():
        raise ValueError(f"No committed daily-history partition exists for {day.isoformat()}.")
    current = pl.read_parquet(current_path).with_columns(
        pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase()
    ).filter(pl.col("drive_id").is_in(drive_ids))
    if current.height and current["drive_id"].n_unique() != current.height:
        raise ValueError(f"Current partition {day} contains duplicate drive rows.")
    if current.height:
        frames.append(current)
    if missing_dates:
        raise ValueError(
            "Daily scoring requires all 30 preceding calendar days. Missing: "
            + ", ".join(missing_dates[:10])
            + (" …" if len(missing_dates) > 10 else "")
        )
    if not frames:
        raise ValueError("No uploaded drives were found in the 30-day history window.")
    frame = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("date").cast(pl.Date),
    ).sort("date")
    return frame, prior_dates


def _build_gold(
    history: pl.DataFrame, day: dt.date, reference_dir: Path
) -> tuple[pl.DataFrame, dict[str, Any]]:
    manifest_path = reference_dir / "manifest.json"
    expected_path = reference_dir / "expected_by_model.parquet"
    zscore_path = reference_dir / "model_family_zscore_stats.parquet"
    if not manifest_path.is_file() or not expected_path.is_file() or not zscore_path.is_file():
        raise FileNotFoundError(
            f"Training feature references are missing under {reference_dir}. "
            "Run the ML repository's build-features pipeline on the frozen training cutoff first."
        )
    manifest = json.loads(manifest_path.read_text())
    feature_config = _load_yaml("configs/features.yaml")
    config_hashes = {
        "features_config_sha256": hashlib.sha256(
            Path("configs/features.yaml").read_bytes()
        ).hexdigest(),
        "data_config_sha256": hashlib.sha256(Path("configs/data.yaml").read_bytes()).hexdigest(),
        "model_config_sha256": hashlib.sha256(Path("configs/model.yaml").read_bytes()).hexdigest(),
    }
    mismatched_configs = [
        name for name, digest in config_hashes.items() if manifest.get(name) != digest
    ]
    if mismatched_configs:
        raise ValueError(
            "Daily scoring configs differ from the frozen feature reference: "
            f"{mismatched_configs}."
        )
    if int(manifest.get("feature_version", -1)) != int(feature_config["version"]):
        raise ValueError("Feature reference version does not match configs/features.yaml.")
    cutoff = manifest.get("feature_stats_cutoff_exclusive")
    if cutoff and day < dt.date.fromisoformat(cutoff):
        raise ValueError(
            f"Upload date {day} predates the training feature-statistics cutoff {cutoff}; "
            "refusing a potentially leaky retrospective score."
        )

    data_config = _load_yaml("configs/data.yaml")
    metadata_path = reference_dir / "drive_metadata.parquet"
    if (
        not metadata_path.is_file()
        and "drive_age_days" in manifest.get("model_feature_columns", [])
    ):
        raise FileNotFoundError(
            "Frozen drive_metadata.parquet is required to reproduce lifecycle-age features. "
            "Rebuild feature references in the ML repository."
        )
    metadata_for_history = None
    if metadata_path.is_file():
        metadata_all = pl.read_parquet(metadata_path)
        history_ids = history["drive_id"].unique().to_list()
        metadata_for_history = metadata_all.filter(pl.col("drive_id").is_in(history_ids))
        if (
            metadata_for_history.height
            and metadata_for_history["last_seen_date"].max() > day
        ):
            raise ValueError(
                "Upload date predates the available Silver drive metadata; "
                "rebuild the historical snapshot or upload a current date."
            )

    # Silver-equivalent drive-day preprocessing. These are per-drive transforms;
    # the current upload and its preceding 30 daily partitions are the only inputs.
    history = history.with_columns(
        pl.lit("backblaze").alias("source_dataset"),
        pl.lit("daily-upload").alias("source_file"),
        pl.lit("daily-upload").alias("ingested_at"),
        pl.lit(1, dtype=pl.Int64).alias("schema_version"),
    )
    drive_day = normalize_identifiers(history.lazy())
    drive_day = derive_failure_date(drive_day)
    data_config = _load_yaml("configs/data.yaml")
    gaps = data_config.get("telemetry_gap", {})
    short_gap_days = int(gaps.get("short_gap_days", 3))
    stale_gap_days = int(gaps.get("stale_gap_days", 7))
    drive_day = compute_telemetry_gaps(
        drive_day,
        short_gap_days=short_gap_days,
        stale_gap_days=stale_gap_days,
    ).collect()

    # The 30-day window may not contain a drive's last prior observation.
    # Use the frozen last_seen_date in that case rather than treating the
    # first row in the window as a fresh telemetry report.
    prior_latest = (
        history.filter(pl.col("date") < day)
        .group_by("drive_id")
        .agg(pl.col("date").max().alias("_last_prior_date"))
    )
    drive_day = drive_day.join(prior_latest, on="drive_id", how="left")
    if metadata_for_history is not None:
        drive_day = drive_day.join(
            metadata_for_history.select("drive_id", "last_seen_date"),
            on="drive_id",
            how="left",
        )
    else:
        drive_day = drive_day.with_columns(
            pl.lit(None, dtype=pl.Date).alias("last_seen_date")
        )
    fallback_gap = (
        pl.when(
            pl.col("last_seen_date").is_not_null()
            & (pl.col("last_seen_date") < pl.col("date"))
        )
        .then((pl.col("date") - pl.col("last_seen_date")).dt.total_days())
        .otherwise(stale_gap_days + 1)
    )
    current_gap = (
        pl.when(
            (pl.col("date") == day) & pl.col("_last_prior_date").is_null()
        )
        .then(fallback_gap)
        .otherwise(pl.col("days_since_last_telemetry"))
    )
    drive_day = drive_day.with_columns(
        current_gap.cast(pl.Int64).alias("days_since_last_telemetry"),
        (current_gap > short_gap_days).alias("telemetry_gap_flag"),
        (current_gap > stale_gap_days).alias("stale_telemetry_flag"),
    ).drop(["_last_prior_date", "last_seen_date"])

    # Backblaze SMART raw columns are melted to canonical badness attributes,
    # then pivoted with the matching drive-day context.
    canonical = melt_smart_attributes(drive_day, id_columns=["drive_id", "date"])
    attribute_names = manifest.get("canonical_attribute_names")
    if not isinstance(attribute_names, list) or not attribute_names:
        raise ValueError(
            "Feature reference manifest has no training-time canonical_attribute_names list. "
            "Rebuild the feature reference in the ML repository."
        )
    wide = pivot_badness_wide(
        canonical, drive_day=drive_day, attribute_names=attribute_names
    )
    attrs, windows, spikes, secondary, secondary_windows = _feature_plan(
        wide.columns, feature_config
    )

    expected = pl.read_parquet(expected_path)
    gold = add_rolling_aggregates(wide, attrs, windows_days=windows)
    gold = add_deltas(gold, attrs, windows_days=windows)
    gold = add_acceleration(
        gold, attrs, short_window_days=windows[0], long_window_days=windows[-1]
    )
    velocity_windows = tuple(sorted({3, *windows}))
    gold = add_defect_velocity(
        gold, windows_days=velocity_windows, acceleration_short_days=windows[0]
    )
    gold = add_days_since_last_increase(gold, attrs)
    gold = add_secondary_deltas(gold, secondary, windows_days=secondary_windows)
    gold = add_temperature_spike(gold)
    gold = add_positive_day_counts(gold, attrs, windows_days=windows)
    if spikes:
        gold = add_spike_counts(gold, spikes, windows_days=windows)
    gold = add_zero_to_nonzero_flags(gold, attrs)
    gold = add_lifecycle_features(gold)
    gold = add_attribute_ratios(gold)
    gold = add_feature_confidence(
        gold,
        attrs,
        recency_tau_hours=float(feature_config["feature_confidence"]["recency_tau_hours"]),
        expected_cadence_days=int(
            feature_config["feature_confidence"].get("expected_cadence_days", 1)
        ),
        expected_by_model=expected,
    )

    zscore_plan = model_family_zscore_plan(gold.columns, attrs, windows_days=windows)
    stats = pl.read_parquet(zscore_path)
    gold = add_model_family_zscores_from_stats(gold, stats, zscore_plan)

    # Lifecycle age and maturity are drive-level properties. Use the frozen
    # training metadata for known drives; unknown drives stay in WARMUP.
    if metadata_for_history is not None:
        gold = gold.join(
            metadata_for_history.select(
                "drive_id", "first_seen_date", "last_seen_date", "total_observed_days"
            ),
            on="drive_id",
            how="left",
        )
        age_from_silver = (pl.col("date") - pl.col("first_seen_date")).dt.total_days()
        age_from_window = (
            pl.col("date") - pl.col("date").min().over("drive_id")
        ).dt.total_days()
        observed_from_silver = (
            pl.when(pl.col("last_seen_date") < pl.col("date"))
            .then(pl.col("total_observed_days") + 1)
            .otherwise(pl.col("total_observed_days"))
        )
        observed_from_window = pl.col("date").n_unique().over("drive_id")
        age = pl.coalesce([age_from_silver, age_from_window]).cast(pl.Float32)
        observed = pl.coalesce([observed_from_silver, observed_from_window])
        gold = gold.with_columns(
            age.alias("drive_age_days"),
            (age * age).alias("drive_age_days_squared"),
            observed.alias("_observed_days_as_of"),
        )
        min_days = int(data_config.get("feature_maturity", {}).get("min_history_days", 30))
        gold = gold.with_columns(
            pl.when(pl.col("first_seen_date").is_null())
            .then(pl.lit("WARMUP"))
            .when(pl.col("stale_telemetry_flag"))
            .then(pl.lit("STALE"))
            .when(pl.col("_observed_days_as_of") >= min_days)
            .then(pl.lit("MATURE"))
            .otherwise(pl.lit("WARMUP"))
            .alias("feature_maturity")
        ).drop(
            ["first_seen_date", "last_seen_date", "total_observed_days", "_observed_days_as_of"]
        )
    else:
        min_days = int(data_config.get("feature_maturity", {}).get("min_history_days", 30))
        gold = gold.with_columns(
            pl.when(pl.col("stale_telemetry_flag"))
            .then(pl.lit("STALE"))
            .otherwise(pl.lit("WARMUP"))
            .alias("feature_maturity")
        )
    gold = gold.filter(pl.col("date") == day)

    required = manifest.get("model_feature_columns", [])
    missing = [column for column in required if column not in gold.columns]
    if missing:
        raise ValueError(
            "Daily feature schema does not match the frozen model reference; "
            f"missing model inputs: {missing[:20]}"
        )
    return gold, {
        "feature_version": manifest["feature_version"],
        "feature_stats_cutoff_exclusive": cutoff,
        "feature_reference": str(reference_dir),
        "feature_rows": gold.height,
        "feature_columns": len(required),
        "model_feature_columns": required,
    }


def score_daily_upload(
    iid: str,
    *,
    history_root: Path = DEFAULT_HISTORY_ROOT,
    model_dir: Path = Path("frozen_runs/stack_chrono_h30_seed0"),
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build point-in-time features and score only drives present on upload date."""
    folder = Path("data/intake") / iid
    result = json.loads((folder / "result.json").read_text())
    day = dt.date.fromisoformat(result["date"])
    current_path = history_root / f"date={day.isoformat()}" / "drives.parquet"
    current = pl.read_parquet(current_path).select(pl.col("drive_id").cast(pl.String))
    ids = current["drive_id"].str.strip_chars().str.to_uppercase().unique().to_list()
    history, prior_dates = _history_frame(day, ids, history_root=history_root)

    features_config = _load_yaml("configs/features.yaml")
    reference_dir = Path("data/gold/feature_reference") / f"v{features_config['version']}"
    gold, info = _build_gold(history, day, reference_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Frozen scorer not found: {model_dir}")
    model = load_stacked_two_stage(model_dir)
    columns = info["model_feature_columns"]
    x = feature_matrix(gold, columns)
    scores = predict_proba_positive(model, x)
    scored = gold.select(
        "drive_id", "date", "feature_confidence", "feature_maturity", "stale_telemetry_flag",
        *([c for c in ("drive_model", "model_family", "datacenter") if c in gold.columns]),
    ).with_columns(pl.Series("p_fail", scores).cast(pl.Float64))
    threshold_path = model_dir / "agent_thresholds_stack_chrono_h30_seed0.json"
    threshold_meta = json.loads(threshold_path.read_text())
    model_config = _load_yaml("configs/model.yaml")
    threshold_key = (
        "action_tiers_cost"
        if model_config.get("threshold", {}).get("tier_rule") == "cost"
        else "action_tiers"
    )
    info.update(
        {
            "watch_line": float(threshold_meta[threshold_key]["warn"]),
            "action_thresholds": threshold_meta[threshold_key],
            "scorer": str(model_dir),
            "model_version": model_dir.name,
            "horizon_days": 30,
            "prior_history_dates": prior_dates,
            "scored_drives": scored.height,
            "not_scored_drives": max(0, int(result.get("drives", 0)) - scored.height),
        }
    )
    return scored, info
