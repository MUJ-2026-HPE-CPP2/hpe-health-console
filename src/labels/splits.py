"""Temporal and drive-level splitting (docs/dataset_strategy.md section 9).

Random splitting is forbidden because it leaks future information; splits
must be chronological, with an optional drive-level holdout to test whether
the model is memorizing specific drives rather than generalizing.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

SPLIT_VERSION = "v1.0"


def add_chronological_split(
    df: pl.DataFrame,
    *,
    train_end: str | dt.date,
    validation_end: str | dt.date,
    date_column: str = "date",
    sealed_start: str | dt.date | None = None,
    fresh_start: str | dt.date | None = None,
    fresh_split: str = "fresh",
) -> pl.DataFrame:
    """Adds a `split` column: "train" up to `train_end`, "validation" up to
    `validation_end`, "test" afterwards. From `sealed_start` on, rows are
    "sealed": a final window that no model choice may look at. From
    `fresh_start` on (configs/model.yaml `fresh_test.start`), rows are "fresh":
    the pre-registered test period, read once by pipelines/evaluate_frozen.py
    and by nothing that trains or selects."""
    train_end = _to_date(train_end)
    validation_end = _to_date(validation_end)

    split_expr = (
        pl.when(pl.col(date_column) <= train_end)
        .then(pl.lit("train"))
        .when(pl.col(date_column) <= validation_end)
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
    )
    if sealed_start is not None:
        split_expr = (
            pl.when(pl.col(date_column) >= _to_date(sealed_start))
            .then(pl.lit("sealed"))
            .otherwise(split_expr)
        )
    if fresh_start is not None:
        split_expr = (
            pl.when(pl.col(date_column) >= _to_date(fresh_start))
            .then(pl.lit(fresh_split))
            .otherwise(split_expr)
        )

    return df.with_columns(
        split_expr.alias("split"),
        pl.lit(SPLIT_VERSION).alias("split_version"),
        pl.lit("chronological").alias("split_strategy"),
    )


def sample_holdout_drive_ids(
    drive_ids: pl.Series | list[str], *, holdout_fraction: float = 0.1, seed: int = 42
) -> list[str]:
    """The random ~`holdout_fraction` subset of `drive_ids` that
    `apply_drive_level_holdout` reassigns to validation. Extracted so a
    caller processing a dataset in batches (see
    `pipelines/build_labels.py`) can sample this set ONCE, from the full
    fleet-wide drive list, and pass the SAME set to every batch's
    `apply_drive_level_holdout` call - resampling independently per batch
    would give each batch its own random ~10%, silently breaking the
    "these drives, consistently held out everywhere" guarantee the whole
    point of this holdout depends on."""
    unique_ids = pl.Series("drive_id", drive_ids).unique().sort()
    if holdout_fraction <= 0:
        # A chronological validation period (docs/dataset_strategy.md section 9.5) holds no
        # drives out; max(1, ...) below would still move one drive.
        return []
    n_holdout = max(1, int(unique_ids.len() * holdout_fraction))
    return unique_ids.sample(n=n_holdout, seed=seed).to_list()


def apply_drive_level_holdout(
    df: pl.DataFrame,
    *,
    holdout_fraction: float = 0.1,
    seed: int = 42,
    holdout_drive_ids: list[str] | None = None,
) -> pl.DataFrame:
    """Reassigns a random subset of drives so they appear only in
    validation/test, never in train — testing generalization to unseen
    physical units. Assumes `add_chronological_split` has already run.

    Pass a precomputed `holdout_drive_ids` (from `sample_holdout_drive_ids`,
    run once over the full fleet) when calling this once per batch of a
    larger, batched dataset - otherwise each batch samples its own
    independent ~`holdout_fraction`, which is wrong (see
    `sample_holdout_drive_ids`'s docstring). Left as `None` (the default),
    this samples from `df`'s own drive_id column exactly as before, which
    is correct only when `df` already contains the whole fleet."""
    if holdout_drive_ids is None:
        drive_ids = df.select("drive_id").unique().sort("drive_id")
        n_holdout = max(1, int(drive_ids.height * holdout_fraction)) if holdout_fraction > 0 else 0
        holdout_drive_ids = drive_ids.sample(n=n_holdout, seed=seed)["drive_id"].to_list()

    is_holdout = pl.col("drive_id").is_in(holdout_drive_ids)
    df = df.with_columns(
        pl.when(is_holdout & (pl.col("split") == "train"))
        .then(pl.lit("validation"))
        .otherwise(pl.col("split"))
        .alias("split"),
        pl.when(is_holdout)
        .then(pl.lit("drive_holdout"))
        .otherwise(pl.col("split_strategy"))
        .alias("split_strategy"),
    )
    return df


def _to_date(value: str | dt.date) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(value)


# --- split periods: shared by `make train`, the separation checks and the tests -------------


def split_boundary(model_config: dict, name: str) -> dt.date | None:
    """`splits.<name>` as a date, or None when unset."""
    value = model_config.get("splits", {}).get(name)
    return dt.date.fromisoformat(str(value)) if value else None


def resolved_test_end(model_config: dict, horizon_days: int) -> dt.date | None:
    """Last date of the test split: `splits.test_end`, capped at
    `splits.observation_end - horizon_days` when that is set. A later row's
    horizon runs past the data, so a healthy row there has no label (it is
    dropped) while a failing one keeps its positive label - those dates would
    add failing drives with no healthy rows beside them. The cap lets runs of
    different horizons share one config and each use all the test data its
    labels allow (30 days: 08-31, 60 days: 08-01 for data ending 09-30)."""
    test_end = split_boundary(model_config, "test_end")
    observation_end = split_boundary(model_config, "observation_end")
    if observation_end is None:
        return test_end
    cap = observation_end - dt.timedelta(days=horizon_days)
    return cap if test_end is None else min(test_end, cap)


def embargo_days(model_config: dict) -> int:
    """`splits.test_embargo_days`: days after `validation_end` that no test row may use. 0
    (the default) keeps the test split starting right after validation, as before. A
    validation row's label looks `horizon_days` ahead, so a test period that starts sooner
    than that after validation ends is scored on outcomes the validation labels already
    carry (docs/dataset_strategy.md section 9.5)."""
    return int(model_config.get("splits", {}).get("test_embargo_days") or 0)


def first_date_after_validation(model_config: dict) -> dt.date | None:
    """The first date after `validation_end` and the embargo: where a window that follows
    validation starts. The day after `validation_end` when there is no embargo."""
    validation_end = split_boundary(model_config, "validation_end")
    if validation_end is None:
        return None
    return validation_end + dt.timedelta(days=embargo_days(model_config) + 1)


def first_test_date(model_config: dict) -> dt.date | None:
    """First date of the test split. After the embargo, and, when `test_split` is "sealed",
    not before `sealed_start` (the Q3 window of runbook 1.1.4, where the days between
    `validation_end` and `sealed_start` are unused). None when neither bound is set."""
    start = first_date_after_validation(model_config)
    splits = model_config.get("splits", {})
    sealed_start = split_boundary(model_config, "sealed_start")
    if splits.get("test_split") == "sealed" and sealed_start is not None:
        return sealed_start if start is None else max(start, sealed_start)
    return start


def fresh_test_settings(model_config: dict) -> dict | None:
    """`fresh_test` from configs/model.yaml, or None when absent."""
    block = model_config.get("fresh_test")
    return dict(block) if block else None


def fresh_start(model_config: dict) -> dt.date | None:
    """First date of the fresh test period (`fresh_test.start`), or None."""
    block = fresh_test_settings(model_config)
    return dt.date.fromisoformat(str(block["start"])) if block and block.get("start") else None


def capped_end(period_end: dt.date | None, last_data_day: dt.date, horizon_days: int) -> dt.date:
    """The last row a single-shot evaluation may read: the period's end, but no later
    than `horizon_days` before the last day of data. A later row's label is not fully
    observed: it keeps a positive label when the drive fails, but has none (and is
    dropped) when it does not, which would add failing drives with no healthy rows
    beside them."""
    cap = last_data_day - dt.timedelta(days=horizon_days)
    return cap if period_end is None else min(period_end, cap)


def evaluation_date_cap(
    model_config: dict, split: str, last_data_day: dt.date, horizon_days: int
) -> dt.date:
    """`capped_end` for a frozen evaluation split: the sealed split ends at
    `splits.observation_end` (or the last day of data), the fresh split at
    `fresh_test.end`."""
    if split == "sealed":
        end = split_boundary(model_config, "observation_end")
    else:
        block = fresh_test_settings(model_config) or {}
        end = dt.date.fromisoformat(str(block["end"])) if block.get("end") else None
    return capped_end(end, last_data_day, horizon_days)


def feature_stats_cutoff(model_config: dict) -> dt.date | None:
    """Rows before this date feed the fleet-wide feature statistics (model-family z-scores,
    expected SMART attributes): `splits.feature_stats_end` when set, else `splits.sealed_start`
    (the behaviour before the setting existed). None means all rows."""
    return split_boundary(model_config, "feature_stats_end") or split_boundary(
        model_config, "sealed_start"
    )


def split_period_predicate(
    split_name: str, model_config: dict, horizon_days: int
) -> pl.Expr | None:
    """The dates each split may use, beyond the label table's own `split`
    column. `split_name` is the role ("train", "validation", "test"), not
    the label-table split the test rows come from (`test_source_split`).

    - **train:** rows on or after `train_start` (when set). With
      `purge_label_window` (default on), only rows dated at least
      `horizon_days` before `train_end`: a later row's label is decided by
      what happens after `train_end`, inside a later validation period.
      Turn it off when validation shares the training dates.
    - **validation:** rows on or after `train_start` (when set). With
      `validation_after_train_only` (default on), only rows after
      `train_end`; the label table also puts the held-out drives' rows from
      the training period here, and thresholds chosen on those carried over
      to test worse than ones chosen on a later period.
    - **test:** only rows up to `resolved_test_end`, and, with
      `test_embargo_days`, only rows more than that many days after `validation_end`."""
    splits = model_config.get("splits", {})
    train_start = split_boundary(model_config, "train_start")
    train_end = split_boundary(model_config, "train_end")
    predicates: list[pl.Expr] = []
    if split_name in ("train", "validation") and train_start is not None:
        predicates.append(pl.col("date") >= train_start)
    if split_name == "train" and train_end and splits.get("purge_label_window", True):
        predicates.append(pl.col("date") <= train_end - dt.timedelta(days=horizon_days))
    if split_name == "validation" and train_end and splits.get("validation_after_train_only", True):
        predicates.append(pl.col("date") > train_end)
    if split_name == "test":
        test_end = resolved_test_end(model_config, horizon_days)
        if test_end is not None:
            predicates.append(pl.col("date") <= test_end)
        embargo = embargo_days(model_config)
        validation_end = split_boundary(model_config, "validation_end")
        if embargo > 0 and validation_end is not None:
            predicates.append(pl.col("date") > validation_end + dt.timedelta(days=embargo))
    if not predicates:
        return None
    combined = predicates[0]
    for predicate in predicates[1:]:
        combined = combined & predicate
    return combined
