"""Daily drive-log intake: one Backblaze-shaped daily CSV in, Bronze-shaped rows out.

This is the planned way daily drive logs would arrive. It validates an uploaded daily
health file, maps it with the same column mapping as `src.ingest.backblaze`, and keeps the
original and mapped upload under data/intake/, and adds an immutable date partition
under data/drive_history/ (never modifying the Q3 replay bundle).

Scoring: a day's failure risk needs about 30 days of prior daily history per drive
(configs/data.yaml feature_maturity.min_history_days). When the uploaded day is a recorded
Backblaze day whose 30 prior days are on disk, the day is scored with the frozen scorer
through the existing feature and scoring code, reading the history from disk, and the result
is compared with the recorded replay scores. Otherwise the logs are shown without scores.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

import polars as pl
import yaml

from src.ingest.backblaze import OPTIONAL_SMART_COLUMNS, REQUIRED_COLUMNS
from src.dashboards.web_api.daily_history import HistoryConflict, persist_daily_history

INTAKE_ROOT = Path("data/intake")
RAW_DIR = Path("data/raw/backblaze")
LOCATION_COLUMNS = ["datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num"]
CORE_SMART = [
    "smart_5_raw",
    "smart_196_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_187_raw",
    "smart_188_raw",
]
CONTEXT_SMART = ["smart_7_raw", "smart_9_raw", "smart_194_raw", "smart_199_raw"]
IDENTITY = ["date", "serial_number", "model", "capacity_bytes"]
BRONZE_SMART = [c for c in REQUIRED_COLUMNS if c.startswith("smart_")] + list(
    OPTIONAL_SMART_COLUMNS
)

_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


def min_history_days() -> int:
    cfg = yaml.safe_load(Path("configs/data.yaml").read_text())
    return int(cfg.get("feature_maturity", {}).get("min_history_days", 30))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IntakeError(ValueError):
    pass


def receive(stream: BinaryIO, filename: str) -> dict[str, Any]:
    """Save, validate and map one uploaded daily file."""
    INTAKE_ROOT.mkdir(parents=True, exist_ok=True)
    iid = dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    folder = INTAKE_ROOT / iid
    folder.mkdir()
    raw = folder / "upload.csv"
    with raw.open("wb") as out:
        shutil.copyfileobj(stream, out, 1 << 20)
    try:
        result = validate_and_map(raw, folder, filename)
    except (IntakeError, HistoryConflict) as e:
        result = {"id": iid, "filename": filename, "accepted": False, "errors": [str(e)]}
    except Exception as e:  # unreadable file
        result = {
            "id": iid,
            "filename": filename,
            "accepted": False,
            "errors": [f"The file could not be read as a CSV: {e}"],
        }
    result["id"] = iid
    result["received_at"] = dt.datetime.now().isoformat(timespec="seconds")
    (folder / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def validate_and_map(raw: Path, folder: Path, filename: str) -> dict[str, Any]:
    header = pl.scan_csv(raw, n_rows=0).collect_schema().names()
    missing_id = [c for c in ["date", "serial_number", "model"] if c not in header]
    if missing_id:
        raise IntakeError(f"Missing columns: {', '.join(missing_id)}")
    missing_core = [c for c in CORE_SMART if c not in header and c != "smart_196_raw"]
    if missing_core:
        raise IntakeError(f"Missing core SMART columns: {', '.join(missing_core)}")

    lf = pl.scan_csv(
        raw,
        infer_schema_length=10_000,
        try_parse_dates=True,
        schema_overrides={c: pl.Float64 for c in header if c.startswith("smart_")},
    )
    df = lf.collect()
    errors: list[str] = []
    warnings: list[str] = []
    if df["date"].dtype == pl.String:
        df = df.with_columns(pl.col("date").str.to_date(strict=False))
    rows_in = df.height
    null_dates = df["date"].null_count()
    df = df.filter(pl.col("date").is_not_null())
    dates = df["date"].unique().sort().to_list()
    if len(dates) != 1:
        raise IntakeError(f"Expected one daily file with a single date, found {len(dates)} dates")
    day: dt.date = dates[0]
    null_serial = df["serial_number"].null_count()
    df = df.filter(pl.col("serial_number").is_not_null())
    dup = df.height - df["serial_number"].n_unique()
    if null_dates:
        warnings.append(f"{null_dates} rows without a date were skipped")
    if null_serial:
        warnings.append(f"{null_serial} rows without a serial number were skipped")
    if dup:
        warnings.append(f"{dup} duplicate drive rows on the same day")

    present_core = [c for c in CORE_SMART if c in df.columns]
    present_ctx = [c for c in CONTEXT_SMART if c in df.columns]
    missing_ctx = [c for c in CONTEXT_SMART if c not in df.columns]
    if "smart_196_raw" not in df.columns:
        warnings.append("smart_196_raw (reallocation events) is not in the file")
    if missing_ctx:
        warnings.append("Optional context columns not in the file: " + ", ".join(missing_ctx))
    coverage = {
        c: round(1 - df[c].null_count() / max(df.height, 1), 4) for c in present_core + present_ctx
    }
    negative = {c: int((df[c] < 0).sum()) for c in present_core + present_ctx if (df[c] < 0).any()}
    if negative:
        warnings.append(f"Negative SMART values: {negative}")

    # Same mapping as src.ingest.backblaze.ingest_backblaze_file: keep the ingested SMART
    # columns, drop rows without a date, rename serial_number/model, stamp provenance.
    bronze_cols = [c for c in REQUIRED_COLUMNS if c in df.columns and c != "failure"]
    bronze_cols += [c for c in OPTIONAL_SMART_COLUMNS if c in df.columns]
    if "capacity_bytes" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("capacity_bytes"))
        bronze_cols = bronze_cols[:3] + ["capacity_bytes"] + bronze_cols[3:]
        warnings.append("capacity_bytes is not in the file; left empty")
    mapped = df.select(bronze_cols).rename({"serial_number": "drive_id", "model": "drive_model"})
    if "failure" in df.columns:
        mapped = mapped.with_columns(df["failure"].alias("failure"))
    else:
        mapped = mapped.with_columns(pl.lit(None, dtype=pl.Int64).alias("failure"))
    mapped = mapped.with_columns(pl.col("drive_id").cast(pl.String))
    loc = [c for c in LOCATION_COLUMNS if c in df.columns]
    mapped_path = folder / f"bronze_{day.isoformat()}.parquet"
    mapped.write_parquet(mapped_path, compression="zstd")
    history = persist_daily_history(
        date=day.isoformat(),
        mapped_path=mapped_path,
        raw_path=raw,
        upload_id=folder.name,
    )
    logs = df.select(
        [
            pl.col("serial_number").cast(pl.String).alias("drive_id"),
            pl.col("model").alias("drive_model"),
        ]
        + [pl.col(c) for c in loc]
        + [pl.col(c) for c in present_core + present_ctx]
    )
    logs.write_parquet(folder / "logs.parquet", compression="zstd")

    recorded = RAW_DIR / f"{day.isoformat()}.csv"
    same_as_recorded = recorded.exists() and _sha256(recorded) == _sha256(raw)
    sites = (
        df.group_by("datacenter").len().sort("len", descending=True).iter_rows()
        if "datacenter" in df.columns
        else []
    )
    need = min_history_days()
    prior = [day - dt.timedelta(days=k) for k in range(need, 0, -1)]
    prior_on_disk = [d for d in prior if (RAW_DIR / f"{d.isoformat()}.csv").exists()]
    scoring = scoring_plan(day, same_as_recorded, len(prior_on_disk), need)
    return {
        "filename": filename,
        "accepted": True,
        "errors": errors,
        "warnings": warnings,
        "date": day.isoformat(),
        "rows_in_file": rows_in,
        "drive_logs": df.height,
        "drives": df["serial_number"].n_unique(),
        "models": df["model"].n_unique(),
        "sites": [{"site": s, "drive_logs": int(n)} for s, n in sites],
        "columns_in_file": len(header),
        "core_smart_present": present_core,
        "context_smart_present": present_ctx,
        "location_present": loc,
        "coverage": coverage,
        "mapped_columns": mapped.columns,
        "mapped_rows": mapped.height,
        "mapped_file": str(mapped_path),
        "recorded_backblaze_day": bool(same_as_recorded),
        "drive_history": history,
        "history": {
            "required_days": need,
            "prior_days_on_disk": len(prior_on_disk),
            "from": prior[0].isoformat(),
            "to": prior[-1].isoformat(),
        },
        "scoring": scoring,
    }


def scoring_plan(day: dt.date, recorded: bool, prior: int, need: int) -> dict[str, Any]:
    """Fail closed unless the uploaded date is scoreable by the exact frozen stack.

    The synthetic demo override is deliberately separate from the trained-model
    readiness checks and always carries an explicit simulation-only mode.
    """
    if os.environ.get("HPE_ENABLE_SYNTHETIC_SCORING") == "1":
        return {
            "status": "ready",
            "mode": "synthetic_demo",
            "reason": "Synthetic demonstration scoring enabled; not a trained-model prediction.",
        }

    if prior < need:
        return {
            "status": "not_scored",
            "reason": f"Scoring needs the prior {need} days of daily history; "
            f"{prior} of {need} are on disk.",
        }
    if not recorded:
        return {
            "status": "not_scored",
            "reason": "The uploaded date is not a recorded Backblaze day with prepared "
            "frozen-model features.",
        }

    config_paths = {
        "features.yaml": Path("configs/features.yaml"),
        "data.yaml": Path("configs/data.yaml"),
        "model.yaml": Path("configs/model.yaml"),
    }
    try:
        configs = {
            name: yaml.safe_load(path.read_text()) for name, path in config_paths.items()
        }
        if any(not isinstance(value, dict) for value in configs.values()):
            raise ValueError("configuration file is not a YAML mapping")
        feature_version = int(configs["features.yaml"]["version"])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        return {
            "status": "not_scored",
            "reason": f"Scoring configuration is missing or invalid: {exc}",
        }

    gold = Path("data/gold/features/part.parquet")
    reference_dir = Path(f"data/gold/feature_reference/v{feature_version}")
    manifest_path = reference_dir / "manifest.json"
    if not gold.is_file() or not manifest_path.is_file():
        return {
            "status": "not_scored",
            "reason": "Prepared gold features or the matching feature-reference manifest "
            "are missing.",
        }

    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "not_scored",
            "reason": f"Feature-reference manifest cannot be read: {exc}",
        }
    if not isinstance(manifest, dict) or manifest.get("feature_version") != feature_version:
        return {
            "status": "not_scored",
            "reason": "Feature-reference manifest version does not match configs/features.yaml.",
        }

    # The reference is valid only for the exact configs used to create it.
    hashes = (
        manifest.get("config_sha256")
        or manifest.get("config_sha256s")
        or manifest.get("config_hashes")
    )
    if not isinstance(hashes, dict):
        return {
            "status": "not_scored",
            "reason": "Feature-reference manifest has no configuration SHA-256 map.",
        }
    for name, path in config_paths.items():
        expected_hash = hashes.get(name) or hashes.get(f"configs/{name}")
        if expected_hash != _sha256(path):
            return {
                "status": "not_scored",
                "reason": f"Feature-reference configuration hash mismatch for configs/{name}.",
            }

    feature_config = configs["features.yaml"]
    canonical_attributes = (
        list(feature_config.get("priority_smart_attributes", []))
        + list(feature_config.get("secondary_smart_attributes", []))
    )
    manifest_attributes = manifest.get("canonical_attribute_names")
    if (
        not isinstance(manifest_attributes, list)
        or sorted(str(x) for x in manifest_attributes) != sorted(str(x) for x in canonical_attributes)
    ):
        return {
            "status": "not_scored",
            "reason": "Feature-reference canonical attribute names do not match the feature config.",
        }
    model_columns = manifest.get("model_feature_columns")
    if not isinstance(model_columns, list) or not model_columns or not all(
        isinstance(column, str) and column for column in model_columns
    ):
        return {
            "status": "not_scored",
            "reason": "Feature-reference manifest has no valid model feature column list.",
        }

    reference_artifacts = (
        "expected_by_model.parquet",
        "model_family_zscore_stats.parquet",
        "drive_metadata.parquet",
    )
    missing_reference = [
        name for name in reference_artifacts if not (reference_dir / name).is_file()
    ]
    if missing_reference:
        return {
            "status": "not_scored",
            "reason": "Feature-reference artifacts are incomplete: "
            + ", ".join(missing_reference),
        }

    model_dir = Path("frozen_runs/stack_chrono_h30_seed0")
    required_model_files = (
        "stack.json",
        "references.npz",
        "stage1/MLmodel",
        "stage1/model.skops",
        "stage2_lightgbm/MLmodel",
        "stage2_lightgbm/model.skops",
        "stage2_cox/cox.json",
        "stage2_cox/cox_meta.json",
    )
    missing_model = [
        name for name in required_model_files if not (model_dir / name).is_file()
    ]
    if missing_model:
        return {
            "status": "not_scored",
            "reason": "Frozen model assets are incomplete: " + ", ".join(missing_model),
        }
    try:
        stack = json.loads((model_dir / "stack.json").read_text())
        members = stack.get("members", {})
        weights = stack.get("weights", {})
        if not isinstance(members, dict) or not {"lightgbm", "cox"}.issubset(members):
            raise ValueError("stack.json must declare lightgbm and cox members")
        if not isinstance(weights, dict) or not {"lightgbm", "cox"}.issubset(weights):
            raise ValueError("stack.json must declare lightgbm and cox weights")
        if any(float(weights[name]) <= 0 for name in ("lightgbm", "cox")):
            raise ValueError("stack.json member weights must be positive")
        json.loads((model_dir / "stage2_cox/cox.json").read_text())
        json.loads((model_dir / "stage2_cox/cox_meta.json").read_text())
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return {
            "status": "not_scored",
            "reason": f"Frozen model metadata is invalid: {exc}",
        }

    return {"status": "ready", "mode": "frozen_model", "reason": None}


def score_import(iid: str, svc: Any) -> dict[str, Any]:
    folder = INTAKE_ROOT / iid
    res = json.loads((folder / "result.json").read_text())
    synthetic_enabled = os.environ.get("HPE_ENABLE_SYNTHETIC_SCORING") == "1"
    if not res.get("accepted") or (
        res["scoring"]["status"] not in ("ready", "done")
        and not (synthetic_enabled and res["scoring"]["status"] == "not_scored")
    ):
        return res
    with _lock:
        if iid in _jobs and _jobs[iid]["status"] == "running":
            return res
        _jobs[iid] = {"status": "running", "started": time.time()}
    mode = (res.get("scoring") or {}).get("mode", "frozen_model")
    res["scoring"] = {"status": "running", "mode": mode}
    (folder / "result.json").write_text(json.dumps(res, indent=1, default=str))
    t = threading.Thread(target=_score_job, args=(iid, svc), daemon=True)
    t.start()
    return res


def _score_job(iid: str, svc: Any) -> None:
    folder = INTAKE_ROOT / iid
    res = json.loads((folder / "result.json").read_text())
    started = time.time()
    try:
        day = dt.date.fromisoformat(res["date"])
        mode = (res.get("scoring") or {}).get("mode")
        if mode == "synthetic_demo":
            scored, info = _score_synthetic_demo(day, res)
        else:
            scored, info = _score_with_history(day, folder)
        summary = _summarize(scored, info, day, res, svc)
        summary["elapsed_s"] = round(time.time() - started, 1)
        scored.write_parquet(folder / "scores.parquet", compression="zstd")
        if mode == "synthetic_demo":
            summary["simulation_only"] = True
            summary["scoring_notice"] = (
                "SIMULATED SMART-based demonstration scores. Not frozen-model predictions; "
                "no operational actions executed."
            )
            summary["agent"] = {
                "status": "simulation_only",
                "reason": "Operational agent execution is disabled for synthetic scores.",
            }
        res["scoring"] = {"status": "done", **summary}
    except Exception as e:
        res["scoring"] = {"status": "failed", "reason": f"Scoring did not finish: {e}"}
    (folder / "result.json").write_text(json.dumps(res, indent=1, default=str))
    _jobs[iid] = {"status": res["scoring"]["status"]}


def _score_synthetic_demo(
    day: dt.date, res: dict[str, Any]
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Deterministic SMART heuristic for UI demonstration only; not a failure model."""
    frame = pl.read_parquet(res["mapped_file"])
    weights = {
        "smart_5_raw": (0.25, 100.0),
        "smart_197_raw": (0.25, 50.0),
        "smart_198_raw": (0.20, 50.0),
        "smart_196_raw": (0.15, 50.0),
        "smart_187_raw": (0.10, 50.0),
        "smart_188_raw": (0.05, 50.0),
    }
    terms = []
    used = []
    total_weight = 0.0
    for name, (weight, scale) in weights.items():
        if name in frame.columns:
            value = (
                pl.col(name).cast(pl.Float64, strict=False).fill_null(0).clip(0, scale)
            )
            terms.append(value / scale * weight)
            total_weight += weight
            used.append(name)
    if not terms:
        raise ValueError("No supported SMART counters found in the uploaded file.")
    risk = (pl.sum_horizontal(terms) / total_weight + 0.01).clip(0.0, 0.99)
    scored = frame.select(
        pl.col("drive_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.lit(day).cast(pl.Date).alias("date"),
        risk.alias("p_fail"),
    )
    return scored, {
        "scorer": "synthetic_smart_heuristic",
        "features": "Weighted normalized SMART counters",
        "feature_rows": scored.height,
        "smart_columns_used": used,
        "watch_line": 0.20,
        "simulation_only": True,
    }


def _score_with_history(day: dt.date, folder: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score the day with the frozen scorer from the prepared gold features on disk. Those
    features are built by the existing pipeline from each drive's prior daily history."""
    from src.agent.fleet import score_snapshot
    from src.models.stacking import load_stacked_two_stage

    gold = (
        pl.scan_parquet("data/gold/features/part.parquet").filter(pl.col("date") == day).collect()
    )
    model = load_stacked_two_stage(Path("frozen_runs/stack_chrono_h30_seed0"))
    scored = score_snapshot(gold, model).select("drive_id", "date", "p_fail")
    info: dict[str, Any] = {
        "scorer": "frozen_runs/stack_chrono_h30_seed0",
        "features": "prepared gold features on disk (built from prior daily history)",
        "feature_rows": gold.height,
    }
    return scored, info


def _summarize(
    scored: pl.DataFrame, info: dict[str, Any], day: dt.date, res: dict[str, Any], svc: Any
) -> dict[str, Any]:
    # Silver normalizes drive ids (strip, uppercase); match scores on the normalized id.
    mapped = pl.read_parquet(res["mapped_file"]).select(
        pl.col("drive_id").str.strip_chars().str.to_uppercase()
    )
    warn = float(info.get("watch_line", svc.thresholds["warn"]))
    joined = mapped.join(scored.select("drive_id", "p_fail"), on="drive_id", how="left")
    out: dict[str, Any] = {
        **info,
        "imported_drives": mapped.height,
        "scored_drives": int(joined["p_fail"].is_not_null().sum()),
        "not_scored_drives": int(joined["p_fail"].is_null().sum()),
        "at_risk": int((joined["p_fail"] >= warn).sum()),
        "watch_line": warn,
    }
    out["healthy_scored"] = out["scored_drives"] - out["at_risk"]
    from src.agent.point_in_time import partition_path

    if svc.scores_dir is not None:
        p = partition_path(Path(svc.scores_dir), day)
        if p.exists():
            rec = pl.read_parquet(p).select("drive_id", pl.col("p_fail").alias("recorded"))
            j = scored.join(rec, on="drive_id", how="full", coalesce=True)
            both = j.filter(pl.col("p_fail").is_not_null() & pl.col("recorded").is_not_null())
            diff = (both["p_fail"] - both["recorded"]).abs().max() if both.height else None
            out["recorded_check"] = {
                "recorded_drives": rec.height,
                "matched_drives": both.height,
                "max_abs_difference": float(diff) if diff is not None else None,
                "same": bool(both.height == rec.height == scored.height and (diff or 0) == 0),
            }
    try:
        i = svc.day_index(day.isoformat())
        from src.dashboards.web_api.operator import OperatorService

        k = OperatorService(svc)._kpis(i)
        out["recorded_day"] = {
            "index": i,
            "actions": k["actions"],
            "watch": k["watch"],
            "protective": k["protective"],
            "pending_approval": k["pending_approval"],
            "queued_tomorrow": k["queued_tomorrow"],
        }
    except (ValueError, IndexError):
        pass
    return out


def site_breakdown(iid: str, res: dict[str, Any]) -> list[dict[str, Any]]:
    """Imported drive logs per site, with scored and at-risk counts once the day is scored."""
    folder = INTAKE_ROOT / iid
    lp = folder / "logs.parquet"
    if not lp.exists():
        return []
    f = pl.read_parquet(lp)
    if "datacenter" not in f.columns:
        return []
    sp = folder / "scores.parquet"
    scored = sp.exists() and (res.get("scoring") or {}).get("status") == "done"
    if scored:
        f = f.with_columns(pl.col("drive_id").str.strip_chars().str.to_uppercase()).join(
            pl.read_parquet(sp).select("drive_id", "p_fail"), on="drive_id", how="left"
        )
        warn = float((res.get("scoring") or {}).get("watch_line") or 1.1)
    g = f.group_by("datacenter").agg(
        pl.len().alias("drive_logs"),
        *(
            [
                pl.col("p_fail").is_not_null().sum().alias("scored"),
                (pl.col("p_fail") >= warn).sum().alias("at_risk"),
            ]
            if scored
            else []
        ),
    )
    out = []
    for r in g.iter_rows(named=True):
        row = {"site": r["datacenter"] or "unplaced", "drive_logs": int(r["drive_logs"])}
        if scored:
            row["scored"] = int(r["scored"])
            row["at_risk"] = int(r["at_risk"])
        out.append(row)
    out.sort(key=lambda x: -x["drive_logs"])
    return out


def get(iid: str) -> dict[str, Any] | None:
    p = INTAKE_ROOT / iid / "result.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    if res.get("accepted"):
        res["site_breakdown"] = site_breakdown(iid, res)
    return res


def list_imports() -> list[dict[str, Any]]:
    if not INTAKE_ROOT.exists():
        return []
    out = []
    for p in sorted(INTAKE_ROOT.glob("*/result.json"), reverse=True):
        r = json.loads(p.read_text())
        out.append(
            {
                k: r.get(k)
                for k in (
                    "id",
                    "filename",
                    "accepted",
                    "date",
                    "drive_logs",
                    "received_at",
                    "recorded_backblaze_day",
                )
            }
            | {"scoring_status": (r.get("scoring") or {}).get("status")}
        )
    return out


def logs(iid: str, page: int = 1, size: int = 50, q: str = "", site: str = "") -> dict[str, Any]:
    folder = INTAKE_ROOT / iid
    f = pl.read_parquet(folder / "logs.parquet")
    sp = folder / "scores.parquet"
    if sp.exists():
        f = f.with_columns(pl.col("drive_id").str.strip_chars().str.to_uppercase()).join(
            pl.read_parquet(sp).select("drive_id", "p_fail"), on="drive_id", how="left"
        )
    if q.strip():
        f = f.filter(pl.col("drive_id").str.contains(q.strip(), literal=True))
    if site and "datacenter" in f.columns:
        f = f.filter(pl.col("datacenter") == site)
    if "p_fail" in f.columns:
        f = f.sort("p_fail", descending=True, nulls_last=True)
    size = max(1, min(size, 200))
    page = max(1, page)
    rows = f.slice((page - 1) * size, size)
    return {
        "total": f.height,
        "page": page,
        "size": size,
        "scored": "p_fail" in f.columns,
        "rows": rows.to_dicts(),
    }
