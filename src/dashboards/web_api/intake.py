"""Daily drive-log intake: one Backblaze-shaped daily CSV in, Bronze-shaped rows out.

This is the planned way daily drive logs would arrive. It validates an uploaded daily
health file, maps it with the same column mapping as `src.ingest.backblaze`, and keeps the
original and mapped upload under data/intake/, and adds an immutable date partition
under data/drive_history/ (never modifying the Q3 replay bundle).

Scoring: an uploaded date is scored from the 30 preceding calendar days plus the
current upload. The daily feature builder uses the training-time SMART attribute schema,
expected-by-model coverage and model-family z-score references exported by the ML repository,
then invokes the frozen two-stage scorer. New-date results are stored separately from the Q3
replay and are never written back into the recorded bundle.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

import polars as pl
import yaml

from src.dashboards.web_api.daily_history import (
    HistoryConflict,
    available_dates,
    persist_daily_history,
)
from src.ingest.backblaze import OPTIONAL_SMART_COLUMNS, REQUIRED_COLUMNS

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
    df = df.filter(pl.col("serial_number").is_not_null()).with_columns(
        pl.col("serial_number").cast(pl.String).str.strip_chars().str.to_uppercase()
    )
    dup = df.height - df["serial_number"].n_unique()
    if null_dates:
        warnings.append(f"{null_dates} rows without a date were skipped")
    if null_serial:
        warnings.append(f"{null_serial} rows without a serial number were skipped")
    if dup:
        raise IntakeError(
            f"{dup} duplicate drive rows on the same day; expected one row per drive."
        )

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
    stored_dates = set(available_dates())
    prior_on_disk = [
        d
        for d in prior
        if (RAW_DIR / f"{d.isoformat()}.csv").exists() or d in stored_dates
    ]
    scoring = scoring_plan(day, len(prior_on_disk), need)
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


def scoring_plan(day: dt.date, prior: int, need: int) -> dict[str, Any]:
    if prior < need:
        return {
            "status": "not_scored",
            "reason": (
                f"Scoring needs the 30 preceding calendar days; "
                f"{prior} of {need} are available."
            ),
        }
    features = yaml.safe_load(Path("configs/features.yaml").read_text())
    reference = Path("data/gold/feature_reference") / f"v{features['version']}"
    model = Path("frozen_runs/stack_chrono_h30_seed0")
    required = [
        reference / "manifest.json",
        reference / "expected_by_model.parquet",
        reference / "model_family_zscore_stats.parquet",
    ]
    required_model = [
        model / "stack.json",
        model / "stage1",
        model / "stage2_lightgbm",
        model / "stage2_cox",
        model / "agent_thresholds_stack_chrono_h30_seed0.json",
    ]
    if (
        not model.is_dir()
        or any(not path.is_file() for path in required)
        or any(not path.exists() for path in required_model[:-1])
        or not required_model[-1].is_file()
    ):
        return {
            "status": "not_scored",
            "reason": (
                "The frozen model or training-cutoff feature references are missing. "
                "Build features in the ML repository and make the exported references available."
            ),
        }
    try:
        manifest = json.loads((reference / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {
            "status": "not_scored",
            "reason": "Feature reference manifest is unreadable; rebuild and recopy the reference.",
        }
    features_hash = hashlib.sha256(Path("configs/features.yaml").read_bytes()).hexdigest()
    data_hash = hashlib.sha256(Path("configs/data.yaml").read_bytes()).hexdigest()
    model_hash = hashlib.sha256(Path("configs/model.yaml").read_bytes()).hexdigest()
    if (
        manifest.get("features_config_sha256") != features_hash
        or manifest.get("data_config_sha256") != data_hash
        or manifest.get("model_config_sha256") != model_hash
    ):
        return {
            "status": "not_scored",
            "reason": (
                "Training and console model/data/feature configs differ. Copy the matching "
                "configs from the ML repository or rebuild the feature reference."
            ),
        }
    if int(manifest.get("feature_version", -1)) != int(features["version"]):
        return {
            "status": "not_scored",
            "reason": "Feature reference version does not match configs/features.yaml.",
        }
    if not manifest.get("model_feature_columns"):
        return {
            "status": "not_scored",
            "reason": "Feature reference manifest has no model feature column list.",
        }
    if not manifest.get("canonical_attribute_names"):
        return {
            "status": "not_scored",
            "reason": (
                "The feature reference is missing the training-time canonical SMART schema. "
                "Rebuild Gold features in the ML repository and copy the complete reference."
            ),
        }
    if (
        "drive_age_days" in manifest.get("model_feature_columns", [])
        and not (reference / "drive_metadata.parquet").is_file()
    ):
        return {
            "status": "not_scored",
            "reason": (
                "The frozen drive lifecycle metadata is missing. Rebuild Gold features in the "
                "ML repository and copy the complete feature-reference directory."
            ),
        }
    return {"status": "ready", "reason": None}


def score_import(iid: str, svc: Any) -> dict[str, Any]:
    folder = INTAKE_ROOT / iid
    res = json.loads((folder / "result.json").read_text())
    if not res.get("accepted"):
        return res

    # Identical re-uploads share the immutable date partition and must also
    # share the original scoring/action result rather than running the agent twice.
    history_record = res.get("drive_history") or {}
    original_id = history_record.get("original_upload_id")
    if history_record.get("status") == "duplicate" and original_id:
        original_folder = INTAKE_ROOT / str(original_id)
        original_result_path = original_folder / "result.json"
        if original_result_path.is_file():
            original = json.loads(original_result_path.read_text())
            if (original.get("scoring") or {}).get("status") != "done":
                score_import(str(original_id), svc)
                original = json.loads(original_result_path.read_text())
            original_scoring = original.get("scoring") or {}
            if original_scoring.get("status") == "done":
                source = original_folder / "scores.parquet"
                if source.is_file():
                    (folder / "scores.parquet").write_bytes(source.read_bytes())
            res["scoring"] = {
                **original_scoring,
                "duplicate_of": original_id,
            }
        else:
            res["scoring"] = {
                "status": "not_scored",
                "reason": f"Original upload {original_id} is unavailable.",
            }
        (folder / "result.json").write_text(json.dumps(res, indent=1, default=str))
        return res

    if res.get("scoring", {}).get("status") == "running":
        return res
    day = dt.date.fromisoformat(res["date"])
    need = min_history_days()
    prior = [day - dt.timedelta(days=k) for k in range(need, 0, -1)]
    stored_dates = set(available_dates())
    prior_on_disk = [
        d for d in prior
        if (RAW_DIR / f"{d.isoformat()}.csv").exists() or d in stored_dates
    ]
    res["history"] = {
        "required_days": need,
        "prior_days_on_disk": len(prior_on_disk),
        "from": prior[0].isoformat(),
        "to": prior[-1].isoformat(),
    }
    plan = scoring_plan(day, len(prior_on_disk), need)
    if plan["status"] != "ready":
        res["scoring"] = plan
        (folder / "result.json").write_text(json.dumps(res, indent=1, default=str))
        return res

    with _lock:
        if iid in _jobs and _jobs[iid]["status"] == "running":
            return res
        _jobs[iid] = {"status": "running", "started": time.time()}
    res["scoring"] = {"status": "running"}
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
        scored, info = _score_with_history(day, folder)
        summary = _summarize(scored, info, day, res, svc)
        summary["elapsed_s"] = round(time.time() - started, 1)
        scored.write_parquet(folder / "scores.parquet", compression="zstd")
        try:
            from src.dashboards.web_api.daily_agent import run_daily_agent

            summary["agent"] = run_daily_agent(iid, scored)
        except Exception as agent_error:
            summary["agent"] = {
                "status": "failed",
                "reason": f"{type(agent_error).__name__}: {agent_error}",
            }
        res["scoring"] = {"status": "done", **summary}
    except Exception as e:
        res["scoring"] = {"status": "failed", "reason": f"Scoring did not finish: {e}"}
    (folder / "result.json").write_text(json.dumps(res, indent=1, default=str))
    _jobs[iid] = {"status": res["scoring"]["status"]}


def _score_with_history(day: dt.date, folder: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build the uploaded date's features from its prior 30 days and score the frozen model."""
    from src.dashboards.web_api.daily_scoring import score_daily_upload

    return score_daily_upload(folder.name)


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
        score_columns = [
            column
            for column in (
                "drive_id",
                "p_fail",
                "feature_confidence",
                "feature_maturity",
                "stale_telemetry_flag",
            )
            if column in pl.read_parquet(sp).columns
        ]
        f = f.with_columns(pl.col("drive_id").str.strip_chars().str.to_uppercase()).join(
            pl.read_parquet(sp).select(score_columns), on="drive_id", how="left"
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
    folder = INTAKE_ROOT / iid
    p = folder / "result.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    history_record = res.get("drive_history") or {}
    original_id = history_record.get("original_upload_id")
    if history_record.get("status") == "duplicate" and original_id:
        original_folder = INTAKE_ROOT / str(original_id)
        original_result_path = original_folder / "result.json"
        if original_result_path.is_file():
            original = json.loads(original_result_path.read_text())
            res["scoring"] = original.get("scoring")
            source_scores = original_folder / "scores.parquet"
            target_scores = folder / "scores.parquet"
            if source_scores.is_file() and not target_scores.is_file():
                shutil.copyfile(source_scores, target_scores)
    if res.get("accepted"):
        res["site_breakdown"] = site_breakdown(iid, res)
    return res


def list_imports() -> list[dict[str, Any]]:
    if not INTAKE_ROOT.exists():
        return []
    out = []
    for p in sorted(INTAKE_ROOT.glob("*/result.json"), reverse=True):
        r = json.loads(p.read_text())
        scoring = r.get("scoring") or {}
        history_record = r.get("drive_history") or {}
        original_id = history_record.get("original_upload_id")
        if history_record.get("status") == "duplicate" and original_id:
            original_path = INTAKE_ROOT / str(original_id) / "result.json"
            if original_path.is_file():
                original = json.loads(original_path.read_text())
                scoring = original.get("scoring") or scoring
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
            | {"scoring_status": scoring.get("status")}
        )
    return out


def logs(iid: str, page: int = 1, size: int = 50, q: str = "", site: str = "") -> dict[str, Any]:
    folder = INTAKE_ROOT / iid
    f = pl.read_parquet(folder / "logs.parquet")
    sp = folder / "scores.parquet"
    if sp.exists():
        score_frame = pl.read_parquet(sp)
        score_columns = [
            column
            for column in (
                "drive_id",
                "p_fail",
                "feature_confidence",
                "feature_maturity",
                "stale_telemetry_flag",
            )
            if column in score_frame.columns
        ]
        f = f.with_columns(pl.col("drive_id").str.strip_chars().str.to_uppercase()).join(
            score_frame.select(score_columns), on="drive_id", how="left"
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
