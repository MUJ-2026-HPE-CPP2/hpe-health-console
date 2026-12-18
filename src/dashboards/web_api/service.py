"""The replay bundle as plain, JSON-safe dicts for the web frontend.

Nothing here re-implements the replay: the bundle is loaded with the Streamlit demo's own
`components.load_bundle`, the per-day KPIs are the recorded `days.parquet` rows, the money
comes from `components.costs_of` / `components.savings_breakdown` (both on
`src.simulator.replay.cost_timeline`), the failure mix from `components.failure_mix` and the
decision-feed text from `components.feed_items`. So every figure matches the Streamlit app
for the same bundle and cost assumptions.

Read-only: it never writes to the bundle, the score cache or data/audit/, and it never
scores data, so it logs no test-set access (src/models/access_log.py is not called).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from src.dashboards.demo import components as c
from src.simulator.replay import FAILURE_KINDS, STATE_CODES

FEATURES_CONFIG = Path("configs/features.yaml")
GUARDRAILS_CONFIG = Path("configs/guardrails.yaml")
DEMO_CONFIG = Path("configs/demo.yaml")

#: A recording is treated as sample data (the "SAMPLE DATA" badge) when its scorer is the
#: unit-test scorer of tests/replay_fixtures.py or the fleet is far smaller than any real one.
SAMPLE_SCORERS = {"test_scorer"}
SAMPLE_MAX_DRIVES = 100

ACTION_KINDS = ("warn", "cordon", "migrate", "drain")
REVIEW_KINDS = ("review_requested", "review_approved", "review_rejected", "review_expired")
OUTCOME_KINDS = (*FAILURE_KINDS, "false_alarm", "outcome_pending")
SMART_LABELS = {"reallocation_event_count": "Reallocation events"}
CODE_TO_STATE = {v: k for k, v in STATE_CODES.items()}


def _clean(value: Any) -> Any:
    """JSON-safe: dates to ISO strings, NaN to None, numpy scalars to Python."""
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _event_line(row: dict[str, Any] | None) -> str:
    if row is None:
        return ""
    headline = c.EVENT_STYLE.get(row["kind"], ("", row["kind"], ""))[1]
    return f"{row['date']:%b %d}: {headline} — {row.get('detail') or ''}"


def _rows(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [_clean(r) for r in frame.iter_rows(named=True)]


def is_sample(meta: dict[str, Any]) -> bool:
    drives = int(meta.get("summary", {}).get("drives", 0) or 0)
    return meta.get("scorer") in SAMPLE_SCORERS or drives < SAMPLE_MAX_DRIVES


def smart_attributes() -> dict[str, Any]:
    """The SMART attributes the features are built from (configs/features.yaml), with their
    standard IDs (src/preprocess/smart_mapping.py)."""
    from src.preprocess.smart_mapping import STANDARD_SMART_ID_TO_CANONICAL

    ids = {name: i for i, name in STANDARD_SMART_ID_TO_CANONICAL.items()}
    cfg = yaml.safe_load(FEATURES_CONFIG.read_text())

    def tag(names: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "name": n,
                "smart_id": ids.get(n),
                "label": SMART_LABELS.get(n) or c._SMART_BASE.get(n, n),
            }
            for n in names
        ]

    return {
        "error_counters": tag(cfg.get("priority_smart_attributes", [])),
        "context": tag(cfg.get("secondary_smart_attributes", [])),
        "windows_days": cfg.get("windows_days", []),
        "context_delta_windows_days": cfg.get("secondary_delta_windows_days", []),
        "source": "configs/features.yaml, src/preprocess/smart_mapping.py",
    }


def guardrail_rules() -> list[dict[str, Any]]:
    cfg = yaml.safe_load(GUARDRAILS_CONFIG.read_text())
    return [
        {
            "id": r["id"],
            "type": r.get("type"),
            "severity": r.get("severity"),
            "description": r.get("description"),
            "params": r.get("params") or {},
        }
        for r in cfg.get("rules", [])
    ]


@lru_cache(maxsize=4)
def repo_model_card(model_dir: str, thresholds_path: str, tier_key: str) -> dict[str, Any] | None:
    """When the bundle has no model.json (older or sample recordings): the frozen scorer in
    the repo, described by the same `describe_scorer` that writes model.json. The gold table
    that names the features is not needed for the counts, trees, weights, windows and tiers;
    without it the top features have no names, so they are left out."""
    from src.simulator.scorer_card import describe_scorer

    mdir, tpath = Path(model_dir), Path(thresholds_path)
    if not (mdir / "stack.json").exists() or not tpath.exists():
        return None
    try:
        from src.models.stacking import load_stacked_two_stage

        names = list(load_stacked_two_stage(mdir).stage1.booster_.feature_name())
        model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
        card = describe_scorer(mdir, tpath, names, model_cfg["splits"], tier_key=tier_key)
    except Exception:  # noqa: BLE001 - the card is decoration; the replay works without it
        return None
    card["top_features"] = []
    return card


class ReplayService:
    """One recorded replay (pipelines/replay_quarter.py output), opened read-only."""

    def __init__(self, bundle_dir: Path, scores_dir: Path | None = None) -> None:
        self.bundle_dir = Path(bundle_dir)
        if not (self.bundle_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"No recorded replay in {self.bundle_dir} (meta.json missing). Run "
                "`make demo-q3`, or unpack `make demo-q3-package` and point --bundle at its "
                "data/demo/q3_replay folder."
            )
        self.bundle = c.load_bundle(self.bundle_dir)
        self.scores_dir = Path(scores_dir) if scores_dir else None
        self.meta = self.bundle.meta
        self.dates = self.bundle.dates
        self.drives = self.bundle.drives.sort("drive_idx")
        self.events = self.bundle.events
        self.days = self.bundle.days
        self.thresholds = {k: float(v) for k, v in self.meta["action_thresholds"].items()}
        self._risk = {
            k[0]: f for k, f in self.bundle.risk.partition_by("date", as_dict=True).items()
        }
        self._events_by_day = {
            k[0]: f for k, f in self.events.partition_by("date", as_dict=True).items()
        }
        self._id_to_idx = dict(
            zip(self.drives["drive_id"].to_list(), self.drives["drive_idx"].to_list(), strict=True)
        )
        landed = (
            self.events.filter(pl.col("kind").is_in(list(FAILURE_KINDS)) & ~pl.col("after_window"))
            .sort("date")
            .select("date", "drive_idx")
        )
        self._failed_dates = landed["date"].to_list()
        self._failed_by_day = [int(x) for x in landed["drive_idx"].to_list()]
        self._topology: dict[str, Any] | None = None
        self.default_costs = (
            self.meta.get("costs") or yaml.safe_load(DEMO_CONFIG.read_text())["costs"]
        )

    # --- helpers -----------------------------------------------------------------------

    def day_index(self, day: int | str) -> int:
        if isinstance(day, str) and not day.lstrip("-").isdigit():
            return self.dates.index(dt.date.fromisoformat(day))
        i = int(day)
        if not 0 <= i < len(self.dates):
            raise IndexError(f"day {i} outside 0..{len(self.dates) - 1}")
        return i

    def costs(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        base = self.default_costs
        o = {k: v for k, v in (overrides or {}).items() if v is not None}
        return {
            "currency": base.get("currency", "USD"),
            "failure_cost": float(o.get("failure_cost", base["failure_cost"])),
            "p_save": float(o.get("p_save", base["p_save"])),
            "action_cost": {
                t: float(o.get(t, base["action_cost"][t]))
                for t in ("warn", "cordon", "migrate", "drain")
            },
        }

    def _day_events(self, day: dt.date) -> pl.DataFrame:
        return self._events_by_day.get(day, self.events.clear())

    def _risk_today(self, day: dt.date) -> pl.DataFrame:
        return self._risk.get(
            day,
            pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "drive_idx": pl.Int32,
                    "bucket": pl.Int8,
                    "p_fail": pl.Float32,
                }
            ),
        )

    def model_card(self) -> tuple[dict[str, Any] | None, str]:
        if self.bundle.model:
            return self.bundle.model, "model.json in the recorded replay"
        cfg = yaml.safe_load(DEMO_CONFIG.read_text())["replay"]
        card = repo_model_card(
            cfg["model_dir"], cfg["thresholds_path"], cfg.get("tier_key", "action_tiers")
        )
        if card is None:
            return None, "no model.json in this recording"
        return (
            card,
            f"{cfg['model_dir']} (described from the repo; this recording has no model.json)",
        )

    # --- endpoints -------------------------------------------------------------------------

    def meta_payload(self) -> dict[str, Any]:
        m = self.meta
        return _clean(
            {
                "title": m.get("title"),
                "created": m.get("created"),
                "git_sha": m.get("git_sha"),
                "scorer": m.get("scorer"),
                "model_dir": m.get("model_dir"),
                "sample": is_sample(m),
                "bundle_dir": str(self.bundle_dir),
                "scores_available": bool(self.scores_dir and self.scores_dir.exists()),
                "dates": [str(d) for d in self.dates],
                "thresholds": self.thresholds,
                "settings": m.get("settings", {}),
                "costs": self.costs(),
                "state_codes": STATE_CODES,
                "state_labels": c.STATE_LABELS,
                "state_colors": c.STATE_COLORS,
                "risk_levels": c.RISK_LEVELS,
                "risk_ramp": c.RISK_RAMP,
                "event_style": {
                    k: {"icon": v[0], "headline": v[1], "color": v[2]}
                    for k, v in c.EVENT_STYLE.items()
                },
                "legend": [{"label": n, "color": col} for n, col in c.LEGEND],
                "tour": sorted(m.get("tour", []), key=lambda t: t["date"]),
                "spotlights": m.get("spotlights", []),
                "summary": m.get("summary", {}),
                "n_drives": self.drives.height,
            }
        )

    def topology(self) -> dict[str, Any]:
        """Columnar: one entry per drive in drive_idx order, plus the datacenter / vault list.
        Built once: the fleet does not change during a replay."""
        if self._topology is None:
            self._topology = self._build_topology()
        return self._topology

    def _build_topology(self) -> dict[str, Any]:
        d = self.drives
        dcs = d["datacenter"].unique(maintain_order=True).to_list()
        vault_keys = d.select("datacenter", "vault").unique(maintain_order=True)
        vaults = [f"{a}/{b}" for a, b in vault_keys.iter_rows()]
        vindex = {v: i for i, v in enumerate(vaults)}
        models = d["drive_model"].fill_null("unknown").unique(maintain_order=True).to_list()
        mindex = {m: i for i, m in enumerate(models)}
        dci = {x: i for i, x in enumerate(dcs)}
        return {
            "n": d.height,
            "datacenters": [
                {
                    "name": x,
                    "drives": int((d["datacenter"] == x).sum()),
                    "vaults": [v.split("/", 1)[1] for v in vaults if v.split("/", 1)[0] == x],
                }
                for x in dcs
            ],
            "vaults": vaults,
            "models": models,
            "drive_id": d["drive_id"].to_list(),
            "dc": [dci[x] for x in d["datacenter"].to_list()],
            "vault": [vindex[f"{a}/{b}"] for a, b in d.select("datacenter", "vault").iter_rows()],
            "pod": d["pod"].fill_null(0).to_list(),
            "slot": d["slot"].fill_null(0).to_list(),
            "model": [mindex[x] for x in d["drive_model"].fill_null("unknown").to_list()],
            "capacity_tb": [
                None if x is None else round(x / 1000, 1) for x in d["capacity_gb"].to_list()
            ],
            "pods_per_vault": int(d["pod"].max() or 0) + 1,
            "slots_per_pod": int(d["slot"].max() or 0) + 1,
        }

    def states(self, i: int) -> bytes:
        return np.asarray(self.bundle.states[i], dtype=np.uint8).tobytes()

    def day_payload(self, i: int, feed_limit: int = 60) -> dict[str, Any]:
        day = self.dates[i]
        events = self._day_events(day)
        risk = self._risk_today(day)
        items, warns = c.feed_items(events, limit=feed_limit)
        for it, row in zip(items, self._feed_rows(events, feed_limit), strict=False):
            it["kind"] = row["kind"]
            it["drive_idx"] = row["drive_idx"]
            it["rules"] = row["rules"]
        kpis = self.days.row(i, named=True)
        prev = self.days.row(i - 1, named=True) if i else None
        counts = dict(events.group_by("kind").len().iter_rows()) if events.height else {}
        rings = [{"drive_idx": idx, "color": col} for idx, col in c.highlight_events(events)]
        return _clean(
            {
                "index": i,
                "date": day,
                "kpis": kpis,
                "prev_kpis": prev,
                "unplanned": c.unplanned_failures(kpis),
                "risk": [
                    [int(a), int(b), round(float(p), 4) if p is not None else None]
                    for a, b, p in risk.select("drive_idx", "bucket", "p_fail").iter_rows()
                ],
                "feed": items,
                "warns": warns,
                "event_counts": counts,
                "rings": rings,
                "toasts": [{"icon": a, "text": b} for a, b in c.toast_lines(events)],
                "failure_mix": c.failure_mix(self.events, day),
                # For the "replace on failure" view: every drive whose real failure has landed.
                "failed_so_far": self._failed_by_day[: self._failed_upto(day)],
            }
        )

    def _failed_upto(self, day: dt.date) -> int:
        import bisect

        return bisect.bisect_right(self._failed_dates, day)

    def _feed_rows(self, events: pl.DataFrame, limit: int) -> list[dict[str, Any]]:
        """The rows behind `feed_items`, in its order (same filter and sort)."""
        if events.is_empty():
            return []
        return list(
            events.filter(pl.col("kind") != "warn")
            .with_columns(pl.col("kind").replace_strict(c.FEED_PRIORITY, default=99).alias("_p"))
            .sort(["_p", "p_fail"], descending=[False, True], nulls_last=True)
            .head(limit)
            .select("kind", "drive_idx", "rules")
            .iter_rows(named=True)
        )

    def timeline(self, costs: dict[str, Any]) -> dict[str, Any]:
        t = c.costs_of(self.events, self.dates, costs)
        risk = c.risk_counts(self.bundle.risk)
        by_bucket: dict[int, list[int]] = {b: [0] * len(self.dates) for b in c.RISK_LEVELS}
        pos = {d: k for k, d in enumerate(self.dates)}
        for d, b, n in risk.iter_rows():
            if int(b) in by_bucket and d in pos:
                by_bucket[int(b)][pos[d]] = int(n)
        days = self.days
        unplanned = [c.unplanned_failures(r) for r in days.iter_rows(named=True)]
        return _clean(
            {
                "dates": self.dates,
                "reactive": t["reactive"].to_list(),
                "agent": t["agent"].to_list(),
                "savings": t["savings"].to_list(),
                "prevented": days["prevented"].to_list(),
                "unplanned": unplanned,
                "false_alarm": days["false_alarm"].to_list(),
                "failures": days["failures"].to_list(),
                "risk_by_level": {c.RISK_LEVELS[b]: v for b, v in by_bucket.items()},
                "costs": costs,
            }
        )

    def results(self, i: int, costs: dict[str, Any]) -> dict[str, Any]:
        """The results panel for day `i`: KPIs, the savings worked through, the failure mix,
        and the same fleet run reactively (replace on failure) for comparison."""
        day = self.dates[i]
        kpis = self.days.row(i, named=True)
        b = c.savings_breakdown(self.events, day, costs)
        t = c.costs_of(self.events, self.dates, costs)
        precision, cohort, recall, open_actions = c.agent_hit_rate(
            self.events, kpis, day, int(self.meta.get("settings", {}).get("outcome_days", 30))
        )
        acted = sum(int(kpis.get(f"actions_{x}", 0)) for x in ("cordon", "migrate", "drain"))
        agent = {
            "failures": kpis["failures"],
            "prevented": kpis["prevented"],
            "unplanned": c.unplanned_failures(kpis),
            "false_alarms": kpis["false_alarm"],
            "outcome_pending": kpis.get("outcome_pending", 0),
            "avg_lead_days": kpis.get("avg_lead_days"),
            "median_lead_days": kpis.get("median_lead_days"),
            "protective_actions": acted,
            "watches": kpis.get("actions_warn", 0),
            "reviews_requested": kpis.get("reviews_requested", 0),
            "reviews_approved": kpis.get("reviews_approved", 0),
            "reviews_pending": kpis.get("reviews_pending", 0),
            "caught_share": kpis["prevented"] / kpis["failures"] if kpis["failures"] else None,
            "cost": float(t["agent"][i]),
            "net_savings": float(t["savings"][i]),
            "hit_rate": precision,
            "hit_rate_cohort": cohort,
            "awaiting_outcome": open_actions,
        }
        # Replace on failure: the same failures on the same days, no prediction, no action.
        # `reactive` is cost_timeline's own column (every failure at full cost).
        reactive = {
            "failures": kpis["failures"],
            "prevented": 0,
            "unplanned": kpis["failures"],
            "false_alarms": 0,
            "protective_actions": 0,
            "cost": float(t["reactive"][i]),
            "net_savings": 0.0,
        }
        return _clean(
            {
                "index": i,
                "date": day,
                "agent": agent,
                "reactive": reactive,
                "breakdown": b,
                "failure_mix": c.failure_mix(self.events, day),
                "costs": costs,
                "guardrail_stops": self.guardrail_stops(i),
            }
        )

    def guardrail_stops(self, i: int) -> dict[str, int]:
        """Guardrail rules that sent an action to a human, counted up to day `i`."""
        req = self.events.filter(
            (pl.col("kind") == "review_requested") & (pl.col("date") <= self.dates[i])
        )
        out: dict[str, int] = {}
        for rules in req["rules"].to_list():
            for r in (rules or "").split(","):
                r = r.strip()
                if r:
                    out[r] = out.get(r, 0) + 1
        return out

    def guardrails(self, i: int) -> dict[str, Any]:
        return {
            "rules": guardrail_rules(),
            "stops_so_far": self.guardrail_stops(i),
            "source": "configs/guardrails.yaml; stops from the recorded events (review_requested)",
        }

    def model_payload(self) -> dict[str, Any]:
        card, source = self.model_card()
        top = [
            {**f, "label": c.humanize_feature(f["name"])}
            for f in (card or {}).get("top_features", [])
        ]
        if card is not None:
            card = {**card, "top_features": top}
        return _clean(
            {
                "card": card,
                "card_source": source,
                "smart": smart_attributes(),
                "thresholds": self.thresholds,
                "thresholds_source": "meta.json action_thresholds of the recorded replay",
            }
        )

    # --- one drive ---------------------------------------------------------------------

    def _smart_today(self, drive_id: str, day: dt.date) -> tuple[dict[str, Any] | None, str | None]:
        """SMART counters of one drive on one day: from the daily score cache if it is there,
        else from the spotlight series in the bundle. None when neither has it."""
        from src.agent.point_in_time import partition_path

        attrs = smart_attributes()
        names = [a["name"] for a in attrs["error_counters"] + attrs["context"]]
        if self.scores_dir is not None:
            p = partition_path(self.scores_dir, day)
            if p.exists():
                frame = pl.read_parquet(p).filter(pl.col("drive_id") == drive_id)
                if frame.height:
                    row = frame.row(0, named=True)
                    vals = {n: row[n] for n in names if n in row}
                    return {**vals, "p_fail": row.get("p_fail")}, f"daily score cache {p.name}"
        s = self.bundle.spotlight.filter((pl.col("drive_id") == drive_id) & (pl.col("date") == day))
        if s.height:
            row = s.row(0, named=True)
            vals = {n: row[n] for n in names if n in row}
            return {**vals, "p_fail": row.get("p_fail")}, "spotlight.parquet in the bundle"
        return None, None

    def drive(self, drive_id: str, i: int) -> dict[str, Any]:
        if drive_id not in self._id_to_idx:
            raise KeyError(drive_id)
        idx = int(self._id_to_idx[drive_id])
        day = self.dates[i]
        row = self.drives.row(idx, named=True)
        info = {
            k: row.get(k)
            for k in (
                "drive_id",
                "drive_idx",
                "datacenter",
                "vault",
                "pod",
                "slot",
                "drive_model",
                "capacity_gb",
            )
        }
        state = CODE_TO_STATE.get(int(self.bundle.states[i][idx]), "healthy")
        risk = self._risk_today(day).filter(pl.col("drive_idx") == idx)
        smart, smart_source = self._smart_today(drive_id, day)
        score = round(float(risk["p_fail"][0]), 4) if risk.height else None
        bucket = int(risk["bucket"][0]) if risk.height else 0
        if score is None and smart and smart.get("p_fail") is not None:
            score = float(smart["p_fail"])
        history = self.events.filter(
            (pl.col("drive_id") == drive_id) & (pl.col("date") <= day)
        ).sort("date")
        today = history.filter(pl.col("date") == day)
        acts = history.filter(pl.col("kind").is_in(list(ACTION_KINDS)))
        reviews = history.filter(pl.col("kind").is_in(list(REVIEW_KINDS)))
        outcomes = history.filter(pl.col("kind").is_in(list(OUTCOME_KINDS)))
        last_act = acts.row(-1, named=True) if acts.height else None
        last_outcome = outcomes.row(-1, named=True) if outcomes.height else None
        failed_today = bool(today.filter(pl.col("kind").is_in(list(FAILURE_KINDS))).height)
        scored_today = self._scored(drive_id, day)
        if score is None and (failed_today or scored_today is False):
            level = "not scored today"
        else:
            level = c.RISK_LEVELS.get(bucket, "below the watch line")
        pending_review = (
            reviews.filter(pl.col("kind").is_in(list(REVIEW_KINDS)))
            .sort("date")
            .tail(1)
            .filter(pl.col("kind") == "review_requested")
        )
        tier_names = {1: "warn", 2: "cordon", 3: "migrate", 4: "drain"}
        steps = [
            {
                "key": "telemetry",
                "status": "ok" if smart else "info",
                "text": "SMART counters reported today"
                if smart
                else "This drive's raw counters are not in the recording (only spotlight "
                "drives, or the daily score cache, carry them).",
                "data": smart,
                "source": smart_source,
            },
            {
                "key": "features",
                "status": "ok",
                "text": "Today's counters turned into trend features (7/14/30-day changes, "
                "slopes, spikes) for the model.",
            },
            {
                "key": "model",
                "status": "ok" if score is not None else "info",
                "text": self._score_text(score, failed_today, scored_today),
                "score": score,
            },
            {
                "key": "decision",
                "status": "alert" if bucket >= 2 else ("watch" if bucket == 1 else "ok"),
                "text": ("No decision: " + level)
                if level == "not scored today"
                else f"Risk level: {level}"
                + (f" (≥ {self.thresholds[tier_names[bucket]]:.3f})" if bucket else ""),
                "bucket": bucket,
                "thresholds": self.thresholds,
            },
            {
                "key": "guardrails",
                "status": "blocked"
                if reviews.filter(pl.col("kind") == "review_requested").height
                else "ok",
                "text": "; ".join(
                    f"{r['date']:%b %d}: {c.EVENT_STYLE.get(r['kind'], ('', r['kind'], ''))[1]}"
                    + (f" ({r['rules']})" if r.get("rules") else "")
                    for r in reviews.iter_rows(named=True)
                )
                or (
                    "Guardrails passed"
                    if last_act and "guardrails ✓" in (last_act.get("detail") or "")
                    else "No action proposed, nothing to check"
                ),
                "events": _rows(reviews.select("date", "kind", "rules", "detail")),
            },
            {
                "key": "action",
                "status": "acting"
                if last_act and last_act["kind"] != "warn"
                else ("watch" if last_act else ("blocked" if pending_review.height else "ok")),
                "text": _event_line(last_act)
                if last_act
                else (
                    f"{(pending_review['tier'][0] or 'action').capitalize()} proposed "
                    f"{pending_review['date'][0]:%b %d}, on hold until a person approves it"
                    if pending_review.height
                    else "No action taken"
                ),
            },
            {
                "key": "outcome",
                "status": {
                    "prevented": "good",
                    "false_alarm": "muted",
                    "outcome_pending": "muted",
                }.get(last_outcome["kind"], "bad")
                if last_outcome
                else "info",
                "text": _event_line(last_outcome)
                if last_outcome
                else c.STATE_LABELS.get(state, state) + " (no outcome yet)",
            },
        ]
        spotlight = self.bundle.spotlight.filter(pl.col("drive_id") == drive_id).sort("date")
        return _clean(
            {
                "drive": info,
                "date": day,
                "state": state,
                "state_label": c.STATE_LABELS.get(state, state),
                "score": score,
                "bucket": bucket,
                "level": level,
                "smart": smart,
                "today": _rows(today.select("kind", "tier", "p_fail", "rules", "detail")),
                "history": _rows(
                    history.select("date", "kind", "tier", "p_fail", "lead_days", "rules", "detail")
                ),
                "pipeline": steps,
                "series": _rows(spotlight) if spotlight.height else [],
            }
        )

    def _scored(self, drive_id: str, day: dt.date) -> bool | None:
        """Whether the drive is in the day's score cache; None when the cache is not here."""
        from src.agent.point_in_time import partition_path

        if self.scores_dir is None:
            return None
        p = partition_path(self.scores_dir, day)
        if not p.exists():
            return None
        return bool(
            pl.scan_parquet(p)
            .filter(pl.col("drive_id") == drive_id)
            .select(pl.len())
            .collect()
            .item()
        )

    def _score_text(self, score: float | None, failed_today: bool, scored: bool | None) -> str:
        warn = self.thresholds["warn"]
        if score is not None:
            return f"Frozen scorer: risk {score:.3f}"
        if failed_today:
            return (
                "Not scored: the drive failed today (the agent never sees a score on the day "
                "a drive fails)"
            )
        if scored is False:
            return "Not in today's scores (the drive did not report, or is out of service)"
        if scored is True:
            return f"Scored below the watch line ({warn:.3f})"
        return (
            f"No score at or above the watch line ({warn:.3f}) today; the recording keeps only "
            "those, so it was lower or the drive was not scored"
        )

    def search(self, q: str, limit: int = 20) -> list[str]:
        q = q.strip()
        if not q:
            return []
        hits = self.drives.filter(pl.col("drive_id").str.contains(q, literal=True)).head(limit)
        return hits["drive_id"].to_list()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())
