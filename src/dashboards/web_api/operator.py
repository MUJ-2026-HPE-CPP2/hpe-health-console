"""Operator console reads over the recorded Q3 replay (read-only).

Every number is computed from the recorded bundle (`days.parquet`, `events.parquet`,
`drives.parquet`) and the daily score cache. Nothing is written, nothing is scored here.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Any

import polars as pl

from src.dashboards.web_api.service import ReplayService, _clean, is_sample

ACTION_LABELS = {
    "warn": "Watch",
    "cordon": "Stop writes",
    "migrate": "Move data",
    "drain": "Retire drive",
}
RULE_LABELS = {
    "HARD_MAX_DRAINS": "Daily retire limit",
    "HARD_QUORUM": "Replication quorum",
    "HARD_NO_LAST_NODE": "Last healthy node in its group",
}
ACTION_ORDER = {"review_requested": 0, "drain": 1, "migrate": 2, "cordon": 3, "warn": 4}
SMART_COLS = {
    "reallocated_sector_count": "reallocated_sectors",
    "current_pending_sector_count": "pending_sectors",
    "offline_uncorrectable": "offline_uncorrectable",
    "reported_uncorrectable_errors": "reported_uncorrectable",
    "power_on_hours": "power_on_hours",
    "command_timeout": "command_timeout",
    "reallocation_event_count": "reallocation_events",
}


def rule_text(rules: str | None) -> str | None:
    if not rules:
        return None
    return ", ".join(RULE_LABELS.get(r.strip(), r.strip()) for r in rules.split(","))


def _int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


class OperatorService:
    def __init__(self, svc: ReplayService) -> None:
        self.svc = svc
        self.drives = svc.drives.select(
            "drive_idx",
            "drive_id",
            "datacenter",
            "vault",
            "pod",
            "slot",
            "drive_model",
            "capacity_gb",
            "failure_date",
        )

    # --- helpers -----------------------------------------------------------------------

    def day_index(self, day: str) -> int:
        return self.svc.day_index(day)

    @lru_cache(maxsize=4)  # noqa: B019
    def scores(self, i: int) -> pl.DataFrame | None:
        """The day's score cache joined to the site, or None when the cache is absent."""
        from src.agent.point_in_time import partition_path

        if self.svc.scores_dir is None:
            return None
        p = partition_path(self.svc.scores_dir, self.svc.dates[i])
        if not p.exists():
            return None
        frame = pl.read_parquet(p)
        return frame.join(
            self.drives.select("drive_id", pl.col("datacenter").alias("site")),
            on="drive_id",
            how="left",
        )

    def _pending(self, i: int) -> pl.DataFrame:
        """Review requests still waiting for a person at the end of day i."""
        day = self.svc.dates[i]
        ev = self.svc.events
        req = ev.filter((pl.col("kind") == "review_requested") & (pl.col("date") <= day))
        settled = ev.filter(
            pl.col("kind").is_in(["review_approved", "review_rejected", "review_expired"])
            & (pl.col("date") <= day)
        ).select("drive_id", pl.col("date").alias("settled"))
        out = req.join(settled, on="drive_id", how="left").filter(
            pl.col("settled").is_null() | (pl.col("settled") < pl.col("date"))
        )
        # a drive is requested at most once in the recording; keep the latest request
        return out.sort("date").unique(subset=["drive_id"], keep="last")

    def _risk_lookup(self, i: int) -> dict[str, float]:
        s = self.scores(i)
        if s is None:
            return {}
        return dict(zip(s["drive_id"].to_list(), s["p_fail"].to_list(), strict=True))

    def _queue(self, i: int) -> list[dict[str, Any]]:
        day = self.svc.dates[i]
        ev = self.svc._day_events(day)
        risk = self._risk_lookup(i)
        rows: list[dict[str, Any]] = []
        pend = self._pending(i)
        for r in pend.iter_rows(named=True):
            rows.append(self._queue_row(r, "review_requested", risk, requested=r["date"]))
        for r in ev.filter(pl.col("kind").is_in(["warn", "cordon", "migrate", "drain"])).iter_rows(
            named=True
        ):
            rows.append(self._queue_row(r, r["kind"], risk))
        rows.sort(
            key=lambda x: (
                ACTION_ORDER[x["kind"]],
                -(x["risk"] if x["risk"] is not None else -1),
            )
        )
        return rows

    def _queue_row(
        self,
        r: dict[str, Any],
        kind: str,
        risk: dict[str, float],
        requested: dt.date | None = None,
    ) -> dict[str, Any]:
        p = risk.get(r["drive_id"])
        if p is None and r.get("p_fail") is not None:
            p = float(r["p_fail"])
        pending = kind == "review_requested"
        tier = r.get("tier") or "drain"
        action = ACTION_LABELS.get(tier if pending else kind, kind)
        status = "Pending" if pending else ("Watching" if kind == "warn" else "Done")
        return {
            "drive_id": r["drive_id"],
            "site": r.get("datacenter"),
            "model": r.get("drive_model"),
            "risk": p,
            "kind": kind,
            "action": action,
            "status": status,
            "hold_reason": rule_text(r.get("rules")) if pending else None,
            "requested": requested.isoformat() if requested else None,
        }

    def _sites(self, i: int) -> list[dict[str, Any]]:
        s = self.scores(i)
        warn = self.svc.thresholds["warn"]
        sites = sorted(self.drives["datacenter"].drop_nulls().unique().to_list())
        if s is None:
            return []
        at = s.filter(pl.col("p_fail") >= warn)
        counts = dict(at.group_by("site").len().iter_rows())
        logs = dict(s.group_by("site").len().iter_rows())
        total = at.height
        out = [
            {
                "site": site,
                "at_risk": int(counts.get(site, 0)),
                "drive_logs": int(logs.get(site, 0)),
                "share": (counts.get(site, 0) / total) if total else 0.0,
            }
            for site in sites
        ]
        out.sort(key=lambda x: (-x["at_risk"], x["site"]))
        return out

    def _outcomes(self, i: int) -> dict[str, int]:
        ev = self.svc._day_events(self.svc.dates[i])
        c = dict(ev.group_by("kind").len().iter_rows()) if ev.height else {}
        prevented = int(c.get("prevented", 0))
        surprise = int(c.get("surprise", 0))
        late = int(c.get("late_failure", 0))
        warned = int(c.get("warned_failure", 0))
        return {
            "failures": prevented + surprise + late + warned,
            "prevented": prevented,
            "no_warning": surprise,
            "late_failures": late,
            "warned_failures": warned,
            "false_alarms": int(c.get("false_alarm", 0)),
        }

    def _kpis(self, i: int) -> dict[str, Any]:
        k = self.svc.days.row(i, named=True)
        ev = self.svc._day_events(self.svc.dates[i])
        c = dict(ev.group_by("kind").len().iter_rows()) if ev.height else {}
        watch = int(c.get("warn", 0))
        stop = int(c.get("cordon", 0))
        move = int(c.get("migrate", 0))
        retire = int(c.get("drain", 0))
        logs = int(k["fleet"])
        at_risk = int(k["above"])
        return {
            "drive_logs": logs,
            "healthy": logs - at_risk,
            "at_risk": at_risk,
            "actions": watch + stop + move + retire,
            "watch": watch,
            "stop_writes": stop,
            "move_data": move,
            "retire": retire,
            "protective": stop + move + retire,
            "pending_approval": int(self._pending(i).height),
            "queued_tomorrow": int(k["deferred"]),
        }

    def _log_rows(self, frame: pl.DataFrame) -> list[dict[str, Any]]:
        out = []
        for r in frame.iter_rows(named=True):
            row = {
                "drive_id": r["drive_id"],
                "site": r.get("site"),
                "model": r.get("drive_model"),
                "risk": r.get("p_fail"),
            }
            for src, dst in SMART_COLS.items():
                if src in r:
                    row[dst] = _int(r[src])
            out.append(row)
        return out

    def _sample_logs(self, i: int, queue: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Five of the day's logs: one low-risk drive, one just under the watch line, the
        highest-risk protective action, the pending drive, and the highest-risk drive."""
        s = self.scores(i)
        if s is None:
            return []
        warn = self.svc.thresholds["warn"]
        picks: list[str] = []

        def add(ids: list[str]) -> None:
            for d in ids:
                if d not in picks:
                    picks.append(d)
                    return

        placed = s.filter(pl.col("site").is_not_null() & (pl.col("site") != "unplaced"))
        low = placed.filter(
            (pl.col("p_fail") < 0.05) & pl.col("power_on_hours").is_not_null()
        ).sort("drive_id")
        add(low["drive_id"].to_list()[:1])
        near = placed.filter(pl.col("p_fail") < warn).sort("p_fail", descending=True)
        add(near["drive_id"].to_list()[:1])
        prot = [q["drive_id"] for q in queue if q["kind"] in ("cordon", "migrate", "drain")]
        add(prot[:1] if prot else [])
        add([q["drive_id"] for q in queue if q["kind"] == "review_requested"][:1])
        top = s.sort("p_fail", descending=True)
        add(top["drive_id"].to_list()[:3])
        rows = s.filter(pl.col("drive_id").is_in(picks[:5]))
        order = {d: n for n, d in enumerate(picks)}
        out = self._log_rows(rows)
        out.sort(key=lambda r: order[r["drive_id"]])
        return out

    def fleet_layout(self) -> dict[str, Any]:
        """Static fleet map: one entry per drive in drive_idx order."""
        d = self.svc.drives.sort("drive_idx")
        m = self.svc.meta.get("map") or {}
        return {
            "n": d.height,
            "width": m.get("width"),
            "height": m.get("height"),
            "labels": m.get("labels", []),
            "drive_id": d["drive_id"].to_list(),
            "row": d["row"].to_list(),
            "col": d["col"].to_list(),
            "site": d["datacenter"].to_list(),
            "model": d["drive_model"].to_list(),
        }

    def heatmap(self, i: int) -> dict[str, Any]:
        """The day's prediction score per drive (drive_idx order), null when the drive has no
        reading that day, plus counts."""
        d = self.svc.drives.sort("drive_idx").select("drive_idx", "drive_id")
        s = self.scores(i)
        warn = float(self.svc.thresholds["warn"])
        if s is None:
            vals: list[float | None] = [None] * d.height
            reported = 0
            at_risk = 0
        else:
            j = d.join(s.select("drive_id", "p_fail"), on="drive_id", how="left").sort("drive_idx")
            vals = [None if v is None else round(float(v), 6) for v in j["p_fail"].to_list()]
            reported = int(j["p_fail"].is_not_null().sum())
            at_risk = int((j["p_fail"] >= warn).sum())
        k = self.svc.days.row(i, named=True)
        return {
            "index": i,
            "date": self.svc.dates[i].isoformat(),
            "scores": vals,
            "reported": reported,
            "at_risk": at_risk,
            "drive_logs": int(k["fleet"]),
            "watch_line": warn,
            "scores_available": s is not None,
        }

    # --- payloads ----------------------------------------------------------------------

    def meta(self) -> dict[str, Any]:
        m = self.svc.meta
        dates = [d.isoformat() for d in self.svc.dates]
        default = "2026-09-04" if "2026-09-04" in dates else dates[0]
        return _clean(
            {
                "dates": dates,
                "default_date": default,
                "thresholds": self.svc.thresholds,
                "actions_per_day": m.get("settings", {}).get("actions_per_day"),
                "sample": is_sample(m),
                "scores_available": self.svc.scores_dir is not None,
                "sites": sorted(self.drives["datacenter"].drop_nulls().unique().to_list()),
                "quarter_summary": m.get("summary"),
                "title": m.get("title"),
            }
        )

    def day(self, i: int) -> dict[str, Any]:
        queue = self._queue(i)
        approvals = [q for q in queue if q["kind"] == "review_requested"]
        for a in approvals:
            info = self.drives.filter(pl.col("drive_id") == a["drive_id"])
            if info.height:
                r = info.row(0, named=True)
                a["vault"] = r["vault"]
                a["pod"] = r["pod"]
                a["capacity_tb"] = round(r["capacity_gb"] / 1000, 1) if r["capacity_gb"] else None
            a["requested_today"] = a["requested"] == self.svc.dates[i].isoformat()
        return _clean(
            {
                "index": i,
                "date": self.svc.dates[i],
                "kpis": self._kpis(i),
                "approvals": approvals,
                "sites": self._sites(i),
                "queue": queue,
                "drive_logs_sample": self._sample_logs(i, queue),
                "outcomes": self._outcomes(i),
                "scores_available": self.scores(i) is not None,
            }
        )

    def logs(
        self,
        i: int,
        q: str = "",
        site: str = "",
        risk: str = "",
        sort: str = "risk",
        page: int = 1,
        size: int = 50,
    ) -> dict[str, Any]:
        s = self.scores(i)
        if s is None:
            return {"total": 0, "rows": [], "page": page, "size": size, "scores_available": False}
        f = s
        if q.strip():
            f = f.filter(pl.col("drive_id").str.contains(q.strip(), literal=True))
        if site:
            f = f.filter(pl.col("site") == site)
        warn = self.svc.thresholds["warn"]
        if risk == "at_risk":
            f = f.filter(pl.col("p_fail") >= warn)
        elif risk == "healthy":
            f = f.filter(pl.col("p_fail") < warn)
        if sort == "drive":
            f = f.sort("drive_id")
        elif sort == "reallocated":
            f = f.sort("reallocated_sector_count", descending=True, nulls_last=True)
        else:
            f = f.sort(["p_fail", "drive_id"], descending=[True, False], nulls_last=True)
        size = max(1, min(size, 200))
        page = max(1, page)
        rows = f.slice((page - 1) * size, size)
        return _clean(
            {
                "date": self.svc.dates[i],
                "total": f.height,
                "page": page,
                "size": size,
                "rows": self._log_rows(rows),
                "scores_available": True,
            }
        )

    def history(self) -> dict[str, Any]:
        out = []
        for i, day in enumerate(self.svc.dates):
            k = self._kpis(i)
            o = self._outcomes(i)
            out.append(
                {
                    "index": i,
                    "date": day,
                    "drive_logs": k["drive_logs"],
                    "at_risk": k["at_risk"],
                    "actions": k["actions"],
                    "pending_approval": k["pending_approval"],
                    "queued_tomorrow": k["queued_tomorrow"],
                    "failures": o["failures"],
                    "prevented": o["prevented"],
                }
            )
        return _clean({"days": out, "quarter_summary": self.svc.meta.get("summary")})

    def drive(self, drive_id: str, i: int) -> dict[str, Any]:
        info = self.drives.filter(pl.col("drive_id") == drive_id)
        if not info.height:
            raise KeyError(drive_id)
        d = info.row(0, named=True)
        day = self.svc.dates[i]
        s = self.scores(i)
        log: dict[str, Any] | None = None
        risk: float | None = None
        if s is not None:
            row = s.filter(pl.col("drive_id") == drive_id)
            if row.height:
                log = self._log_rows(row)[0]
                risk = row["p_fail"][0]
        hist = self.svc.events.filter(
            (pl.col("drive_id") == drive_id) & (pl.col("date") <= day)
        ).sort("date")
        today = hist.filter(pl.col("date") == day)
        warn_line = self.svc.thresholds["warn"]

        # decision on the selected day
        decision: dict[str, Any] = {"action": None, "status": None, "hold_reason": None}
        pend = self._pending(i).filter(pl.col("drive_id") == drive_id)
        t_kinds = today["kind"].to_list()
        if pend.height:
            r = pend.row(0, named=True)
            decision = {
                "action": ACTION_LABELS.get(r.get("tier") or "drain"),
                "status": "Waiting for approval",
                "hold_reason": rule_text(r.get("rules")),
                "pending": True,
                "requested": r["date"].isoformat(),
            }
        else:
            for kind in ("drain", "migrate", "cordon", "warn"):
                if kind in t_kinds:
                    decision = {
                        "action": ACTION_LABELS[kind],
                        "status": "Watching" if kind == "warn" else "Done",
                        "hold_reason": None,
                        "pending": False,
                    }
                    break
            if decision["action"] is None:
                settled = today.filter(pl.col("kind").is_in(["review_approved", "review_rejected"]))
                if settled.height:
                    r = settled.row(0, named=True)
                    decision = {
                        "action": ACTION_LABELS.get(r.get("tier") or "drain"),
                        "status": "Approved" if r["kind"] == "review_approved" else "Declined",
                        "hold_reason": None,
                        "pending": False,
                    }

        earlier_watch = hist.filter((pl.col("kind") == "warn") & (pl.col("date") < day))
        if log is None:
            health = "No log today"
        elif risk is not None and risk >= warn_line:
            health = "At risk"
        else:
            health = "Healthy"
        if decision.get("status") == "Waiting for approval":
            status = "Waiting for approval"
        else:
            status = health

        events = []
        for r in hist.iter_rows(named=True):
            text = self._event_text(r)
            if text:
                events.append(
                    {
                        "date": r["date"],
                        "kind": r["kind"],
                        "text": text,
                        "risk": r.get("p_fail"),
                    }
                )
        cap = d.get("capacity_gb")
        return _clean(
            {
                "drive": {
                    "drive_id": drive_id,
                    "site": d["datacenter"],
                    "vault": d["vault"],
                    "pod": d["pod"],
                    "slot": d["slot"],
                    "model": d["drive_model"],
                    "capacity_tb": round(cap / 1000, 1) if cap else None,
                    "failure_date": d["failure_date"],
                },
                "date": day,
                "status": status,
                "reported": log is not None,
                "log": log,
                "risk": risk,
                "watch_line": warn_line,
                "earlier_watch": earlier_watch["date"][-1] if earlier_watch.height else None,
                "decision": decision,
                "history": events,
            }
        )

    @staticmethod
    def _event_text(r: dict[str, Any]) -> str | None:
        kind = r["kind"]
        p = r.get("p_fail")
        risk = f" Failure risk {p:.6f}" if p is not None else ""
        tier = ACTION_LABELS.get(r.get("tier") or "", r.get("tier"))
        if kind == "warn":
            return f"Watch.{risk}"
        if kind in ("cordon", "migrate", "drain"):
            after = " after approval" if "after approval" in (r.get("detail") or "") else ""
            return f"{ACTION_LABELS[kind]}{after}.{risk}"
        if kind == "review_requested":
            reason = rule_text(r.get("rules"))
            return f"{tier} held for approval." + (f" {reason}" if reason else "")
        if kind == "review_approved":
            return f"{tier} approved"
        if kind == "review_rejected":
            return f"{tier} declined"
        if kind == "review_expired":
            return f"{tier} approval expired"
        if kind == "prevented":
            return f"Failure prevented ({tier})"
        if kind == "surprise":
            return "Failed with no warning"
        if kind == "late_failure":
            return f"Late failure ({tier})"
        if kind == "warned_failure":
            return "Failed after a watch"
        if kind == "false_alarm":
            return f"False alarm ({tier})"
        if kind == "outcome_pending":
            return "Outcome pending"
        return None
