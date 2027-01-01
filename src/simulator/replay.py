"""Day-by-day replay of a real window through the agent and the fleet simulator
(docs/demo_q3_replay.md).

`pipelines/run_agent_fleet.py` replays one frozen snapshot; this moves a clock. Each
simulated day:

1. Drains older than `drain_days` finish, freeing the concurrent-drain slot
   (HARD_MAX_DRAINS), and actions waiting for a human are decided
   (`review_policy`; on the live page a person decides through `decide_review`).
2. Real failures land: every drive whose `failure_date` is today becomes FAILED.
   Its outcome is **prevented** if the agent had already cordoned, migrated or
   drained it (lead time = today minus the action date), **warned** if it only
   had a warning, **surprise** otherwise. The agent never sees a drive's score on
   the day it fails.
3. Actions older than `outcome_days` on drives that have not failed resolve as
   **false alarms** (the model's label horizon).
4. The day's scores (the frozen model on that day's features, cached per day by
   `make demo-q3-scores`) form the candidate pool: drives at or above the warn tier
   that are still serving, not yet acted on and not waiting for review. A drive
   already warned is re-decided only once it reaches the cordon tier.
5. The real MAPE-K graph (`src.agent.graph`) decides one drive per cycle, highest
   score first, with the real guardrails. Execution goes to `src.simulator.actions`
   against the simulated fleet, so quorum and last-node checks see the drives
   already cordoned or failed. At most `actions_per_day` cordon / migrate / drain
   actions a day; higher-tier drives beyond that wait for the next day.

The wall-clock cooldown of the plan node does not apply: an acted drive leaves the
pool for good. The guardrails' operational state runs on simulated time
(`SimClockOperationalState`). Every cycle is its own LangGraph thread, so a cycle
paused for human review can be resumed days later; hysteresis is the agent's
setting (1 cycle, configs/agent.yaml), so no state needs to carry between cycles.

Costs are not computed here: `cost_timeline` applies assumptions to the event log,
so the demo's sliders can change them without re-running.
"""

from __future__ import annotations

import datetime as dt
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from langgraph.types import Command

from data_contracts.schemas import ActionTier, GuardrailSeverity, GuardrailViolation
from src.agent.deps import AgentDependencies, GuardrailEvaluator, InMemoryActionLedger
from src.agent.graph import compiled_agent
from src.agent.point_in_time import partition_path
from src.guardrails.adapter import build_guardrail_evaluator
from src.guardrails.operational_state import InMemoryOperationalState
from src.preprocess.feature_maturity import DEFAULT_MIN_HISTORY_DAYS
from src.simulator.actions import apply_action, validate_action
from src.simulator.fleet import DriveState, FleetSimulator
from src.simulator.topology import build_fleet_simulator

ACTIVE_TIERS = ("cordon", "migrate", "drain")
MIN_HISTORY_DAYS = DEFAULT_MIN_HISTORY_DAYS
TIERS = ("warn", *ACTIVE_TIERS)
#: Rule id on a review that only the approval policy asked for (`ReplaySettings.approval_tiers`).
APPROVAL_RULE = "OPERATOR_APPROVAL"

#: Per-drive display state for the fleet map; a drive's code only moves forward.
STATE_CODES = {
    "healthy": 0,
    "warned": 1,
    "review": 2,
    "cordon": 3,
    "migrate": 4,
    "drain": 5,
    "prevented": 6,
    "warned_failure": 7,
    "surprise": 8,
    "false_alarm": 9,
    "declined": 10,
    "late_failure": 11,
}

#: Event kinds that are a failure landing; every real failure in the window is exactly one.
FAILURE_KINDS = ("prevented", "warned_failure", "surprise", "late_failure")

#: Event kinds the engine writes, in the order a day produces them.
EVENT_KINDS = (
    "review_approved",
    "review_rejected",
    "review_expired",
    "prevented",
    "warned_failure",
    "surprise",
    "late_failure",
    "false_alarm",
    "warn",
    "cordon",
    "migrate",
    "drain",
    "review_requested",
    "outcome_pending",
)


class SimClockOperationalState(InMemoryOperationalState):
    """The guardrails' drain and rate counters on simulated time.

    The rate limit counts only fleet-changing actions (a warning is a notification),
    and `now` is set by the engine: the start of the simulated day plus 12 minutes
    per action already taken that day, so the 5-an-hour limit and a 120-a-day
    capacity agree."""

    now: dt.datetime = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)

    def actions_in_last_hour(self, *, now: dt.datetime | None = None) -> int:
        # Strictly within the hour: actions spaced exactly 12 minutes apart are 5 an hour.
        cutoff = (now or self.now) - dt.timedelta(hours=1)
        self._action_timestamps = [t for t in self._action_timestamps if t > cutoff]
        return len(self._action_timestamps)

    def record_action(
        self, action_id: str, proposed_action: ActionTier, *, now: dt.datetime | None = None
    ) -> None:
        if proposed_action.value not in ACTIVE_TIERS:
            return
        super().record_action(action_id, proposed_action, now=now or self.now)

    def active_drain_ids(self) -> list[str]:
        return list(self._active_drains)


@dataclass
class ReplaySettings:
    start_date: dt.date
    end_date: dt.date
    action_thresholds: dict[str, float]
    actions_per_day: int = 120
    review_policy: str = "approve"  # approve | reject | manual
    drain_days: int = 1
    outcome_days: int = 30
    hysteresis_cycles_required: int = 1
    min_confidence_for_destructive_action: float = 0.8
    #: the last day failures are known (the data's end); None means `end_date`. An action
    #: whose horizon ends after it, on a drive not yet failed, is "outcome pending".
    outcome_known_until: dt.date | None = None
    #: tiers a person must approve even when every guardrail passes. Empty keeps the
    #: agent's own behaviour: only an action a guardrail stops waits for review.
    approval_tiers: tuple[str, ...] = ()

    def dates(self) -> list[dt.date]:
        n = (self.end_date - self.start_date).days + 1
        return [self.start_date + dt.timedelta(days=i) for i in range(n)]


@dataclass
class ReplayData:
    """Everything the engine reads. `drives` has one row per drive in map order
    (`drive_idx`, `drive_id`, `datacenter`, `vault`, `pod`, `slot`, `row`, `col`,
    `drive_model`, `capacity_gb`, `failure_date`, `first_seen_date`); `context` has
    `drive_id, date, feature_confidence, stale_telemetry_flag` for the candidate rows;
    `scores_dir` holds one `date=YYYY-MM-DD.parquet` per day (`drive_id, p_fail, ...`)."""

    drives: pl.DataFrame
    context: pl.DataFrame
    scores_dir: Path
    map_height: int
    map_width: int
    dc_labels: list[dict]


@dataclass
class DayResult:
    date: dt.date
    events: list[dict]
    kpis: dict[str, Any]
    risk: pl.DataFrame  # drive_idx, bucket (1 warn .. 4 drain)


@dataclass
class _Pending:
    thread_id: str
    drive_id: str
    tier: str
    p_fail: float
    requested_on: dt.date
    rules: list[str]


@dataclass
class _Counters:
    prevented: int = 0
    warned_failure: int = 0
    surprise: int = 0
    late_failure: int = 0
    false_alarm: int = 0
    pending: int = 0
    lead_days: list[int] = field(default_factory=list)
    actions: Counter = field(default_factory=Counter)
    reviews: Counter = field(default_factory=Counter)
    blocks: Counter = field(default_factory=Counter)


def read_day_scores(scores_dir: Path, day: dt.date) -> pl.DataFrame | None:
    path = partition_path(scores_dir, day)
    return pl.read_parquet(path) if path.exists() else None


def risk_bucket(p_fail: pl.Expr, thresholds: dict[str, float]) -> pl.Expr:
    """1 warn, 2 cordon, 3 migrate, 4 drain, 0 below warn."""
    return (
        pl.when(p_fail >= thresholds["drain"])
        .then(4)
        .when(p_fail >= thresholds["migrate"])
        .then(3)
        .when(p_fail >= thresholds["cordon"])
        .then(2)
        .when(p_fail >= thresholds["warn"])
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
    )


def require_approval(
    evaluate: GuardrailEvaluator, tiers: tuple[str, ...], ops: InMemoryOperationalState
) -> GuardrailEvaluator:
    """`evaluate`, with an action in `tiers` that passes every guardrail sent to a person.

    The evaluator reserves a drain slot and counts the action as soon as it passes. An
    action still waiting for a person holds neither, so the reservation is released."""

    def with_approval(proposal: dict[str, Any]) -> dict[str, Any]:
        result = evaluate(proposal)
        if not result["passed"] or proposal["proposed_action"] not in tiers:
            return result
        ops.release(proposal["action_id"])
        violation = GuardrailViolation(
            rule_id=APPROVAL_RULE,
            severity=GuardrailSeverity.SOFT,
            message=f"A person must approve every {proposal['proposed_action']}.",
        )
        return {
            **result,
            "passed": False,
            "violations": [*result["violations"], violation.model_dump(mode="json")],
        }

    return with_approval


class ReplayEngine:
    """Steps a `ReplayData` through the agent one simulated day at a time.

    Use as a context manager (it holds the agent's checkpointer open), or call
    `close()`. `step()` returns the day's `DayResult`; `states` is the per-drive
    display code (`STATE_CODES`) after the last step."""

    def __init__(
        self,
        data: ReplayData,
        settings: ReplaySettings,
        *,
        checkpoint_path: str | None = None,
    ):
        self.data = data
        self.settings = settings
        self.dates = settings.dates()
        self.day_index = 0
        self.drive_idx: dict[str, int] = dict(
            zip(data.drives["drive_id"].to_list(), data.drives["drive_idx"].to_list(), strict=True)
        )
        self.info = {
            row["drive_id"]: row
            for row in data.drives.select(
                "drive_id", "datacenter", "vault", "pod", "drive_model", "capacity_gb"
            ).iter_rows(named=True)
        }
        self.failures: dict[dt.date, list[str]] = {}
        self.failure_date: dict[str, dt.date] = {}
        for drive_id, day in (
            data.drives.filter(pl.col("failure_date").is_not_null())
            .select("drive_id", "failure_date")
            .iter_rows()
        ):
            self.failure_date[drive_id] = day
            self.failures.setdefault(day, []).append(drive_id)
        # Point-in-time feature maturity (src/preprocess/feature_maturity.py, as of the
        # day): the metadata's own column is assigned from the dataset's last date, so a
        # drive that later failed reads DECOMMISSIONED on every earlier day (runbook 4.7).
        self.first_seen: dict[str, dt.date] = {
            drive_id: day
            for drive_id, day in data.drives.select("drive_id", "first_seen_date").iter_rows()
            if day is not None
        }
        self.sim: FleetSimulator = build_fleet_simulator(data.drives)
        self.states = np.zeros(data.drives.height, dtype=np.int8)
        self.acted: dict[str, tuple[dt.date, str]] = {}
        self.warned: dict[str, dt.date] = {}
        self.resolved: set[str] = set()
        self.declined: set[str] = set()
        self.pending: dict[str, _Pending] = {}
        self.drain_started: dict[str, dt.date] = {}
        self.counters = _Counters()
        self.history: list[DayResult] = []
        self._current: list[dict] = []
        self._cycle = 0

        self.ops = SimClockOperationalState()
        thresholds = settings.action_thresholds
        evaluate = build_guardrail_evaluator(
            operational_state=self.ops,
            prediction_threshold=thresholds["migrate"],
            min_feature_confidence=settings.min_confidence_for_destructive_action,
        )
        if settings.approval_tiers:
            evaluate = require_approval(evaluate, settings.approval_tiers, self.ops)
        deps = AgentDependencies(
            fleet_state_provider=self._provider,
            predictor=lambda snapshot: {"drives": snapshot["drives"]},
            guardrail_evaluator=evaluate,
            executor=partial(apply_action, self.sim),
            validator=partial(validate_action, self.sim),
            action_ledger=InMemoryActionLedger(),
        )
        self._stack = ExitStack()
        if checkpoint_path is None:
            tmp = self._stack.enter_context(tempfile.TemporaryDirectory(prefix="replay_ckpt_"))
            checkpoint_path = str(Path(tmp) / "checkpoints.sqlite")
        self.app = self._stack.enter_context(
            compiled_agent(
                deps,
                checkpoint_path=checkpoint_path,
                plan_kwargs={
                    "action_thresholds": thresholds,
                    "hysteresis_cycles_required": settings.hysteresis_cycles_required,
                    "cooldown_seconds": 0,
                    "min_confidence_for_destructive_action": (
                        settings.min_confidence_for_destructive_action
                    ),
                },
            )
        )

    # --- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> ReplayEngine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def done(self) -> bool:
        return self.day_index >= len(self.dates)

    @property
    def today(self) -> dt.date | None:
        return None if self.done else self.dates[self.day_index]

    # --- the agent's seams -----------------------------------------------------

    def _provider(self) -> dict[str, Any]:
        return {"fleet_snapshot_id": f"replay-{self.today}", "drives": self._current}

    def _invoke(self, payload: Any, thread_id: str) -> dict[str, Any]:
        return self.app.invoke(payload, config={"configurable": {"thread_id": thread_id}})

    # --- events ------------------------------------------------------------------

    def _event(self, day: dt.date, kind: str, drive_id: str, **extra: Any) -> dict[str, Any]:
        info = self.info.get(drive_id, {})
        event = {
            "date": day,
            "kind": kind,
            "drive_id": drive_id,
            "drive_idx": self.drive_idx.get(drive_id, -1),
            "tier": extra.pop("tier", None),
            "p_fail": extra.pop("p_fail", None),
            "lead_days": extra.pop("lead_days", None),
            "rules": extra.pop("rules", None),
            "detail": extra.pop("detail", ""),
            "drive_model": info.get("drive_model"),
            "capacity_gb": info.get("capacity_gb"),
            "datacenter": info.get("datacenter"),
            "vault": info.get("vault"),
            "pod": info.get("pod"),
        }
        event.update(extra)
        return event

    def _set_state(self, drive_id: str, code: str) -> None:
        idx = self.drive_idx.get(drive_id)
        if idx is not None:
            self.states[idx] = STATE_CODES[code]

    # --- one day -------------------------------------------------------------------

    def step(self) -> DayResult:
        if self.done:
            raise StopIteration("the replay window is over")
        day = self.dates[self.day_index]
        events: list[dict] = []
        self.ops.now = dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)

        for action_id in self.ops.active_drain_ids():
            started = self.drain_started.get(action_id)
            if started is None or (day - started).days >= self.settings.drain_days:
                self.ops.complete_drain(action_id)
                self.drain_started.pop(action_id, None)

        if self.settings.review_policy in {"approve", "reject"}:
            for review_id in list(self.pending):
                events.extend(
                    self._decide(
                        review_id,
                        approved=self.settings.review_policy == "approve",
                        operator_id="sim-operator",
                        reason_code="policy_" + self.settings.review_policy,
                        day=day,
                    )
                )

        events.extend(self._land_failures(day))
        events.extend(self._resolve_false_alarms(day))

        scores = read_day_scores(self.data.scores_dir, day)
        thresholds = self.settings.action_thresholds
        if scores is None:
            scores = pl.DataFrame(schema={"drive_id": pl.String, "p_fail": pl.Float64})
        scored = scores.select("drive_id", "p_fail").with_columns(
            risk_bucket(pl.col("p_fail"), thresholds).alias("bucket")
        )
        above = scored.filter(pl.col("bucket") > 0)
        risk = (
            above.with_columns(
                pl.col("drive_id")
                .replace_strict(self.drive_idx, default=-1, return_dtype=pl.Int32)
                .alias("drive_idx")
            )
            .filter(pl.col("drive_idx") >= 0)
            .select("drive_idx", "bucket", pl.col("p_fail").cast(pl.Float32))
        )

        decided, deferred = self._run_agent(day, above)
        events.extend(decided)

        kpis = self._kpis(day, fleet=scores.height, above=above.height, deferred=deferred)
        result = DayResult(date=day, events=events, kpis=kpis, risk=risk)
        self.history.append(result)
        self.day_index += 1
        return result

    def _land_failures(self, day: dt.date) -> list[dict]:
        events = []
        for drive_id in self.failures.get(day, []):
            drive = self.sim.drives.get(drive_id)
            if drive is None or drive.state == DriveState.FAILED:
                continue
            for review_id, pending in list(self.pending.items()):
                if pending.drive_id == drive_id:
                    del self.pending[review_id]
                    self.counters.reviews["expired"] += 1
                    events.append(
                        self._event(
                            day,
                            "review_expired",
                            drive_id,
                            tier=pending.tier,
                            p_fail=pending.p_fail,
                            detail=f"failed while its {pending.tier} waited for approval "
                            f"since {pending.requested_on:%b %d}",
                        )
                    )
            acted = self.acted.get(drive_id)
            if acted is not None and drive_id not in self.resolved:
                acted_on, tier = acted
                lead = (day - acted_on).days
                self.counters.prevented += 1
                self.counters.lead_days.append(lead)
                kind, detail = "prevented", f"data already moved off ({tier} on {acted_on:%b %d})"
                self._set_state(drive_id, "prevented")
                events.append(
                    self._event(day, kind, drive_id, tier=tier, lead_days=lead, detail=detail)
                )
            elif acted is not None:
                # Acted on, no failure within the horizon (already a false alarm), and it
                # fails now: an early warning the horizon does not credit. It costs a full
                # unplanned failure, and its action stays a false alarm.
                acted_on, tier = acted
                self.counters.late_failure += 1
                self._set_state(drive_id, "late_failure")
                events.append(
                    self._event(
                        day,
                        "late_failure",
                        drive_id,
                        tier=tier,
                        lead_days=(day - acted_on).days,
                        detail=f"{tier} on {acted_on:%b %d} counted as a false alarm (no "
                        f"failure within {self.settings.outcome_days} days); failed "
                        f"{(day - acted_on).days} days after it",
                    )
                )
            elif drive_id in self.warned:
                warned_on = self.warned[drive_id]
                self.counters.warned_failure += 1
                self._set_state(drive_id, "warned_failure")
                events.append(
                    self._event(
                        day,
                        "warned_failure",
                        drive_id,
                        tier="warn",
                        lead_days=(day - warned_on).days,
                        detail=f"warned on {warned_on:%b %d}, never reached the cordon tier",
                    )
                )
            elif acted is None:
                self.counters.surprise += 1
                self._set_state(drive_id, "surprise")
                events.append(
                    self._event(day, "surprise", drive_id, detail="failed with no warning")
                )
            self.resolved.add(drive_id)
            drive.state = DriveState.FAILED
        return events

    def _resolve_false_alarms(self, day: dt.date) -> list[dict]:
        events = []
        horizon = self.settings.outcome_days
        for drive_id, (acted_on, tier) in self.acted.items():
            if drive_id in self.resolved or (day - acted_on).days < horizon:
                continue
            self.resolved.add(drive_id)
            self.counters.false_alarm += 1
            self._set_state(drive_id, "false_alarm")
            later = self.failure_date.get(drive_id)
            detail = f"no failure within {horizon} days of the {tier} on {acted_on:%b %d}"
            if later is not None and later > day:
                detail += f"; it failed later, on {later:%b %d}"
            events.append(self._event(day, "false_alarm", drive_id, tier=tier, detail=detail))
        return events

    def _candidate_pool(self, day: dt.date, above: pl.DataFrame) -> list[dict]:
        pending_drives = {p.drive_id for p in self.pending.values()}
        cordon = self.settings.action_thresholds["cordon"]
        context = self.data.context.filter(pl.col("date") == day).select(
            "drive_id", "feature_confidence", "stale_telemetry_flag"
        )
        rows = (
            above.join(context, on="drive_id", how="left")
            .sort("p_fail", descending=True)
            .iter_rows(named=True)
        )
        pool = []
        for row in rows:
            drive_id = row["drive_id"]
            drive = self.sim.drives.get(drive_id)
            if (
                drive is None
                or drive.state == DriveState.FAILED
                or drive_id in self.acted
                or drive_id in pending_drives
                or drive_id in self.declined
                or (drive_id in self.warned and row["p_fail"] < cordon)
            ):
                continue
            confidence = row["feature_confidence"]
            stale = bool(row["stale_telemetry_flag"] or False)
            pool.append(
                {
                    "drive_id": drive_id,
                    "p_fail": float(row["p_fail"]),
                    "feature_confidence": 1.0 if confidence is None else float(confidence),
                    "feature_maturity": self.maturity_on(drive_id, day, stale=stale),
                    "stale_telemetry": stale,
                    "as_of": day.isoformat(),
                }
            )
        return pool

    def maturity_on(self, drive_id: str, day: dt.date, *, stale: bool) -> str:
        """WARMUP / MATURE / STALE for a drive reporting on `day`. History is counted
        as calendar days since first seen, an upper bound on observed days."""
        if stale:
            return "STALE"
        first = self.first_seen.get(drive_id)
        if first is None or (day - first).days + 1 >= MIN_HISTORY_DAYS:
            return "MATURE"
        return "WARMUP"

    def _run_agent(self, day: dt.date, above: pl.DataFrame) -> tuple[list[dict], int]:
        events: list[dict] = []
        cordon = self.settings.action_thresholds["cordon"]
        taken = 0
        deferred = 0
        for candidate in self._candidate_pool(day, above):
            if candidate["p_fail"] >= cordon and taken >= self.settings.actions_per_day:
                deferred += 1
                continue
            drive_id = candidate["drive_id"]
            candidate["is_last_healthy_node_in_domain"] = self.sim.is_last_healthy_node_in_domain(
                drive_id
            )
            candidate["quorum_ok_after_action"] = self.sim.quorum_ok_after_drain(drive_id)
            self._current = [candidate]
            self.ops.now = dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC) + dt.timedelta(
                minutes=12 * taken
            )
            self._cycle += 1
            thread_id = f"replay-{day}-{self._cycle}"
            result = self._invoke({}, thread_id)
            proposal = result.get("proposed_action")
            if proposal is None:
                continue
            tier = proposal["proposed_action"]
            if "__interrupt__" in result:
                rules = [v["rule_id"] for v in result["guardrail_result"]["violations"]]
                self.counters.reviews["requested"] += 1
                for rule in rules:
                    self.counters.blocks[rule] += 1
                review_id = proposal["action_id"]
                self.pending[review_id] = _Pending(
                    thread_id, drive_id, tier, candidate["p_fail"], day, rules
                )
                self._set_state(drive_id, "review")
                events.append(
                    self._event(
                        day,
                        "review_requested",
                        drive_id,
                        tier=tier,
                        p_fail=candidate["p_fail"],
                        rules=", ".join(rules),
                        detail="guardrail stopped the action: " + ", ".join(rules),
                        review_id=review_id,
                    )
                )
                continue
            executed = result.get("execution_result") or {}
            if tier in ACTIVE_TIERS and executed.get("success"):
                taken += 1
                events.append(
                    self._record_action(
                        day, drive_id, tier, candidate["p_fail"], proposal["action_id"]
                    )
                )
            elif tier == "warn" and drive_id not in self.warned:
                self.warned[drive_id] = day
                self.counters.actions["warn"] += 1
                self._set_state(drive_id, "warned")
                events.append(
                    self._event(
                        day,
                        "warn",
                        drive_id,
                        tier="warn",
                        p_fail=candidate["p_fail"],
                        detail="flagged for watch",
                    )
                )
        self._current = []
        return events, deferred

    def _record_action(
        self,
        day: dt.date,
        drive_id: str,
        tier: str,
        p_fail: float,
        action_id: str,
        *,
        via_review: bool = False,
    ) -> dict:
        self.acted[drive_id] = (day, tier)
        self.counters.actions[tier] += 1
        self._set_state(drive_id, tier)
        if tier == "drain":
            self.drain_started[action_id] = day
        what = {
            "cordon": "cordoned: no new writes",
            "migrate": "data migrated off",
            "drain": "drained: data moved, drive out of service",
        }[tier]
        detail = what + (" (after approval)" if via_review else "") + " · guardrails ✓"
        return self._event(day, tier, drive_id, tier=tier, p_fail=p_fail, detail=detail)

    # --- human review ------------------------------------------------------------------

    def pending_reviews(self) -> list[dict]:
        out = []
        for review_id, p in self.pending.items():
            info = self.info.get(p.drive_id, {})
            out.append(
                {
                    "review_id": review_id,
                    "drive_id": p.drive_id,
                    "tier": p.tier,
                    "p_fail": p.p_fail,
                    "requested_on": p.requested_on,
                    "rules": p.rules,
                    **{k: info.get(k) for k in ("drive_model", "capacity_gb", "datacenter")},
                }
            )
        return out

    def decide_review(
        self,
        review_id: str,
        *,
        approved: bool,
        operator_id: str,
        reason_code: str,
        comment: str | None = None,
    ) -> list[dict]:
        """A person's decision on the live page; the events are added to the last day."""
        day = self.history[-1].date if self.history else self.dates[0]
        events = self._decide(
            review_id,
            approved=approved,
            operator_id=operator_id,
            reason_code=reason_code,
            comment=comment,
            day=day,
        )
        if self.history:
            self.history[-1].events.extend(events)
            self.history[-1].kpis.update(
                self._kpis(
                    day, **{k: self.history[-1].kpis[k] for k in ("fleet", "above", "deferred")}
                )
            )
        return events

    def _decide(
        self,
        review_id: str,
        *,
        approved: bool,
        operator_id: str,
        reason_code: str,
        day: dt.date,
        comment: str | None = None,
    ) -> list[dict]:
        pending = self.pending.pop(review_id, None)
        if pending is None:
            return []
        drive_id = pending.drive_id
        if self.sim.drives[drive_id].state == DriveState.FAILED:
            self.counters.reviews["expired"] += 1
            return [
                self._event(
                    day,
                    "review_expired",
                    drive_id,
                    tier=pending.tier,
                    p_fail=pending.p_fail,
                    detail="drive failed before a decision",
                )
            ]
        result = self._invoke(
            Command(
                resume={
                    "approved": approved,
                    "operator_id": operator_id,
                    "reason_code": reason_code,
                    "comment": comment,
                }
            ),
            pending.thread_id,
        )
        waited = (day - pending.requested_on).days
        if not approved:
            self.counters.reviews["rejected"] += 1
            self.declined.add(drive_id)
            self._set_state(drive_id, "declined")
            return [
                self._event(
                    day,
                    "review_rejected",
                    drive_id,
                    tier=pending.tier,
                    p_fail=pending.p_fail,
                    detail=f"operator {operator_id} declined the {pending.tier}",
                )
            ]
        self.counters.reviews["approved"] += 1
        events = [
            self._event(
                day,
                "review_approved",
                drive_id,
                tier=pending.tier,
                p_fail=pending.p_fail,
                detail=f"operator {operator_id} approved after {waited} day(s)",
            )
        ]
        executed = result.get("execution_result") or {}
        if pending.tier in ACTIVE_TIERS and executed.get("success"):
            if pending.tier == "drain":
                # Approved past the drain limit: it still occupies a slot while it runs.
                self.ops._active_drains.add(review_id)
            events.append(
                self._record_action(
                    day, drive_id, pending.tier, pending.p_fail, review_id, via_review=True
                )
            )
        return events

    # --- summary ---------------------------------------------------------------------------

    def _kpis(self, day: dt.date, *, fleet: int, above: int, deferred: int) -> dict[str, Any]:
        c = self.counters
        failures = c.prevented + c.warned_failure + c.surprise + c.late_failure
        lead = c.lead_days
        return {
            "date": day,
            "fleet": fleet,
            "above": above,
            "deferred": deferred,
            "failures": failures,
            "prevented": c.prevented,
            "warned_failure": c.warned_failure,
            "surprise": c.surprise,
            "late_failure": c.late_failure,
            "false_alarm": c.false_alarm,
            "outcome_pending": c.pending,
            "avg_lead_days": float(np.mean(lead)) if lead else None,
            "median_lead_days": float(np.median(lead)) if lead else None,
            **{f"actions_{t}": c.actions[t] for t in TIERS},
            "reviews_requested": c.reviews["requested"],
            "reviews_approved": c.reviews["approved"],
            "reviews_rejected": c.reviews["rejected"],
            "reviews_expired": c.reviews["expired"],
            "reviews_pending": len(self.pending),
            "in_service_acted": sum(1 for d in self.acted if d not in self.resolved),
        }

    def finalize(self) -> list[dict]:
        """After the last day, resolve the actions still inside their outcome horizon from
        the known failure dates (`outcome_known_until`, which may run past the window):

        - the drive fails within the horizon, by `outcome_known_until`: **prevented**;
        - the horizon ends by `outcome_known_until` with no failure: **false alarm**;
        - otherwise the outcome is not known yet: **outcome_pending** (neither a hit nor a
          false alarm; its action cost has been paid).

        The events are dated the last replay day and marked `after_window`."""
        if not self.history:
            return []
        last = self.history[-1].date
        known = max(self.settings.outcome_known_until or last, last)
        horizon = self.settings.outcome_days
        events = []
        for drive_id, (acted_on, tier) in self.acted.items():
            if drive_id in self.resolved:
                continue
            self.resolved.add(drive_id)
            failed = self.failure_date.get(drive_id)
            ends = acted_on + dt.timedelta(days=horizon)
            if failed is not None and failed <= known and failed <= ends:
                lead = (failed - acted_on).days
                self.counters.prevented += 1
                self.counters.lead_days.append(lead)
                self._set_state(drive_id, "prevented")
                events.append(
                    self._event(
                        last,
                        "prevented",
                        drive_id,
                        tier=tier,
                        lead_days=lead,
                        after_window=True,
                        detail=f"fails {failed:%b %d}, after the replay window; data already "
                        f"moved off ({tier} on {acted_on:%b %d})",
                    )
                )
            elif ends <= known:
                self.counters.false_alarm += 1
                self._set_state(drive_id, "false_alarm")
                events.append(
                    self._event(
                        last,
                        "false_alarm",
                        drive_id,
                        tier=tier,
                        after_window=True,
                        detail=f"no failure within {horizon} days of the {tier} on "
                        f"{acted_on:%b %d} (known from data after the window)",
                    )
                )
            else:
                self.counters.pending += 1
                events.append(
                    self._event(
                        last,
                        "outcome_pending",
                        drive_id,
                        tier=tier,
                        after_window=True,
                        detail=f"{tier} on {acted_on:%b %d}: no failure by {known:%b %d}; its "
                        f"{horizon}-day outcome is not in the data yet",
                    )
                )
        self.history[-1].events.extend(events)
        h = self.history[-1].kpis
        h.update(self._kpis(last, fleet=h["fleet"], above=h["above"], deferred=h["deferred"]))
        return events


def events_frame(results: list[DayResult]) -> pl.DataFrame:
    rows = [e for r in results for e in r.events]
    schema = {
        "date": pl.Date,
        "kind": pl.String,
        "drive_id": pl.String,
        "drive_idx": pl.Int32,
        "tier": pl.String,
        "p_fail": pl.Float64,
        "lead_days": pl.Int32,
        "rules": pl.String,
        "detail": pl.String,
        "drive_model": pl.String,
        "capacity_gb": pl.Float64,
        "datacenter": pl.String,
        "vault": pl.String,
        "pod": pl.Int32,
        "after_window": pl.Boolean,
        "review_id": pl.String,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    frame = pl.DataFrame(rows, schema_overrides=schema, infer_schema_length=None, strict=False)
    for name, dtype in schema.items():
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=dtype).alias(name))
    return frame.select(list(schema)).with_columns(pl.col("after_window").fill_null(False))


def kpis_frame(results: list[DayResult]) -> pl.DataFrame:
    return pl.DataFrame([r.kpis for r in results], infer_schema_length=None)


def cost_timeline(
    events: pl.DataFrame,
    dates: list[dt.date],
    *,
    failure_cost: float,
    p_save: float,
    action_cost: dict[str, float],
) -> pl.DataFrame:
    """Cumulative cost per day, reactive against the agent, from the event log.

    Reactive: every failure costs `failure_cost`. Agent: each action costs its tier's
    `action_cost` when taken; a failure the agent prevented costs
    `(1 - p_save) * failure_cost`; a warned, surprise or late failure costs `failure_cost`.
    So a prevented failure is worth `p_save * failure_cost - action_cost` and a false
    alarm costs its action, as in src/models/threshold.py `cost_ratios_from_costs`.
    Events marked `after_window` are dated the last day."""
    frame = pl.DataFrame({"date": dates}, schema={"date": pl.Date})
    ev = events.select("date", "kind", "tier")
    action_kinds = list(TIERS)
    acts = (
        ev.filter(pl.col("kind").is_in(action_kinds))
        .with_columns(
            pl.col("kind")
            .replace_strict(action_cost, default=0.0, return_dtype=pl.Float64)
            .alias("cost")
        )
        .group_by("date")
        .agg(pl.col("cost").sum().alias("action_cost"))
    )
    fails = (
        ev.filter(pl.col("kind").is_in(list(FAILURE_KINDS)))
        .with_columns(
            pl.when(pl.col("kind") == "prevented")
            .then((1 - p_save) * failure_cost)
            .otherwise(failure_cost)
            .alias("failure_cost_agent"),
            pl.lit(failure_cost).alias("failure_cost_reactive"),
        )
        .group_by("date")
        .agg(pl.col("failure_cost_agent").sum(), pl.col("failure_cost_reactive").sum())
    )
    out = (
        frame.join(acts, on="date", how="left")
        .join(fails, on="date", how="left")
        .fill_null(0.0)
        .sort("date")
        .with_columns(
            pl.col("failure_cost_reactive").cum_sum().alias("reactive"),
            (pl.col("action_cost") + pl.col("failure_cost_agent")).cum_sum().alias("agent"),
        )
        .with_columns((pl.col("reactive") - pl.col("agent")).alias("savings"))
    )
    return out
