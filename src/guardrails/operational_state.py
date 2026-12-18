"""Operational state for the guardrail counters (docs/design_goal.md section 14):
active drains and actions in the last hour.

Three backends implement `OperationalState`:

- `InMemoryOperationalState` (this module): one process; batch runs, tests and the
  replay demo, which want counters that start empty and die with the run.
- `SqliteOperationalState` (`src/guardrails/sqlite_operational_state.py`): the
  durable default for the running service. Shared by every process on one host
  through one file, and it survives a restart.
- `RedisOperationalState` (`src/guardrails/redis_operational_state.py`): shared
  across hosts.

`reserve` is the call that matters: it checks the drain limit and records the
action as one atomic step, so two callers cannot both take the last drain slot.
Reading the counts and then calling `record_action` is check-then-act and races.

A drain is a lease. It ends at `complete_drain` or, when `drain_lease_hours` is
set, when the lease runs out, so a drain whose completion is never reported does
not hold its slot for ever.
"""

from __future__ import annotations

import datetime as dt
import threading
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from data_contracts.schemas import ActionTier


@dataclass(frozen=True)
class Reservation:
    """The result of `reserve`. The counts are the ones seen inside the atomic
    step, before this action was recorded; the guardrail engine re-runs on them
    when they differ from the counts it was first given."""

    ok: bool
    concurrent_drains: int
    actions_in_last_hour: int


@runtime_checkable
class OperationalState(Protocol):
    def concurrent_drains(self, *, now: dt.datetime | None = None) -> int: ...

    def actions_in_last_hour(self, *, now: dt.datetime | None = None) -> int: ...

    def record_action(
        self, action_id: str, proposed_action: ActionTier, *, now: dt.datetime | None = None
    ) -> None: ...

    def reserve(
        self,
        action_id: str,
        proposed_action: ActionTier,
        *,
        max_concurrent_drains: int,
        now: dt.datetime | None = None,
    ) -> Reservation: ...

    def release(self, action_id: str) -> None: ...

    def complete_drain(self, action_id: str) -> None: ...

    def prune(self, *, now: dt.datetime | None = None) -> int: ...


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


@dataclass
class InMemoryOperationalState:
    """Counters in this process only. `drain_lease_hours=None` (the default) keeps
    a drain until `complete_drain`, which the replay demo relies on.

    `_active_drains` and `_action_timestamps` are read and changed directly by
    `src/simulator/replay.py` (`SimClockOperationalState`), so they keep their
    names and types; `reserve` goes through the public methods so a subclass's
    overrides of `actions_in_last_hour` and `record_action` still apply."""

    _active_drains: set[str] = field(default_factory=set)
    _action_timestamps: list[dt.datetime] = field(default_factory=list)
    drain_lease_hours: float | None = None
    _drain_started: dict[str, dt.datetime] = field(default_factory=dict)
    _action_ids: dict[str, dt.datetime] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def _prune_drains(self, now: dt.datetime) -> int:
        if self.drain_lease_hours is None:
            return 0
        cutoff = now - dt.timedelta(hours=self.drain_lease_hours)
        expired = [
            action_id
            for action_id in self._active_drains
            if self._drain_started.get(action_id, now) < cutoff
        ]
        for action_id in expired:
            self._active_drains.discard(action_id)
            self._drain_started.pop(action_id, None)
        return len(expired)

    def concurrent_drains(self, *, now: dt.datetime | None = None) -> int:
        with self._lock:
            self._prune_drains(now or _utcnow())
            return len(self._active_drains)

    def actions_in_last_hour(self, *, now: dt.datetime | None = None) -> int:
        with self._lock:
            now = now or _utcnow()
            cutoff = now - dt.timedelta(hours=1)
            self._action_timestamps = [t for t in self._action_timestamps if t >= cutoff]
            return len(self._action_timestamps)

    def record_action(
        self, action_id: str, proposed_action: ActionTier, *, now: dt.datetime | None = None
    ) -> None:
        with self._lock:
            now = now or _utcnow()
            self._action_timestamps.append(now)
            self._action_ids[action_id] = now
            if proposed_action == ActionTier.DRAIN:
                self._active_drains.add(action_id)
                self._drain_started[action_id] = now

    def reserve(
        self,
        action_id: str,
        proposed_action: ActionTier,
        *,
        max_concurrent_drains: int,
        now: dt.datetime | None = None,
    ) -> Reservation:
        with self._lock:
            drains = self.concurrent_drains(now=now)
            actions = self.actions_in_last_hour(now=now)
            ok = not (proposed_action == ActionTier.DRAIN and drains >= max_concurrent_drains)
            if ok:
                self.record_action(action_id, proposed_action, now=now)
            return Reservation(ok=ok, concurrent_drains=drains, actions_in_last_hour=actions)

    def release(self, action_id: str) -> None:
        """Undo a reservation for an action that will not run (rejected, expired):
        frees its drain slot and its place in the hourly count."""
        with self._lock:
            self._active_drains.discard(action_id)
            self._drain_started.pop(action_id, None)
            recorded_at = self._action_ids.pop(action_id, None)
            if recorded_at is not None and recorded_at in self._action_timestamps:
                self._action_timestamps.remove(recorded_at)

    def complete_drain(self, action_id: str) -> None:
        with self._lock:
            self._active_drains.discard(action_id)
            self._drain_started.pop(action_id, None)

    def prune(self, *, now: dt.datetime | None = None) -> int:
        """Drop expired drain leases and hour-old action records; returns how many
        drain leases expired."""
        with self._lock:
            now = now or _utcnow()
            self.actions_in_last_hour(now=now)
            cutoff = now - dt.timedelta(hours=1)
            self._action_ids = {k: v for k, v in self._action_ids.items() if v >= cutoff}
            return self._prune_drains(now)
