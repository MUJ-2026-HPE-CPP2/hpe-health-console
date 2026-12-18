"""Durable guardrail counters in one SQLite file (the default backend,
`configs/guardrails.yaml` `operational_state.backend: sqlite`).

Every process on the host that opens the same file (the API, the sweep, an agent
run) sees the same drains and hourly count, and both survive a restart.
`reserve` runs inside `BEGIN IMMEDIATE`, which takes SQLite's write lock before
reading, so the drain-limit check and the insert are one step across processes:
of N callers racing for the last slot, one gets it.

Drains are leases: each row has an expiry (`drain_lease_hours`), and expired rows
are ignored and pruned, so a drain whose completion is never reported frees its
slot. A connection is opened per call, so one instance is safe to share between
threads.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from data_contracts.schemas import ActionTier
from src.guardrails.operational_state import Reservation

DEFAULT_DRAIN_LEASE_HOURS = 4.0
BUSY_TIMEOUT_MS = 5000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    action_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    recorded_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS actions_recorded_at ON actions (recorded_at);
CREATE TABLE IF NOT EXISTS drain_leases (
    action_id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""


def _ts(now: dt.datetime | None) -> float:
    return (now or dt.datetime.now(dt.UTC)).timestamp()


class SqliteOperationalState:
    def __init__(
        self, path: str | Path, *, drain_lease_hours: float = DEFAULT_DRAIN_LEASE_HOURS
    ) -> None:
        if drain_lease_hours <= 0:
            raise ValueError("drain_lease_hours must be positive")
        self.path = Path(path)
        self.drain_lease_hours = drain_lease_hours
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: transactions are opened explicitly, so BEGIN
        # IMMEDIATE is not preceded by an implicit BEGIN.
        conn = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    @staticmethod
    def _drains(conn: sqlite3.Connection, now: float) -> int:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM drain_leases WHERE expires_at > ?", (now,)
            ).fetchone()[0]
        )

    @staticmethod
    def _actions(conn: sqlite3.Connection, now: float) -> int:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM actions WHERE recorded_at >= ?", (now - 3600.0,)
            ).fetchone()[0]
        )

    def _insert(
        self, conn: sqlite3.Connection, action_id: str, tier: ActionTier, now: float
    ) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO actions (action_id, tier, recorded_at) VALUES (?, ?, ?)",
            (action_id, tier.value, now),
        )
        if tier == ActionTier.DRAIN:
            conn.execute(
                "INSERT OR REPLACE INTO drain_leases (action_id, started_at, expires_at) "
                "VALUES (?, ?, ?)",
                (action_id, now, now + self.drain_lease_hours * 3600.0),
            )

    def concurrent_drains(self, *, now: dt.datetime | None = None) -> int:
        with self._connect() as conn:
            return self._drains(conn, _ts(now))

    def actions_in_last_hour(self, *, now: dt.datetime | None = None) -> int:
        with self._connect() as conn:
            return self._actions(conn, _ts(now))

    def record_action(
        self, action_id: str, proposed_action: ActionTier, *, now: dt.datetime | None = None
    ) -> None:
        with self._write() as conn:
            self._insert(conn, action_id, proposed_action, _ts(now))

    def reserve(
        self,
        action_id: str,
        proposed_action: ActionTier,
        *,
        max_concurrent_drains: int,
        now: dt.datetime | None = None,
    ) -> Reservation:
        ts = _ts(now)
        with self._write() as conn:
            drains = self._drains(conn, ts)
            actions = self._actions(conn, ts)
            ok = not (proposed_action == ActionTier.DRAIN and drains >= max_concurrent_drains)
            if ok:
                self._insert(conn, action_id, proposed_action, ts)
        return Reservation(ok=ok, concurrent_drains=drains, actions_in_last_hour=actions)

    def release(self, action_id: str) -> None:
        with self._write() as conn:
            conn.execute("DELETE FROM actions WHERE action_id = ?", (action_id,))
            conn.execute("DELETE FROM drain_leases WHERE action_id = ?", (action_id,))

    def complete_drain(self, action_id: str) -> None:
        with self._write() as conn:
            conn.execute("DELETE FROM drain_leases WHERE action_id = ?", (action_id,))

    def prune(self, *, now: dt.datetime | None = None) -> int:
        """Delete expired drain leases and action rows older than an hour; returns
        how many drain leases expired."""
        ts = _ts(now)
        with self._write() as conn:
            expired = conn.execute("DELETE FROM drain_leases WHERE expires_at <= ?", (ts,)).rowcount
            conn.execute("DELETE FROM actions WHERE recorded_at < ?", (ts - 3600.0,))
        return int(expired)
