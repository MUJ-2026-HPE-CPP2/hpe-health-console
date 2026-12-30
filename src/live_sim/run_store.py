"""The saved record of live agent runs: a small append-only SQLite log.

One row in ``runs`` per run and one row in ``entries`` per thing that happened to it:
a day stepped, or a person's decision. Nothing else about a run's progress is saved.
``src/live_sim/run.py`` rebuilds the full state by repeating the entries in order.

``digest`` is a fingerprint of the engine's state after the entry. A rebuild compares
it at every entry, so a run that no longer replays the same way is refused instead of
continuing from a different state.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    digest TEXT NOT NULL,
    at TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""


class LogConflict(Exception):
    """Another writer already saved this position in the run's log."""


class RunStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # One short connection per call: requests arrive on different threads.
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            with conn:  # commits, or rolls back if the block raises
                yield conn
        finally:
            conn.close()

    def create(self, run_id: str, settings: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?)", (run_id, _now(), json.dumps(settings))
            )

    def settings(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT settings FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def runs(self) -> list[dict[str, Any]]:
        """Newest first, with how many days each has completed."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT r.run_id, r.created_at, "
                "(SELECT COUNT(*) FROM entries e WHERE e.run_id = r.run_id AND e.kind = 'step') "
                "FROM runs r ORDER BY r.created_at DESC, r.rowid DESC"
            ).fetchall()
        return [{"run_id": r[0], "created_at": r[1], "days_done": r[2]} for r in rows]

    def length(self, run_id: str) -> int:
        with self._connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM entries WHERE run_id = ?", (run_id,)
            ).fetchone()[0]

    def entries(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, kind, payload, digest FROM entries WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        return [
            {"seq": r[0], "kind": r[1], "payload": json.loads(r[2]), "digest": r[3]} for r in rows
        ]

    def append(
        self, run_id: str, seq: int, kind: str, payload: dict[str, Any], digest: str
    ) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, seq, kind, json.dumps(payload), digest, _now()),
                )
        except sqlite3.IntegrityError as exc:
            raise LogConflict(f"run {run_id} already has entry {seq}") from exc


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()
