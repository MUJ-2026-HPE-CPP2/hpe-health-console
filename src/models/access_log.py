"""Append-only record of every computation on the test split.

Reporting test metrics for many model variants inflates the apparent result:
each look is another comparison. Logging every look makes the number of
comparisons a fact, so a reported gain can be discounted for it. Entries are
only appended, never rewritten.

Each entry has a kind:

- `selection`: a look that could influence a modelling choice (the default).
- `demo`: a demonstration that reads test data but chooses nothing (the Q3
  replay and its live page). Counted separately so the selection count keeps
  its meaning.
- `confirmatory`: the single pre-registered look at a fresh period.

Entries written before kinds existed carry no `kind` field; `classify_access`
assigns one when the log is read, so the history is never rewritten. The demo
callers are recognised by name (a `demo_replay*` variant, a `*_demo` run id)
even when an entry says `selection`: that is the default, written by any caller
that did not choose a kind, so it does not show that the look chose anything.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast, get_args

DEFAULT_LOG = Path("data/audit/test_access_log.jsonl")

AccessKind = Literal["selection", "demo", "confirmatory"]
ACCESS_KINDS: tuple[AccessKind, ...] = get_args(AccessKind)

# Demo callers, recognised by name: `demo_replay`, `demo_replay_live`,
# `demo_replay_scores`, and point-in-time runs labelled `..._demo`.
DEMO_VARIANT_PREFIX = "demo_replay"
DEMO_RUN_SUFFIX = "_demo"


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def record_test_access(
    variant: str,
    purpose: str,
    *,
    kind: AccessKind = "selection",
    log_path: Path = DEFAULT_LOG,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Appends one line describing a test-split computation and returns it."""
    if kind not in ACCESS_KINDS:
        raise ValueError(f"kind must be one of {ACCESS_KINDS}, got {kind!r}")
    entry: dict[str, Any] = {
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "variant": variant,
        "purpose": purpose,
        "git_sha": _git_sha(),
        **(extra or {}),
        "kind": kind,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def record_demo_access(
    variant: str,
    purpose: str,
    *,
    log_path: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`record_test_access` with `kind="demo"`, for runs that read test data to show it."""
    kwargs: dict[str, Any] = {} if log_path is None else {"log_path": log_path}
    return record_test_access(variant, purpose, kind="demo", extra=extra, **kwargs)


def classify_access(entry: Mapping[str, Any]) -> AccessKind:
    """The kind of one log entry. An explicit `demo` or `confirmatory` stands; otherwise
    (no kind, or the default `selection`) a demo caller's name makes it `demo`."""
    kind = entry.get("kind")
    if kind in ("demo", "confirmatory"):
        return cast(AccessKind, kind)
    if str(entry.get("variant") or "").startswith(DEMO_VARIANT_PREFIX):
        return "demo"
    if str(entry.get("run_id") or "").endswith(DEMO_RUN_SUFFIX):
        return "demo"
    return "selection"


def read_test_accesses(log_path: Path = DEFAULT_LOG) -> list[dict[str, Any]]:
    """Every entry of the log, in order; an empty list when no log exists."""
    if not log_path.exists():
        return []
    with log_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def count_test_accesses(
    log_path: Path = DEFAULT_LOG,
    *,
    kind: AccessKind | None = None,
    period: str | None = None,
) -> int:
    """Number of recorded test-split computations; 0 when no log exists.

    With no filter every line counts, as before kinds existed. `kind` counts one kind
    (see `classify_access`); `period` counts entries whose `period` field matches."""
    if kind is None and period is None:
        if not log_path.exists():
            return 0
        with log_path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    return sum(
        1
        for entry in read_test_accesses(log_path)
        if (kind is None or classify_access(entry) == kind)
        and (period is None or entry.get("period") == period)
    )


def summarize_test_accesses(log_path: Path = DEFAULT_LOG) -> dict[str, Any]:
    """Totals by kind and period, and the first and last timestamps."""
    entries = read_test_accesses(log_path)
    by_kind = Counter(classify_access(entry) for entry in entries)
    by_period = Counter(str(entry["period"]) for entry in entries if entry.get("period"))
    timestamps = [str(entry["timestamp"]) for entry in entries if entry.get("timestamp")]
    return {
        "total": len(entries),
        "by_kind": {kind: by_kind.get(kind, 0) for kind in ACCESS_KINDS},
        "by_period": dict(sorted(by_period.items())),
        "first": min(timestamps) if timestamps else None,
        "last": max(timestamps) if timestamps else None,
    }
