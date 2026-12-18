"""Redis-backed operational state (docs/design_goal.md section 14;
docs/project_plan.md: "Fleet-state cache | Redis | Live fleet state;
guardrail counters; cooldowns; active-action tracking"). Implements
`OperationalState` (`src/guardrails/operational_state.py`) for counters shared
across hosts; on one host the SQLite backend does the same without a server.

Both counters are sorted sets: actions scored by when they were recorded, drains
scored by when their lease expires. `reserve` is one Lua script, which Redis runs
atomically, so the drain-limit check and the record cannot interleave with
another caller's.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Protocol, cast

from data_contracts.schemas import ActionTier
from src.guardrails.operational_state import Reservation
from src.guardrails.sqlite_operational_state import DEFAULT_DRAIN_LEASE_HOURS

DRAIN_LEASES_KEY = "guardrails:drain_leases"
ACTION_TIMESTAMPS_KEY = "guardrails:action_timestamps"

# KEYS: actions, drain leases. ARGV: now, max drains, is_drain (1/0), action id,
# lease seconds. Returns {ok, drains, actions_in_last_hour}, counts before the record.
_RESERVE_SCRIPT = """
local now = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', '(' .. (now - 3600))
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now)
local actions = redis.call('ZCARD', KEYS[1])
local drains = redis.call('ZCARD', KEYS[2])
local is_drain = ARGV[3] == '1'
if is_drain and drains >= tonumber(ARGV[2]) then
  return {0, drains, actions}
end
redis.call('ZADD', KEYS[1], now, ARGV[4])
if is_drain then
  redis.call('ZADD', KEYS[2], now + tonumber(ARGV[5]), ARGV[4])
end
return {1, drains, actions}
"""


class RedisLike(Protocol):
    """The subset of the `redis.Redis` client this module needs."""

    def zadd(self, name: str, mapping: dict[str, float]) -> int: ...
    def zrem(self, name: str, *values: str) -> int: ...
    def zremrangebyscore(self, name: str, min: float | str, max: float | str) -> int: ...
    def zcard(self, name: str) -> int: ...
    def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


def _ts(now: dt.datetime | None) -> float:
    return (now or dt.datetime.now(dt.UTC)).timestamp()


class RedisOperationalState:
    def __init__(
        self,
        redis_url: str | None = None,
        *,
        client: RedisLike | None = None,
        drain_lease_hours: float = DEFAULT_DRAIN_LEASE_HOURS,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            if redis_url is None:
                raise ValueError("redis_url is required when no client is provided")
            import redis

            self._client = cast(RedisLike, redis.Redis.from_url(redis_url, decode_responses=True))
        self.drain_lease_hours = drain_lease_hours

    def concurrent_drains(self, *, now: dt.datetime | None = None) -> int:
        self._client.zremrangebyscore(DRAIN_LEASES_KEY, "-inf", _ts(now))
        return int(self._client.zcard(DRAIN_LEASES_KEY))

    def actions_in_last_hour(self, *, now: dt.datetime | None = None) -> int:
        self._client.zremrangebyscore(ACTION_TIMESTAMPS_KEY, "-inf", f"({_ts(now) - 3600.0}")
        return int(self._client.zcard(ACTION_TIMESTAMPS_KEY))

    def record_action(
        self, action_id: str, proposed_action: ActionTier, *, now: dt.datetime | None = None
    ) -> None:
        ts = _ts(now)
        # Members are action ids, so two actions in the same instant stay distinct.
        self._client.zadd(ACTION_TIMESTAMPS_KEY, {action_id: ts})
        if proposed_action == ActionTier.DRAIN:
            self._client.zadd(DRAIN_LEASES_KEY, {action_id: ts + self.drain_lease_hours * 3600.0})

    def reserve(
        self,
        action_id: str,
        proposed_action: ActionTier,
        *,
        max_concurrent_drains: int,
        now: dt.datetime | None = None,
    ) -> Reservation:
        ok, drains, actions = self._client.eval(
            _RESERVE_SCRIPT,
            2,
            ACTION_TIMESTAMPS_KEY,
            DRAIN_LEASES_KEY,
            repr(_ts(now)),
            str(max_concurrent_drains),
            "1" if proposed_action == ActionTier.DRAIN else "0",
            action_id,
            repr(self.drain_lease_hours * 3600.0),
        )
        return Reservation(
            ok=bool(int(ok)), concurrent_drains=int(drains), actions_in_last_hour=int(actions)
        )

    def release(self, action_id: str) -> None:
        self._client.zrem(ACTION_TIMESTAMPS_KEY, action_id)
        self._client.zrem(DRAIN_LEASES_KEY, action_id)

    def complete_drain(self, action_id: str) -> None:
        self._client.zrem(DRAIN_LEASES_KEY, action_id)

    def prune(self, *, now: dt.datetime | None = None) -> int:
        ts = _ts(now)
        self._client.zremrangebyscore(ACTION_TIMESTAMPS_KEY, "-inf", f"({ts - 3600.0}")
        return int(self._client.zremrangebyscore(DRAIN_LEASES_KEY, "-inf", ts))
