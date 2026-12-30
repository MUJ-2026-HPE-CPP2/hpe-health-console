"""Run the live simulation through the real agent from the terminal.

    uv run python scripts/run_live_agent.py               # a new run, all 30 days
    uv run python scripts/run_live_agent.py --days 10     # stop after day 10
    uv run python scripts/run_live_agent.py --run <id>    # continue a run

A day the live page has not scored is scored here with the frozen model (a few seconds
a day). Those scores are kept with the run only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dashboards.web_api.frozen_score import score_day  # noqa: E402
from src.live_sim import generate  # noqa: E402
from src.live_sim.run import LiveRuns, fleet_scores  # noqa: E402


def scores(day: dt.date) -> pl.DataFrame:
    saved = fleet_scores(day)
    if saved is not None:
        return saved
    return score_day(day, history_root=generate.fleet_dir() / "history", include_recorded=False)[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", help="continue this run instead of starting one")
    p.add_argument("--days", type=int, default=generate.HORIZON_DAYS, help="stop after this day")
    a = p.parse_args()
    if generate.read_meta() is None:
        print("Building the one-site fleet...")
        generate.build_fleet()
    runs = LiveRuns(scores=scores)
    try:
        view = runs.view(a.run) if a.run else runs.start()
        print(f"run {view['run_id']}, {view['day']} of {view['days']} days done")
        while view["day"] < min(a.days, view["days"]):
            before = len(view["events"])
            view = runs.step(view["run_id"], view["day"] + 1)
            print(f"day {view['day']:2} {view['date']}")
            for e in view["events"][before:]:
                print(f"    {e['drive']:16} {e['kind']:16} {e['detail']}")
        print(f"results so far: {view['results']}")
        print(f"waiting for approval: {len(view['reviews'])}")
    finally:
        runs.close()


if __name__ == "__main__":
    main()
