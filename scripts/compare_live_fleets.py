"""Run the real agent for 30 days on the default fleet and on the realistic-failure fleets.

    uv run python scripts/compare_live_fleets.py                  # default fleet and draws 0-2
    uv run python scripts/compare_live_fleets.py --draws 1        # default fleet and draw 0
    uv run python scripts/compare_live_fleets.py --allow-gaps     # also accept broken records

The default fleet is rebuilt in its own folder here, so the console's copy is not touched.
Everything is written under data/live_simulation, which git ignores. Scores are kept, so a
second run is quick. To show a realistic fleet in the console, start it with
HPE_LIVE_SIM_ROOT set to the folder printed for that draw.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402

from src.live_sim import generate  # noqa: E402
from src.live_sim.recorded_failures import build_recorded_fleet, recorded_root  # noqa: E402
from src.live_sim.run import LiveRuns  # noqa: E402
from src.live_sim.run_scores import DayScores  # noqa: E402

EARLY_DAY = 3


def score(root: str, day: dt.date) -> None:
    os.environ["HPE_LIVE_SIM_ROOT"] = root
    DayScores()(day)


def run_agent(approve: bool) -> dict[str, Any]:
    """All 30 days. Either every waiting action is approved the day it is asked, or none is."""
    runs = LiveRuns(scores=DayScores())
    try:
        view = runs.start()
        while view["day"] < view["days"]:
            view = runs.step(view["run_id"], view["day"] + 1)
            for review in view["reviews"] if approve else []:
                view = runs.decide(
                    view["run_id"],
                    drive_id=review["drive"],
                    requested_on=dt.date.fromisoformat(review["requested_on"]),
                    approved=True,
                    operator_id="compare-script",
                )
        return view["results"]
    finally:
        runs.close()


def flagged(scores: pl.DataFrame, truth: dict[str, dt.date], warn: float) -> dict[str, int]:
    """Failing drives at or above the warn line, and healthy drives that ever were.

    A flag only counts before the drive's failure date."""
    failures = pl.DataFrame(
        {"drive_id": list(truth), "failure_date": list(truth.values())},
        schema={"drive_id": pl.String, "failure_date": pl.Date},
    )
    high = scores.filter(pl.col("p_fail") >= warn).join(failures, on="drive_id", how="left")
    hit = high.filter(pl.col("date") < pl.col("failure_date"))
    healthy = high.filter(pl.col("failure_date").is_null())
    early = generate.ANCHOR + dt.timedelta(days=EARLY_DAY)
    return {
        "failing_drives": len(truth),
        "flagged_day_3": hit.filter(pl.col("date") == early)["drive_id"].n_unique(),
        "flagged_before_failure": hit["drive_id"].n_unique(),
        "healthy_ever_flagged": healthy["drive_id"].n_unique(),
    }


def measure(name: str, root: str) -> dict[str, Any]:
    from src.live_sim.run import _thresholds

    os.environ["HPE_LIVE_SIM_ROOT"] = root
    saved = DayScores()
    scores = pl.concat(
        [
            saved(day).select("drive_id", pl.col("date").cast(pl.Date), "p_fail")
            for day in generate.simulated_days()
        ]
    )
    truth = {
        row["drive_id"]: dt.date.fromisoformat(row["failure_date"])
        for row in generate.read_hidden_truth()
    }
    approved, unanswered = run_agent(True), run_agent(False)
    return {
        "fleet": name,
        **flagged(scores, truth, _thresholds()[0]["warn"]),
        "prevented_all_approved": approved["prevented"],
        "prevented_none_answered": unanswered["prevented"],
        "healthy_drives_acted_on": approved["acted_outcome_unknown"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--draws", type=int, default=3, help="how many realistic fleets to build")
    p.add_argument("--allow-gaps", action="store_true", help="accept records with missing days")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()

    roots = {"default": generate.REPO_ROOT / "data" / "live_simulation" / "compare_default"}
    if generate.read_meta(roots["default"] / "fleet") is None:
        generate.build_fleet(roots["default"] / "fleet")
    for draw in range(a.draws):
        root = recorded_root(draw, a.allow_gaps)
        if generate.read_meta(root / "fleet") is None:
            build_recorded_fleet(root, draw=draw, allow_gaps=a.allow_gaps)
        roots[f"realistic draw {draw}"] = root
        print(f"draw {draw}: {root}")

    # Each worker is one process, so the libraries inside it should not start more threads.
    os.environ.update(POLARS_MAX_THREADS="1", OMP_NUM_THREADS="1")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=context) as pool:
        days = generate.simulated_days()
        jobs = [pool.submit(score, str(root), day) for root in roots.values() for day in days]
        for job in jobs:
            job.result()
        rows = list(pool.map(measure, roots, map(str, roots.values())))
    out = generate.REPO_ROOT / "data" / "live_simulation" / (
        "comparison_gaps.json" if a.allow_gaps else "comparison.json"
    )
    out.write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(json.dumps(row))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
