"""A live run remembers its actions, survives a restart, and never shows the answers.

The fleet here is 40 made-up drives over 8 days, so no model or recorded data is needed.
The agent, the safety rules and the fleet simulator are the real ones.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import polars as pl
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.live_sim import generate
from src.live_sim.run import Conflict, Diverged, LiveRuns, NotFound, NotReady, state_digest
from src.live_sim.run_api import build_router
from src.live_sim.run_scores import DayScores

DAYS = 8
D = [f"D{n:02d}" for n in range(40)]
DAY1 = dt.date(2026, 10, 1)
# Two drives reach the retire tier on day 1, and one reaches the move-data tier. A person
# must approve all three. Stopping writes and watching are automatic.
DRAIN, WAITING, CORDON, WATCH, MIGRATE = D[0], D[1], D[2], D[3], D[4]
SCORE = {DRAIN: 0.999, WAITING: 0.998, CORDON: 0.97, WATCH: 0.93, MIGRATE: 0.99}
FAILS = {CORDON: "2026-10-05", D[9]: "2026-10-06"}  # D09 never scores high
PROTECTIVE = ("cordon", "migrate", "drain")


def build_world(root: Path, failures: dict[str, str]) -> None:
    fleet = root / "fleet"
    (fleet / "scored").mkdir(parents=True)
    (fleet / "meta.json").write_text(
        json.dumps(
            {
                "version": generate.VERSION,
                "site": "sac0",
                "racks": [{"rack": 1, "vault": "1", "drives": D}],
            }
        )
    )
    (fleet / "hidden_truth.json").write_text(
        json.dumps({"drives": [{"drive_id": d, "failure_date": f} for d, f in failures.items()]})
    )
    pl.DataFrame(
        {
            "drive_idx": range(40),
            "drive_id": D,
            "datacenter": ["sac0"] * 40,
            "vault": ["1"] * 40,
            "pod": [n % 20 for n in range(40)],
            "slot": [n // 20 for n in range(40)],
            "row": [0] * 40,
            "col": [0] * 40,
            "drive_model": ["M"] * 40,
            "capacity_gb": [8000.0] * 40,
            "failure_date": [None] * 40,
            "first_seen_date": [dt.date(2025, 1, 1)] * 40,
        },
        schema_overrides={"pod": pl.Int32, "slot": pl.Int32, "failure_date": pl.Date},
    ).write_parquet(root / "catalog.parquet")
    for n in range(DAYS):
        day = DAY1 + dt.timedelta(days=n)
        alive = [d for d in D if day < dt.date.fromisoformat(failures.get(d, "2027-01-01"))]
        folder = fleet / "history" / f"date={day}"
        folder.mkdir(parents=True)
        pl.DataFrame({"drive_id": alive}).write_parquet(folder / "drives.parquet")
        pl.DataFrame(
            {
                "drive_id": alive,
                "date": [day] * len(alive),
                "p_fail": [SCORE.get(d, 0.1) for d in alive],
                "feature_confidence": [1.0] * len(alive),
                "stale_telemetry_flag": [False] * len(alive),
            }
        ).write_parquet(fleet / "scored" / f"date={day}.parquet")


class LiveRunCase(unittest.TestCase):
    def setUp(self) -> None:
        self.root = self.world(FAILS)
        self.runs = self.open()

    def world(self, failures: dict[str, str]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        build_world(root, failures)
        self.use(root)
        return root

    def use(self, root: Path) -> None:
        for patch in (
            mock.patch.dict(os.environ, {"HPE_LIVE_SIM_ROOT": str(root)}),
            mock.patch.object(generate, "DRIVES_PATH", root / "catalog.parquet"),
            mock.patch.object(generate, "HORIZON_DAYS", DAYS),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def open(self) -> LiveRuns:
        runs = LiveRuns()
        self.addCleanup(runs.close)
        return runs

    def advance(self, runs: LiveRuns, run_id: str, to: int) -> dict:
        view = runs.view(run_id)
        while view["day"] < to:
            view = runs.step(run_id, view["day"] + 1)
        return view

    def decide(self, runs: LiveRuns, run_id: str, approved: bool, **kw) -> dict:
        args = {"drive_id": WAITING, "requested_on": DAY1, "operator_id": "op", **kw}
        return runs.decide(run_id, approved=approved, **args)

    def digest(self, runs: LiveRuns, run_id: str) -> str:
        return state_digest(runs._get(run_id).engine)


class MemoryTests(LiveRunCase):
    def test_no_drive_gets_a_second_protective_action(self) -> None:
        run = self.runs.start()["run_id"]
        self.advance(self.runs, run, 2)
        self.decide(self.runs, run, True)
        view = self.advance(self.runs, run, DAYS)
        acted = [e["drive"] for e in view["events"] if e["kind"] in PROTECTIVE]
        self.assertEqual(sorted(acted), [WAITING, CORDON])
        self.assertEqual([e["drive"] for e in view["events"] if e["kind"] == "warn"], [WATCH])
        self.assertEqual(view["phase"], "done")

    def test_outcomes_follow_what_the_agent_did(self) -> None:
        run = self.runs.start()["run_id"]
        results = self.advance(self.runs, run, DAYS)["results"]
        self.assertEqual(results["prevented"], 1)
        self.assertEqual(results["not_prevented"], 1)
        self.assertEqual(results["failures"], 2)
        self.assertEqual(results["acted_outcome_unknown"], 0)


class RestartTests(LiveRunCase):
    def test_a_rebuilt_run_finishes_the_same_as_an_uninterrupted_one(self) -> None:
        for approved in (True, False):
            ends = []
            for restart in (False, True):
                runs = self.open()
                run = runs.start()["run_id"]
                self.advance(runs, run, 3)
                if restart:
                    runs.close()
                    runs = self.open()  # the review is still waiting after this
                    waiting = [r["drive"] for r in runs.view(run)["reviews"]]
                    self.assertEqual(waiting, [DRAIN, WAITING, MIGRATE])
                self.decide(runs, run, approved)
                if restart:
                    runs.close()
                    runs = self.open()
                view = self.advance(runs, run, DAYS)
                ends.append((self.digest(runs, run), view["events"], view["drives"]))
            self.assertEqual(ends[0], ends[1])

    def test_rescoring_a_day_on_the_page_does_not_change_a_run(self) -> None:
        run = self.runs.start()["run_id"]
        before = self.advance(self.runs, run, 3)
        for path in (self.root / "fleet" / "scored").glob("*.parquet"):
            path.unlink()
        self.runs.close()
        self.assertEqual(self.open().view(run)["events"], before["events"])

    def test_a_run_that_replays_differently_is_refused(self) -> None:
        run = self.runs.start()["run_id"]
        self.advance(self.runs, run, 2)
        self.runs.close()
        path = self.root / "runs" / run / "scores" / f"date={DAY1}.parquet"
        frame = pl.read_parquet(path)
        frame.with_columns(pl.lit(0.1).alias("p_fail")).write_parquet(path)
        with self.assertRaises(Diverged):
            self.open().view(run)

    def test_a_failed_save_leaves_the_run_at_the_saved_day(self) -> None:
        run = self.runs.start()["run_id"]
        self.advance(self.runs, run, 1)
        with mock.patch.object(self.runs.store, "append", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.runs.step(run, 2)
        self.assertEqual(self.runs.view(run)["day"], 1)
        self.assertEqual(self.runs.step(run, 2)["day"], 2)

    def test_a_second_process_sees_the_first_ones_progress(self) -> None:
        run = self.runs.start()["run_id"]
        other = self.open()
        self.advance(self.runs, run, 2)
        other.step(run, 3)
        self.assertEqual(self.runs.view(run)["day"], 3)
        self.assertEqual(self.digest(self.runs, run), self.digest(other, run))


class RepeatedRequestTests(LiveRunCase):
    def test_the_same_step_sent_many_times_runs_once(self) -> None:
        run = self.runs.start()["run_id"]
        with ThreadPoolExecutor(8) as pool:
            views = list(pool.map(lambda _: self.runs.step(run, 1), range(8)))
        self.assertEqual({v["day"] for v in views}, {1})
        self.assertEqual(self.runs.store.length(run), 1)
        with self.assertRaises(Conflict):
            self.runs.step(run, 3)

    def test_a_decision_counts_once_and_cannot_be_reversed(self) -> None:
        run = self.runs.start()["run_id"]
        self.advance(self.runs, run, 1)
        first = self.decide(self.runs, run, True)
        self.assertEqual(self.decide(self.runs, run, True)["events"], first["events"])
        self.assertEqual(self.runs.store.length(run), 2)
        with self.assertRaises(Conflict):
            self.decide(self.runs, run, False)
        with self.assertRaises(NotFound):
            self.decide(self.runs, run, True, drive_id=WATCH)

    def test_rejecting_leaves_the_drive_unchanged(self) -> None:
        run = self.runs.start()["run_id"]
        self.advance(self.runs, run, 1)
        self.decide(self.runs, run, False)
        view = self.advance(self.runs, run, DAYS)
        engine = self.runs._get(run).engine
        self.assertEqual(engine.sim.drives[WAITING].state.value, "HEALTHY")
        self.assertNotIn(WAITING, [e["drive"] for e in view["events"] if e["kind"] in PROTECTIVE])


class ApprovalTests(LiveRunCase):
    def test_only_disruptive_actions_wait_for_a_person(self) -> None:
        run = self.runs.start()["run_id"]
        view = self.advance(self.runs, run, 1)
        waiting = {r["drive"]: r["action"] for r in view["reviews"]}
        self.assertEqual(
            waiting, {DRAIN: "Retire drive", WAITING: "Retire drive", MIGRATE: "Move data"}
        )
        self.assertEqual([e["drive"] for e in view["events"] if e["kind"] in PROTECTIVE], [CORDON])
        fleet = self.runs._get(run).engine.sim.drives
        self.assertEqual({fleet[d].state.value for d in waiting}, {"HEALTHY"})
        self.decide(self.runs, run, True, drive_id=MIGRATE)
        self.assertEqual(self.runs._get(run).engine.sim.drives[MIGRATE].state.value, "MIGRATED")

    def test_a_drive_can_fail_while_it_waits(self) -> None:
        self.world({MIGRATE: "2026-10-03"})
        runs = self.open()
        run = runs.start()["run_id"]
        view = self.advance(runs, run, 3)
        self.assertIn(
            (MIGRATE, "review_expired"), [(e["drive"], e["kind"]) for e in view["events"]]
        )
        self.assertEqual(view["results"]["prevented"], 0)
        self.assertEqual(view["results"]["failed_while_waiting"], 1)
        with self.assertRaises(NotFound):
            self.decide(runs, run, True, drive_id=MIGRATE)

    def test_without_the_setting_the_engine_keeps_its_own_behaviour(self) -> None:
        """Off, only the action a guardrail stops (a second drain at once) waits."""
        with mock.patch("src.live_sim.run.APPROVAL_TIERS", ()):
            run = self.runs.start()["run_id"]
        view = self.advance(self.runs, run, 1)
        self.assertEqual(
            [(r["drive"], r["rules"]) for r in view["reviews"]], [(WAITING, ["HARD_MAX_DRAINS"])]
        )
        acted = {e["drive"] for e in view["events"] if e["kind"] in PROTECTIVE}
        self.assertEqual(acted, {DRAIN, CORDON, MIGRATE})


class HiddenAnswerTests(LiveRunCase):
    def test_future_failures_change_nothing_the_agent_or_the_page_sees(self) -> None:
        """The same scores with different future failures must look identical until the
        first failure happens. If a failure date leaked anywhere, the two would differ."""
        seen = []
        for failures in ({D[2]: "2026-10-05"}, {D[7]: "2026-10-06", D[3]: "2026-10-07"}):
            self.world(failures)
            runs = self.open()
            run = runs.start()["run_id"]
            engine = runs._get(run).engine
            invoke, read_by_agent = engine._invoke, []

            def spy(payload, thread_id, invoke=invoke, engine=engine, out=read_by_agent):
                out.append((engine._provider(), payload))
                return invoke(payload, thread_id)

            engine._invoke = spy
            view = self.advance(runs, run, 4)
            self.assertTrue(read_by_agent)
            seen.append((read_by_agent, {k: v for k, v in view.items() if k != "run_id"}))
        self.assertEqual(seen[0], seen[1])


class MissingScoreTests(LiveRunCase):
    def test_a_day_without_complete_scores_is_refused_and_can_be_retried(self) -> None:
        run = self.runs.start()["run_id"]
        path = self.root / "fleet" / "scored" / f"date={DAY1}.parquet"
        good = pl.read_parquet(path)
        no_value = pl.when(pl.col("drive_id") == DRAIN).then(None).otherwise(pl.col("p_fail"))
        for bad in (None, good.head(39), good.with_columns(no_value.alias("p_fail"))):
            path.unlink() if bad is None else bad.write_parquet(path)
            with self.assertRaises(NotReady):
                self.runs.step(run, 1)
            self.assertEqual(self.runs.view(run)["day"], 0)
        good.write_parquet(path)
        self.assertEqual(self.runs.step(run, 1)["day"], 1)


class ApiTests(LiveRunCase):
    def test_a_run_over_http(self) -> None:
        app = FastAPI()
        app.include_router(build_router(self.runs))
        http = TestClient(app)
        base = "/api/live-sim/runs"
        started = http.post(base)
        self.assertEqual(started.status_code, 201)
        url = f"{base}/{started.json()['run_id']}"
        self.assertEqual(http.post(f"{url}/step", json={"day": 2}).status_code, 409)
        view = http.post(f"{url}/step", json={"day": 1}).json()
        waiting = view["reviews"][1]
        self.assertEqual((waiting["drive"], waiting["action"]), (WAITING, "Retire drive"))
        self.assertEqual(waiting["rules"], ["OPERATOR_APPROVAL"])
        body = {"drive": WAITING, "requested_on": waiting["requested_on"], "operator": "op"}
        done = http.post(f"{url}/reviews", json={**body, "approved": True})
        self.assertNotIn(WAITING, [r["drive"] for r in done.json()["reviews"]])
        again = http.post(f"{url}/reviews", json={**body, "approved": False})
        self.assertEqual(again.status_code, 409)
        self.assertEqual(http.get(f"{base}/nope").status_code, 404)
        self.assertEqual(http.get(url).json()["day"], 1)
        self.assertEqual(http.get(base).json()[0]["days_done"], 1)


class DayScoresTests(LiveRunCase):
    def unscore(self, day: dt.date) -> pl.DataFrame:
        path = generate.fleet_dir() / "scored" / f"date={day}.parquet"
        frame = pl.read_parquet(path)
        path.unlink()
        return frame

    def test_a_missing_day_is_scored_once_and_not_added_to_the_live_page(self) -> None:
        frame = self.unscore(DAY1)
        with mock.patch("src.live_sim.run_scores.score_day", return_value=(frame, {})) as score:
            for _ in range(2):
                runs = LiveRuns(scores=DayScores())
                self.addCleanup(runs.close)
                view = runs.step(runs.start()["run_id"], 1)
                self.assertEqual(view["day"], 1)
        self.assertEqual(score.call_count, 1)
        self.assertFalse((generate.fleet_dir() / "scored" / f"date={DAY1}.parquet").exists())

    def test_a_rebuilt_fleet_is_scored_again(self) -> None:
        frame = self.unscore(DAY1)
        logs = generate.fleet_dir() / "history" / f"date={DAY1}" / "drives.parquet"
        with mock.patch("src.live_sim.run_scores.score_day", return_value=(frame, {})) as score:
            DayScores()(DAY1)
            pl.DataFrame({"drive_id": D[:5]}).write_parquet(logs)
            DayScores()(DAY1)
        self.assertEqual(score.call_count, 2)

    def test_a_failed_scoring_leaves_the_run_where_it_was(self) -> None:
        self.unscore(DAY1)
        runs = LiveRuns(scores=DayScores())
        self.addCleanup(runs.close)
        run = runs.start()["run_id"]
        with (
            mock.patch("src.live_sim.run_scores.score_day", side_effect=ValueError("no model")),
            self.assertLogs("src.live_sim.run_scores", "ERROR"),
            self.assertRaisesRegex(NotReady, "no model"),
        ):
            runs.step(run, 1)
        self.assertEqual(runs.view(run)["day"], 0)

    def test_a_run_can_be_read_while_another_day_is_scored(self) -> None:
        run = self.runs.start()["run_id"]
        seen = []

        def slow(day: dt.date) -> pl.DataFrame:
            with ThreadPoolExecutor(1) as pool:
                seen.append(pool.submit(self.runs.view, run).result(timeout=10)["day"])
            return pl.read_parquet(generate.fleet_dir() / "scored" / f"date={day}.parquet")

        self.runs.scores = slow
        self.assertEqual(self.runs.step(run, 1)["day"], 1)
        self.assertEqual(seen, [0])


if __name__ == "__main__":
    unittest.main()
