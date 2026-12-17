import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ballbuddy.ingestion import datasets
from ballbuddy.ingestion.runner import Ingestion, migrate, seal_plan
from ballbuddy.ingestion.storage import LocalStore, encode
from scripts import nba_holdout_capture as capture


class HoldoutCaptureTests(unittest.TestCase):
    def test_schedule_window_reuse_and_fresh_full_game_scope(self):
        game_id = "0022609991"

        def game(gid, tip, status=3, **extra):
            return dict(gameId=gid, gameDateTimeUTC=tip, gameStatus=status,
                        homeTeam={"teamId": 1, "score": 193},
                        awayTeam={"teamId": 2, "score": 181}, **extra)

        schedule = {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [
            game(game_id, "2026-12-10T00:00:00Z", finalAt="2026-12-10T02:14:00Z"),
            game("0022609992", "2026-12-09T23:55:00Z"),
            game("0062609993", "2026-12-10T00:30:00Z"),
            game("0022609994", "2026-12-10T10:30:00Z", status=1),
            game("0022609995", "2026-12-10T00:30:00Z", finalAt="2026-12-11T00:00:00Z"),
        ]}]}}
        response_status = 200
        calls = []
        clock = datetime(2026, 12, 10, 2, 20, tzinfo=UTC).timestamp()

        def fetch(task):
            nonlocal clock
            calls.append((task["dataset"], task["endpoint"], task["params"], task["credits"]))
            clock += 1
            if task["dataset"] == "games":
                return response_status, {}, encode(schedule) if response_status == 200 else b"unavailable"
            key = {"teams": "boxScoreTraditional", "advanced": "boxScoreAdvanced"}[task["dataset"]]

            def team(tid):
                return {"teamId": tid, "statistics": {"minutes": "240:00"},
                        "players": [{"personId": tid + 10, "statistics": {"minutes": "45:00"}}]}

            return 200, {}, encode({key: {"gameId": game_id, "homeTeam": team(1), "awayTeam": team(2)}})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalStore(root / "catalog")
            migrate(store.d1)
            runner = Ingestion(store, now=lambda: clock)
            state = root / "holdout"

            def tick(*, force=False):
                return capture.main(state, force, runner=runner, fetch=fetch)

            self.assertEqual(tick()["schedule"]["status"], "waiting_for_window")
            self.assertEqual(calls, [])

            # A standard, already-published schedule keeps its actual receipt; force doesn't re-fetch it.
            external = seal_plan(datasets.plan("nba", "games", "2026-27", "2026-27",
                                              vintage=datetime.fromtimestamp(clock, UTC)), "nba")
            run = runner.apply(external, max_calls=1, max_credits=0)
            self.assertEqual(runner.work("nba", run, fetch=fetch)["status"], "complete")
            first = tick(force=True)
            self.assertEqual(first["schedule"]["status"], "reused", first)
            self.assertEqual(first["boxes"]["status"], "complete", first)
            self.assertCountEqual(calls, [
                ("games", datasets.NBA_SCHEDULE, {"LeagueID": "00", "Season": "2026-27"}, 0),
                ("teams", datasets.NBA_BOX, dict(capture.FULL_GAME, GameID=game_id), 0),
                ("advanced", datasets.NBA_ADVANCED, dict(capture.FULL_GAME, GameID=game_id), 0),
            ])
            saved, = (state / "capture" / "plans").glob("boxes-*.json")
            game_pin, = json.loads(saved.read_bytes())["schedule"]
            self.assertEqual(game_pin["received_at"], "2026-12-10T02:20:01+00:00")
            self.assertEqual(game_pin["final_at"], "2026-12-10T02:14:00Z")
            self.assertNotIn("home_points", game_pin)
            status_file = state / "capture-status.json"
            self.assertEqual(json.loads(status_file.read_bytes()), first)
            self.assertNotIn(b"home_points", status_file.read_bytes())

            clock = datetime(2026, 12, 10, 10, tzinfo=UTC).timestamp()
            response_status = 503
            self.assertEqual(tick()["schedule"]["status"], "active")
            pending, = (state / "capture" / "pending").glob("schedule-*.json")
            original_plan = pending.read_bytes()
            clock += 3600
            owned = json.loads(original_plan)["id"]
            foreign = external["tasks"][0]["fingerprint"]
            runner.query("INSERT INTO ingestion_members VALUES (?,?)", (owned, foreign))
            self.assertEqual(tick()["status"], "blocked")
            self.assertEqual(len(calls), 4)
            runner.query("DELETE FROM ingestion_members WHERE run_id=? AND fingerprint=?", (owned, foreign))
            response_status = 200
            self.assertEqual(tick()["schedule"]["status"], "complete")
            self.assertEqual((state / "capture" / "plans" / pending.name).read_bytes(), original_plan)
            self.assertEqual(tick()["schedule"]["status"], "reused")
            self.assertEqual(len(calls), 5)  # One retry, one postgame publication, no repeat boxes.

            clock = datetime(2026, 12, 11, 10, tzinfo=UTC).timestamp()
            response_status = 403
            self.assertEqual(tick()["schedule"]["status"], "failed")
            self.assertEqual(tick()["schedule"]["status"], "unavailable_this_window")
            self.assertEqual(len(calls), 6)  # A terminal provider denial is not retried in the same window.
