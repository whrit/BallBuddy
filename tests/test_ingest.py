import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from ballbuddy.ingestion.catalog import manifests, read_rows
from ballbuddy.ingestion.runner import Ingestion, fingerprint, migrate, seal_plan
from ballbuddy.ingestion.storage import LocalStore, VerifiedCache, sha256


class FaultStore(LocalStore):
    failure: str | None = None

    def put(self, key, data):
        if self.failure and key.startswith(self.failure):
            raise IOError("injected object write failure")
        return super().put(key, data)


def task(hour="18"):
    return dict(
        provider="odds",
        league="nba",
        dataset="odds",
        season="2024-25",
        date="2024-11-15",
        endpoint="/v4/historical/sports/basketball_nba/odds",
        params=dict(
            date=f"2024-11-15T{hour}:00:00Z",
            regions="us",
            markets="h2h,spreads,totals",
            oddsFormat="decimal",
        ),
        credits=30,
    )


def empty(t):
    return (
        200,
        {"x-requests-last": "0", "x-requests-remaining": "120"},
        json.dumps({"timestamp": t["params"]["date"], "data": []}).encode(),
    )


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = FaultStore(self.tmp.name)
        migrate(self.store.d1)
        self.now = 1_732_000_000
        self.runner = Ingestion(self.store, now=lambda: self.now)

    def submit(self, *tasks, calls=None, credit=None, tag=None):
        plan = seal_plan({"tasks": list(tasks), "tag": tag}, "nba")
        return self.runner.apply(
            plan,
            max_calls=calls or plan["calls"],
            max_credits=credit or plan["credits"],
            approved=True,
        )

    def test_concurrent_claims_and_shared_historical_request(self):
        self.runner.set_quota("odds", self.now - 500, self.now + 1000, 60)
        first = self.submit(task(), tag="first")
        another = self.submit(task(), tag="second")
        with ThreadPoolExecutor(2) as pool:
            futures = [
                pool.submit(self.runner.work, "nba", run, fetch=empty)
                for run in (first, another)
            ]
            result = [p.result() for p in futures]
        self.assertEqual(sum(x is not None for x in result), 1)
        self.assertEqual(self.runner.status(first)["spend"]["calls"], 1)
        self.assertEqual(self.runner.status(another)["tasks"][0]["status"], "complete")
        refs = manifests(self.store, "nba", "2024-25", "odds")
        self.assertEqual(len(refs), 1)
        self.assertEqual(list(read_rows(self.store, refs[0])), [])

    def test_resume_replays_failed_normalization_from_verified_archive(self):
        from ballbuddy.ingestcli import main
        from ballbuddy.ingestion import datasets

        game_id = "0022400001"
        req = dict(
            task(),
            provider="nba",
            dataset="plays",
            endpoint=datasets.NBA_PLAYS,
            params={"GameID": game_id},
            credits=0,
        )
        run = self.submit(req)
        action = dict(
            actionNumber=37,
            actionId=25,
            period=1,
            clock="PT08M50.00S",
            actionType="Turnover",
        )
        payload = {
            "game": {
                "gameId": game_id,
                "actions": [action, dict(action, actionId=26, actionType="")],
            }
        }
        with patch.object(
            datasets, "normalize", side_effect=ValueError("old parser collision")
        ):
            self.assertEqual(
                self.runner.work(
                    "nba", run, fetch=lambda _: (200, {}, json.dumps(payload).encode())
                )["status"],
                "failed",
            )
        before = self.runner.query(
            "SELECT * FROM request_receipts WHERE run_id=?", (run,)
        )
        self.assertEqual(self.runner.resume(run)["status"], "failed")

        def forbidden(_):
            self.fail("archive replay attempted a provider request")

        self.runner.resume(run, replay_failed=True)
        with patch.object(self.store, "get", return_value=None):
            self.assertEqual(
                self.runner.work("nba", run, fetch=forbidden)["error"],
                "archive_missing",
            )

        self.now += 60
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(
                [
                    "--offline",
                    "--quiet",
                    "--state",
                    self.tmp.name,
                    "resume",
                    "--run",
                    run,
                    "--replay-failed",
                ]
            )
        self.assertEqual(json.loads(output.getvalue())["status"], "active")
        self.assertEqual(
            self.runner.work("nba", run, fetch=forbidden)["status"], "complete"
        )
        self.assertEqual(
            self.runner.query("SELECT * FROM request_receipts WHERE run_id=?", (run,)),
            before,
        )
        (ref,) = manifests(self.store, "nba", dataset="plays")
        rows = list(read_rows(self.store, ref))
        self.assertEqual(
            [(r["event_id"], r["sequence"]) for r in rows], [("25", 37), ("26", 38)]
        )
        self.assertEqual(
            {datetime.fromisoformat(r["received_at"]) for r in rows},
            {datetime.fromisoformat(before[0]["observed_at"])},
        )

    def test_r2_after_journal_recovers_without_fetch(self):
        self.runner.set_quota("odds", self.now - 500, self.now + 1000, 60)
        run = self.submit(task())
        self.store.failure = "normalized/"
        with self.assertRaises(IOError):
            self.runner.work("nba", run, fetch=empty)
        self.assertEqual(manifests(self.store, "nba"), [])
        self.store.failure = None
        self.now += 121

        def forbidden(_):
            self.fail("billable response was fetched twice")

        self.assertEqual(
            self.runner.work("nba", run, fetch=forbidden)["status"], "complete"
        )
        self.assertEqual(
            self.runner.status(run)["spend"], {"calls": 1, "used": 0, "reserved": 0}
        )

    def test_d1_after_journal_recovers_without_fetch(self):
        self.runner.set_quota("odds", self.now - 500, self.now + 1000, 60)
        run = self.submit(task())
        query = self.runner.query

        def failed(sql, params=()):
            if "UPDATE request_receipts SET state" in sql:
                raise OSError("injected metadata write failure")
            return query(sql, params)

        with patch.object(self.runner, "query", failed), self.assertRaises(OSError):
            self.runner.work("nba", run, fetch=empty)
        self.now += 121
        self.assertEqual(
            self.runner.work("nba", run, fetch=lambda _: self.fail("unexpected fetch"))[
                "status"
            ],
            "complete",
        )
        self.assertEqual(self.runner.status(run)["spend"]["calls"], 1)

    def test_lost_response_requires_reconciliation_and_does_not_leak(self):
        self.runner.set_quota("odds", self.now - 500, self.now + 1000, 60)
        run = self.submit(task(), calls=2, credit=60)

        def lost(_):
            raise OSError("transport URL secret=never-serialize")

        self.assertEqual(
            self.runner.work("nba", run, fetch=lost)["status"], "uncertain"
        )
        status = self.runner.status(run)
        self.assertEqual(status["spend"], {"calls": 1, "used": 0, "reserved": 30})
        self.assertNotIn("never-serialize", json.dumps(status))
        self.runner.resume(run)
        from ballbuddy.ingestcli import main

        output, logs = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(logs),
            self.assertRaises(SystemExit) as exc,
        ):
            main(
                [
                    "--offline",
                    "--state",
                    self.tmp.name,
                    "worker",
                    "--run",
                    run,
                    "--fixture",
                    self.tmp.name,
                ]
            )
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("needs_reconciliation", logs.getvalue())
        self.assertIn("30 reserved", logs.getvalue())
        self.assertNotIn("never-serialize", logs.getvalue())
        self.assertEqual(json.loads(output.getvalue())["status"], "worker_ready")
        self.assertIsNone(self.runner.work("nba", run, fetch=empty))
        self.runner.reconcile(fingerprint(task()), charged=30, retry=True)
        self.now += 1
        self.assertEqual(
            self.runner.work("nba", run, fetch=empty)["status"], "complete"
        )
        self.assertEqual(
            self.runner.status(run)["spend"], {"calls": 2, "used": 30, "reserved": 0}
        )

    def test_extend_zero_credit_call_cap_preserves_attempts_and_allows_recovery(self):
        from ballbuddy.ingestion.datasets import NBA_SCHEDULE
        from ballbuddy.ingestcli import main

        request = dict(
            task(),
            provider="nba",
            dataset="games",
            endpoint=NBA_SCHEDULE,
            params={},
            credits=0,
        )
        run = self.submit(request)
        shared = self.submit(request, tag="shared")
        with self.assertRaisesRegex(ValueError, "pending owned tasks"):
            self.runner.extend_calls(shared, 2)

        def lost(_):
            raise OSError("provider did not respond")

        self.assertEqual(self.runner.work("nba", run, fetch=lost)["status"], "queued")
        self.now += 30
        self.assertEqual(
            self.runner.work("nba", run, fetch=lambda _: self.fail("cap exceeded"))[
                "status"
            ],
            "paused",
        )
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(
                [
                    "--offline",
                    "--quiet",
                    "--state",
                    self.tmp.name,
                    "extend-calls",
                    "--run",
                    run,
                    "--max-calls",
                    "2",
                ]
            )
        snapshot = json.loads(output.getvalue())
        self.assertEqual(
            (
                snapshot["max_calls"],
                snapshot["max_credits"],
                snapshot["spend"]["calls"],
            ),
            (2, 0, 1),
        )
        with self.assertRaisesRegex(ValueError, "higher call cap"):
            self.runner.extend_calls(run, 1)
        self.now += 5
        payload = b'{"leagueSchedule":{"seasonYear":"2024-25","gameDates":[]}}'
        self.assertEqual(
            self.runner.work("nba", run, fetch=lambda _: (200, {}, payload))["status"],
            "complete",
        )
        self.assertEqual(
            self.runner.status(run)["spend"], {"calls": 2, "used": 0, "reserved": 0}
        )
        with self.assertRaisesRegex(ValueError, "pending owned tasks"):
            self.runner.extend_calls(run, 3)

    def test_extend_calls_rejects_metered_run(self):
        run = self.submit(task())
        with self.assertRaisesRegex(ValueError, "zero-credit NBA run"):
            self.runner.extend_calls(run, 2)
        self.assertEqual(self.runner.status(run)["max_calls"], 1)

    def test_expired_lease_cannot_publish(self):
        run = self.submit(task())
        old = self.runner.claim("nba", run, lease=2)
        self.now += 2
        current = self.runner.claim("nba", run)
        self.assertNotEqual(old["lease_token"], current["lease_token"])
        self.assertFalse(self.runner.renew(old))
        with self.assertRaisesRegex(RuntimeError, "lease lost"):
            self.runner._transition(old, "complete", manifests={"forged": {}})
        self.assertEqual(manifests(self.store, "nba"), [])

    def test_quota_bound_and_retry_after(self):
        self.runner.set_quota("odds", self.now - 500, self.now + 1000, 30)
        run = self.submit(task(), task("19"), calls=3, credit=90)

        def retry(_):
            return (
                429,
                {
                    "x-requests-last": "0",
                    "x-requests-remaining": "30",
                    "retry-after": "5",
                },
                b"{}",
            )

        self.assertEqual(self.runner.work("nba", run, fetch=retry)["status"], "queued")
        self.assertEqual(
            self.runner.work(
                "nba", run, fetch=lambda _: self.fail("same-second second send")
            )["status"],
            "paused",
        )
        self.now += 5

        def billed(t):
            _, _, data = empty(t)
            return 200, {"x-requests-last": "30", "x-requests-remaining": "0"}, data

        self.assertEqual(
            self.runner.work("nba", run, fetch=billed)["status"], "complete"
        )
        self.now += 1
        self.assertEqual(
            self.runner.work("nba", run, fetch=lambda _: self.fail("quota exhausted"))[
                "status"
            ],
            "paused",
        )
        self.assertEqual(self.runner.quota()[0]["remaining"], 0)

    def test_plan_tampering_and_zero_network(self):
        from ballbuddy.ingestcli import main

        with (
            patch("socket.socket", side_effect=AssertionError("no sockets expected")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main(
                [
                    "plan",
                    "--dataset",
                    "games",
                    "--from-season",
                    "2024-25",
                    "--to-season",
                    "2024-25",
                    "--dry-run",
                ]
            )
        plan = seal_plan({"tasks": [task()]}, "nba")
        plan["tasks"][0]["params"]["date"] = "2024-11-15T18:05:00Z"
        with self.assertRaisesRegex(ValueError, "plan changed"):
            self.runner.apply(plan, max_calls=1, max_credits=30, approved=True)
        with self.assertRaisesRegex(ValueError, "invalid request filters"):
            modified = task()
            modified["params"]["apiKey"] = "secret"
            seal_plan({"tasks": [modified]}, "nba")

    def test_retired_injury_task_cannot_send_or_read_an_import(self):
        request = dict(
            task(),
            provider="nba",
            dataset="injuries",
            endpoint="official-injury-report",
            params={"reportSha": "0" * 64},
            credits=0,
        )
        with self.assertRaisesRegex(ValueError, "injury report ingestion is disabled"):
            self.submit(request)
        run = self.submit(task())
        self.runner.query("DELETE FROM ingestion_members WHERE run_id=?", (run,))
        self.runner._register(run, [request])  # Job queued by the old collector.
        with patch.object(
            self.store, "get", side_effect=AssertionError("retired import read")
        ):
            result = self.runner.work(
                "nba", run, fetch=lambda _: self.fail("retired provider request")
            )
        self.assertEqual(result["error"], "dataset_retired")
        self.assertEqual(self.runner.status(run)["spend"]["calls"], 0)

    def test_cli_backfill_progress_keeps_json_clean_and_worker_exits(self):
        from ballbuddy.ingestcli import main

        def cli(*args):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                main(["--offline", "--state", self.tmp.name, *args])
            self.assertNotIn("\x1b", stderr.getvalue())
            return stdout.getvalue(), stderr.getvalue()

        root = Path(self.tmp.name)
        plan_path, schedule = root / "plan.json", root / "schedule.json"
        season = ("--from-season", "2024-25", "--to-season", "2024-25")
        stdout, logs = cli(
            "plan", "--dataset", "games", *season, "--output", str(plan_path)
        )
        self.assertEqual(stdout, "")
        self.assertIn("1 requests / 0 maximum credits", logs)
        plan = json.loads(plan_path.read_text())
        game = {
            "gameId": "0022400001",
            "gameDateTimeUTC": "2024-11-15T20:00:00Z",
            "gameStatus": 3,
            "homeTeam": {"teamId": 1, "score": 100},
            "awayTeam": {"teamId": 2, "score": 99},
        }
        payload = {
            "leagueSchedule": {
                "seasonYear": "2024-25",
                "gameDates": [{"games": [game]}],
            }
        }
        (root / f"{plan['tasks'][0]['fingerprint']}.json").write_text(
            json.dumps(payload)
        )

        stdout, logs = cli(
            "apply", "--plan", str(plan_path), "--max-calls", "1", "--max-credits", "0"
        )
        self.assertEqual(json.loads(stdout)["status"], "active")
        self.assertIn("Run registered", logs)
        stdout, logs = cli("worker", "--run", plan["id"], "--fixture", str(root))
        ready, end = json.JSONDecoder().raw_decode(stdout)
        self.assertEqual(
            (ready["status"], json.loads(stdout[end:])["status"]),
            ("worker_ready", "complete"),
        )
        self.assertIn("Run complete", logs)
        self.assertIn("1/1 attempts recorded", " ".join(logs.split()))
        stdout, logs = cli("--quiet", "status", "--run", plan["id"])
        self.assertEqual(json.loads(stdout)["status"], "complete")
        self.assertEqual(logs, "")

        stdout, logs = cli(
            "export-schedule", "--season", "2024-25", "--output", str(schedule)
        )
        self.assertEqual(stdout, "")
        self.assertIn("Exported 1 games", logs)
        self.assertEqual(json.loads(schedule.read_text())[0]["home_points"], 100)
        common = ("--schedule", str(schedule))
        stdout, logs = cli(
            "plan", "--dataset", "teams,advanced,plays", *season, *common
        )
        self.assertEqual(json.loads(stdout)["calls"], 3)
        self.assertIn("advanced: 1", logs)
        stdout, logs = cli(
            "plan", "--dataset", "odds", "--odds-policy", "pregame", *season, *common
        )
        plan = json.loads(stdout)
        self.assertEqual((plan["calls"], plan["credits"]), (5, 150))
        self.assertIn("150 maximum credits", logs)
        stdout, logs = cli(
            "quota",
            "--provider",
            "odds",
            "--period-start",
            "2025-01-01T00:00:00Z",
            "--period-end",
            "2025-02-01T00:00:00Z",
            "--allowance",
            "150",
        )
        self.assertEqual(json.loads(stdout)[0]["remaining"], 150)
        self.assertIn("150/150 credits left", logs)
        stdout, logs = cli("audit", "--season", "2024-25", *common, "--record")
        self.assertEqual(json.loads(stdout)["gaps"]["plays"], [game["gameId"]])
        self.assertIn("Recorded audit", logs)
        self.assertIn("plays: 1", logs)
        stdout, logs = cli("manifest", "--season", "2024-25")
        self.assertEqual(json.loads(stdout)["by_dataset"], {"games": 1})
        self.assertIn("Pinned 1 partitions", logs)

    def test_cli_cloud_failure_reports_stage_and_status_without_request_details(self):
        from httpx import Request, Response
        from ballbuddy.ingestcli import main

        plan = seal_plan({"tasks": [task()]}, "nba")
        path = Path(self.tmp.name) / "plan.json"
        path.write_text(json.dumps(plan))
        request = Request(
            "POST",
            "https://api.cloudflare.com/private-db-id",
            headers={"Authorization": "Bearer do-not-log-this"},
        )

        def denied(*_):
            Response(403, request=request).raise_for_status()

        with (
            patch("ballbuddy.ingestcli.CloudflareStore", return_value=self.store),
            patch.object(self.store.d1, "query", side_effect=denied),
            contextlib.redirect_stderr(io.StringIO()) as logs,
            self.assertRaises(SystemExit) as exc,
        ):
            main(
                [
                    "apply",
                    "--plan",
                    str(path),
                    "--max-calls",
                    "1",
                    "--max-credits",
                    "30",
                    "--approve-budget",
                ]
            )
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("opening run", logs.getvalue())
        self.assertIn("D1 returned HTTP 403", logs.getvalue())
        self.assertNotIn("do-not-log-this", logs.getvalue())
        self.assertNotIn("private-db-id", logs.getvalue())

    def test_cache_cap_does_not_delete_unowned_files(self):
        cache = VerifiedCache(self.store.root / "cache", cap=5)
        cache.root.mkdir(parents=True)
        (cache.root / "keep.txt").write_text("unowned")
        for value in (b"1234", b"abcd", b"oversize"):
            checksum = sha256(value)
            self.store.put(checksum, value)
            self.assertEqual(cache.get(self.store, checksum, checksum), value)
        self.assertEqual(sum(p.stat().st_size for p in cache.root.glob("*.blob")), 4)
        self.assertEqual((cache.root / "keep.txt").read_text(), "unowned")


if __name__ == "__main__":
    unittest.main()
