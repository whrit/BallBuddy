import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from ballbuddy.catalog import manifests, read_rows
from ballbuddy.ingest import Ingestion, fingerprint, migrate, seal_plan
from ballbuddy.ingest_storage import LocalStore, VerifiedCache, sha256


class FaultStore(LocalStore):
    failure: str | None = None

    def put(self, key, data):
        if self.failure and key.startswith(self.failure):
            raise IOError("injected object write failure")
        return super().put(key, data)


def task(hour="18"):
    return dict(provider="odds", league="nba", dataset="odds", season="2024-25", date="2024-11-15",
                endpoint="/v4/historical/sports/basketball_nba/odds", params=dict(date=f"2024-11-15T{hour}:00:00Z",
                regions="us",markets="h2h,spreads,totals",oddsFormat="decimal"), credits=30)


def empty(t):
    return 200,{"x-requests-last":"0","x-requests-remaining":"120"},json.dumps({"timestamp":t["params"]["date"],"data":[]}).encode()


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = FaultStore(self.tmp.name)
        migrate(self.store.d1)
        self.now = 1_732_000_000
        self.runner = Ingestion(self.store, now=lambda:self.now)

    def submit(self, *tasks, calls=None, credit=None, tag=None):
        plan = seal_plan({"tasks":list(tasks),"tag":tag}, "nba")
        return self.runner.apply(plan,max_calls=calls or plan["calls"],max_credits=credit or plan["credits"],approved=True)

    def test_concurrent_claims_and_shared_historical_request(self):
        self.runner.set_quota("odds",self.now-500,self.now+1000,60)
        first = self.submit(task(),tag="first")
        another = self.submit(task(),tag="second")
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(self.runner.work,"nba",run,fetch=empty) for run in (first,another)]
            result = [p.result() for p in futures]
        self.assertEqual(sum(x is not None for x in result),1)
        self.assertEqual(self.runner.status(first)["spend"]["calls"],1)
        self.assertEqual(self.runner.status(another)["tasks"][0]["status"],"complete")
        refs = manifests(self.store,"nba","2024-25","odds")
        self.assertEqual(len(refs),1)
        self.assertEqual(list(read_rows(self.store,refs[0])),[])

    def test_r2_after_journal_recovers_without_fetch(self):
        self.runner.set_quota("odds",self.now-500,self.now+1000,60)
        run = self.submit(task())
        self.store.failure = "normalized/"
        with self.assertRaises(IOError):
            self.runner.work("nba",run,fetch=empty)
        self.assertEqual(manifests(self.store,"nba"),[])
        self.store.failure = None
        self.now += 121
        def forbidden(_):
            self.fail("billable response was fetched twice")
        self.assertEqual(self.runner.work("nba",run,fetch=forbidden)["status"],"complete")
        self.assertEqual(self.runner.status(run)["spend"],{"calls":1,"used":0,"reserved":0})

    def test_d1_after_journal_recovers_without_fetch(self):
        self.runner.set_quota("odds",self.now-500,self.now+1000,60)
        run = self.submit(task())
        query = self.runner.query
        def failed(sql, params=()):
            if "UPDATE request_receipts SET state" in sql:
                raise OSError("injected metadata write failure")
            return query(sql,params)
        with patch.object(self.runner,"query",failed), self.assertRaises(OSError):
            self.runner.work("nba",run,fetch=empty)
        self.now += 121
        self.assertEqual(self.runner.work("nba",run,fetch=lambda _:self.fail("unexpected fetch"))["status"],"complete")
        self.assertEqual(self.runner.status(run)["spend"]["calls"],1)

    def test_lost_response_requires_reconciliation_and_does_not_leak(self):
        self.runner.set_quota("odds",self.now-500,self.now+1000,60)
        run = self.submit(task(),calls=2,credit=60)
        def lost(_):
            raise OSError("transport URL secret=never-serialize")
        self.assertEqual(self.runner.work("nba",run,fetch=lost)["status"],"uncertain")
        status = self.runner.status(run)
        self.assertEqual(status["spend"],{"calls":1,"used":0,"reserved":30})
        self.assertNotIn("never-serialize",json.dumps(status))
        self.runner.resume(run)
        self.assertIsNone(self.runner.work("nba",run,fetch=empty))
        self.runner.reconcile(fingerprint(task()),charged=30,retry=True)
        self.now += 1
        self.assertEqual(self.runner.work("nba",run,fetch=empty)["status"],"complete")
        self.assertEqual(self.runner.status(run)["spend"],{"calls":2,"used":30,"reserved":0})

    def test_expired_lease_cannot_publish(self):
        run = self.submit(task())
        old = self.runner.claim("nba",run,lease=2)
        self.now += 2
        current = self.runner.claim("nba",run)
        self.assertNotEqual(old["lease_token"],current["lease_token"])
        self.assertFalse(self.runner.renew(old))
        with self.assertRaisesRegex(RuntimeError,"lease lost"):
            self.runner._transition(old,"complete",manifests={"forged":{}})
        self.assertEqual(manifests(self.store,"nba"),[])

    def test_quota_bound_and_retry_after(self):
        self.runner.set_quota("odds",self.now-500,self.now+1000,30)
        run = self.submit(task(),task("19"),calls=3,credit=90)
        def retry(_):
            return 429,{"x-requests-last":"0","x-requests-remaining":"30","retry-after":"5"},b'{}'
        self.assertEqual(self.runner.work("nba",run,fetch=retry)["status"],"queued")
        self.assertEqual(self.runner.work("nba",run,fetch=lambda _:self.fail("same-second second send"))["status"],"paused")
        self.now += 5
        def billed(t):
            _,_,data = empty(t)
            return 200,{"x-requests-last":"30","x-requests-remaining":"0"},data
        self.assertEqual(self.runner.work("nba",run,fetch=billed)["status"],"complete")
        self.now += 1
        self.assertEqual(self.runner.work("nba",run,fetch=lambda _:self.fail("quota exhausted"))["status"],"paused")
        self.assertEqual(self.runner.quota()[0]["remaining"],0)

    def test_plan_tampering_and_zero_network(self):
        from ballbuddy.ingestcli import main
        with patch("socket.socket",side_effect=AssertionError("no sockets expected")), contextlib.redirect_stdout(io.StringIO()):
            main(["plan","--dataset","games","--from-season","2024-25","--to-season","2024-25","--dry-run"])
        plan = seal_plan({"tasks":[task()]},"nba")
        plan["tasks"][0]["params"]["date"] = "2024-11-15T18:05:00Z"
        with self.assertRaisesRegex(ValueError,"plan changed"):
            self.runner.apply(plan,max_calls=1,max_credits=30,approved=True)
        with self.assertRaisesRegex(ValueError,"invalid request filters"):
            modified = task()
            modified["params"]["apiKey"] = "secret"
            seal_plan({"tasks":[modified]},"nba")

    def test_retired_injury_task_cannot_send_or_read_an_import(self):
        request = dict(task(), provider="nba", dataset="injuries", endpoint="official-injury-report",
                       params={"reportSha": "0" * 64}, credits=0)
        with self.assertRaisesRegex(ValueError, "injury report ingestion is disabled"):
            self.submit(request)
        run = self.submit(task())
        self.runner.query("DELETE FROM ingestion_members WHERE run_id=?", (run,))
        self.runner._register(run, [request])  # Job queued by the old collector.
        with patch.object(self.store, "get", side_effect=AssertionError("retired import read")):
            result = self.runner.work("nba", run, fetch=lambda _: self.fail("retired provider request"))
        self.assertEqual(result["error"], "dataset_retired")
        self.assertEqual(self.runner.status(run)["spend"]["calls"], 0)

    def test_cache_cap_does_not_delete_unowned_files(self):
        cache = VerifiedCache(self.store.root / "cache",cap=5)
        cache.root.mkdir(parents=True)
        (cache.root/"keep.txt").write_text("unowned")
        for value in (b"1234",b"abcd",b"oversize"):
            checksum = sha256(value)
            self.store.put(checksum,value)
            self.assertEqual(cache.get(self.store,checksum,checksum),value)
        self.assertEqual(sum(p.stat().st_size for p in cache.root.glob("*.blob")),4)
        self.assertEqual((cache.root/"keep.txt").read_text(),"unowned")


if __name__ == "__main__":
    unittest.main()
