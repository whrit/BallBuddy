import os, tempfile, unittest, sqlite3, json
from unittest.mock import patch
from datetime import datetime, timezone
from decimal import Decimal
import numpy as np
from ballbuddy.markets.orderbook import Books, Gap
from ballbuddy.execution import Execution
from ballbuddy.possession import Possession, PossessionSimulator
from ballbuddy.cloud import D1, SCHEMA, digest, work_once
from ballbuddy.matching import Mapping, match
from ballbuddy.markets.replay import replay
from ballbuddy.walkforward import walkforward
from ballbuddy.demo import demo_games


class TestsV2(unittest.TestCase):
    def test_books(self):
        b = Books()
        t = "2026-01-01T00:00:00+00:00"
        now = datetime.fromisoformat(t)
        b.apply(
            {
                "type": "orderbook_snapshot",
                "sid": 1,
                "seq": 2,
                "msg": {
                    "market_ticker": "X",
                    "yes_dollars_fp": [[".48", "10"]],
                    "no_dollars_fp": [[".50", "20"]],
                },
            },
            t,
        )
        self.assertEqual(b.quote("X", now)["ask"], 0.5)
        b.apply(
            {
                "type": "orderbook_delta",
                "sid": 1,
                "seq": 3,
                "msg": {
                    "market_ticker": "X",
                    "side": "yes",
                    "price_dollars": ".48",
                    "delta_fp": "-5",
                },
            },
            t,
        )
        self.assertEqual(b.quote("X", now)["bid_depth"], 5)
        with self.assertRaises(Gap):
            b.apply(
                {
                    "type": "orderbook_delta",
                    "sid": 1,
                    "seq": 5,
                    "msg": {"market_ticker": "X"},
                },
                t,
            )
        self.assertIsNone(b.quote("X", now))

    def test_execution_paper(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                {
                    "BALLBUDDY_EXECUTION_MODE": "paper",
                    "BALLBUDDY_MAX_ORDER_DOLLARS": "10",
                    "BALLBUDDY_MAX_DAY_DOLLARS": "30",
                },
            ),
        ):
            e = Execution(d)
            r = e.submit("X", "bid", 2, ".50")
            self.assertTrue(r["paper"])
            self.assertEqual(r["payload"]["count"], "2.00")
            with self.assertRaises(ValueError):
                e.submit("X", "bid", 100, ".50")
            (e.gate.root / "KILL_SWITCH").touch()
            with self.assertRaises(RuntimeError):
                e.submit("X", "bid", 1, ".50")

    def test_production_gate(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                {"BALLBUDDY_EXECUTION_MODE": "production", "BALLBUDDY_LIVE_ACK": ""},
            ),
        ):
            with self.assertRaises(PermissionError):
                Execution(d).submit("X", "bid", 1, ".50", True)

    def test_demo_mock_request(self):
        import httpx

        seen = []

        def handler(req):
            seen.append((req.method, req.url.path, json.loads(req.content)))
            return httpx.Response(
                201,
                json={
                    "order_id": "demo-1",
                    "fill_count": "1.00",
                    "remaining_count": "0.00",
                },
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                {
                    "BALLBUDDY_EXECUTION_MODE": "demo",
                    "BALLBUDDY_MAX_ORDER_DOLLARS": "10",
                    "BALLBUDDY_MAX_DAY_DOLLARS": "30",
                },
            ),
            patch("ballbuddy.execution.kalshi_headers", return_value={}),
        ):
            client = httpx.Client(
                transport=httpx.MockTransport(handler), trust_env=False
            )
            result = Execution(d, client).submit("X", "bid", 1, ".50")
            self.assertEqual(result["order_id"], "demo-1")
            self.assertEqual(seen[0][1], "/trade-api/v2/portfolio/events/orders")
            self.assertEqual(seen[0][2]["time_in_force"], "immediate_or_cancel")

    def test_simulation(self):
        p = [Possession(t, i % 4, 15) for t in (1, -1) for i in range(20)]
        s = PossessionSimulator().fit(p).simulate(120, current=(50, 50), n=100)
        self.assertEqual(s.shape, (100, 2))
        self.assertTrue(np.all(s >= 50))
        self.assertTrue(np.all(s[:, 0] != s[:, 1]))

    def test_cloud_local_sql(self):
        class Local(D1):
            def __init__(self):
                self.db = sqlite3.connect(":memory:")
                self.db.row_factory = sqlite3.Row

            def query(self, sql, params=()):
                return [dict(x) for x in self.db.execute(sql, params).fetchall()]

        d = Local()
        d.init()
        i = d.enqueue("nba", "baseline", "cpu", "pregame", "abc")
        job = d.claim()
        self.assertEqual(job["id"], i)
        self.assertIsNone(d.claim())
        d.finish(job, "model", {"brier": 0.2})
        self.assertEqual(d.query("SELECT status FROM jobs")[0]["status"], "complete")

    def test_matching(self):
        m = Mapping("nba", "a", "b", "C", "h2h", "Home", None, "binary_identical", True)
        self.assertTrue(
            match(
                m,
                {"league": "nba", "event_id": "b", "market": "h2h", "outcome": "Home"},
                {"ticker": "C", "settlement": "binary_identical"},
            )
        )
        with self.assertRaises(ValueError):
            match(
                m,
                {"league": "nba", "event_id": "b", "market": "h2h", "outcome": "Away"},
                {"ticker": "C", "settlement": "binary_identical"},
            )

    def test_walkforward(self):
        r = walkforward(demo_games("nba"), "cpu", "baseline", folds=2)
        self.assertEqual(len(r), 2)
