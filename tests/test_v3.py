import unittest, tempfile, sqlite3, os
from unittest.mock import patch
from datetime import datetime, timezone
from ballbuddy.data import Game, pregame_rows
from ballbuddy.bayes import BayesianRatings
from ballbuddy.cloud import D1
from ballbuddy.matching import automatic, rule_hash
from ballbuddy.execution import Execution
from ballbuddy.autotrade import Supervisor


class V3(unittest.TestCase):
    def test_bayesian(self):
        r = BayesianRatings()
        g = Game("nba", "g", "2025-01-01", "A", "B", 120, 90)
        before = r.features(g)
        r.update(g)
        after = r.features(g)
        self.assertGreater(after[0], before[0])
        self.assertLess(after[12], before[12])
        rows, _ = pregame_rows([g, Game("nba", "h", g.start, "A", "B", 90, 120)])
        self.assertEqual(rows[0][1].tolist(), rows[1][1].tolist())

    def test_routing(self):
        class DB(D1):
            def __init__(self):
                self.db = sqlite3.connect(":memory:")
                self.db.row_factory = sqlite3.Row

            def query(self, s, p=()):
                return [dict(x) for x in self.db.execute(s, p).fetchall()]

        d = DB()
        d.init()
        d.heartbeat("gpu", "cuda")
        job = d.enqueue("nba", "xgb", "auto", "pregame", "abc")
        self.assertIsNone(d.claim(device="cpu"))
        j = d.claim(device="cuda")
        self.assertEqual(j["id"], job)
        self.assertTrue(d.renew(j))
        self.assertFalse(d.cancel_queued(job))
        d.finish(j, "sha", {})
        k = d.enqueue("nba", "baseline", "cpu", "walkforward", "abc")
        self.assertTrue(d.cancel_queued(k))

    def fixture(self):
        t = datetime.now(timezone.utc).isoformat()
        g = {
            "league": "nba",
            "game_id": "g",
            "home": "Boston Celtics",
            "away": "NY Knicks",
            "start": t,
        }
        e = {
            **g,
            "event_id": "e",
            "offers": [{"market": "h2h", "outcome": "home", "line": None}],
        }
        c = {
            **g,
            "ticker": "TEST",
            "market": "h2h",
            "outcome": "home",
            "line": None,
            "rules_primary": "example",
            "rules_secondary": "",
        }
        return g, e, c

    def test_matching(self):
        g, e, c = self.fixture()
        rules = {rule_hash(c): "binary_identical"}
        self.assertEqual(len(automatic([g], [e], [c], rules)["matches"]), 1)
        self.assertEqual(
            len(automatic([g], [e, {**e, "event_id": "e2"}], [c], rules)["matches"]), 0
        )
        self.assertEqual(len(automatic([g], [e], [c], {})["matches"]), 0)

    def test_supervisor(self):
        g, e, c = self.fixture()
        m = automatic([g], [e], [c], {rule_hash(c): "binary_identical"})["matches"][0]
        s = {
            **g,
            "ticker": "TEST",
            "model_sha": "hash",
            "observed_at": g["start"],
            "source_at": g["start"],
            "home_win": 0.8,
            "paper_market": {**c, "status": "active"},
            "paper_book": {
                "orderbook_fp": {
                    "yes_dollars": [[".45", "5"]],
                    "no_dollars": [[".50", "5"]],
                }
            },
        }
        cfg = {
            "lifetime_gross_limit": 5,
            "max_contracts": 1,
            "min_edge": 0.08,
            "approved_models": ["hash"],
            "approved_tickers": ["TEST"],
        }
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
            a = Supervisor(Execution(d), cfg)
            self.assertTrue(a.step(s, m)["paper"])
            self.assertEqual(a.step(s, m), "already attempted")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                {
                    "BALLBUDDY_EXECUTION_MODE": "production",
                    "BALLBUDDY_AUTOTRADE_ACK": "",
                },
            ),
        ):
            with self.assertRaises(PermissionError):
                Supervisor(Execution(d), cfg).arm()
