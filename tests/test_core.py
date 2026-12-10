import unittest
import numpy as np
from ballbuddy.data import Event, clock_seconds, pregame_rows, remaining
from ballbuddy.demo import demo_games
from ballbuddy.markets.pricing import fee, no_vig, paper_fill, quote_compare
from ballbuddy.models import Continuous, price
from ballbuddy.research import train


class Tests(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(clock_seconds("PT11M58.00S"), 718)
        self.assertEqual(remaining("ncaa", 1, 1200), 2400)

    def test_price(self):
        p = price(np.array([[100, 90], [90, 100], [101, 99]]), -2, 190)
        self.assertAlmostEqual(p["home_win"] + p["away_win"], 1)
        self.assertAlmostEqual(p["home_spread"]["push"], 1 / 3)
        self.assertAlmostEqual(p["over_total"]["push"], 2 / 3)

    def test_market(self):
        self.assertAlmostEqual(fee(0.5, 100), 1.75)
        self.assertAlmostEqual(sum(no_vig([1.91, 1.91])), 1)
        self.assertEqual(paper_fill(0.5, 10, 20)["filled"], 10)
        self.assertAlmostEqual(
            quote_compare(0.5, 0.4, 0.1, decimal=2)["sportsbook"]["expected_return"],
            0.1,
        )

    def test_no_leakage(self):
        g = demo_games("nba")[:10]
        rows, _ = pregame_rows(g)
        self.assertTrue(all(x[1] == 0 for _, x in rows))

    def test_continuous(self):
        x = np.arange(30).reshape(10, 3)
        np.testing.assert_allclose(
            Continuous().filter(x)[:5], Continuous().filter(x[:5])
        )

    def test_training(self):
        b = train(demo_games("nba"), "cpu", "baseline")
        self.assertTrue(0 <= b["metrics"]["brier"] <= 1)

    def test_live_train(self):
        from ballbuddy.research import fit_live

        games = demo_games("ncaa")[::10]
        ev = {
            g.game_id: [
                Event(
                    g.game_id,
                    1,
                    1800,
                    g.home_points // 4,
                    g.away_points // 4,
                    1,
                    "shot",
                ),
                Event(
                    g.game_id,
                    2,
                    1200,
                    g.home_points // 2,
                    g.away_points // 2,
                    -1,
                    "shot",
                ),
                Event(
                    g.game_id,
                    3,
                    600,
                    g.home_points * 3 // 4,
                    g.away_points * 3 // 4,
                    1,
                    "shot",
                ),
            ]
            for g in games
        }
        for regime in ("none", "continuous"):
            b = fit_live(games, ev, "cpu", "baseline", regime)
            self.assertGreater(b["metrics"]["unique_games"], 0)


if __name__ == "__main__":
    unittest.main()
