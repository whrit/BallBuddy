import unittest
from ballbuddy.data import nba_events, ncaa_events, ncaa_games
from ballbuddy.markets.replay import replay


class ProviderTests(unittest.TestCase):
    def test_nba(self):
        p = {
            "game": {
                "gameId": "123",
                "actions": [
                    {
                        "actionNumber": 1,
                        "period": 1,
                        "clock": "PT11M00S",
                        "scoreHome": "2",
                        "scoreAway": "0",
                        "teamId": 7,
                        "actionType": "2pt",
                    },
                    {
                        "actionNumber": 2,
                        "period": 1,
                        "clock": "PT10M00S",
                        "scoreHome": "",
                        "scoreAway": "3",
                        "teamId": 8,
                        "actionType": "3pt",
                    },
                ],
            }
        }
        a, b = nba_events(p, 7)
        self.assertEqual(
            (a.home_score, b.home_score, b.away_score, b.team), (2, 2, 3, -1)
        )

    def test_ncaa(self):
        p = [
            {
                "gameId": 1,
                "period": 1,
                "clock": "19:30",
                "homeScore": 2,
                "awayScore": 0,
                "isHomeTeam": True,
                "playType": "shot",
                "homeWinProbability": 0.9,
            }
        ]
        self.assertEqual(ncaa_events(p)[0].remaining, 2370)
        self.assertEqual(
            len(
                ncaa_games(
                    [
                        {
                            "id": 1,
                            "startDate": "2025-01-01",
                            "homeTeamId": 1,
                            "awayTeamId": 2,
                            "homePoints": 4,
                            "awayPoints": 2,
                            "status": "in_progress",
                        }
                    ]
                )
            ),
            0,
        )

    def test_replay(self):
        rows = [
            {
                "received_at": "2026-01-01T12:00:00Z",
                "probability": 0.8,
                "ask": 0.5,
                "bid": 0.48,
                "ask_depth": 10,
                "bid_depth": 10,
            },
            {
                "received_at": "2026-01-01T12:01:00Z",
                "probability": 0.4,
                "ask": 0.73,
                "bid": 0.7,
                "ask_depth": 10,
                "bid_depth": 10,
            },
        ]
        z = replay(rows)
        self.assertEqual(z["open_quantity"], 0)
        self.assertEqual(z["fills"], 2)

    def test_odds_normalization(self):
        from ballbuddy.markets.quotes import normalize_odds

        event = {
            "id": "a",
            "commence_time": "2026-01-01",
            "home_team": "A",
            "away_team": "B",
            "bookmakers": [
                {
                    "key": "draftkings",
                    "markets": [
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "price": 1.91, "point": 182.5}
                            ],
                        }
                    ],
                }
            ],
        }
        q = list(
            normalize_odds(
                {"timestamp": "2026-01-01T00:00:00Z", "data": [event]}, "nba", "later"
            )
        )[0]
        self.assertEqual(
            (q.line, q.bookmaker, q.snapshot_at),
            (182.5, "draftkings", "2026-01-01T00:00:00Z"),
        )
