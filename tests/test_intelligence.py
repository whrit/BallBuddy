import json
import pickle
import unittest
from datetime import datetime, timezone

from ballbuddy.intelligence import (
    Lineups,
    build_features,
    date_split,
    predict,
    train_features,
)


def ts(day, hour=18, minute=0):
    return datetime(2025, 1, day, hour, minute, tzinfo=timezone.utc).isoformat()


def game(gid, day, home="A", away="B", **changes):
    return {
        "game_id": gid,
        "league": "nba",
        "season": "2024-25",
        "tip_utc": ts(day),
        "final_at": ts(day, 21),
        "known_at": ts(day, 21),
        "received_at": ts(day, 21),
        "home_id": home,
        "away_id": away,
        "home_points": 105 + day,
        "away_points": 103,
        "status": "final",
        "neutral": False,
        **changes,
    }


def player(gid, pid, team, day, **changes):
    return {
        "game_id": gid,
        "player_id": pid,
        "team_id": team,
        "minutes": 36.0,
        "starter": True,
        "plus_minus": 15,
        "known_at": ts(day, 21),
        "received_at": ts(day, 21),
        **changes,
    }


def quotes(gid, day, hour, *, home=2.0, away=2.0, received=None):
    stamp = ts(day, hour)
    return [
        {
            "game_id": gid,
            "bookmaker": "book",
            "market": "h2h",
            "side": side,
            "odds": odds,
            "snapshot_at": stamp,
            "known_at": stamp,
            "provider_updated_at": stamp,
            "received_at": received or stamp,
        }
        for side, odds in (("home", home), ("away", away))
    ]


def play(seq, period, clock, minute, **changes):
    return {
        "game_id": "live",
        "sequence": seq,
        "period": period,
        "clock": clock,
        "team_id": "A",
        "kind": "shot",
        "home_score": 0,
        "away_score": 0,
        "event_at": ts(1, 18, minute),
        "known_at": ts(1, 18, minute),
        "received_at": ts(1, 18, minute),
        **changes,
    }


class IntelligenceTests(unittest.TestCase):
    def test_pregame_cutoff_blocks_late_results_players_and_odds(self):
        inputs = {
            "games": [
                game("completed", 1),
                game("delayed", 2, known_at=ts(4), received_at=ts(4)),
                game("forecast", 3, decision_at=ts(3, 16)),
            ],
            "players": [
                player("completed", "seen", "A", 1),
                player("completed", "report_delayed", "A", 1, received_at=ts(4)),
                player("delayed", "box_claims_early", "A", 2),
                player("forecast", "starter_leak", "A", 3),
            ],
            "odds": [
                *quotes("forecast", 3, 10),
                *quotes("forecast", 3, 14, home=1.8, away=2.2),
                *quotes("forecast", 3, 15, home=1.05, away=8.0, received=ts(3, 17)),
                *quotes("forecast", 3, 17, home=1.01, away=10.0),
                *quotes("unmatched", 3, 16, home=1.01, away=10.0),
            ],
            "teams": [
                {
                    "game_id": "completed",
                    "team_id": team,
                    "fga": 85,
                    "fta": 20,
                    "offensive_rebounds": 10,
                    "turnovers": 15,
                    "known_at": ts(1, 21),
                    "received_at": ts(4) if team == "B" else ts(1, 21),
                }
                for team in ("A", "B")
            ],
        }
        output = build_features(inputs, "nba")
        forecast = next(r for r in output["rows"] if r["game_id"] == "forecast")
        self.assertEqual(forecast["cutoff"], ts(3, 16))
        self.assertEqual(forecast["features"]["home_games"], 1)
        self.assertEqual(forecast["features"]["home_recent_scoring"], 106.0)
        self.assertIsNone(forecast["features"]["home_recent_possessions"])
        self.assertEqual(set(forecast["rotation"]["home"]["players"]), {"seen"})
        self.assertAlmostEqual(forecast["features"]["market_home_no_vig"], 0.55)
        self.assertAlmostEqual(forecast["features"]["market_home_change"], 0.05)
        self.assertGreater(forecast["closing_no_vig"], 0.8)
        self.assertNotIn("market_home_no_vig", output["feature_schema"]["independent"])
        self.assertIsNone(
            next(r for r in output["rows"] if r["game_id"] == "completed")["features"][
                "home_rest_days"
            ]
        )

    def test_missing_minutes_are_not_zero_and_a_trade_carries_impact(self):
        inputs = {
            "games": [
                game("before", 1),
                game("trade", 2, "C", "B"),
                game("after", 3, "A", "C"),
            ],
            "players": [
                player("before", "traded", "A", 1),
                player("trade", "traded", "C", 2, minutes=None),
                player("before", "regular", "A", 1),
            ],
        }
        row = build_features(inputs, "nba")["rows"][-1]
        legacy_reports = dict(
            inputs,
            injuries=[
                {
                    "game_id": "after",
                    "player_id": "regular",
                    "team_id": "A",
                    "status": "out",
                    "known_at": ts(3, 17),
                    "received_at": ts(3, 17),
                },
            ],
        )
        self.assertEqual(build_features(legacy_reports, "nba")["rows"][-1], row)
        home, away = row["rotation"]["home"], row["rotation"]["away"]
        self.assertNotIn("traded", home["players"])
        self.assertIsNone(away["players"]["traded"]["prior_minutes"])
        self.assertGreater(away["players"]["traded"]["impact"], 0)
        self.assertLess(away["players"]["traded"]["impact_variance"], 36)
        self.assertGreater(home["players"]["regular"]["minutes"], 0)
        for rotation in (home, away):
            self.assertAlmostEqual(
                sum(p["minutes"] for p in rotation["players"].values())
                + rotation["unknown_minutes"],
                240.0,
            )
            self.assertGreater(rotation["unknown_minutes"], 0)
        self.assertIsNone(row["features"]["market_home_no_vig"])
        self.assertGreater(row["features"]["away_rotation_variance"], 0)

    def test_archival_reconstruction_requires_opt_in_and_never_produces_a_live_final(
        self,
    ):
        old = game("archived", 1, known_at=ts(8), received_at=ts(8), final_at=None)
        games = [old, game("query", 2)]
        queries = lambda **kwargs: build_features({"games": games}, "nba", **kwargs)[
            "rows"
        ][-1]
        self.assertEqual(queries()["features"]["home_games"], 0)
        self.assertEqual(queries(reconstructed=True)["features"]["home_games"], 1)
        untimed = play(1, 1, 660, 1, game_id="archived", event_at=None)
        live = build_features(
            {"games": [old], "plays": [untimed]},
            "nba",
            regime="live",
            reconstructed=True,
        )
        self.assertEqual(live["rows"], [])

    def test_live_prefix_revisions_clock_and_source_confirmed_final(self):
        start = play(1, 1, 720, 0, kind="lineup", participants=list("abcde"))
        substitute = play(
            2,
            1,
            600,
            3,
            kind="substitution",
            outgoing_player_id="a",
            incoming_player_id="f",
        )
        original = play(3, 1, 540, 4, home_score=3, player_id="f")
        revised = {**original, "home_score": 2, "received_at": ts(1, 18, 5)}
        zero_clock = play(4, 4, 0, 6, home_score=98, away_score=98)
        overtime = play(5, 5, 300, 7, home_score=98, away_score=98, kind="period")
        data = {
            "games": [game("live", 1)],
            "plays": [overtime, start, zero_clock, revised, substitute, original],
        }
        early = build_features(data, "nba", regime="continuous", as_of=ts(1, 18, 4))[
            "rows"
        ][-1]
        later = build_features(data, "nba", regime="continuous", as_of=ts(1, 18, 5))[
            "rows"
        ][-1]
        zero = build_features(data, "nba", regime="continuous", as_of=ts(1, 18, 6))[
            "rows"
        ][-1]
        self.assertEqual(early["score"], [3, 0])
        self.assertEqual(later["score"], [2, 0])
        self.assertEqual(early["lineups"], {"A": list("bcdef"), "B": None})
        self.assertIsNone(early["target"])
        self.assertFalse(zero["final"])
        self.assertEqual(zero["features"]["remaining"], 0)
        rows = build_features(data, "nba", regime="continuous")["rows"]
        self.assertEqual(rows[-2]["bucket"], "overtime")
        self.assertEqual(rows[-2]["features"]["remaining"], 300)
        self.assertTrue(rows[-1]["final"])
        self.assertEqual(rows[-1]["score"], [106, 103])

    def test_live_receipt_and_out_in_pair_are_causal(self):
        start = play(1, 1, 720, 0, kind="lineup", participants=list("abcde"))
        outgoing = play(2, 1, 600, 3, kind="substitution", outgoing_player_id="a")
        incoming = play(
            3,
            1,
            600,
            3,
            kind="substitution",
            incoming_player_id="f",
            reconstructed=True,
            received_at=ts(1, 18, 4),
        )
        late_quote = quotes("live", 1, 18, home=1.8, away=2.2, received=ts(1, 18, 5))
        data = {
            "games": [game("live", 1)],
            "plays": [incoming, outgoing, start],
            "odds": late_quote,
        }
        query = lambda minute, **opts: build_features(
            data, "nba", regime="live", as_of=ts(1, 18, minute), **opts
        )["rows"][-1]
        self.assertIsNone(query(3)["lineups"]["A"])
        self.assertEqual(query(3, reconstructed=True)["lineups"]["A"], list("bcdef"))
        self.assertEqual(query(4)["lineups"]["A"], list("bcdef"))
        self.assertIsNone(query(4)["features"]["market_home_no_vig"])
        self.assertAlmostEqual(query(5)["features"]["market_home_no_vig"], 0.55)
        self.assertEqual(query(5)["features"]["observed_event_age"], 120.0)
        self.assertEqual(query(5)["state_steps"], query(4)["state_steps"])

    def test_lineup_edges_reject_duplicates_cross_team_and_ambiguous_substitutions(
        self,
    ):
        lineups = Lineups(("A", "B"))
        lineups.update(
            {"team_id": "A", "kind": "lineup", "participants": list("abcdd")}, (0, 0)
        )
        self.assertIsNone(lineups.fives["A"])
        lineups.update(
            {"team_id": "A", "kind": "lineup", "participants": list("abcde")}, (0, 0)
        )
        lineups.update(
            {"team_id": "B", "kind": "lineup", "participants": list("afghi")}, (0, 0)
        )
        self.assertIsNone(lineups.fives["B"])
        lineups.advance(30)
        lineups.update(
            {"team_id": "A", "kind": "substitution", "participants": ["a", "f"]}, (4, 2)
        )
        self.assertIsNone(lineups.fives["A"])
        self.assertEqual(lineups.stints[0]["score_change"], [4, 2])
        lineups.advance(60)
        self.assertEqual(lineups.minutes["a"], 0.5)

    def test_date_grouping_and_pricing_bundle_pickle_round_trip(self):
        games = [game(str(day), day) for day in range(1, 13)]
        late = game("late-label", 1, known_at=ts(12, 22), received_at=ts(12, 22))
        games.extend((late, game("same-date", 11, "C", "D")))
        odds = [
            q
            for day in range(1, 13)
            for q in quotes(str(day), day, 16, home=1.8, away=2.2)
        ]
        features = json.loads(
            json.dumps(
                build_features({"games": games, "odds": odds}, "nba"), allow_nan=False
            )
        )
        train, cal, test = date_split(features["rows"])
        self.assertNotIn("late-label", {r["game_id"] for r in train})
        self.assertLess(max(r["date"] for r in train), min(r["date"] for r in cal))
        self.assertLess(max(r["date"] for r in cal), min(r["date"] for r in test))
        self.assertTrue({"11", "same-date"} <= {r["game_id"] for r in test})
        bundle = pickle.loads(
            pickle.dumps(train_features(features, "nba", backend="baseline"))
        )
        self.assertEqual(bundle["metrics"]["market_no_vig"]["games"], 3)
        self.assertEqual(bundle["metrics"]["independent"]["matched_market"]["games"], 3)
        result = predict(
            bundle,
            features,
            game_id="12",
            variant="informed",
            spread=-5,
            home_total=114,
            n=100,
        )
        self.assertAlmostEqual(result["home_win"] + result["away_win"], 1.0)
        self.assertAlmostEqual(
            sum(result["home_spread"][key] for key in ("yes", "no", "push")), 1.0
        )
        self.assertTrue(0 <= result["home_over"]["push"] <= 1.0)
        legacy = dict(bundle, feature_schema=dict(bundle["feature_schema"], version=1))
        with self.assertRaisesRegex(ValueError, "rebuild features and retrain"):
            predict(
                legacy,
                dict(features, feature_schema=legacy["feature_schema"]),
                game_id="12",
                n=100,
            )

    def test_live_regime_pricing_requires_causal_prefix(self):
        games = [game(str(day), day) for day in range(1, 11)]
        plays = [
            play(
                sequence,
                1,
                clock,
                sequence,
                game_id=str(day),
                home_score=2 * sequence + day % 3,
                away_score=sequence // 2,
                event_at=ts(day, 18, sequence),
                known_at=ts(day, 18, sequence),
                received_at=ts(day, 18, sequence),
            )
            for day in range(1, 11)
            for sequence, clock in enumerate((660, 600, 540), 1)
        ]
        data = {"games": games, "plays": plays}
        for regime in ("continuous", "hmm"):
            with self.subTest(regime=regime):
                payload = build_features(data, "nba", regime=regime)
                model = train_features(
                    payload, "nba", backend="baseline", regime=regime
                )
                current = build_features(
                    data, "nba", regime=regime, as_of=ts(10, 18, 2)
                )
                with self.assertRaisesRegex(ValueError, "full earlier feature history"):
                    predict(model, current["rows"][-1], n=100)
                result = predict(model, current, game_id="10", n=100)
                self.assertEqual(result["cutoff"], ts(10, 18, 2))
                self.assertGreaterEqual(result["expected_home"], 5)
                self.assertFalse(result["final"])
                if regime == "hmm":
                    observations = [
                        row["observation"]
                        for row in current["rows"]
                        if row["game_id"] == "10"
                    ]
                    for posterior in model["state"].filter(observations):
                        self.assertAlmostEqual(sum(posterior), 1.0)
                    self.assertIn("no_hmm", model["metrics"])
