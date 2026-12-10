import gzip
import io
import tempfile
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from ballbuddy.ingestion import datasets


RECEIVED = "2025-05-02T00:00:00+00:00"
GAME = "0022400001"
TIP = "2025-01-11T00:30:00+00:00"


def task(provider, dataset, endpoint, params=None):
    league, season = ("ncaa", "2025") if provider == "cbbd" else ("nba", "2024-25")
    return dict(
        provider=provider,
        dataset=dataset,
        league=league,
        endpoint=endpoint,
        params=params or {},
        season=season,
        date="season",
        credits=0,
    )


def game(game_id=GAME, tip=TIP, **extra):
    return dict(
        dict(
            game_id=game_id,
            tip_utc=tip,
            league="nba",
            season="2024-25",
            home_id="1610612746",
            away_id="1610612738",
            home_name="LA Clippers",
            away_name="Boston Celtics",
            status="final",
        ),
        **extra,
    )


class DatasetTests(unittest.TestCase):
    def test_pilot_deduplicates_league_snapshots_and_ignores_unverified_tips(self):
        schedule = [
            game(),
            game("0022400002", "2025-01-10T19:33:00-05:00"),
            game("0022400003", "2025-01-12"),
            game("0022400004", "2025-01-13T00:30:00Z", status="postponed"),
            game("0012400001", "2024-10-04T00:30:00Z"),
        ]
        with patch.object(
            datasets, "fetch", side_effect=AssertionError("dry run attempted HTTP")
        ):
            plan = datasets.plan(
                "nba", ["odds"], "2024-25", "2024-25", schedule, vintage=RECEIVED
            )
        self.assertEqual(
            [row["params"]["date"] for row in plan["tasks"]],
            ["2025-01-10T18:30:00Z", "2025-01-11T00:15:00Z"],
        )
        self.assertEqual(plan["credits"], 60)
        self.assertTrue(all("vintage" not in row for row in plan["tasks"]))

    def test_pregame_and_dense_merge_tip_windows(self):
        schedule = [game(), game("0022400002", "2025-01-11T00:33:00Z")]
        pregame = datasets.plan(
            "nba", "odds", "2024-25", "2024-25", schedule, "pregame", vintage=RECEIVED
        )
        self.assertEqual(len(pregame["tasks"]), 5)
        self.assertEqual(pregame["tasks"][-1]["params"]["date"], "2025-01-11T00:25:00Z")
        dense = datasets.plan(
            "nba", "odds", "2024-25", "2024-25", schedule, "dense", vintage=RECEIVED
        )
        self.assertEqual(len(dense["tasks"]), 37)
        self.assertEqual(dense["tasks"][-1]["params"]["date"], "2025-01-11T03:30:00Z")

    def test_odds_preserve_snapshot_and_identity_without_fuzzy_time(self):
        request = task(
            "odds",
            "odds",
            "/v4/historical/sports/basketball_nba/odds",
            {"date": "2025-01-10T23:30:00Z"},
        )
        payload = {
            "timestamp": "2025-01-10T23:25:00Z",
            "data": [
                {
                    "id": "external-1",
                    "commence_time": TIP,
                    "home_team": "Los Angeles Clippers",
                    "away_team": "Boston Celtics",
                    "bookmakers": [
                        {
                            "key": "book",
                            "last_update": "2025-01-10T23:23:00Z",
                            "markets": [
                                {
                                    "key": "spreads",
                                    "last_update": "2025-01-10T23:24:00Z",
                                    "outcomes": [
                                        {
                                            "name": "LA Clippers",
                                            "price": "1.9",
                                            "point": -2.5,
                                        },
                                        {
                                            "name": "Boston Celtics",
                                            "price": "NaN",
                                            "point": 2.5,
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        known = datasets.normalize(request, payload, RECEIVED, [game()])
        (quote,) = known
        self.assertEqual(
            (quote["game_id"], quote["side"], quote["line"], quote["odds"]),
            (GAME, "home", -2.5, 1.9),
        )
        self.assertEqual(quote["snapshot_at"], "2025-01-10T23:25:00+00:00")
        self.assertEqual(quote["known_at"], quote["snapshot_at"])
        self.assertTrue(quote["reconstructed"])
        self.assertEqual(quote["requested_at"], "2025-01-10T23:30:00+00:00")
        self.assertEqual(quote["provider_updated_at"], "2025-01-10T23:24:00+00:00")
        self.assertEqual(quote["bookmaker_updated_at"], "2025-01-10T23:23:00+00:00")
        (ambiguous,) = datasets.normalize(
            request, payload, RECEIVED, [game(), game("0022400002")]
        )
        self.assertEqual(
            (ambiguous["game_id"], ambiguous["match_status"]), (None, "ambiguous")
        )
        (unmatched,) = datasets.normalize(
            request, payload, RECEIVED, [game(tip="2025-01-11T00:30:01Z")]
        )
        self.assertIsNone(unmatched["game_id"])
        self.assertEqual(
            datasets.normalize(request, dict(payload, data=[]), RECEIVED), []
        )
        with self.assertRaisesRegex(ValueError, "must precede"):
            datasets.normalize(
                request, dict(payload, timestamp="2025-01-10T23:31:00Z"), RECEIVED
            )

    def test_neutral_reverse_team_mapping_also_reverses_quote_side(self):
        req = task("odds", "odds", "/v4/sports/basketball_nba/odds")
        event = {
            "id": "e",
            "commence_time": TIP,
            "home_team": "Boston Celtics",
            "away_team": "LAC",
            "bookmakers": [
                {
                    "key": "book",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [{"name": "Boston Celtics", "price": 2.0}],
                        }
                    ],
                }
            ],
        }
        (quote,) = datasets.normalize(req, [event], RECEIVED, [game(neutral=True)])
        self.assertEqual(
            (quote["game_id"], quote["side"], quote["known_at"]),
            (GAME, "away", RECEIVED),
        )
        (quote,) = datasets.normalize(req, [event], RECEIVED, [game(neutral=False)])
        self.assertIsNone(quote["game_id"])

    def test_nba_schedule_uses_exact_source_tip_and_never_backdates_final(self):
        req = task("nba", "games", "/stats/scheduleleaguev2")
        row = {
            "gameId": GAME,
            "gameStatus": 3,
            "gameStatusText": "Final",
            "gameDateTimeUTC": TIP,
            "gameTimeUTC": "1900-01-01T00:30:00Z",
            "isNeutral": False,
            "homeTeam": {
                "teamId": 1610612746,
                "teamCity": "LA",
                "teamName": "Clippers",
                "score": 123,
            },
            "awayTeam": {
                "teamId": 1610612738,
                "teamCity": "Boston",
                "teamName": "Celtics",
                "score": 119,
            },
        }
        payload = {
            "leagueSchedule": {
                "seasonYear": req["season"],
                "gameDates": [
                    {
                        "games": [
                            row,
                            dict(
                                row,
                                gameId="0022400002",
                                gameDateTimeUTC=None,
                                gameStatus=1,
                                gameStatusText="TBD",
                            ),
                        ]
                    }
                ],
            }
        }
        final, unknown = datasets.normalize(req, payload, RECEIVED)
        self.assertEqual(
            (
                final["tip_utc"],
                final["known_at"],
                final["status"],
                final["home_points"],
            ),
            (TIP, RECEIVED, "final", 123),
        )
        self.assertIsNone(final["final_at"])
        self.assertIsNone(unknown["tip_utc"])
        self.assertIsNone(unknown["home_points"])
        payload["leagueSchedule"]["seasonYear"] = "2025-26"
        with self.assertRaisesRegex(ValueError, "different season"):
            datasets.normalize(req, payload, RECEIVED)

    def test_player_logs_keep_trade_team_and_missing_minutes(self):
        req = task("nba", "players", "/stats/playergamelogs")
        payload = {
            "resultSets": [
                {
                    "name": "PlayerGameLogs",
                    "headers": ["GAME_ID", "PLAYER_ID", "TEAM_ID", "MIN", "PTS"],
                    "rowSet": [
                        [GAME, 50, 7, "30:30", 16],
                        ["0022400002", 50, 8, "", None],
                    ],
                }
            ]
        }
        first, second = datasets.normalize(
            req, payload, RECEIVED, [game(final_at="2025-01-11T03:30:00Z")]
        )
        self.assertEqual(
            (first["player_id"], first["team_id"], second["team_id"]), ("50", "7", "8")
        )
        self.assertEqual(first["minutes"], 30.5)
        self.assertEqual(first["known_at"], "2025-01-11T03:30:00+00:00")
        self.assertIsNone(second["minutes"])
        self.assertIsNone(second["points"])
        self.assertIsNone(first["starter"])

    def test_box_score_dnp_does_not_become_zero_minute_appearance(self):
        req = task("nba", "players", "/stats/boxscoretraditionalv3", {"GameID": GAME})
        payload = {
            "boxScoreTraditional": {
                "gameId": GAME,
                "homeTeam": {
                    "teamId": 7,
                    "players": [
                        {
                            "personId": 50,
                            "position": "F",
                            "statistics": {"minutes": "31:30", "points": 16},
                        },
                        {
                            "personId": 51,
                            "position": "",
                            "comment": "DNP - Coach's Decision",
                            "statistics": {"minutes": "0:00", "points": 0},
                        },
                    ],
                },
                "awayTeam": {"teamId": 8, "players": []},
            }
        }
        starter, dnp = datasets.normalize(req, payload, RECEIVED)
        self.assertTrue(starter["starter"])
        self.assertTrue(dnp["dnp"])
        self.assertIsNone(dnp["minutes"])
        self.assertIsNone(dnp["points"])
        self.assertNotIn("status", dnp)

    def test_overtime_corrections_use_actual_edit_time_not_tip_plus_game_clock(self):
        req = task("nba", "plays", "/stats/playbyplayv3", {"GameID": GAME})
        payload = {
            "game": {
                "gameId": GAME,
                "actions": [
                    {
                        "actionNumber": 511,
                        "period": 4,
                        "clock": "PT00M00.00S",
                        "scoreHome": "102",
                        "scoreAway": "102",
                        "actionType": "period",
                    },
                    {
                        "actionNumber": 512,
                        "period": 5,
                        "clock": "PT05M00.00S",
                        "personId": 123,
                        "personIdsFilter": [123],
                        "teamId": 7,
                        "actionType": "substitution",
                        "subType": "in",
                        "timeActual": "2025-01-11T03:00:00Z",
                        "edited": "2025-01-11T03:00:02Z",
                    },
                ],
            }
        }
        end, ot = datasets.normalize(req, payload, RECEIVED)
        self.assertIsNone(end["event_at"])
        self.assertEqual(end["known_at"], RECEIVED)
        self.assertEqual(
            (ot["period"], ot["clock"], ot["incoming_player_id"], ot["participants"]),
            (5, 300.0, "123", ["123"]),
        )
        self.assertEqual(ot["event_at"], "2025-01-11T03:00:00+00:00")
        self.assertEqual(ot["known_at"], "2025-01-11T03:00:02+00:00")

    def test_nba_stats_tied_action_numbers_keep_distinct_actions_in_response_order(
        self,
    ):
        req = task("nba", "plays", datasets.NBA_PLAYS, {"GameID": GAME})
        first = dict(
            actionNumber=37,
            actionId=25,
            period=1,
            clock="PT08M50.00S",
            actionType="Turnover",
        )
        second = dict(first, actionId=26, actionType="", edited="2025-01-11T00:34:00Z")
        following = dict(first, actionNumber=38, actionId=27, clock="PT08M49.00S")
        payload = {
            "game": {"gameId": GAME, "actions": [following, first, first, second]}
        }
        rows = datasets.normalize(req, payload, RECEIVED)
        self.assertEqual(
            [(r["event_id"], r["sequence"], r["kind"]) for r in rows],
            [("25", 37, "Turnover"), ("26", 38, None), ("27", 39, "Turnover")],
        )
        self.assertIsNone(rows[1]["event_at"])
        self.assertEqual(rows[1]["known_at"], "2025-01-11T00:34:00+00:00")
        payload["game"]["actions"] = [first, dict(first, actionType="Foul")]
        with self.assertRaisesRegex(ValueError, "conflicting duplicate plays"):
            datasets.normalize(req, payload, RECEIVED)
        payload["game"]["actions"] = [first, dict(second, actionId=None)]
        with self.assertRaisesRegex(ValueError, "missing action IDs"):
            datasets.normalize(req, payload, RECEIVED)

    def test_cbbd_splits_at_1000_player_team_rows_and_3000_games(self):
        plan = datasets.plan(
            "ncaa", ["players", "games", "odds"], "2025", "2025", vintage=RECEIVED
        )
        for dataset, cap in (("players", 1000), ("games", 3000), ("odds", 3000)):
            req = next(row for row in plan["tasks"] if row["dataset"] == dataset)
            self.assertEqual(datasets.split_task(req, [{}] * (cap - 1)), [])
            left, right = datasets.split_task(req, [{}] * cap)
            self.assertEqual(
                left["params"]["startDateRange"], req["params"]["startDateRange"]
            )
            self.assertEqual(
                right["params"]["endDateRange"], req["params"]["endDateRange"]
            )
            self.assertEqual(
                datetime.fromisoformat(left["params"]["endDateRange"])
                + timedelta(milliseconds=1),
                datetime.fromisoformat(right["params"]["startDateRange"]),
            )

    def test_cbbd_lines_do_not_claim_pregame_snapshot_or_synthetic_prices(self):
        req = task("cbbd", "odds", "/lines")
        rows = datasets.normalize(
            req,
            [
                {
                    "gameId": 5,
                    "startDate": "2025-02-15T00:00:00Z",
                    "homeTeam": "A",
                    "awayTeam": "B",
                    "lines": [
                        {
                            "provider": "Book",
                            "spread": -2.5,
                            "spreadOpen": -1.5,
                            "homeMoneyline": -125,
                            "awayMoneyline": 105,
                            "overUnder": 140.5,
                        }
                    ],
                }
            ],
            RECEIVED,
        )
        home_moneyline = next(
            r for r in rows if r["side"] == "home" and r["market"] == "h2h"
        )
        self.assertEqual(home_moneyline["odds"], 1.8)
        self.assertIsNone(home_moneyline["tip_utc"])
        self.assertTrue(
            all(r["snapshot_at"] is None and r["known_at"] == RECEIVED for r in rows)
        )
        opened = [r for r in rows if r["line_type"] == "opening"]
        self.assertEqual(
            {(r["side"], r["line"], r["odds"]) for r in opened},
            {("home", -1.5, None), ("away", 1.5, None)},
        )

    def test_cbbd_tbd_time_and_nested_player_statistics(self):
        req = task("cbbd", "games", "/games")
        (row,) = datasets.normalize(
            req,
            [
                {
                    "id": 5,
                    "startDate": "2025-02-15T00:00:00Z",
                    "startTimeTbd": True,
                    "homeTeamId": 7,
                    "awayTeamId": 8,
                    "homePoints": None,
                    "status": "scheduled",
                }
            ],
            RECEIVED,
        )
        self.assertIsNone(row["tip_utc"])
        self.assertIsNone(row["home_points"])
        req = task("cbbd", "players", "/games/players")
        (player,) = datasets.normalize(
            req,
            [
                {
                    "gameId": 5,
                    "teamId": 7,
                    "players": [
                        {
                            "athleteId": 12,
                            "minutes": None,
                            "starter": False,
                            "rebounds": {"total": 4},
                            "fieldGoals": {"attempted": 3},
                        }
                    ],
                }
            ],
            RECEIVED,
        )
        self.assertEqual(
            (player["team_id"], player["rebounds"], player["fga"]), ("7", 4, 3)
        )
        self.assertIsNone(player["minutes"])
        self.assertIs(player["starter"], False)

    def test_injury_dataset_is_not_plannable_or_normalizable(self):
        with self.assertRaisesRegex(ValueError, "datasets must be chosen from"):
            datasets.plan("nba", ["injuries"], "2024-25", "2024-25")
        with self.assertRaisesRegex(ValueError, "unsupported provider dataset"):
            datasets.normalize(
                task("nba", "injuries", "official-injury-report"), {}, RECEIVED
            )

    def test_zstd_parquet_round_trip_and_external_schedule_file(self):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("requires research extra")
        rows = [game(), game("0022400002", None)]
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("json", "parquet"):
                path = Path(folder) / f"schedule.{ext}"
                datasets.export_schedule(path, rows)
                loaded = datasets.load_schedule(path)
                self.assertEqual(
                    [(r["game_id"], r["tip_utc"]) for r in loaded],
                    [(GAME, TIP), ("0022400002", None)],
                )
        document = pq.ParquetFile(
            io.BytesIO(
                datasets.parquet(
                    "plays", [dict(game_id=GAME, sequence=1, participants=["12"])]
                )
            )
        )
        self.assertEqual(document.metadata.row_group(0).column(0).compression, "ZSTD")
        self.assertEqual(document.read().to_pylist()[0]["participants"], ["12"])
        self.assertIn(
            "game_id",
            pq.ParquetFile(io.BytesIO(datasets.parquet("odds", []))).schema_arrow.names,
        )

    def test_sync_vintages_mutable_requests_without_rekeying_season_schedule_every_poll(
        self,
    ):
        first = datasets.sync_plan(
            "nba", "2025-01-11T01:06:00Z", [game(status="in_progress")]
        )
        second = datasets.sync_plan(
            "nba", "2025-01-11T01:11:00Z", [game(status="in_progress")]
        )
        self.assertEqual(first["credits"], 3)
        self.assertEqual(first["tasks"][0], second["tasks"][0])
        self.assertNotEqual(first["tasks"][2]["vintage"], second["tasks"][2]["vintage"])
        self.assertIn(f"playbyplay_{GAME}.json", first["tasks"][3]["endpoint"])

    def test_fetch_sends_once_with_header_auth_and_stops_on_oversized_decoded_body(
        self,
    ):
        requests = []
        body = b'{"data":[]}'

        class Response:
            status_code = 429
            headers = {
                "X-Requests-Remaining": "0",
                "Retry-After": "60",
                "Set-Cookie": "not quota",
            }

            async def aiter_bytes(self, chunk_size):
                yield body[:4]
                yield body[4:]

        @asynccontextmanager
        async def stream_response(method, url, *, params, headers):
            requests.append((method, url, params, headers))
            yield Response()

        class Client:
            stream = staticmethod(stream_response)

        @asynccontextmanager
        async def client(**kwargs):
            yield Client()

        req = task("odds", "odds", "/v4/sports/basketball_nba/odds", {"regions": "us"})
        with (
            patch.dict("os.environ", {"ODDS_API_KEY": "test-key"}),
            patch.object(datasets.httpx, "AsyncClient", client),
        ):
            self.assertEqual(
                datasets.fetch(req),
                (429, {"x-requests-remaining": "0", "retry-after": "60"}, body),
            )
            method, url, params, headers = requests.pop()
            self.assertEqual(
                (method, url, params),
                (
                    "GET",
                    "https://api.the-odds-api.com" + req["endpoint"],
                    {"regions": "us"},
                ),
            )
            self.assertEqual(headers["x-api-key"], "test-key")
            with (
                patch.object(datasets, "MAX_BODY_BYTES", 5),
                self.assertRaisesRegex(RuntimeError, "safety limit"),
            ):
                datasets.fetch(req)
            self.assertEqual(len(requests), 1)

    def test_nba_stats_fetch_bounds_gzip_and_returns_original_json(self):
        body = b'{"data":"' + b"0" * 1024 + b'"}'
        wire = gzip.compress(body)
        calls = []

        class Client:
            @asynccontextmanager
            async def stream(self, method, url, *, params, headers):
                calls.append((method, url, params, headers))
                yield self

            status_code = 200
            headers = {"content-encoding": "gzip"}

            async def aiter_raw(self, **_):
                yield wire

        @asynccontextmanager
        async def client(**options):
            self.assertFalse(options["follow_redirects"])
            yield Client()

        req = task(
            "nba",
            "games",
            datasets.NBA_SCHEDULE,
            {"Season": "2024-25", "LeagueID": "00"},
        )
        with patch.object(datasets.httpx, "AsyncClient", client):
            self.assertEqual(datasets.fetch(req), (200, {}, body))
            with (
                patch.object(datasets, "MAX_BODY_BYTES", len(wire)),
                self.assertRaisesRegex(RuntimeError, "safety limit"),
            ):
                datasets.fetch(req)
        self.assertEqual(len(calls), 2)

    def test_cbbd_preserves_period_clock_and_uses_schedule_game_id_when_time_tbd(self):
        schedule = [
            dict(
                game_id="5", season="2025", league="ncaa", tip_utc=None, status="final"
            )
        ]
        plan = datasets.plan(
            "ncaa", "plays", "2025", "2025", schedule, vintage=RECEIVED
        )
        (req,) = plan["tasks"]
        self.assertEqual(req["endpoint"], "/plays/game/5")
        first, second = datasets.normalize(
            req,
            [
                {
                    "id": 9,
                    "gameId": 5,
                    "period": 2,
                    "secondsRemaining": 0,
                    "homeScore": 71,
                    "awayScore": 71,
                    "playType": "EndPeriod",
                },
                {
                    "id": 2,
                    "gameId": 5,
                    "period": 3,
                    "secondsRemaining": 300,
                    "homeScore": 71,
                    "awayScore": 71,
                    "playType": "StartPeriod",
                    "participants": [{"id": 11, "name": "Player"}],
                },
            ],
            RECEIVED,
        )
        self.assertEqual(
            [(r["sequence"], r["period"], r["clock"]) for r in (first, second)],
            [(1, 2, 0), (2, 3, 300)],
        )
        self.assertIsNone(second["event_at"])
        self.assertEqual(second["participants"], ["11"])
