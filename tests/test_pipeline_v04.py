import gzip
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from botocore.exceptions import ClientError

from ballbuddy.cloud import D1, R2, Store, work_once
from ballbuddy.ingestion import datasets
from ballbuddy.ingestion.catalog import (
    audit,
    export_schedule,
    manifests,
    pin,
    read_rows,
)
from ballbuddy.ingestion.runner import Ingestion, migrate, seal_plan
from ballbuddy.ingestion.storage import CloudflareStore, SQLite
from ballbuddy.manifest_compute import (
    _publish_native,
    approve,
    migrate_registry,
    predict_file,
    research_artifact,
    run,
)
from ballbuddy.markets.archive import MarketArchive
from ballbuddy.markets.replay import replay
from ballbuddy.providers import Kalshi


class MemoryS3:
    def __init__(self):
        self.objects = {}

    @staticmethod
    def error(status):
        return ClientError({"ResponseMetadata": {"HTTPStatusCode": status}}, "fixture")

    def put_object(self, *, Bucket, Key, Body, Metadata, IfNoneMatch):
        if IfNoneMatch == "*" and Key in self.objects:
            raise self.error(412)
        self.objects[Key] = Body, Metadata

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise self.error(404)
        body, metadata = self.objects[Key]
        return {"Body": io.BytesIO(body), "Metadata": metadata}


def fixture_games(days=45):
    start = datetime(2024, 11, 1, 22, tzinfo=timezone.utc)
    return [
        {
            "gameId": f"0022400{i:03d}",
            "gameDateTimeUTC": (start + timedelta(days=i)).isoformat(),
            "gameStatus": 3,
            "isNeutral": False,
            "homeTeam": {
                "teamId": 1610612746,
                "teamCity": "LA",
                "teamName": "Clippers",
                "score": 99 + i % 13,
            },
            "awayTeam": {
                "teamId": 1610612738,
                "teamCity": "Boston",
                "teamName": "Celtics",
                "score": 101 + i % 7,
            },
        }
        for i in range(1, days + 1)
    ]


class PipelineTests(unittest.TestCase):
    def test_fixture_r2_manifest_feature_model_and_probabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s3 = MemoryS3()
            db = D1.__new__(D1)
            db.query = SQLite(root / "metadata.sqlite").query
            r2 = R2.__new__(R2)
            r2.s3, r2.prefix, r2.bucket = s3, "ballbuddy", "test"
            store = CloudflareStore(r2=r2, d1=db)
            migrate(store.d1)
            migrate_registry(store.d1)
            clock = [datetime(2025, 1, 15, tzinfo=timezone.utc).timestamp()]
            ingest = Ingestion(store, now=lambda: clock[0])
            season = "2024-25"
            games = fixture_games()
            results = {
                "leagueSchedule": {
                    "seasonYear": season,
                    "gameDates": [{"games": games}],
                }
            }
            plan = datasets.plan("nba", ["games"], season, season, vintage="2025-01-14")
            run_id = ingest.apply(seal_plan(plan, "nba"), max_calls=1, max_credits=0)
            self.assertEqual(
                ingest.work(
                    "nba",
                    run_id,
                    fetch=lambda t: (200, {}, json.dumps(results).encode()),
                )["rows"],
                len(games),
            )
            schedule = export_schedule(store, "nba", [season])
            self.assertEqual(len(schedule), len(games))
            plan = datasets.plan(
                "nba",
                ["odds", "players"],
                season,
                season,
                schedule,
                pilot_days=1,
                vintage="2025-01-14",
            )
            plan["tasks"] = [
                t
                for t in plan["tasks"]
                if t["dataset"] == "odds"
                or t["params"]["SeasonType"] == "Regular Season"
            ]
            plan["tasks"].extend(
                datasets.plan(
                    "nba",
                    ["plays", "teams", "advanced"],
                    season,
                    season,
                    schedule[:1],
                    vintage="2025-01-14",
                )["tasks"]
            )
            doc = seal_plan(plan, "nba", schedule)
            ingest.set_quota(
                "odds", int(clock[0]) - 100, int(clock[0]) + 1000, doc["credits"]
            )
            run_id = ingest.apply(
                doc, max_calls=doc["calls"], max_credits=doc["credits"], approved=True
            )

            def response(t):
                if t["dataset"] == "odds":
                    first = schedule[0]
                    payload = {
                        "timestamp": t["params"]["date"],
                        "data": [
                            {
                                "id": "fixture-event",
                                "commence_time": first["tip_utc"],
                                "home_team": "LA Clippers",
                                "away_team": "Boston Celtics",
                                "bookmakers": [
                                    {
                                        "key": "sample",
                                        "markets": [
                                            {
                                                "key": "h2h",
                                                "outcomes": [
                                                    {
                                                        "name": "LA Clippers",
                                                        "price": 1.95,
                                                    },
                                                    {
                                                        "name": "Boston Celtics",
                                                        "price": 1.95,
                                                    },
                                                ],
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                elif t["dataset"] == "plays":
                    g = games[0]
                    payload = {
                        "game": {
                            "gameId": g["gameId"],
                            "actions": [
                                {
                                    "actionNumber": 1,
                                    "period": 4,
                                    "clock": "PT00M00.00S",
                                    "actionType": "period",
                                    "scoreHome": str(g["homeTeam"]["score"]),
                                    "scoreAway": str(g["awayTeam"]["score"]),
                                }
                            ],
                        }
                    }
                elif t["dataset"] == "teams":
                    payload = {
                        "boxScoreTraditional": {
                            "gameId": games[0]["gameId"],
                            "homeTeam": {
                                "teamId": 1610612746,
                                "statistics": {"points": 100},
                                "players": [
                                    {
                                        "personId": 7,
                                        "position": "G",
                                        "statistics": {
                                            "minutes": "32:00",
                                            "points": 22,
                                        },
                                    },
                                    {
                                        "personId": 8,
                                        "comment": "private-absence-reason",
                                        "statistics": {"minutes": "0:00"},
                                    },
                                ],
                            },
                            "awayTeam": {
                                "teamId": 1610612738,
                                "statistics": {"points": 102},
                                "players": [],
                            },
                        }
                    }
                elif t["dataset"] == "advanced":
                    payload = {
                        "boxScoreAdvanced": {
                            "gameId": games[0]["gameId"],
                            "homeTeam": {
                                "teamId": 1610612746,
                                "statistics": {"possessions": 93},
                                "players": [
                                    {
                                        "personId": 7,
                                        "statistics": {"usagePercentage": 0.21},
                                    }
                                ],
                            },
                            "awayTeam": {
                                "teamId": 1610612738,
                                "statistics": {"possessions": 93},
                                "players": [],
                            },
                        }
                    }
                else:
                    columns = [
                        "GAME_ID",
                        "PLAYER_ID",
                        "PLAYER_NAME",
                        "TEAM_ID",
                        "MIN",
                        "PTS",
                        "PLUS_MINUS",
                    ]
                    payload = {
                        "resultSets": [
                            {
                                "name": "PlayerGameLogs",
                                "headers": columns,
                                "rowSet": [
                                    [
                                        g["game_id"],
                                        7,
                                        "Fixture Player",
                                        1610612746,
                                        32,
                                        22,
                                        5,
                                    ]
                                    for g in schedule
                                ],
                            }
                        ]
                    }
                return 200, {}, json.dumps(payload).encode()

            for _ in doc["tasks"]:
                clock[0] += 1
                self.assertEqual(
                    ingest.work("nba", run_id, fetch=response)["status"], "complete"
                )
            (box_ref,) = manifests(store, "nba", season, "boxscores")
            played, absent = read_rows(store, box_ref)
            self.assertEqual((played["player_id"], played["minutes"]), ("7", 32))
            self.assertTrue(absent["dnp"])
            self.assertNotIn("status", absent)
            self.assertNotIn(
                b"private-absence-reason",
                gzip.decompress(store.get(box_ref["raw_key"])),
            )
            (receipt,) = db.query(
                "SELECT id FROM request_receipts WHERE fingerprint=?",
                (box_ref["fingerprint"],),
            )
            journal = store.get(f"receipts/{receipt['id']}.json.gz")
            self.assertNotIn(b"private-absence-reason", gzip.decompress(journal))
            # Index old injury metadata with a deliberately unreadable object.
            old = dict(
                doc["tasks"][0],
                provider="nba",
                dataset="injuries",
                endpoint="official-injury-report",
            )
            ingest._register(run_id, [old])
            db.query(
                "UPDATE ingestion_tasks SET status='complete', manifests=? WHERE dataset='injuries'",
                (
                    json.dumps(
                        {
                            "season": {
                                "key": "not-accessed",
                                "dataset": "injuries",
                                "rows": 1,
                            }
                        }
                    ),
                ),
            )
            report = audit(store, "nba", season, schedule=schedule)
            self.assertEqual(
                (report["rows"]["players"], report["checks"]["unmatched_odds"]),
                (len(games), 0),
            )
            self.assertEqual(
                (
                    report["rows"]["plays"],
                    report["rows"]["boxscores"],
                    report["rows"]["advanced"],
                ),
                (1, 2, 3),
            )
            self.assertEqual(report["rows"]["roster_memberships"], len(games) + 1)
            manifest = pin(store, "nba", [season])
            self.assertNotIn("injuries", manifest["by_dataset"])
            manifest = manifest["manifest"]
            spec = dict(
                league="nba",
                manifest=manifest,
                task="feature-build",
                backend="baseline",
                regime="pregame",
                reconstructed=True,
            )
            features, freport = run(store, spec, "cpu")
            bundle, mreport = run(store, dict(spec, task="train"), "cpu")
            self.assertEqual(research_artifact(store, freport["artifact"]), features)
            self.assertEqual(
                approve(store, "nba", mreport["artifact"])["state"], "approved"
            )
            self.assertGreater(mreport["metrics"]["independent"]["games"], 0)
            (root / "model.pkl").write_bytes(bundle)
            (root / "features.json.gz").write_bytes(features)
            forecast = predict_file(
                root / "model.pkl",
                root / "features.json.gz",
                games[-1]["gameId"],
                total=205.0,
            )
            self.assertAlmostEqual(forecast["home_win"] + forecast["away_win"], 1)
            self.assertAlmostEqual(
                sum(forecast["over_total"][k] for k in ("yes", "no", "push")), 1
            )
            from ballbuddy.ingestion.storage import encode
            from streamlit.testing.v1 import AppTest

            legacy = Store(r2=r2, d1=db)
            request = legacy.put(encode(spec), "manifest-task-v04", "nba")
            job = db.enqueue("nba", "baseline", "auto", "pregame", request)
            db.heartbeat("gpu-fixture", "cuda")
            self.assertIsNone(work_once(legacy, device="cpu"))
            remote = work_once(legacy, device="cuda")
            self.assertIsNotNone(remote)
            self.assertEqual(remote["job"], job)
            self.assertEqual(
                legacy.get(remote["artifact"]),
                research_artifact(store, remote["artifact"]),
            )
            with patch("ballbuddy.dashboard_v04.CloudflareStore", return_value=store):
                script = (
                    Path(__file__).resolve().parents[1]
                    / "src"
                    / "ballbuddy"
                    / "dashboard.py"
                )
                dashboard = AppTest.from_file(str(script)).run()
                dashboard.text_input(key="bb_v04_season_nba").set_value(season)
                dashboard.checkbox(key="bb_v04_read").check().run()
                self.assertFalse(dashboard.exception)
                self.assertTrue(
                    any(
                        "dataset" in frame.value.columns
                        for frame in dashboard.dataframe
                    )
                )
                dashboard.selectbox(key="bb_v04_page").select("Player Intel").run()
                self.assertEqual(
                    dashboard.selectbox(key="bb_v04_dataset").options,
                    ["players", "boxscores", "advanced", "roster_memberships"],
                )

    def test_native_tree_artifacts_match_the_fitted_models(self):
        from catboost import CatBoostRegressor
        from xgboost import XGBRegressor
        import numpy as np
        from ballbuddy.ingestion.storage import LocalStore

        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(tmp)
            x = np.arange(24, dtype=float).reshape(12, 2)
            y = x[:, 0] ** 2
            original = (
                XGBRegressor(n_estimators=3, n_jobs=1, device="cpu").fit(x, y),
                CatBoostRegressor(
                    iterations=3,
                    verbose=False,
                    thread_count=1,
                    allow_writing_files=False,
                ).fit(x, y),
            )
            model = SimpleNamespace(models=original)
            refs = _publish_native(store, {"models": {"fixture": {"model": model}}})
            self.assertEqual([r["format"] for r in refs], ["ubj", "cbm"])
            for ref, tree in zip(refs, original, strict=True):
                blob = store.get(ref["key"], ref["sha"])
                if ref["format"] == "ubj":
                    restored = XGBRegressor()
                    restored.load_model(bytearray(blob))
                else:
                    path = Path(tmp) / "tree.cbm"
                    path.write_bytes(blob)
                    restored = CatBoostRegressor()
                    restored.load_model(path)
                np.testing.assert_allclose(
                    restored.predict(x), tree.predict(x), rtol=1e-6
                )

    def test_kalshi_read_only_routes_and_stale_quote_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            s3 = MemoryS3()
            store = CloudflareStore(
                r2=SimpleNamespace(s3=s3, prefix="ballbuddy", bucket="test"),
                d1=SQLite(Path(tmp) / "metadata.sqlite"),
            )
            migrate(store.d1)
            capture = MarketArchive(store, records=4)
            provider = Kalshi(capture)
            seen = []

            def handle(req):
                seen.append((req.method, req.url.path, dict(req.url.params)))
                if req.url.path.endswith("/historical/markets"):
                    return httpx.Response(
                        200,
                        json={
                            "markets": [
                                {
                                    "ticker": "SECOND"
                                    if "cursor" in req.url.params
                                    else "FIRST"
                                }
                            ],
                            "cursor": "" if "cursor" in req.url.params else "next",
                        },
                    )
                return httpx.Response(200, json={"candlesticks": []})

            with httpx.Client(
                base_url="https://fixture.invalid/trade-api/v2/",
                transport=httpx.MockTransport(handle),
            ) as client:
                with patch.object(provider, "client", client):
                    self.assertEqual(
                        len(list(provider.markets("SERIES", historical=True))), 2
                    )
                    self.assertEqual(
                        provider.historical_candles("FIRST", 0, 120, 1),
                        {"candlesticks": []},
                    )
            capture.flush()
            self.assertEqual([m for m, _, _ in seen], ["GET"] * 3)
            self.assertEqual(seen[1][2]["cursor"], "next")
            (data,) = list(s3.objects.values())
            self.assertNotIn(b'"kind":"quote"', gzip.decompress(data[0]))
        quote = {
            "probability": 0.8,
            "bid": 0.45,
            "ask": 0.5,
            "bid_depth": 10,
            "ask_depth": 10,
        }
        result = replay(
            [
                dict(
                    quote,
                    received_at="2025-01-10T12:02:00Z",
                    observed_at="2025-01-10T12:00:00Z",
                ),
                dict(quote, received_at="2025-01-10T12:02:01Z", gap=True),
            ]
        )
        self.assertEqual(result["fills"], 0)
        self.assertEqual(
            (result["coverage"]["stale_quotes"], result["coverage"]["rejected_quotes"]),
            (1, 1),
        )


if __name__ == "__main__":
    unittest.main()
