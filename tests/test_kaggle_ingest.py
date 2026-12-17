import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from ballbuddy.data import Game
from ballbuddy.ingestion import datasets as ds, kaggle
from ballbuddy.ingestion.catalog import manifests, read_rows, scan_manifests
from ballbuddy.ingestion.runner import Ingestion, migrate, seal_plan
from ballbuddy.ingestion.storage import LocalStore, sha256
from ballbuddy.intelligence import _live_rows


class KaggleIngestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = LocalStore(self.root / "state")
        self.db = self.store.d1
        migrate(self.db)
        self.gid = "0022500029"
        self.season = "2025-26"
        self.tip = "2025-10-25T02:00:00+00:00"
        self.game = dict(
            game_id=self.gid,
            season=self.season,
            league="nba",
            status="final",
            tip_utc=self.tip,
            home_id="123",
            away_id="456",
            home_points=95,
            away_points=100,
        )
        self.tasks = [
            dict(
                provider="nba",
                league="nba",
                season=self.season,
                dataset=kind,
                endpoint=endpoint,
                params={"GameID": self.gid},
                date="2025-10-25",
                credits=0,
            )
            for kind, endpoint in kaggle._ENDPOINTS.items()
        ]
        self.plan = seal_plan({"tasks": self.tasks}, "nba", [self.game])
        self.digests = {}
        replacement = patch.object(kaggle, "_FILES", self.digests)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.csv(
            "Games.csv",
            [
                dict(
                    gameId=str(int(self.gid)),
                    hometeamId="123",
                    awayteamId="456",
                    homeScore=95,
                    awayScore=100,
                    hometeamCity="Portland",
                    hometeamName="Home",
                    awayteamCity="Seattle",
                    awayteamName="Away",
                )
            ],
        )
        traditional = dict.fromkeys(ds._BOX_STATS.values(), 0)
        advanced = dict.fromkeys(ds._ADVANCED_STATS.values(), 99)
        self.csv(
            "TeamStatisticsExtended.csv",
            [
                dict(
                    traditional,
                    **advanced,
                    gameId=self.gid,
                    teamId=tid,
                    teamScore=score,
                    numMinutes=240,
                )
                for tid, score in (("123", 95), ("456", 100))
            ],
        )
        players = [
            dict(
                traditional,
                gameId=self.gid,
                firstName="Player",
                lastName=str(pid),
                personId=str(pid),
                home=home,
                playerteamId="",
                playerteamCity=city,
                playerteamName=team,
                numMinutes=48,
                points=points,
                startingPosition="G",
                comment="",
            )
            for home, city, team, start, points in (
                (1, "Portland", "Home", 10, 19),
                (0, "Seattle", "Away", 20, 20),
            )
            for pid in range(start, start + 5)
        ]
        players.append(
            dict(
                players[0],
                personId="30",
                numMinutes="",
                points=0,
                comment="private absence reason",
            )
        )
        unknown = dict(players[-1], personId="31", comment="")
        self.csv("PlayerStatistics.csv", [*players, unknown])
        self.csv(
            "PlayerStatisticsExtended.csv",
            [dict(row, **advanced) for row in players[:-1]],
        )
        self.plays(95)

    def csv(self, filename, rows):
        path = self.root / filename
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        self.digests[filename] = sha256(path.read_bytes())

    def plays(self, home_score):
        path = self.root / "PlayByPlay.parquet"
        base = dict(
            gameId=str(int(self.gid)),
            period=4,
            clock="PT00M00.00S",
            actionNumber=4,
            scoreHome=home_score,
            scoreAway=100,
            timeActual="2025-10-25T04:20:00Z",
            personId="10",
            teamId="123",
            actionType="substitution",
            subType="",
            description="",
            subsInPersonId="11",
            personIdsFilter=["10"],
        )
        pq.write_table(
            pa.Table.from_pylist(
                [
                    dict(base, orderNumber=50, actionId=40),
                    dict(
                        base,
                        orderNumber=60,
                        actionId=41,
                        period=0,
                        actionType="game",
                        subType="end",
                    ),
                ]
            ),
            path,
        )
        self.digests[path.name] = sha256(path.read_bytes())

    def run_import(self, apply=False):
        return kaggle.import_snapshot(
            self.db, self.plan, self.root, store=self.store if apply else None
        )

    def collect_direct(self, *, vintage=False):
        task = next(t for t in self.tasks if t["dataset"] == "plays")
        if vintage:
            task = dict(task, vintage="2025-10-25")
        runner = Ingestion(self.store)
        plan = seal_plan({"tasks": [task]}, "nba", [self.game])
        run = runner.apply(plan, max_calls=1, max_credits=0)
        payload = {
            "game": {
                "gameId": self.gid,
                "actions": [
                    {
                        "period": 4,
                        "clock": "PT00M00.00S",
                        "actionNumber": 12,
                        "scoreHome": 95,
                        "scoreAway": 100,
                    }
                ],
            }
        }
        result = runner.work(
            "nba", run, fetch=lambda _: (200, {}, json.dumps(payload).encode())
        )
        self.assertEqual(result["status"], "complete")

    def test_compare_apply_and_keep_provenance(self):
        result = self.run_import()
        self.assertEqual({p["status"] for p in result["pairs"]}, {"importable"})
        self.assertEqual(manifests(self.store, "nba"), [])
        self.assertFalse((self.store.root / "objects").exists())
        self.assertEqual(self.run_import(True)["published"], 3)
        self.assertEqual(self.run_import(True)["published"], 0)
        self.assertEqual(
            {p["status"] for p in self.run_import()["pairs"]}, {"already_imported"}
        )
        self.assertEqual(self.db.query("SELECT id FROM request_receipts"), [])
        refs = {r["dataset"]: r for r in manifests(self.store, "nba")}
        players = list(read_rows(self.store, refs["boxscores"]))
        self.assertEqual(len(players), 12)
        dnp = next(row for row in players if row["player_id"] == "30")
        self.assertEqual(
            (dnp["team_id"], dnp["tip_utc"], dnp["dnp"], dnp["minutes"]),
            ("123", self.tip, True, None),
        )
        self.assertNotIn("private absence reason", str(dnp))
        unknown = next(row for row in players if row["player_id"] == "31")
        self.assertEqual(
            (unknown["minutes"], unknown["dnp"], unknown["points"]), (None, None, None)
        )
        self.assertEqual(refs["roster_memberships"]["rows"], 10)
        rows = list(read_rows(self.store, refs["plays"]))
        self.assertEqual(
            [(r["event_id"], r["sequence"], r["period"]) for r in rows],
            [("40", 1, 4), ("41", 2, 4)],
        )
        self.assertEqual(
            (rows[0]["incoming_player_id"], rows[0]["outgoing_player_id"]), ("11", "10")
        )
        self.assertEqual(rows[0]["event_at"], "2025-10-25T04:20:00+00:00")
        self.assertEqual(rows[0]["known_at"], rows[0]["received_at"])
        self.assertTrue(rows[0]["reconstructed"])
        game = Game("nba", self.gid, self.tip, "123", "456", 95, 100)
        self.assertEqual(list(_live_rows(game, rows, [], True, None)), [])
        self.collect_direct(vintage=True)
        plays = next(p for p in self.run_import()["pairs"] if p["dataset"] == "plays")
        self.assertEqual(plays["status"], "already_nba")
        refs = list(scan_manifests(self.store, "nba", [self.season], ["plays"]))
        (direct,) = refs
        self.assertEqual(direct["provider"], "nba")
        self.assertEqual(list(read_rows(self.store, direct))[0]["sequence"], 12)

    def test_bad_plays_not_published_and_nba_already_present_wins(self):
        self.plays(94)
        first = self.run_import()
        plays = next(p for p in first["pairs"] if p["dataset"] == "plays")
        self.assertEqual(plays["status"], "needs_nba")
        self.collect_direct()
        result = self.run_import(True)
        self.assertEqual(result["published"], 2)
        self.assertEqual(
            next(p for p in result["pairs"] if p["dataset"] == "plays")["status"],
            "already_nba",
        )
        self.assertEqual(
            [r["provider"] for r in manifests(self.store, "nba", dataset="plays")],
            ["nba"],
        )

    def test_advanced_requires_active_players_from_traditional_box(self):
        with (self.root / "PlayerStatistics.csv").open(newline="") as stream:
            players = list(csv.DictReader(stream))
        self.csv(
            "PlayerStatistics.csv",
            [*players, dict(players[0], personId="32", numMinutes=1, points=0)],
        )
        pairs = {p["dataset"]: p["status"] for p in self.run_import()["pairs"]}
        self.assertEqual(pairs["teams"], "importable")
        self.assertEqual(pairs["advanced"], "needs_nba")

    def test_direct_publication_between_compare_and_apply_wins(self):
        def progress(message):
            if message == "Validating and ordering archived play-by-play":
                self.collect_direct(vintage=True)

        result = kaggle.import_snapshot(
            self.db, self.plan, self.root, store=self.store, progress=progress
        )
        self.assertEqual(result["published"], 2)
        self.assertEqual(result["already_present_or_completed_during_apply"], 1)
        self.assertEqual(
            self.db.query("SELECT provider FROM ingestion_tasks WHERE dataset='plays'"),
            [{"provider": "nba"}],
        )

    def test_checksum_mismatch_has_no_side_effects(self):
        (self.root / "PlayerStatistics.csv").write_text("not the audited data")
        with self.assertRaisesRegex(
            ValueError, "checksum mismatch: PlayerStatistics.csv"
        ):
            self.run_import(True)
        self.assertEqual(self.db.query("SELECT id FROM ingestion_runs"), [])
        self.assertFalse((self.store.root / "objects").exists())
