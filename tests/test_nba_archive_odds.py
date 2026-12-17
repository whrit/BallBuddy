import json
import sqlite3
import sys
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow.parquet as pq

from scripts import nba_archive_odds
from scripts.nba_archive_snapshot import file_sha


class NbaArchiveOddsTests(unittest.TestCase):
    def test_reconciles_only_unambiguous_finals_and_preserves_market_quality(self):
        def game(gid, day, *, season="2024-25", **overrides):
            # 02:30Z is the preceding evening in the official Eastern calendar.
            tip = (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat() + "T02:30:00Z"
            return {**dict(league="nba", season=season, game_id=gid, tip_utc=tip,
                           home_id="1610612746", away_id="1610612747", home_name="LA Clippers",
                           away_name="Los Angeles Lakers", season_type="regular", status="final",
                           home_points=104, away_points=110), **overrides}

        def raw(day, home_ml=+105, away_ml=-120, total=222.5, points=214, margin=-6, *, reverse=False):
            teams = ("Los Angeles Clippers", "Los Angeles Lakers")
            return day, *(teams[::-1] if reverse else teams), home_ml, away_ml, total, points, margin

        games = [
            game("exact", "2024-10-22"),
            game("conflict", "2024-10-23"),
            game("ambiguous-a", "2024-10-24"),
            game("ambiguous-b", "2024-10-24", home_points=105),
            game("wrong-sign", "2024-10-25"),
            game("only-total", "2024-10-26"),
            game("only-ml", "2024-10-27"),
            game("false-final", "2024-10-28", home_points=0, away_points=0),
            game("tie", "2024-10-29", home_points=110),
            game("in-progress", "2024-10-30", status="in_progress"),
            game("nonregular", "2024-10-31", season_type="cup_final"),
            game("no-source", "2024-11-01"),
            game("empty-markets", "2024-11-02"),
            game("reversed", "2024-11-03"),
            game("latest", "2026-10-20", season="2026-27"),
            game("middle", "2025-10-21", season="2025-26"),
        ]
        rows = [
            raw("2024-10-22"), raw("2024-10-22"),
            raw("2024-10-23"), raw("2024-10-23", home_ml=115), raw("2024-10-23"),
            raw("2024-10-24"), raw("2024-10-25", margin=6),
            raw("2024-10-26", away_ml=None), raw("2024-10-27", total=0),
            raw("2024-10-28", points=0, margin=0), raw("2024-10-29", points=220, margin=0),
            raw("2024-10-30"), raw("2024-10-31"),
            raw("2024-11-02", home_ml=99, total=None), raw("2024-11-03", reverse=True),
        ]
        clock = "2026-12-10T20:00:00Z"
        with TemporaryDirectory() as directory:
            state = Path(directory) / "staged odds #1"
            snapshot = state / "snapshots" / "OddsData.sqlite"
            snapshot.parent.mkdir(parents=True)
            with closing(sqlite3.connect(snapshot)) as conn, conn:
                # Explicit fixture table names catch a mistaken year-to-table mapping.
                for table, source_rows in (("2024-25", rows), ("odds_2025-26", [raw("2025-10-21")]),
                                           ("2026-27", [raw("2026-10-20")])):
                    conn.execute(f'''CREATE TABLE "{table}" (Date DATE, Home TEXT, Away TEXT, ML_Home INTEGER,
                        ML_Away INTEGER, OU REAL, Points INTEGER, Win_Margin INTEGER, Spread REAL,
                        Days_Rest_Home INTEGER, Days_Rest_Away INTEGER)''')
                    conn.executemany(f'INSERT INTO "{table}" VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)', source_rows)
            (state / "official-games.json").write_text(json.dumps(games), encoding="utf-8")
            (state / "snapshots.json").write_text(json.dumps({
                "imported_at": clock, "files": {p.name: {"sha256": file_sha(p)}
                                                for p in (snapshot, state / "official-games.json")}
            }), encoding="utf-8")
            before = snapshot.read_bytes()
            with patch.object(sys, "argv", ["nba_archive_odds.py", "--state", str(state)]):
                nba_archive_odds.main()
            self.assertEqual(snapshot.read_bytes(), before)
            table = pq.read_table(state / "odds.parquet")
            odds = {row["game_id"]: row for row in table.to_pylist()}
            coverage = json.loads((state / "coverage.json").read_bytes())["seasons"]["2024-25"]
            quarantine = {row["source_rowid"]: row for row in json.loads((state / "quarantine.json").read_bytes())}

        self.assertEqual(set(odds), {"exact", "only-total", "only-ml", "middle", "latest"})
        self.assertEqual(odds["exact"], dict(
            game_id="exact", season="2024-25", tip_utc="2024-10-23T02:30:00Z", date_eastern="2024-10-22",
            home_id="1610612746", away_id="1610612747", home_points=104, away_points=110,
            home_ml_american=105, away_ml_american=-120, total_line=222.5,
            source_rowid=1, source_table="2024-25", imported_at=clock, bookmaker=None, quote_at=None,
        ))
        self.assertIsNone(odds["only-total"]["home_ml_american"])
        self.assertIsNone(odds["only-total"]["away_ml_american"])
        self.assertEqual(odds["only-total"]["total_line"], 222.5)
        self.assertIsNone(odds["only-ml"]["total_line"])
        self.assertEqual(odds["only-ml"]["away_ml_american"], -120)
        self.assertEqual(odds["middle"]["source_table"], "odds_2025-26")
        self.assertEqual(coverage["markets"], {
            "moneyline": dict(scheduled=13, final=10, covered=2, missing=8),
            "total_line": dict(scheduled=13, final=10, covered=2, missing=8),
            "total_prices": dict(scheduled=13, final=10, covered=0, missing=10),
        })
        self.assertEqual(coverage["final_without_source_match"], 4)
        self.assertEqual((coverage["official_nonregular"], coverage["raw_nonregular"]), (1, 1))
        self.assertEqual(coverage["reasons"]["missing_moneyline"], 1)
        self.assertEqual(coverage["reasons"]["invalid_total_line"], 1)
        self.assertEqual({i: row["reason"] for i, row in quarantine.items()}, {
            2: "identical_duplicate", 3: "conflicting_prices", 4: "conflicting_prices", 5: "conflicting_prices",
            6: "ambiguous_official_match", 7: "score_mismatch", 10: "invalid_official_score",
            11: "tied_official_final", 12: "nonfinal", 13: "nonregular", 14: "no_valid_market",
            15: "no_official_match",
        })
        self.assertEqual(quarantine[6]["candidate_game_ids"], ["ambiguous-a", "ambiguous-b"])
        self.assertEqual(quarantine[14]["market_issues"], ["invalid_moneyline", "missing_total_line"])
