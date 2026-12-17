"""Reconcile the audited local NBA odds snapshot with official regular-season finals."""

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.nba_archive_snapshot import file_sha
from scripts.nba_pregame_forecast import ARCHIVE

TABLES = {"2024-25": "2024-25", "2025-26": "odds_2025-26", "2026-27": "2026-27"}
EASTERN = ZoneInfo("America/New_York")
ODDS_SCHEMA = pa.schema([
    ("game_id", pa.string()), ("season", pa.string()), ("tip_utc", pa.string()),
    ("date_eastern", pa.string()), ("home_id", pa.string()), ("away_id", pa.string()),
    ("home_points", pa.int64()), ("away_points", pa.int64()),
    ("home_ml_american", pa.int64()), ("away_ml_american", pa.int64()), ("total_line", pa.float64()),
    ("source_table", pa.string()), ("source_rowid", pa.int64()), ("imported_at", pa.string()),
    ("bookmaker", pa.string()), ("quote_at", pa.string()),
])


def _team_key(name):
    key = re.sub(r"[^a-z]", "", (name or "").lower())
    return "losangelesclippers" if key == "laclippers" else key


def _final_issue(game):
    if game["status"] != "final":
        return "nonfinal"
    home, away = game["home_points"], game["away_points"]
    if any(type(points) is not int or points <= 0 for points in (home, away)):
        return "invalid_official_score"
    if home == away:
        return "tied_official_final"
    return None


def _markets(home_ml, away_ml, total):
    issues = []
    if any(price is not None and (type(price) is not int or abs(price) < 100) for price in (home_ml, away_ml)):
        issues.append("invalid_moneyline")
    elif home_ml is None or away_ml is None:
        issues.append("missing_moneyline")
    if issues:
        home_ml = away_ml = None
    if total is None:
        issues.append("missing_total_line")
    elif type(total) not in (int, float) or not math.isfinite(total) or not 0 < total <= 500:
        issues.append("invalid_total_line")
        total = None
    return (home_ml, away_ml, total), issues


def _reconcile_season(conn, season, table, official, imported_at, quarantine):
    team_ids = defaultdict(set)
    by_key = defaultdict(list)
    official_counts = Counter()
    finals = set()
    for game in official:
        gid = str(game["game_id"])
        if game["season_type"] == "regular":
            official_counts["scheduled"] += 1
            if issue := _final_issue(game):
                official_counts[issue] += 1
            else:
                finals.add(gid)
        else:
            official_counts["nonregular"] += 1
        for side in ("home", "away"):
            if game[f"{side}_name"] and game[f"{side}_id"]:
                team_ids[_team_key(game[f"{side}_name"])].add(str(game[f"{side}_id"]))
        if game["tip_utc"] is not None:
            tip = datetime.fromisoformat(game["tip_utc"])
            if tip.utcoffset() is None:
                raise ValueError(f"Official tip lacks a UTC offset: {gid}")
            key = tip.astimezone(EASTERN).date().isoformat(), str(game["home_id"]), str(game["away_id"])
            by_key[key].append(game)

    reasons = Counter()
    counts = Counter()
    candidates = defaultdict(list)
    matched_finals = set()

    def reject(ref, reason, **details):
        reasons[reason] += 1
        counts["quarantined_rows"] += 1
        quarantine.append({**ref, "reason": reason, **details})

    # The identifiers are fixed in TABLES, never supplied by the SQLite database or CLI.
    for row in conn.execute(f'''SELECT rowid, Date, Home, Away, ML_Home, ML_Away, OU,
        Points, Win_Margin, Spread, Days_Rest_Home, Days_Rest_Away FROM "{table}" ORDER BY rowid'''):
        rowid, day, home_name, away_name, home_ml, away_ml, total, points, margin, *_ = row
        counts["source_rows"] += 1
        ref = {"season": season, "source_table": table, "source_rowid": rowid}
        try:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except (TypeError, ValueError):
            reject(ref, "invalid_source_date")
            continue
        homes, aways = team_ids.get(_team_key(home_name)), team_ids.get(_team_key(away_name))
        if not homes or not aways:
            reject(ref, "unknown_team")
            continue
        if len(homes) != 1 or len(aways) != 1:
            reject(ref, "ambiguous_team")
            continue
        home_id, away_id = next(iter(homes)), next(iter(aways))
        matches = by_key.get((day, home_id, away_id), ())
        if not matches:
            reject(ref, "no_official_match")
            continue
        if len(matches) != 1:
            reject(ref, "ambiguous_official_match", candidate_game_ids=sorted(str(g["game_id"]) for g in matches))
            continue
        game, = matches
        gid = str(game["game_id"])
        ref["game_id"] = gid
        if game["season_type"] != "regular":
            reject(ref, "nonregular")
            continue
        if issue := _final_issue(game):
            reject(ref, issue)
            continue
        matched_finals.add(gid)
        home, away = game["home_points"], game["away_points"]
        if (points, margin) != (home + away, home - away):
            reject(ref, "score_mismatch", expected_points=home + away, expected_win_margin=home - away)
            continue
        markets, issues = _markets(home_ml, away_ml, total)
        reasons.update(issues)
        candidates[gid].append((row, ref, game, markets, issues))

    exported = []
    for entries in candidates.values():
        first, ref, game, markets, issues = entries[0]
        if any(other[0][4:7] != first[4:7] for other in entries[1:]):
            reason = "conflicting_prices"
        elif any(other[0][1:] != first[1:] for other in entries[1:]):
            reason = "nonidentical_duplicates"
        elif markets == (None, None, None):
            reason = "no_valid_market"
        else:
            reason = None
        if reason:
            for _, other_ref, _, _, market_issues in entries:
                reject(other_ref, reason, **({"market_issues": market_issues} if market_issues else {}))
            continue
        for _, other_ref, _, _, _ in entries[1:]:
            reject(other_ref, "identical_duplicate", kept_source_rowid=ref["source_rowid"])
        home_ml, away_ml, total = markets
        exported.append(dict(
            **ref, tip_utc=game["tip_utc"], date_eastern=first[1], home_id=str(game["home_id"]),
            away_id=str(game["away_id"]), home_points=game["home_points"], away_points=game["away_points"],
            home_ml_american=home_ml, away_ml_american=away_ml, total_line=total,
            imported_at=imported_at, bookmaker=None, quote_at=None,
        ))

    scheduled, final = official_counts["scheduled"], len(finals)
    market_coverage = {}
    for market, field in (("moneyline", "home_ml_american"), ("total_line", "total_line"),
                          ("total_prices", None)):
        covered = sum(row[field] is not None for row in exported) if field else 0
        market_coverage[market] = dict(scheduled=scheduled, final=final, covered=covered, missing=final - covered)
    return exported, dict(
        source_table=table, scheduled=scheduled, final=final, covered=len(exported), missing=final - len(exported),
        final_without_source_match=final - len(matched_finals),
        official_nonregular=official_counts["nonregular"], raw_nonregular=reasons["nonregular"],
        official_nonfinal=official_counts["nonfinal"],
        official_invalid_score=official_counts["invalid_official_score"],
        official_tied_final=official_counts["tied_official_final"],
        source_rows=counts["source_rows"], quarantined_rows=counts["quarantined_rows"],
        reasons=dict(reasons), markets=market_coverage,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    state = parser.parse_args().state.resolve()
    if state.is_relative_to(ARCHIVE):
        raise ValueError("Archival odds cannot be written into the frozen holdout")
    manifest = json.loads((state / "snapshots.json").read_bytes())
    imported_at = manifest["imported_at"]
    official_path = state / "official-games.json"
    odds_path = state / "snapshots" / "OddsData.sqlite"
    for path in (official_path, odds_path):
        if file_sha(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Snapshot digest mismatch: {path.name}")
    if datetime.fromisoformat(imported_at).utcoffset() != timedelta(0):
        raise ValueError("Snapshot imported_at must be a UTC timestamp")
    games_by_season = defaultdict(list)
    seen_game_ids = set()
    for game in json.loads(official_path.read_bytes()):
        if game["league"] != "nba" or game["season"] not in TABLES:
            continue
        gid = str(game["game_id"])
        if gid in seen_game_ids:
            raise ValueError(f"Duplicate official game ID: {gid}")
        seen_game_ids.add(gid)
        games_by_season[game["season"]].append(game)

    snapshot = odds_path.as_uri()
    odds, quarantine, coverage = [], [], {}
    with closing(sqlite3.connect(f"{snapshot}?mode=ro", uri=True)) as conn:
        for season, table in TABLES.items():
            rows, coverage[season] = _reconcile_season(conn, season, table, games_by_season[season], imported_at, quarantine)
            odds.extend(rows)
    odds.sort(key=lambda row: (row["tip_utc"], row["game_id"]))
    with TemporaryDirectory(dir=state) as directory:
        staging = Path(directory)
        pq.write_table(pa.Table.from_pylist(odds, schema=ODDS_SCHEMA), staging / "odds.parquet")
        report = {"imported_at": imported_at, "seasons": coverage,
                  "odds_sha256": file_sha(staging / "odds.parquet"),
                  "source_sha256": manifest["files"]["OddsData.sqlite"]["sha256"],
                  "official_games_sha256": manifest["files"]["official-games.json"]["sha256"]}
        for path, data in (("coverage.json", report), ("quarantine.json", quarantine)):
            (staging / path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for path in ("odds.parquet", "coverage.json", "quarantine.json"):
            (staging / path).replace(state / path)


if __name__ == "__main__":
    main()
