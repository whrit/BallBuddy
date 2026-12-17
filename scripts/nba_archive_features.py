"""Materialize local NBA development features without rebuilding the frozen archive."""

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import _atomic_write, encode

if __package__:
    from . import nba_holdout_evaluate as holdout
else:
    import nba_holdout_evaluate as holdout

ARCHIVE = Path(__file__).resolve().parents[1] / 'data/nba-holdout-2026-12-10'
EASTERN = ZoneInfo('America/New_York')
OLDER = '2024-25'
SEASONS = holdout.SEASONS | {OLDER}
TEAM_STATS = ('GP', 'W_PCT', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'REB', 'AST', 'TOV', 'PTS', 'PLUS_MINUS')
MARKETS = ('home_ml_american', 'away_ml_american', 'total_line')
ODDS_SOURCE = ('source_table', 'source_rowid', 'imported_at', 'bookmaker', 'quote_at')
IDENTITY = ('season', 'home_id', 'away_id', 'home_points', 'away_points')
DAY = timedelta(days=1)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _canonical(archive):
    doc = json.loads(gzip.decompress(holdout.verified_bytes(archive, 'features.json.gz')))
    schedule = [row for row in json.loads(holdout.verified_bytes(archive, 'pinned-schedule.json'))
                if holdout.regular_cover(row)]
    pinned = {row['game_id']: row for row in schedule}
    holdout.require(len(pinned) == len(schedule), 'Ambiguous pinned official game ID')
    rows, _, _ = holdout.development(doc, pinned)
    return {row['game_id']: (pinned[row['game_id']]['season'], row) for row in rows}


def _team_snapshot(db, day):
    table = day.isoformat()
    if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is None:
        return None, 'missing_previous_date_table'
    try:
        columns = ', '.join(TEAM_STATS)
        rows = db.execute(f'SELECT TEAM_ID, {columns} FROM "{table}"').fetchall()
    except sqlite3.OperationalError as exc:
        if 'no such column' not in str(exc):
            raise
        return None, 'invalid_team_snapshot_schema'
    teams = {str(team): values for team, *values in rows}
    if len(teams) != len(rows):
        return None, 'duplicate_team_snapshot_identity'
    return teams, None


class _LaggedTeams:
    """Replay the official standings once, advancing only after a target Eastern date."""

    def __init__(self, db):
        self.db = db
        self.games = Counter()
        self.points = Counter()
        self.latest_final = {}
        self.unfinished = set()
        self.day = None
        self.teams = None
        self.reason = None

    def features(self, row, tip):
        source = tip.astimezone(EASTERN).date() - DAY
        cutoff = datetime.combine(source + DAY, time.min, EASTERN).astimezone(holdout.UTC)
        if tip <= cutoff:
            return None, 'non_pretip_team_cutoff'
        if any(team in self.unfinished for team in (row['home_id'], row['away_id'])):
            return None, 'unfinished_prior_team_game'
        if source != self.day:
            self.day = source
            self.teams, self.reason = _team_snapshot(self.db, source)
        if self.reason:
            return None, self.reason
        values = {}
        for side in ('home', 'away'):
            team = row[f'{side}_id']
            if team in self.latest_final and self.latest_final[team] >= tip:
                return None, 'prior_team_final_not_pretip'
            stats = self.teams.get(team)
            if stats is None:
                return None, 'missing_team_snapshot_identity'
            if not all(_number(value) for value in stats):
                return None, 'invalid_team_snapshot_values'
            gp, ppg = stats[0], stats[TEAM_STATS.index('PTS')]
            if gp != self.games[team]:
                return None, 'team_gp_mismatch'
            if not gp:
                return None, 'no_prior_team_finals'
            # NBA source stores PerGame PTS rounded to one decimal, not raw season totals.
            if not math.isclose(ppg, self.points[team] / gp, rel_tol=0, abs_tol=0.050000001):
                return None, 'team_points_mismatch'
            values.update((f'{side}_{key.lower()}', val) for key, val in zip(TEAM_STATS, stats, strict=True))
        return {
            'feature_family': 'lagged_team', 'features_json': encode(values).decode(),
            'feature_cutoff_utc': cutoff.isoformat(), 'feature_snapshot_date_eastern': source.isoformat(),
            'feature_source': 'snapshots/TeamData.sqlite',
        }, None

    def finish_date(self, fixtures):
        for row, valid_final in fixtures:
            final_at = holdout.instant(row.get('final_at')) if valid_final else None
            for side in ('home', 'away'):
                team = row[f'{side}_id']
                if valid_final:
                    self.games[team] += 1
                    self.points[team] += row[f'{side}_points']
                    if final_at and (team not in self.latest_final or final_at > self.latest_final[team]):
                        self.latest_final[team] = final_at
                elif row['status'] not in holdout.DISPOSED | {'canceled'}:
                    self.unfinished.add(team)


def _build_training(official, odds, canonical, db):
    counts = Counter()
    excluded = defaultdict(list)
    odds_excluded = defaultdict(list)
    eligible = {}
    older_days = defaultdict(list)
    pending_dates = set()
    date_finals = {}
    for row in official:
        counts['official_input_rows'] += 1
        if row.get('league') != 'nba' or row.get('season') not in SEASONS or row.get('season_type') != 'regular':
            counts['outside_nba_regular_seasons'] += 1
            continue
        gid = row['game_id']
        tip = holdout.instant(row['tip_utc'])
        holdout.require(tip is not None, f'Missing official tip: {gid}')
        if tip.date() >= holdout.DEV_STOP:
            counts['at_or_after_utc_tip_cutoff'] += 1
            continue
        holdout.require(gid not in eligible, f'Duplicate official game ID: {gid}')
        row = {**row, 'status': row['status'].lower(), 'home_id': str(row['home_id']), 'away_id': str(row['away_id'])}
        holdout.require(row['home_id'].isdigit() and row['away_id'].isdigit() and row['home_id'] != row['away_id'],
                        f'Invalid official team identity: {gid}')
        eastern_day = tip.astimezone(EASTERN).date()
        valid_final = False
        if row['status'] in holdout.FINAL:
            try:
                holdout.score_tuple(row)
                holdout.final_clock(row)
            except holdout.Blocked:
                excluded['invalid_official_final'].append(gid)
            else:
                valid_final = True
                counts['verified_official_finals'] += 1
        else:
            excluded['not_official_final'].append(gid)
        eligible[gid] = row, tip, eastern_day, valid_final
        if row['season'] == OLDER:
            older_days[eastern_day].append((row, valid_final))
            if not valid_final and row['status'] not in holdout.DISPOSED | {'canceled'}:
                pending_dates.add(eastern_day)
            if valid_final and (final_at := holdout.instant(row.get('final_at'))):
                date_finals[eastern_day] = max(date_finals.get(eastern_day, final_at), final_at)

    joined_odds = {}
    seen_odds = set()
    for quote in odds:
        counts['odds_input_rows'] += 1
        gid = quote['game_id']
        if gid in seen_odds:
            if gid in joined_odds:
                odds_excluded['duplicate_odds'].append(gid)
                del joined_odds[gid]
            continue
        seen_odds.add(gid)
        if gid not in eligible or not eligible[gid][3]:
            counts['odds_outside_verified_training_finals'] += 1
            continue
        row, tip, _, _ = eligible[gid]
        if holdout.instant(quote['tip_utc']) != tip or any(quote[key] != row[key] for key in IDENTITY):
            odds_excluded['odds_identity_mismatch'].append(gid)
            continue
        joined_odds[gid] = {key: quote[key] for key in MARKETS + ODDS_SOURCE}

    result = []
    by_family = defaultdict(Counter)
    by_season = defaultdict(Counter)

    def add(row, features, issue):
        gid = row['game_id']
        if issue:
            excluded[issue].append(gid)
            return
        _, tip, eastern_day, _ = eligible[gid]
        prices = joined_odds.get(gid, {})
        markets = {
            'rows': 1,
            'with_odds': int(any(prices.get(key) is not None for key in MARKETS)),
            'with_ml_pair': int(all(prices.get(key) is not None for key in MARKETS[:2])),
            'with_total_line': int(prices.get('total_line') is not None),
            'with_ml_pair_and_total': int(all(prices.get(key) is not None for key in MARKETS)),
        }
        by_family[features['feature_family']].update(markets)
        by_season[row['season']].update(markets)
        result.append({**{key: row[key] for key in IDENTITY}, 'game_id': gid, 'tip_utc': tip.isoformat(),
                       'date_eastern': eastern_day.isoformat(), 'official_received_at': row['received_at'],
                       **features, **prices})

    for gid, (row, tip, _, valid_final) in eligible.items():
        if not valid_final:
            continue
        if gid not in canonical:
            if row['season'] != OLDER:
                add(row, None, 'missing_pinned_ballbuddy_features')
            continue
        season, pinned = canonical[gid]
        if (season != row['season'] or holdout.instant(pinned['tip_utc']) != tip
                or (str(pinned['home_id']), str(pinned['away_id'])) != (row['home_id'], row['away_id'])
                or tuple(pinned['target']) != holdout.score_tuple(row)):
            add(row, None, 'pinned_ballbuddy_official_mismatch')
            continue
        values = {key: value for key, value in pinned['features'].items() if key not in bb._MARKET}
        holdout.require(all(value is None or _number(value) for value in values.values()),
                        f'Non-numeric pinned BallBuddy feature: {gid}')
        add(row, {'feature_family': 'ballbuddy', 'features_json': encode(values).decode(),
                  'label_at': pinned['label_at'],
                  'feature_cutoff_utc': pinned['cutoff'], 'feature_source': 'features.json.gz'}, None)

    lagged = _LaggedTeams(db)
    for eastern_day, fixtures in sorted(older_days.items()):
        for row, valid_final in fixtures:
            if not valid_final or row['game_id'] in canonical:
                continue
            tip = eligible[row['game_id']][1]
            source_final = date_finals.get(eastern_day - DAY)
            if eastern_day - DAY in pending_dates:
                add(row, None, 'unfinished_game_on_snapshot_date')
            elif source_final and source_final >= tip:
                add(row, None, 'snapshot_date_final_not_pretip')
            else:
                add(row, *lagged.features(row, tip))
        lagged.finish_date(fixtures)

    result.sort(key=lambda row: (row['tip_utc'], row['game_id']))
    return result, {
        'utc_tip_date_before': holdout.DEV_STOP.isoformat(),
        'counts': dict(counts), 'training_rows': len(result), 'by_family': dict(by_family), 'by_season': dict(by_season),
        'pinned_ballbuddy_without_verified_official_final': sum(
            gid not in eligible or not eligible[gid][3] for gid in canonical),
        'exclusions': {reason: {'count': len(ids), 'game_ids': sorted(ids)} for reason, ids in excluded.items()},
        'odds_exclusions': {reason: {'count': len(ids), 'game_ids': sorted(ids)} for reason, ids in odds_excluded.items()},
    }


def _file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _run(state, archive):
    import pyarrow as pa
    import pyarrow.parquet as pq

    state, archive = state.resolve(), archive.resolve()
    holdout.require(not state.is_relative_to(archive) and not state.is_relative_to(ARCHIVE.resolve()),
                    'Training outputs must not be written into the frozen archive')
    manifest = json.loads((state / 'snapshots.json').read_bytes())
    official_bytes = (state / 'official-games.json').read_bytes()
    official_sha = hashlib.sha256(official_bytes).hexdigest()
    holdout.require(official_sha == manifest['files']['official-games.json']['sha256'],
                    'Official game inventory digest mismatch')
    official = json.loads(official_bytes)
    odds_path = state / 'odds.parquet'
    odds_sha = _file_sha(odds_path)
    odds = pq.read_table(odds_path, columns=['game_id', 'tip_utc', *IDENTITY, *MARKETS, *ODDS_SOURCE]).to_pylist()
    canonical = _canonical(archive)
    team_db = state / 'snapshots/TeamData.sqlite'
    team_sha = _file_sha(team_db)
    holdout.require(team_sha == manifest['files']['TeamData.sqlite']['sha256'], 'Team snapshot digest mismatch')
    with closing(sqlite3.connect(team_db.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        rows, coverage = _build_training(official, odds, canonical, db)
    coverage['pinned_ballbuddy_features_sha256'] = holdout.SEEDS['features.json.gz']
    coverage['official_games_sha256'] = official_sha
    coverage['team_snapshot_sha256'] = team_sha
    coverage['odds_sha256'] = odds_sha
    coverage['archive_imported_at'] = manifest['imported_at']
    coverage['team_snapshot_timing'] = 'Retrospective date-filtered per-game stats; actual publication time unknown'
    schema = pa.schema([(name, pa.int64() if name in ('home_points', 'away_points', 'source_rowid', *MARKETS[:2])
                         else pa.float64() if name == 'total_line' else pa.string()) for name in (
        'game_id', 'season', 'tip_utc', 'date_eastern', 'home_id', 'away_id', 'home_points', 'away_points',
        'official_received_at', 'label_at', 'feature_family', 'features_json', 'feature_cutoff_utc',
        'feature_snapshot_date_eastern', 'feature_source', *MARKETS, *ODDS_SOURCE,
    )])
    with NamedTemporaryFile(dir=state, suffix='.parquet', delete=False) as out:
        temporary = Path(out.name)
    try:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), temporary)
        coverage['training_sha256'] = _file_sha(temporary)
        temporary.replace(state / 'training.parquet')
    finally:
        temporary.unlink(missing_ok=True)
    _atomic_write(state / 'training-coverage.json', encode(coverage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True, help='Local archival import and output directory')
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='Read-only directory of frozen BallBuddy pins')
    args = parser.parse_args()
    _run(args.state, args.archive)


if __name__ == '__main__':
    main()
