"""Read audited NBA archives and reconstruct one pretip schema across completed seasons."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from statistics import mean

from ballbuddy import intelligence as bb
from ballbuddy.data import Game
from scripts.nba_archive_odds import _final_issue, _reconcile_season
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import DEV_STOP, instant, midnight

# The earliest full season warms the canonical ratings; it is not a fit/eval cohort.
SEASONS = ('2021-22', '2022-23', '2023-24', '2024-25', '2025-26')
WARMUP = SEASONS[0]
SOURCE_HASHES = {
    '2021-22': 'ede814ff1b34f3a4b088f41b7972fa460d93b1573fb0a31edf37fa33c21cec12',
    '2022-23': '3b37b54bf70422d4c1486d212035faf8324f245f4aab0b3bd731b444645ca18d',
    '2023-24': '94d4adf8e3c38394184f27302f6e49928cdc50f3250815ea5d9ee752a5d83f7c',
}
ODDS_TABLES = {'2022-23': 'odds_2022-23_new', '2023-24': '2023-24', '2024-25': '2024-25', '2025-26': 'odds_2025-26'}
BAYES_FEATURES = ('bayes_home', 'bayes_away', 'neutral', 'home_offense_variance', 'home_defense_variance',
                  'away_offense_variance', 'away_defense_variance')
LEAD = timedelta(minutes=30)


def _verified(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'Archive checksum mismatch: {path}')
    return json.loads(path.read_bytes())


def load_archives(state, sources):
    manifest = json.loads((state / 'snapshots.json').read_bytes())
    inventory_path = state / 'official-games.json'
    inventory_sha = manifest['files'][inventory_path.name]['sha256']
    by_season = defaultdict(list)
    for row in _verified(inventory_path, inventory_sha):
        if row['league'] == 'nba' and row['provider'] == 'nba' and row['season'] in SEASONS[-2:]:
            by_season[row['season']].append(row)
    for season, expected in SOURCE_HASHES.items():
        doc = _verified(sources / f'{season}.json', expected)
        if doc['season'] != season or doc['endpoint'] != 'https://stats.nba.com/stats/scheduleleaguev2':
            raise ValueError(f'Unexpected archive identity: {season}')
        by_season[season] = [dict(row, league='nba', season=season) for row in doc['records']]

    finals = []
    for season in SEASONS:
        regular = [r for r in by_season[season] if r['season_type'] == 'regular']
        team_games = Counter(team for r in regular for team in (r['home_id'], r['away_id']))
        if (len(regular) != 1230 or len(team_games) != 30 or set(team_games.values()) != {82}
                or any(_final_issue(r) or r['home_id'] == r['away_id'] or not r['home_id'].isdigit() or not r['away_id'].isdigit()
                       or not r['game_id'].startswith(f'002{season[2:4]}') for r in regular)):
            raise ValueError(f'Expected a complete official regular season: {season}')
        finals.extend(regular)

    odds_path = state / 'snapshots/OddsData.sqlite'
    odds_sha = manifest['files'][odds_path.name]['sha256']
    if file_sha(odds_path) != odds_sha:
        raise ValueError('Odds snapshot checksum mismatch')
    lines, coverage = {}, {}
    with closing(sqlite3.connect(odds_path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        for season, table in ODDS_TABLES.items():
            quotes, coverage[season] = _reconcile_season(db, season, table, by_season[season], manifest['imported_at'], [])
            lines.update((r['game_id'], r) for r in quotes if r['total_line'] is not None)
    return finals, lines, {'official_schedule_docs': SOURCE_HASHES, 'official_games_sha256': inventory_sha,
                           'odds_snapshot_sha256': odds_sha, 'line_reconciliation': coverage}


def pregame_features(history, game, season):
    """Use only results already visible in history; reset team form and rest by season."""
    tip = datetime.fromisoformat(game.start)
    ratings = dict(zip(bb._BAYES, history.ratings.features(game), strict=True))
    features: dict[str, float | None] = {k: float(ratings[k]) for k in BAYES_FEATURES}
    for side, team in (('home', game.home), ('away', game.away)):
        prior = [(stamp, prev) for stamp, prev, record in history.teams[team].values() if record['season'] == season]
        own, against = [], []
        for _, prev in prior:
            h, a = prev.home_points, prev.away_points
            scored, allowed = (h, a) if team == prev.home else (a, h)
            own.append(scored)
            against.append(allowed)
        features.update({
            f'{side}_season_games': len(prior),
            f'{side}_rest_days': (tip - datetime.fromisoformat(max(stamp for stamp, _ in prior))) / timedelta(days=1) if prior else None,
            f'{side}_season_ppg': mean(own) if prior else None,
            f'{side}_season_allowed': mean(against) if prior else None,
            f'{side}_season_win_rate': mean(a > b for a, b in zip(own, against, strict=True)) if prior else None,
        })
    return features


def result_embargo(tip):
    return max(tip + timedelta(hours=8), midnight(tip.date() + timedelta(days=1)))


def build_rows(finals, lines):
    ordered = []
    for row in finals:
        tip = instant(row['tip_utc'])
        if tip is None:
            raise ValueError(f"Missing official tip: {row['game_id']}")
        ordered.append((tip, row['game_id'], row))
    ordered.sort(key=lambda item: item[:2])
    if len({gid for _, gid, _ in ordered}) != len(ordered):
        raise ValueError('Duplicate official game ID')
    archived = []
    for tip, gid, row in ordered:
        if tip.date() >= DEV_STOP:
            raise ValueError('Protected holdout games cannot enter the season backfill')
        final = instant(row.get('final_at'))
        if final is not None and final <= tip:
            raise ValueError(f'Invalid official final clock: {gid}')
        known = max(result_embargo(tip), final or tip)
        archived.append(dict(row, tip_utc=tip.isoformat(), known_at=known.isoformat(), reconstructed=True))
    results = sorted(bb._results(archived, True), key=lambda item: (item[0], item[1].game_id))
    if len(results) != len(ordered):
        raise ValueError('Missing verified final in historical replay')
    history = bb._History(results, {}, {}, True)
    appearances = Counter()
    rows = []
    for (tip, gid, row), label in zip(ordered, archived, strict=True):
        season = row['season']
        cutoff = tip - LEAD
        history.advance(cutoff)
        game = Game('nba', gid, tip.isoformat(), row['home_id'], row['away_id'], 0, 0, bool(row.get('neutral')))
        features = pregame_features(history, game, season)
        numbers = {}
        for side, team in (('home', game.home), ('away', game.away)):
            appearances[season, team] += 1
            numbers[side] = appearances[season, team]
        line = lines.get(gid)
        rows.append(dict(game_id=gid, season=season, date=tip.date().isoformat(), tip_utc=game.start,
                         cutoff=cutoff.isoformat(), label_at=label['known_at'], bucket='pregame', score=[0, 0],
                         home_id=game.home, away_id=game.away, season_game_number=numbers, features=features,
                         target=[row['home_points'], row['away_points']], total_line=line['total_line'] if line else None,
                         line_source={'table': line['source_table'], 'rowid': line['source_rowid']} if line else None))
    return rows
