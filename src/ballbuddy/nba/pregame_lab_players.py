"""Public player game logs and historical NBA participation listings for the offline lab."""

import gzip
import json
import re
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from scripts.nba_archive_snapshot import file_sha
from scripts.nba_season_features import result_embargo

_ET = ZoneInfo('America/New_York')
_YEARS = range(2022, 2026)
_PLAYERS = 'https://basketball-data.billmill.org/nba/stats/player_game_logs/season={year}/data.parquet'
_AVAILABILITY = ('https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
                 'nba_stats_injury_report/injury_report_{year}.parquet')
_AVAILABILITY_SHA = {
    2022: '9788575c97862f931a55e6582c0e6b2a5c0e0b49af2d34b4d364e73992485dc4',
    2023: 'a11e69bbd37ae8e9f77cd5b39b52177e6c0a46a9813558d5fe1b3f01f1516dff',
    2024: '884da7cfacefaafa8be7e54f98fffa80b11b9dcc328a9a822fb3450f6534539c',
    2025: 'b48be65101c922683a745f6b81c87f019c9b6c990fa41dfc24863492037d1cf8',
}
_PLAYER_COLUMNS = ('season', 'game_id', 'game_date', 'team_id', 'opp_team_id', 'home', 'player_id',
                   'min', 'plus_minus')
_STATUS_COLUMNS = ('season', 'game_id', 'game_date', 'team_id', 'person_id', 'match_method',
                   'report_datetime', 'report_player_name', 'current_status', 'reason')
_STATUSES = {'available', 'probable', 'questionable', 'doubtful', 'out'}


def _archive(source_dir, filename, url):
    directory = Path(source_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    receipt = path.with_suffix('.receipt.json')
    if not path.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            pending = Path(stream.name)
            try:
                with urlopen(url, timeout=60) as response:
                    copyfileobj(response, stream)
                stream.close()
                sha = file_sha(pending)
                received_at = datetime.now(UTC).isoformat()
                pending.replace(path)
                receipt.write_text(json.dumps({'url': url, 'sha256': sha, 'received_at': received_at}))
            finally:
                pending.unlink(missing_ok=True)
    else:
        sha = file_sha(path)
        received_at = None
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            if saved['url'] != url or saved['sha256'] != sha:
                raise ValueError(f'Archive receipt does not match {path}')
            received_at = _instant(saved['received_at']).isoformat()
    return path, {'file': filename, 'url': url, 'sha256': sha, 'received_at': received_at}


def _rows(path, columns):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as archive:
        missing = set(columns).difference(archive.schema_arrow.names)
        if missing:
            raise ValueError(f'{path} is missing required columns: {sorted(missing)}')
        for batch in archive.iter_batches(columns=columns):
            yield from batch.to_pylist()


def _instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError(f'Expected an aware timestamp: {value!r}')
    return stamp.astimezone(UTC)


def _person_id(value):
    identifier = str(value)
    return identifier if re.fullmatch(r'[1-9][0-9]{0,9}', identifier) else None


def _team_id(value):
    identifier = str(value)
    return identifier if re.fullmatch(r'161061[0-9]{4}', identifier) else None


def _games_by_year(games):
    index = {year: {} for year in _YEARS}
    for game in games:
        if game['league'] != 'nba' or game['season_type'] != 'regular' or game['status'] != 'final':
            continue
        season = game['season']
        if not re.fullmatch(r'[0-9]{4}-[0-9]{2}', season):
            raise ValueError(f'Invalid NBA season {season!r}')
        start = int(season[:4])
        year = start + 1
        if year not in index:
            continue
        game_id = game['game_id']
        home, away = _team_id(game['home_id']), _team_id(game['away_id'])
        if (season[-2:] != str(year)[-2:] or not re.fullmatch(rf'002{start % 100:02d}[0-9]{{5}}', game_id)
                or not home or not away or home == away or game_id in index[year]):
            raise ValueError(f'Invalid or duplicate regular season NBA game: {game_id!r}')
        tip = _instant(game['tip_utc'])
        eastern = tip.astimezone(_ET)
        known = result_embargo(tip)
        if game['final_at'] is not None:
            known = max(known, _instant(game['final_at']))
        index[year][game_id] = (home, away, eastern.date(), known.isoformat(), game['neutral'])
    return index


def _joined_game(row, year, index, counts):
    game_id = row['game_id']
    if game_id is None:
        counts['unjoined_game'] += 1
        return None
    if not re.fullmatch(r'00[1-6][0-9]{7}', game_id):
        counts['invalid_game_id'] += 1
        return None
    if not game_id.startswith('002'):
        counts['outside_regular_season'] += 1
        return None
    game = index.get(game_id)
    if game is None:
        counts['unjoined_game'] += 1
        return None
    home, away, game_date, _, _ = game
    team = _team_id(row['team_id'])
    if row['season'] != year or row['game_date'] != game_date or team not in (home, away):
        counts['season_date_or_team_mismatch'] += 1
        return None
    return game, team


def _finite(value):
    return float(value) if value is not None and isfinite(value) else None


def load_players(source_dir, games):
    """Load played-only logs; reconstructed result availability is distinct from archive receipt."""
    players, archives = [], []
    for year, index in _games_by_year(games).items():
        if not index:
            continue
        path, archive = _archive(source_dir, f'player_game_logs_{year}.parquet', _PLAYERS.format(year=year))
        counts = Counter()
        seen = set()
        for row in _rows(path, _PLAYER_COLUMNS):
            counts['source_rows'] += 1
            joined = _joined_game(row, year, index, counts)
            if joined is None:
                continue
            (home, away, _, known_at, neutral), team = joined
            player_id = _person_id(row['player_id'])
            valid_side = row['home'] == (team == home) or (neutral and row['home'] is None)
            if not player_id or not valid_side or row['opp_team_id'] != (away if team == home else home):
                counts['invalid_player_or_opponent'] += 1
                continue
            game_id = row['game_id']
            key = (game_id, player_id)
            if key in seen:
                raise ValueError(f'Duplicate player game log: {game_id}, {player_id}')
            seen.add(key)
            minutes = _finite(row['min'])
            players.append({'game_id': game_id, 'team_id': team, 'player_id': player_id,
                            'minutes': minutes if minutes is None or minutes >= 0 else None,
                            'plus_minus': _finite(row['plus_minus']), 'starter': None, 'dnp': False,
                            'received_at': archive['received_at'], 'known_at': known_at, 'reconstructed': True})
            counts['canonical_rows'] += 1
        archives.append(dict(archive, season_end=year, counts=dict(counts)))
    return players, {'source': 'llimllib/nba_data NBA player game logs', 'archives': archives,
                     'known_at': 'Reconstructed: latest of tip + 8h, next UTC midnight, and final_at if known.',
                     'participation': 'Played rows only; no DNP, starter, or team roster inferred.'}


@lru_cache(maxsize=4096)
def _published_at(local):
    if local is None or local.tzinfo is not None or local.second or local.microsecond:
        return None
    first, second = (local.replace(tzinfo=_ET, fold=fold).astimezone(UTC) for fold in (0, 1))
    if first != second or first.astimezone(_ET).replace(tzinfo=None) != local:
        return None  # A naive report label cannot resolve a DST gap or repeated wall-clock hour.
    return first.isoformat()


def _participation(source, year, index):
    counts, statuses = Counter(), []
    for row in _rows(source, _STATUS_COLUMNS):
        counts['source_rows'] += 1
        joined = _joined_game(row, year, index, counts)
        if joined is None:
            continue
        (_, _, game_date, _, _), team = joined
        local = row['report_datetime']
        published_at = _published_at(local)
        if published_at is None or local.date() > game_date:
            counts['invalid_publication_timestamp'] += 1
            continue
        status = (row['current_status'] or '').strip().lower()
        player_id = None
        if (row['current_status'] is None and row['report_player_name'] is None
                and row['reason'] == 'NOT YET SUBMITTED'):
            status = 'not_submitted'
            counts['not_submitted'] += 1
        elif status in _STATUSES and row['report_player_name']:
            method = row['match_method']
            if method == 'exact':
                player_id = _person_id(row['person_id'])
            if player_id is None:
                counts['unknown_player'] += 1
                counts[f'unusable_identity_{method or "unmatched"}'] += 1
        else:
            counts['unknown_status'] += 1
            continue
        statuses.append({'game_id': row['game_id'], 'team_id': team, 'player_id': player_id,
                         'published_at': published_at, 'status': status})
    counts['canonical_rows'] = len(statuses)
    return statuses, dict(counts)


def _status_archive(directory, year, index):
    url = _AVAILABILITY.format(year=year)
    expected = _AVAILABILITY_SHA[year]
    path = directory / f'participation_{year}.json.gz'
    if path.exists():
        with gzip.open(path, 'rt') as stream:
            cache = json.load(stream)
        if cache['source_sha256'] != expected or cache['url'] != url:
            raise ValueError(f'Participation cache source mismatch: {path}')
    else:
        # The source includes medical text. Read it only in memory; the disk snapshot is status-only.
        with urlopen(url, timeout=60) as response:
            data = response.read(2 << 20)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Participation source checksum mismatch: {url}')
        received = datetime.now(UTC).isoformat()
        rows, counts = _participation(BytesIO(data), year, index)
        cache = {'source_sha256': expected, 'url': url, 'received_at': received, 'counts': counts, 'rows': rows}
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                with gzip.open(stream, 'wt') as zipped:
                    json.dump(cache, zipped, separators=(',', ':'))
                stream.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    rows = cache.pop('rows')
    return rows, dict(cache, file=path.name, sha256=file_sha(path), season_end=year)


def load_availability(source_dir, games):
    """Load published participation listings without inferring health."""
    statuses, archives = [], []
    for year, index in _games_by_year(games).items():
        if index:
            rows, archive = _status_archive(source_dir, year, index)
            statuses.extend(rows)
            archives.append(archive)
    return statuses, {'source': 'HoopR archive of official NBA participation reports', 'license': 'CC BY 4.0',
                      'archives': archives, 'published_at': 'Printed Eastern report minute, converted to UTC.',
                      'identity': 'Exact season team/name identity only, not evidence of current roster membership.',
                      'coverage': 'Only explicit report rows; no unlisted player or team is assumed healthy.'}
