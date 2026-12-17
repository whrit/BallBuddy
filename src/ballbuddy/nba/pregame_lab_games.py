"""Verified closed-season NBA schedules for the offline pregame lab."""

import gzip
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zoneinfo import ZoneInfo

_ARCHIVE_ROOT = 'https://basketball-data.billmill.org/nba/raw/stats'
_NBA_SCHEDULE = 'https://stats.nba.com/stats/scheduleleaguev2'
_EASTERN = ZoneInfo('America/New_York')
# Pins are for the compressed public bytes, not a locally recompressed copy.
_SCHEDULES = {
    2016: (273281, '65042fa6c1798ef050d1dab1a2043d96e403f60b2fc73bd55a458508b89ef774'),
    2017: (269352, '90bec7f61d88e2af433f9f703288fe032548cdb2efa5aeb02764a9f04f281ca1'),
    2018: (264227, 'e73bd36dae5c9d5775a53d7acb51b943d7b6e6d8cd019886ecc02864893da813'),
    2019: (282471, 'eab777a02c69b5d70d1fda9b187202fcac4dcce863bc90e93ff8909c959cb431'),
    2020: (231332, '8c558aa113c4784fa8ac5dcaedfbf6013d41e59ac0ac2f0a457284587fea4918'),
    2021: (238678, '9771c95171a554bc1797011801b96a0cebfcf2c0972bb6655feb5c5ba996e4a7'),
    2022: (299265, '42c0bca8688c5836e0a10d3def54f88f08bd96ca6507c979211e70936a5011da'),
    2023: (316892, 'f9aaea841c69f10f5abc622ddaa7093e6259dab0d3c15039efa3c5133066e167'),
    2024: (343843, '366fbc13319ab21cce325b06e968b0dc4f673df6f1631d1d818b0fd906d4d3c8'),
    2025: (341856, 'd2140535ed780e7efb6da56b2f0ecf286fffdf636bd6d0ccd6995f5c03094b52'),
}
_AUDITED = {
    '2021-22': ('nba-season-research/sources/2021-22.json', 'ede814ff1b34f3a4b088f41b7972fa460d93b1573fb0a31edf37fa33c21cec12'),
    '2022-23': ('nba-season-research/sources/2022-23.json', '3b37b54bf70422d4c1486d212035faf8324f245f4aab0b3bd731b444645ca18d'),
    '2023-24': ('nba-season-research/sources/2023-24.json', '94d4adf8e3c38394184f27302f6e49928cdc50f3250815ea5d9ee752a5d83f7c'),
    '2024-25': ('nba-archival-odds/official-2024-25.json', '5996c35f4e1bf5bc677ac7254f3c2acc2d49f8430d67a6a3d70818a091269f64'),
}
# Older schedule snapshots mark some Global Games and the 2023 Cup semifinals
# as non-neutral. Use the known event venues, not a home-city mismatch (e.g. Tampa).
_NEUTRAL_VENUES = {'Mexico City Arena', 'Arena Ciudad de Mexico', 'Arena CDMX', 'The O2 Arena',
                   'AccorHotels Arena', 'Accor Arena', 'T-Mobile Arena'}
_BUBBLE_VENUES = {'AdventHealth Arena', 'HP Field House', 'VISA Athletic Center'}
_COMPARE_FIELDS = ('tip_utc', 'home_id', 'away_id', 'home_points', 'away_points', 'status', 'final_at')


def _get_schedule(source_dir, year):
    url = f'{_ARCHIVE_ROOT}/{year}/schedule.json.gz'
    path = source_dir / f'historical-schedule-{year}.json.gz'
    size, sha = _SCHEDULES[year]
    try:
        data = path.read_bytes()
        missing = False
    except FileNotFoundError:
        with urlopen(url, timeout=30) as response:
            data = response.read(size + 1)
        missing = True
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Historical schedule checksum mismatch: {path} ({url})')
    if missing:
        source_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=source_dir, delete=False) as staged:
            tmp = Path(staged.name)
            try:
                with staged:
                    staged.write(data)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return json.loads(gzip.decompress(data)), {'url': url, 'file': path.name, 'bytes': size, 'sha256': sha}


def _tip(game, year):
    value = game['gameDateTimeUTC']
    tip = datetime.fromisoformat(value)
    local = datetime.fromisoformat(game['gameDateTimeEst']).replace(tzinfo=_EASTERN)
    if ('T' not in value or tip.utcoffset() != timedelta(0) or tip != local
            or local.year not in (year - 1, year) or local.strftime('%Y%m%d') != game['gameCode'][:8]
            or tip.time() != datetime.fromisoformat(game['gameTimeUTC']).time()
            or local.time() != datetime.fromisoformat(game['gameTimeEst']).time()):
        raise ValueError(f"Invalid or inconsistent tip: {game['gameId']}")
    return tip.astimezone(UTC).isoformat()


def _season_games(schedule, year, season):
    if schedule['seasonYear'] != season or schedule['leagueId'] != '00':
        raise ValueError(f'Unexpected NBA archive identity: {season}')
    games, ids, team_ids = [], set(), {}
    venues_corrected = Counter()
    for day in schedule['gameDates']:
        for raw in day['games']:
            game_id = raw['gameId']
            # Regular-season Cup games (including semifinals) count. The Cup final is 006, not 002.
            if not game_id.startswith('002'):
                continue
            if game_id in ids or not re.fullmatch(rf'002{(year - 1) % 100:02d}[0-9]{{5}}', game_id):
                raise ValueError(f'Duplicate or invalid NBA game ID: {game_id}')
            ids.add(game_id)
            home, away = raw['homeTeam'], raw['awayTeam']
            for team in (home, away):
                code, team_id = team['teamTricode'], str(team['teamId'])
                if not re.fullmatch(r'161061[0-9]{4}', team_id) or team_ids.setdefault(code, team_id) != team_id:
                    raise ValueError(f'Inconsistent NBA team in {game_id}: {team_id}')
            if (home['teamId'] == away['teamId']
                    or raw['gameCode'][8:] != f"/{away['teamTricode']}{home['teamTricode']}"):
                raise ValueError(f'NBA matchup disagrees with game code: {game_id}')
            h, a = home['score'], away['score']
            if (raw['gameStatus'] != 3 or not raw['gameStatusText'].startswith('Final')
                    or type(h) is not int or type(a) is not int or min(h, a) <= 0 or h == a):
                raise ValueError(f'Missing or invalid NBA final: {game_id}')
            venue = raw['arenaName']
            neutral = raw['isNeutral']
            if not neutral and (venue in _NEUTRAL_VENUES or year == 2020 and venue in _BUBBLE_VENUES):
                neutral = True
                venues_corrected[venue] += 1
            games.append({'game_id': game_id, 'league': 'nba', 'season': season, 'season_type': 'regular',
                          'tip_utc': _tip(raw, year), 'home_id': str(home['teamId']), 'away_id': str(away['teamId']),
                          'home_points': h, 'away_points': a, 'status': 'final', 'neutral': neutral, 'final_at': None})
    counts = Counter(team for g in games for team in (g['home_id'], g['away_id']))
    expected = {2020: {64: 1, 65: 4, 66: 2, 67: 1, 71: 2, 72: 10, 73: 8, 74: 1, 75: 1},
                2021: {72: 30}}.get(year, {82: 30})
    if len(team_ids) != 30 or Counter(counts.values()) != expected:
        raise ValueError(f'Incomplete NBA regular season {season}: {len(games)} games, {len(counts)} teams')
    return games, dict(venues_corrected)


def _check_audit(season, games):
    relative, expected = _AUDITED[season]
    path = Path(__file__).resolve().parents[3] / 'data' / relative
    if not path.is_file():
        return {'file': relative, 'expected_sha256': expected, 'status': 'not_available'}
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Official snapshot checksum mismatch: {relative}')
    doc = json.loads(data)
    pinned = {g['game_id']: g for g in doc['records'] if g['season_type'] == 'regular'}
    if doc['season'] != season or doc['endpoint'] != _NBA_SCHEDULE or pinned.keys() != {g['game_id'] for g in games}:
        raise ValueError(f'Historical regular-season IDs disagree with official snapshot: {season}')
    for game in games:
        if any(game[field] != pinned[game['game_id']][field] for field in _COMPARE_FIELDS):
            raise ValueError(f"Historical game disagrees with official snapshot: {game['game_id']}")
    return {'file': relative, 'sha256': expected, 'bytes': len(data), 'url': doc['endpoint'],
            'snapshot_received_at': doc['received_at'], 'matched_games': len(games), 'compared_fields': _COMPARE_FIELDS}


def load_games(source_dir):
    """Return chronological regular-season finals plus JSON-serializable source provenance.

    A cold cache fetches only pinned closed-season archives. Tips are published
    scheduled times, not measured jump balls; the archives have no final times.
    """
    games, seasons = [], {}
    for year in _SCHEDULES:
        season = f'{year - 1}-{year % 100:02d}'
        doc, source = _get_schedule(Path(source_dir), year)
        rows, corrected = _season_games(doc['leagueSchedule'], year, season)
        games.extend(rows)
        source.update(archive_capture_at=doc['meta']['time'], games=len(rows),
                      neutral_games=sum(g['neutral'] for g in rows), neutral_venue_corrections=corrected)
        if season in _AUDITED:
            source['official_snapshot_crosscheck'] = _check_audit(season, rows)
        seasons[season] = source
    games.sort(key=lambda game: (game['tip_utc'], game['game_id']))
    return games, {'provider': 'llimllib NBA Stats scheduleleaguev2 archive', 'seasons': seasons,
                   'tip_kind': 'published scheduled UTC tip', 'final_at_available': False,
                   'bubble_reference': 'https://www.nba.com/news/nba-schedule-release-2019-20-season-comeback-official'}
