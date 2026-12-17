"""Current ESPN injury listings for dashboard previews, not official NBA evidence."""

import re
from collections import Counter
from datetime import date, timedelta

import httpx

from .injury_alerts import _key
from .injury_t15 import EASTERN, live, time

URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries'
WEEKDAYS = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')
MATCHUP = re.compile(r"\b(\w+)'s (?:game|contest|matchup) (?:against|versus|at|vs\.?) (?:the )?([^,.;]+)")
STATUS = re.compile(r'\b(ruled out|out|doubtful|questionable|probable) for $')


def fetch():
    response = httpx.get(URL, timeout=4)
    received = live.clock()
    data = response.raise_for_status().json()
    updated = time(data['timestamp'])
    if data['status'] != 'success' or not isinstance(data['injuries'], list) or not (
            received - timedelta(minutes=30) <= updated <= received):
        raise ValueError('ESPN injury feed unavailable or stale')
    teams = {_key(team['displayName']): team['injuries'] for team in data['injuries']}
    if len(teams) != len(data['injuries']) or any(not isinstance(rows, list) for rows in teams.values()):
        raise ValueError('Invalid ESPN team injury lists')
    return received, data['season']['displayName'], teams


def _status(row, note, updated_day, day, opponent):
    text = _key(note)
    if match := MATCHUP.search(text):
        city, nickname = opponent.rsplit(' ', 1)
        if opponent.endswith('trail blazers'):
            city, nickname = 'portland', 'trail blazers'
        aliases = {opponent, nickname}
        if city not in {'la', 'los angeles'}:
            aliases.add(city)
        weekday, team = match.groups()
        if not (day - timedelta(days=1) <= updated_day <= day
                and weekday == WEEKDAYS[day.weekday()] and team.strip() in aliases):
            return None
        if status := STATUS.search(text[:match.start()]):
            return status[1].removeprefix('ruled ')
        return None
    # An active multi-game listing can outlast the last news item. The estimated
    # return must still be later than this game; GTD alone never implies an absence.
    details = row.get('details') or {}
    if row['status'] == 'Out' and (details.get('fantasyStatus') or {}).get('abbreviation') in {'OUT', 'OFS'}:
        try:
            if date.fromisoformat(details.get('returnDate') or '') > day:
                return 'out'
        except ValueError:
            pass
    return None


def listings(teams, game, roster, received):
    day = time(game['tip_utc']).astimezone(EASTERN).date()
    rows = []
    for side, other in (('home', 'away'), ('away', 'home')):
        team, tid = game[f'{side}_name'], game[f'{side}_id']
        key = _key(team).replace('los angeles clippers', 'la clippers')
        for row in teams.get(key, ()):
            updated = time(row['date'])
            if updated > received:
                continue
            name = row['athlete']['displayName']
            note = row.get('shortComment') or ''
            status = _status(row, note, updated.astimezone(EASTERN).date(), day, _key(game[f'{other}_name']))
            rows.append(dict(team=team, team_id=tid, player_name=name, player_id=roster.get((tid, _key(name))),
                             status=status, reported_status=row['status'], updated_at=updated, reason=note,
                             corroborated=False))
    counts = Counter((row['team_id'], row['player_id']) for row in rows)
    for row in rows:
        if counts[row['team_id'], row['player_id']] > 1:
            row['player_id'] = None
    return rows
