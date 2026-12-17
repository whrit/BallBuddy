"""Read NBA pregame SBR prices and preserve each market response's receipt clock."""

import json
import math
import re
from collections import defaultdict
from itertools import chain
from zoneinfo import ZoneInfo

import httpx

from ballbuddy.ingestion.storage import _atomic_write, encode, sha256
from scripts.nba_holdout_evaluate import instant

BASE = 'https://www.sportsbookreview.com'
LEAGUE = 'nba-basketball'
EASTERN = ZoneInfo('America/New_York')
MARKETS = {'moneyline': ('money-line', 'home', 'away'), 'total': ('totals', 'over', 'under')}
TRACKED_BOOKS = ('fanduel', 'draftkings', 'betmgm')


def team_key(value):
    key = re.sub(r'[^a-z]', '', value.lower())
    return 'losangelesclippers' if key == 'laclippers' else key


def market_rows(payload, games, market, received, *, diagnostics=None):
    _, left, right = MARKETS[market]
    match = defaultdict(list)
    requested = defaultdict(list)
    fixture_status = {}
    for game in games:
        tip = instant(game['tip_utc'])
        start = instant(game.get('actual_tip')) or tip
        if game['status'] == 'scheduled' and tip and start and received < min(tip, start):
            match[team_key(game['home_name']), team_key(game['away_name']), tip].append(game)
        if diagnostics is not None:
            home, away = game.get('home_name'), game.get('away_name')
            if isinstance(home, str) and isinstance(away, str) and 'game_id' in game:
                gid = game['game_id']
                requested[team_key(home), team_key(away)].append((gid, tip))
                fixture_status[gid] = 'fixture_absent'
    quotes = defaultdict(list)
    tables = payload['pageProps']['oddsTables']
    if not isinstance(tables, list):
        raise ValueError('Invalid SBR odds tables')
    for row in chain.from_iterable(table['oddsTableModel']['gameRows'] for table in tables):
        event = row['gameView']
        # SBR's scheduled status is 6 with a displayed ET tip, not a live/final clock.
        scheduled = str(event.get('status')) == '6' and re.fullmatch(r'\d{1,2}:\d{2} ET', event.get('gameStatusText') or '')
        tip = instant(event.get('startDate')) if scheduled else None
        if diagnostics is not None:
            home, away = (team.get('fullName') if isinstance(team, dict) else None
                          for team in (event.get('homeTeam'), event.get('awayTeam')))
            if isinstance(home, str) and isinstance(away, str):
                for gid, expected in requested.get((team_key(home), team_key(away)), ()):
                    if tip is not None and tip == expected:
                        fixture_status[gid] = 'exact_match'
                    elif fixture_status[gid] == 'fixture_absent':
                        fixture_status[gid] = 'fixture_mismatch'
        if not scheduled:
            continue
        fixtures = match[team_key(event['homeTeam']['fullName']), team_key(event['awayTeam']['fullName']), tip]
        if len(fixtures) != 1 or tip is None:
            continue
        game = fixtures[0]
        for view in row.get('oddsViews') or ():
            if not view or not (current := view.get('currentLine')):
                continue  # Do not substitute openingLine or consensus for a current book quote.
            book = view.get('sportsbook')
            prices = {side: current.get(side + 'Odds') for side in (left, right)}
            line = current.get('total') if market == 'total' else None
            if (not isinstance(book, str) or not book.strip() or book.lower() == 'consensus'
                    or any(type(p) not in (int, float) or not math.isfinite(p) or abs(p) < 100 for p in prices.values())
                    or (market == 'total' and (not isinstance(line, (int, float)) or isinstance(line, bool) or not 0 < line <= 500))):
                continue
            quotes[game['game_id'], book].append({'source': 'sportsbookreview', 'bookmaker': book,
                'game_id': game['game_id'], 'provider_event_id': event['gameId'], 'market': market, 'line': line,
                'prices_american': prices, 'tip_utc': tip.isoformat(), 'received_at': received.isoformat(),
                'provider_quote_at': None})
    accepted = [entries[0] for entries in quotes.values() if all(r == entries[0] for r in entries)]
    if diagnostics is not None:
        pairs = {(q['game_id'], q['bookmaker'].strip().lower()) for q in accepted}
        for gid, status in fixture_status.items():
            diagnostics[gid] = {'fixture': status}
            if status == 'exact_match':
                diagnostics[gid]['books'] = {book: 'accepted' if (gid, book) in pairs else 'no_valid_pair'
                                              for book in TRACKED_BOOKS}
    return accepted


def capture(state, games, clock):
    by_day = defaultdict(list)
    for game in games:
        tip = instant(game['tip_utc'])
        if tip:
            by_day[tip.astimezone(EASTERN).date().isoformat()].append(game)
    output = defaultdict(list)
    if not by_day:
        return output
    with httpx.Client(timeout=10) as client:
        for day, fixtures in sorted(by_day.items()):
            report = {'source': 'sportsbookreview', 'date_eastern': day, 'responses': [], 'quotes': [],
                      'requested_games': {game['game_id']: game['tip_utc'] for game in fixtures}}
            start = clock()

            def get(url, params, market):
                try:
                    response = client.get(url, params=params)
                except httpx.HTTPError:
                    report.setdefault('failed_requests', []).append({'market': market, 'failed_at': clock().isoformat()})
                    raise
                received = clock()  # The entire HTTP body is already local; parse only after stamping.
                report['responses'].append({'market': market, 'received_at': received.isoformat(),
                    'http_status': response.status_code, 'body_sha': sha256(response.content)})
                response.raise_for_status()
                return response, received

            try:
                page, _ = get(f'{BASE}/betting-odds/{LEAGUE}/', {'date': day}, 'scoreboard')
                data = re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', page.text, re.S)
                build = json.loads(data[1])['buildId'] if data else ''
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', build):
                    raise ValueError('Invalid SBR build ID')
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                report['error'] = type(exc).__name__
            else:
                for market, (kind, _, _) in MARKETS.items():
                    try:
                        response, received = get(f'{BASE}/_next/data/{build}/betting-odds/{LEAGUE}/{kind}/full-game.json',
                            {'league': LEAGUE, 'oddsType': kind, 'oddsScope': 'full-game', 'date': day}, market)
                        diagnostics = {}
                        report['quotes'].extend(market_rows(response.json(), fixtures, market, received,
                                                            diagnostics=diagnostics))
                        report['responses'][-1]['game_diagnostics'] = diagnostics
                    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                        report.setdefault('errors', {})[market] = type(exc).__name__
            name = f'{day}-{start:%Y%m%dT%H%M%S%f}Z.json'
            _atomic_write(state / 'quotes' / name, encode(report), create_only=True)
            for quote in report['quotes']:
                output[quote['game_id']].append({**quote, 'receipt_file': name})
    return output


