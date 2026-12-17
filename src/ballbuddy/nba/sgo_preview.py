"""One-page SportsGameOdds refresh for the NBA board, not the research ledgers."""

import json
from collections import Counter
from datetime import timedelta
from os import getenv

from ballbuddy.ingestion import datasets
from .odds_preview import Unavailable, _pretip, save_receipt

SOURCE = 'sportsgameodds'
STATE = 'nba-sgo-preview'
LABEL = 'SportsGameOdds'
KEY = 'SPORTS_ODDS_API_KEY_HEADER'
MARKETS = {
    'moneyline': {'home': 'points-home-game-ml-home', 'away': 'points-away-game-ml-away'},
    'total': {'over': 'points-all-game-ou-over', 'under': 'points-all-game-ou-under'},
}


def _object(value):
    return value if isinstance(value, dict) else {}


def _object_at(row, key):
    return _object(row.get(key))


def matched_events(events, games, received):
    fixtures = {game['game_id']: game for game in games}
    aliases, matches = datasets._odds_matches('nba', fixtures)
    matched = []
    for event in datasets._records(events):
        status = _object_at(event, 'status')
        tip = datasets._dt(status.get('startsAt'))
        event_id = datasets._text(event.get('eventID'))
        if event.get('leagueID') != 'NBA' or event.get('type') != 'match' or not event_id or tip is None:
            continue
        teams = _object_at(event, 'teams')
        names = (datasets._alias(_object_at(_object_at(teams, side), 'names').get('long'))
                 for side in ('home', 'away'))
        home, away = (aliases.get(name, name) for name in names)
        candidates = matches.get((home, away, tip), ())
        if len(candidates) != 1:
            continue
        (gid, reverse), = candidates
        if not reverse and _pretip(fixtures[gid], received):
            matched.append((gid, event_id, tip, status, event))
    ids = Counter(event['eventID'] for event in events if isinstance(event.get('eventID'), str))
    fixtures_seen = Counter(gid for gid, *_ in matched)
    for gid, event_id, tip, status, event in matched:
        if (fixtures_seen[gid] != 1 or ids[event_id] != 1 or status.get('started') is not False
                or any(status.get(flag) for flag in ('live', 'ended', 'finalized', 'cancelled', 'delayed'))):
            continue
        yield gid, event_id, tip, event


def book_pairs(odds, sides, books, received, max_age):
    rows = {side: _object_at(odds, odd_id) for side, odd_id in sides.items()}
    if any(row.get('oddID', sides[side]) != sides[side] or any(
            row.get(flag) for flag in ('started', 'ended', 'cancelled')) for side, row in rows.items()):
        return
    for book in books:
        offers = {side: _object_at(_object_at(row, 'byBookmaker'), book) for side, row in rows.items()}
        if any(offer.get('available') is not True for offer in offers.values()):
            continue
        updates = {}
        prices = {}
        for side, offer in offers.items():
            stamp = datasets._dt(offer.get('lastUpdatedAt'))
            price = datasets._number(offer.get('odds'))
            if (stamp is None or not received - max_age <= stamp <= received
                    or price is None or not price.is_integer() or abs(price) < 100):
                break
            updates[side] = stamp
            prices[side] = int(price)
        else:
            line = None
            if 'over' in sides:
                line = datasets._number(offers['over'].get('overUnder'))
                if line is None or not 0 < line <= 500 or line != datasets._number(offers['under'].get('overUnder')):
                    continue
                if line.is_integer():
                    line = int(line)
            yield dict(bookmaker=book, line=line, prices_american=prices, received_at=received.isoformat(),
                       provider_quote_at=min(updates.values()).isoformat(),
                       provider_side_updates={side: stamp.isoformat() for side, stamp in updates.items()})


def _pairs(events, games, books, received, max_age):
    for gid, event_id, tip, event in matched_events(events, games, received):
        odds = _object_at(event, 'odds')
        for kind, sides in MARKETS.items():
            for pair in book_pairs(odds, sides, books, received, max_age):
                yield dict(pair, source=SOURCE, game_id=gid, market=kind, provider_event_id=event_id, tip_utc=tip.isoformat())


def capture(root, day, games, books, clock, max_age):
    start = clock()
    tips = [tip for game in games if (tip := _pretip(game, start)) is not None]
    if not tips:
        return [], 'No games still pregame; no request made.'
    events, received, body, filtered = event_page(dict(
        leagueID='NBA', type='match', started='false', cancelled='false', oddsAvailable='true',
        oddID=','.join(odd_id for sides in MARKETS.values() for odd_id in sides.values()),
        bookmakerID=','.join(books), limit=20,
        startsAfter=(min(tips) - timedelta(seconds=1)).isoformat(),
        startsBefore=(max(tips) + timedelta(seconds=1)).isoformat()), clock)
    quotes = list(_pairs(events, games, books, received, max_age))
    save_receipt(root, STATE, SOURCE, day, start, received, body, MARKETS, quotes,
                 events_returned=len(events), plan_filter_reported=filtered)
    return quotes, ('The provider reported plan filtering.' if filtered else '')


def event_page(params, clock):
    """One authenticated request; no retries, pagination, or raw vendor errors."""
    if not getenv(KEY):
        raise Unavailable(f'{KEY} is not configured; no SportsGameOdds request made.')
    try:
        status, _, body = datasets.fetch(dict(provider=SOURCE, endpoint=datasets.SGO_EVENTS, params=params))
    except RuntimeError:
        raise Unavailable('SportsGameOdds request failed.') from None
    received = clock()
    if status == 429:
        raise Unavailable('SportsGameOdds rate or object limit reached (HTTP 429). No retry made.')
    if status != 200:
        raise Unavailable(f'SportsGameOdds returned HTTP {status}.')
    reply = _object(json.loads(body))
    if reply.get('success') is not True:
        raise Unavailable('SportsGameOdds did not return a successful event page.')
    if reply.get('nextCursor'):
        raise Unavailable('SportsGameOdds returned an incomplete slate page. No additional page requested.')
    return datasets._records(reply.get('data')), received, body, bool(reply.get('notice'))
