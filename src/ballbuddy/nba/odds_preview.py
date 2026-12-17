"""One explicitly requested Odds API fallback, isolated from prospective quote ledgers."""

import json
from collections import defaultdict
from os import getenv

from ballbuddy.ingestion import datasets
from ballbuddy.ingestion.storage import _atomic_write, encode, sha256

STATE = 'nba-odds-preview'
SOURCE = 'odds-api'
SPORT = datasets.SPORTS['nba']
MARKETS = {'h2h': 'moneyline', 'totals': 'total'}


class Unavailable(RuntimeError):
    """A sanitized message safe to display on the board."""


def _pretip(game, at):
    tip = datasets._dt(game['tip_utc'])
    return tip if game['status'] == 'scheduled' and tip and at < min(
        tip, datasets._dt(game.get('actual_tip')) or tip) else None


def _pairs(payload, games, books, received, max_age):
    fixtures = {g['game_id']: g for g in games}
    aliases, matches = datasets._odds_matches('nba', fixtures)

    def team_key(name):
        key = datasets._alias(name)
        return aliases.get(key, key)

    event_ids, game_ids, by_key = defaultdict(set), defaultdict(set), defaultdict(list)
    for event in datasets._records(payload):
        tip, event_id = datasets._dt(event.get('commence_time')), event.get('id')
        if event.get('sport_key') != SPORT or not tip or not isinstance(event_id, str) or not event_id:
            continue
        home, away = (team_key(event.get(f'{side}_team')) for side in ('home', 'away'))
        candidates = matches.get((home, away, tip), ())
        if len(candidates) != 1:
            continue
        (gid, reverse), = candidates
        if reverse or not _pretip(fixtures[gid], received):
            continue
        event_ids[gid].add(event_id)
        game_ids[event_id].add(gid)
        for book in datasets._records(event.get('bookmakers')):
            bookmaker = book.get('key')
            if not isinstance(bookmaker, str) or bookmaker not in books:
                continue
            for market in datasets._records(book.get('markets')):
                key = market.get('key')
                kind = MARKETS.get(key) if isinstance(key, str) else None
                if kind is None:
                    continue
                stamp = market.get('last_update')
                updated = datasets._dt(book.get('last_update') if stamp is None else stamp)
                if updated is None or not received - max_age <= updated <= received:
                    continue
                outcomes = datasets._records(market.get('outcomes'))
                sides = ('over', 'under') if kind == 'total' else ('home', 'away')
                labels = ('over', 'under') if kind == 'total' else (home, away)
                mapped = {(datasets._alias(o.get('name')) if kind == 'total' else team_key(o.get('name'))): o
                          for o in outcomes}
                if len(outcomes) != 2 or mapped.keys() != set(labels):
                    continue
                prices = {side: mapped[label].get('price') for side, label in zip(sides, labels, strict=True)}
                if any(type(price) not in (int, float) or datasets._american(price) is None for price in prices.values()):
                    continue
                line = None
                if kind == 'total':
                    line, under = (mapped[label].get('point') for label in labels)
                    if (type(line) not in (int, float) or type(under) not in (int, float)
                            or line != under or not 0 < line <= 500):
                        continue
                by_key[gid, bookmaker, kind].append(dict(source=SOURCE, game_id=gid, bookmaker=bookmaker, market=kind,
                    line=line, prices_american=prices, provider_event_id=event_id, tip_utc=tip.isoformat(),
                    received_at=received.isoformat(), provider_quote_at=updated.isoformat()))
    accepted = []
    for (gid, _, _), rows in by_key.items():
        first = rows[0]
        if (len(event_ids[gid]) == len(game_ids[first['provider_event_id']]) == 1
                and all(row == first for row in rows)):
            accepted.append(first)
    return accepted


def save_receipt(root, state, source, day, start, received, body, markets, quotes, **meta):
    digest = sha256(body)
    responses = [dict(market=kind, http_status=200, received_at=received.isoformat(), body_sha=digest)
                 for kind in markets]
    day_key = day.isoformat()
    report = dict(source=source, date_eastern=day_key, responses=responses, quotes=quotes, **meta)
    _atomic_write(root / state / 'quotes' / f'{day_key}-{start:%Y%m%dT%H%M%S%f}Z.json', encode(report), create_only=True)


def capture(root, day, games, books, clock, max_age):
    start = clock()
    tips = [tip for game in games if (tip := _pretip(game, start)) is not None]
    if not tips:
        return [], 0
    if not getenv('ODDS_API_KEY'):
        raise Unavailable('ODDS_API_KEY is not configured; no API request made.')
    try:
        status, quota, body = datasets.fetch(dict(provider='odds', endpoint=f'/v4/sports/{SPORT}/odds', params=dict(
            regions='us', bookmakers=','.join(books), markets=','.join(MARKETS), oddsFormat='american', dateFormat='iso',
            commenceTimeFrom=min(tips).strftime('%Y-%m-%dT%H:%M:%SZ'),
            commenceTimeTo=max(tips).strftime('%Y-%m-%dT%H:%M:%SZ'))))
    except RuntimeError:
        raise Unavailable('Odds API request failed; usage was not reported.') from None
    received = clock()
    if status != 200:
        raise Unavailable(f'Odds API returned HTTP {status}.')
    quotes = _pairs(json.loads(body), games, books, received, max_age)
    used = quota.get('x-requests-last', '')
    credits = int(used) if used in ('0', '1', '2') else None
    save_receipt(root, STATE, SOURCE, day, start, received, body, MARKETS.values(), quotes, credits=credits)
    return quotes, credits
