"""Compare pregame moneylines prospectively; no sportsbook calls or orders."""

import argparse
import fcntl
import json
import sys
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import median
from time import sleep
from urllib.parse import urlsplit

import httpx
import numpy as np
from botocore.exceptions import BotoCoreError, ClientError

from ballbuddy.ingestion.storage import CloudflareStore
from ballbuddy.markets.pricing import no_vig
from scripts.nba_archive_snapshot import file_sha

from . import injury_preview as preview, injury_t15 as study, paper_report, pregame, pregame_market as market
from .artifacts import read_manifest, version_path
from .historical_challengers import _scores

STATE = 'nba-results'
V3_MODELS = {'ensemble': 'pregame-ensemble', 'xgboost': 'xgb-moneyline'}
PAPER_ARMS = (*V3_MODELS, 'injury')
ARMS = (*V3_MODELS, 'injury_baseline', 'injury', 'market')
QUOTE_AGE = timedelta(minutes=30)
BUFFER = .03
READ_ERRORS = (OSError, ValueError, RuntimeError, httpx.HTTPError, ClientError, BotoCoreError)


def _paths(root):
    return (version_path(root, 'pregame', market.VERSION),
            version_path(root, study.injury_t15_model.REGIME, study.VERSION))


def _protocol(root, at):
    paths = _paths(root)
    manifests = [file_sha(path / 'manifest.json') for path in paths]
    fixed = {'pregame_version': market.VERSION, 'injury_version': study.VERSION,
             'manifest_sha256': dict(zip(('pregame', 'injury'), manifests, strict=True)),
             'cutoff_minutes': 15, 'issue_grace_seconds': int(study.ISSUE_WINDOW.total_seconds()),
             'quote_age_minutes': 30, 'buffer': BUFFER, 'anchor_books': list(market.sbr.TRACKED_BOOKS),
             'source_sha256': {path.name: file_sha(path) for path in (Path(__file__), Path(preview.__file__))}}
    state = root / STATE
    path = study._path(state, 'protocol.json')
    if not path.exists():
        study._put(state, 'protocol.json', {**fixed, 'started_at': at.isoformat()})
    protocol = study.official.read_json(path)
    if any(protocol.get(key) != value for key, value in fixed.items()) or study.time(protocol['started_at']) > at:
        raise ValueError('NBA Results protocol or model pins changed')
    return paths, protocol


def add_injury_report(root, store, report, *, now=study.live.clock):
    """Seal a transcribed official report with a local receipt clock and fixture identities."""
    root = Path(root).resolve()
    at = now()
    schedule, _ = study.live.current_schedule(store, at)
    parts = urlsplit(report['source'])
    if (parts.scheme != 'https' or not parts.hostname or parts.netloc != parts.hostname
            or parts.hostname not in {'nba.com', 'www.nba.com', 'official.nba.com', 'ak-static.cms.nba.com'}):
        raise ValueError('Source must be an official NBA HTTPS report URL')
    published = study.time(report['published_at'])
    received = now()
    if not received - study.injury_alerts._FRESHNESS <= published <= received or not report['games']:
        raise ValueError('Supply a recent, published NBA injury report with game rows')
    pending = []
    for gid, entries in report['games'].items():
        game = schedule.get(gid)
        if not game or not study.live.pretip(game, received) or received >= study.time(game['tip_utc']) - study.LEAD:
            raise ValueError(f'No eligible pre-cutoff fixture for {gid}')
        if not preview._match_report(game, entries, {}):
            raise ValueError(f'No listed statuses for {gid}')
        pending.append({**market._fixture(game), 'published_at': published.isoformat(),
                        'received_at': received.isoformat(), 'source': report['source'], 'entries': sorted(entries)})
    for row in pending:
        study._put(root / STATE, f'official-injuries/{study.official.digest(row)}.json', row)
    return len(pending)


def _injuries(records, games, roster, cutoff):
    latest = {}
    for row in records:
        game = games.get(row['game_id'])
        if not game or market.identity(row) != market.identity(game):
            continue
        published, received = (study.time(row[key]) for key in ('published_at', 'received_at'))
        if cutoff - study.injury_alerts._FRESHNESS <= published <= received < cutoff:
            study.injury_alerts._latest(latest, row['game_id'], published, row)
    reports, decisions = {}, {}
    for gid, (_, rows) in latest.items():
        if len({study.official.digest(row['entries']) for row in rows}) != 1:
            reports[gid] = {'status': 'conflicting_reports'}
            continue
        row = min(rows, key=lambda entry: (entry['received_at'], entry['source']))
        reports[gid] = {key: row[key] for key in ('source', 'published_at', 'received_at')}
        reports[gid]['status'] = 'official_report'
        listings = preview._match_report(games[gid], row['entries'], roster)
        reports[gid]['players'] = listings
        decisions[gid] = [player for player in listings if player['player_id'] is not None]
    return reports, decisions


def _prices(root, games, cutoff):
    observations, _ = market._sbr_receipts(root, games, cutoff - study.TICK)
    priced = {}
    for gid, rows in observations.items():
        operators = {}
        for stamp, offer in sorted(rows, key=lambda pair: (-pair[0].timestamp(), pair[1]['bookmaker'],
                                                           pair[1]['receipt']['sha256'])):
            operator = market.OPERATORS.get(offer['bookmaker'])
            if (operator and operator not in operators and offer['market'] == 'moneyline'
                    and cutoff - QUOTE_AGE <= stamp < cutoff):
                home, away = (offer['prices_decimal'][side] for side in ('home', 'away'))
                operators[operator] = {**offer, 'operator': operator, 'home_no_vig': no_vig([home, away])[0]}
        priced[gid] = list(operators.values())
    return priced


def _paper_pick(p, quotes):
    best = None
    for quote in quotes:
        book = quote['bookmaker']
        if book not in market.sbr.TRACKED_BOOKS:
            continue
        for side, prob in (('home', p), ('away', 1 - p)):
            decimal = quote['prices_decimal'][side]
            if prob - BUFFER > 1 / decimal:
                edge = prob * decimal - 1
                if best is None or edge > best['expected_return']:
                    best = {'side': side, 'bookmaker': book, 'price_american': quote['prices_american'][side],
                            'price_decimal': decimal, 'expected_return': edge, 'stake_units': 1,
                            'received_at': quote['received_at']}
    return best


def _settle(root, forecasts, schedule, digest, at):
    state = root / STATE
    for row in forecasts:
        path = f'game-settlements/{market._key(row)}.json'
        if study._path(state, path).exists() or not (game := schedule.get(row['game_id'])):
            continue
        if game['status'] in study.official.DISPOSED:
            status, score = game['status'], None
        elif market.identity(row) != market.identity(game):
            status, score = 'rescheduled', None
        elif study.time(row['issued_at']) >= market._start(game):
            status, score = 'invalid_timing', None
        elif (score := paper_report._final(game, at)) is not None:
            status = 'final'
        else:
            continue
        study._put(state, path, {'status': status, 'score': score, 'result_schedule_sha256': digest,
                                 'official_received_at': game['received_at'], 'recorded_at': at.isoformat()})


def tick(root, store, *, now=study.live.clock):
    root = Path(root).resolve()
    state = root / STATE
    lock_path = study._path(state, '.tick.lock')
    lock_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _tick(root, store, now(), now)


def _tick(root, store, at, now):
    state = root / STATE
    paths, protocol = _protocol(root, at)
    started = study.time(protocol['started_at'])
    schedule, digest = study.live.current_schedule(store, at)
    _settle(root, study._records(state, 'forecasts'), schedule, digest, at)
    groups = defaultdict(dict)
    for gid, game in schedule.items():
        if study.live.pretip(game, at):
            cutoff = study.time(game['tip_utc']) - study.LEAD
            if started <= cutoff <= at <= cutoff + study.ISSUE_WINDOW:
                if not study._path(state, f'forecasts/{market._key(game)}.json').exists():
                    groups[cutoff][gid] = game
    recorded = 0
    for cutoff, current in sorted(groups.items()):
        source, schedule_sha = study.live.current_schedule(store, cutoff - study.TICK)
        games = {gid: source[gid] for gid, game in current.items() if gid in source
                 and study.live.pretip(source[gid], cutoff) and market.identity(source[gid]) == market.identity(game)
                 and source[gid]['neutral'] == game['neutral']}
        if not games:
            continue
        inputs_at = cutoff - study.TICK
        players, players_sha = preview._player_inputs(root, store, source, {g['season'] for g in games.values()}, inputs_at)
        roster = preview._reported_roster(players, source, inputs_at)
        injuries, decisions = _injuries(study._records(state, 'official-injuries'), games, roster, cutoff)
        quotes = _prices(root, games, cutoff)
        manifest = read_manifest(paths[0], 'pregame', market.VERSION)
        v3, _ = pregame.score_slate(paths[0], manifest, source, games, (), cutoff, selected=tuple(V3_MODELS.values()))
        injury = study.injury_t15_model.score(paths[1], source, games, players, decisions, cutoff)
        verified_at = now()
        if not cutoff <= verified_at <= cutoff + study.ISSUE_WINDOW:
            continue
        current, _ = study.live.current_schedule(store, verified_at)
        issued = now()
        if not verified_at <= issued <= cutoff + study.ISSUE_WINDOW:
            continue
        for gid in injury:
            game = games[gid]
            if not (latest := market._matching(game, current)) or not study.live.pretip(latest, issued):
                continue
            if latest['neutral'] != game['neutral']:
                continue
            offers = quotes.get(gid, [])
            points = {arm: v3[gid][model]['home_win'] for arm, model in V3_MODELS.items()}
            points.update(injury_baseline=injury[gid]['baseline'], injury=injury[gid]['lineup'],
                          market=median(q['home_no_vig'] for q in offers) if len(offers) >= 2 else None)
            evidence = injuries.get(gid, {'status': 'missing_report'})
            row = {**market._fixture(game), 'home_name': game['home_name'], 'away_name': game['away_name'],
                   'cutoff_at': cutoff.isoformat(), 'issued_at': issued.isoformat(), 'schedule_sha256': schedule_sha,
                   'model_versions': {'pregame': market.VERSION, 'injury': study.VERSION},
                   'manifest_sha256': protocol['manifest_sha256'], 'player_inputs_sha256': players_sha,
                   'injury_evidence': evidence, 'injury_status': evidence['status'],
                   'actionable_players': injury[gid]['actionable_players'], 'probabilities': points, 'quotes': offers,
                   'paper': {arm: _paper_pick(points[arm], offers) for arm in PAPER_ARMS}}
            study._put(state, f'forecasts/{market._key(game)}.json', row)
            recorded += 1
    return {'recorded': recorded}


def _metrics(rows, arms):
    y = np.asarray([int(row['score'][0] > row['score'][1]) for row in rows])
    return {arm: _scores(np.asarray([row['probabilities'][arm] for row in rows]), y) for arm in arms}


def _paper(rows, arm):
    bets, counts, profit = [], Counter(), 0.0
    for row in rows:
        if (pick := row['paper'][arm]) is None:
            continue
        if row['status'] == 'final':
            outcome = 'home' if row['score'][0] > row['score'][1] else 'away'
            result = 'win' if pick['side'] == outcome else 'loss'
            units = pick['price_decimal'] - 1 if result == 'win' else -1
            profit += units
        elif row['status'] == 'pending':
            result, units = 'unresolved', None
        else:
            result, units = 'void', 0
        counts[result] += 1
        bets.append({**pick, 'game_id': row['game_id'], 'tip_utc': row['tip_utc'], 'result': result, 'profit_units': units,
                     'selection': row[f'{pick["side"]}_name']})
    risked = counts['win'] + counts['loss']
    return {'bets': bets, 'wins': counts['win'], 'losses': counts['loss'], 'pushes': 0, 'voids': counts['void'],
            'unresolved': counts['unresolved'], 'passes': len(rows) - len(bets), 'profit_units': profit,
            'roi': profit / risked if risked else None}


def report(root):
    """Read local files only. Every issued probability is included, even on a pass."""
    state = Path(root).resolve() / STATE
    protocol_path = study._path(state, 'protocol.json')
    protocol = study.official.read_json(protocol_path) if protocol_path.exists() else None
    rows = []
    for row in study._records(state, 'forecasts'):
        path = study._path(state, f'game-settlements/{market._key(row)}.json')
        result = study.official.read_json(path) if path.exists() else {'status': 'pending', 'score': None}
        score = result['score']
        winner = row['home_name' if score[0] > score[1] else 'away_name'] if score else None
        rows.append({**row, **result, 'winner': winner})
    rows.sort(key=lambda row: (row['tip_utc'], row['game_id']), reverse=True)
    finals = [row for row in rows if row['status'] == 'final']
    paired = [row for row in finals if row['probabilities']['market'] is not None]
    return {'protocol': protocol, 'forecasts': rows, 'paper': {arm: _paper(rows, arm) for arm in PAPER_ARMS},
            'metrics': {'all_models': _metrics(finals, ARMS[:-1]), 'market_paired': _metrics(paired, ARMS),
                        'injury_evidence_paired': _metrics([row for row in paired if row['actionable_players']], ARMS)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('tick', help='read saved inputs, record due forecasts, and settle official finals')
    commands.add_parser('serve', help='run a read-only-source tick once per minute')
    commands.add_parser('report', help='read the local results ledger')
    commands.add_parser('injury-report', help='record a transcribed official NBA injury report from JSON stdin')
    args = parser.parse_args()
    root = args.data_root.resolve()
    try:
        if args.command == 'report':
            result = report(root)
        else:
            store = CloudflareStore()
            if args.command == 'injury-report':
                result = {'injury_reports': add_injury_report(root, store, json.load(sys.stdin))}
            else:
                result = tick(root, store)
                if args.command == 'serve':
                    print('NBA Results collector ready', flush=True)
                    while True:
                        sleep(60 - (study.live.clock().timestamp() % 60))
                        try:
                            result = tick(root, store)
                            if result['recorded']:
                                print(json.dumps(result), flush=True)
                        except READ_ERRORS as error:
                            print(f'Results tick: {type(error).__name__}', file=sys.stderr, flush=True)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (*READ_ERRORS, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
