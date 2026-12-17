"""Record T−15 NBA injury shadow forecasts. No orders or dashboard promotion."""

import argparse
import fcntl
import gzip
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

import numpy as np

from ballbuddy.ingestion.catalog import read_rows
from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore, VerifiedCache, encode, sha256
from ballbuddy.markets.pricing import no_vig
from scripts import nba_holdout_evaluate as official, nba_pregame_forecast as live
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_capture import FULL_GAME
from scripts.nba_sbr_quotes import EASTERN
from scripts.nba_season_features import result_embargo
from scripts.nba_slate_predict import captured_observations
from scripts.nba_totals_shadow import required_time as time

from . import injury_alerts, injury_t15_model, pregame_market as market
from .artifacts import read_manifest, version_path
from .historical_challengers import _scores

STATE = 'nba-injury-t15'
VERSION = 'injury-alerts-v1'
LEAD = timedelta(minutes=15)
FETCH_WINDOW = timedelta(minutes=2)
ISSUE_WINDOW = timedelta(minutes=2)
TICK = timedelta(microseconds=1)
MARKET_AGE = timedelta(minutes=10)
PLAYER_AGE = timedelta(days=30)
CACHE_AGE = timedelta(hours=30)
MAX_ATTEMPTS = 100
STAMP = '%Y%m%dT%H%M%S%fZ'
STATUSES = ('out', 'doubtful', 'questionable', 'probable', 'available')


def _path(state, relative):
    dest = state / relative
    if dest.resolve() != dest:
        raise ValueError('Injury research state must not redirect through a symlink')
    return dest


def _put(state, relative, data):
    return official.archive(_path(state, relative), data)


def _records(state, folder):
    return [official.read_json(_path(state, path.relative_to(state)))
            for path in sorted(_path(state, folder).glob('*.json'))]


def _final(row, before):
    return row['status'] in official.FINAL and max(official.final_clock(row), result_embargo(time(row['tip_utc']))) < before


def _player_refs(store, schedule, at):
    # Keep the latest season-log partition and latest box for each recent official final.
    refs = {}
    for task in official.observations(store, at):
        observed = time(task['observed_at'])
        if observed >= at:
            continue
        params = task['request']['params']
        if task['dataset'] == 'players' and params.get('SeasonType') == 'Regular Season':
            key, kind = 'regular-season', 'players'
        elif task['dataset'] == 'teams' and (gid := params.get('GameID')) in schedule and params == dict(FULL_GAME, GameID=gid):
            game = schedule[gid]
            if at - time(game['tip_utc']) > PLAYER_AGE or not _final(game, at):
                continue
            key, kind = gid, 'boxscores'
        else:
            continue
        for ref in task['manifests'].values():
            if ref['dataset'] == kind and ref['rows'] and (key not in refs or observed > refs[key][0]):
                refs[key] = observed, {**ref, 'object_key': ref['key']}
    return refs


def prepare(root, store, *, now=live.clock):
    state, at = root / STATE, now()
    schedule, schedule_sha = live.current_schedule(store, at)
    refs = _player_refs(store, schedule, at)
    cache = VerifiedCache(_path(state, 'player-partitions'), cap=128 * 1024**2)

    def read(part):
        observed, ref = part
        output = []
        for row in read_rows(store, ref, cache=cache):
            game = schedule.get(row['game_id'])
            if not game or at - time(game['tip_utc']) > PLAYER_AGE or not _final(game, at):
                continue
            if (row['provider'], row['league'], row['season']) != ('nba', 'nba', game['season']) or (
                    row['team_id'] not in (game['home_id'], game['away_id']) or time(row['received_at']) != observed):
                raise ValueError(f'Official player box failed identity or clock checks: {row["game_id"]}')
            if max(observed, official.instant(row.get('known_at')) or observed) < at:
                output.append(row)
        return output

    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = [row for partition in workers.map(read, refs.values()) for row in partition]
    if not rows:
        raise ValueError('No eligible NBA player history; no paid capture will be enabled')
    finished = now()
    digest = _put(state, f'players/{finished:{STAMP}}.json.gz', {
        'as_of': at.isoformat(), 'prepared_at': finished.isoformat(), 'schedule_sha256': schedule_sha,
        'partitions': sorted(ref['sha'] for _, ref in refs.values()), 'players': rows})
    return {'players': len({row['player_id'] for row in rows}), 'rows': len(rows), 'sha256': digest,
            'prepared_at': finished.isoformat()}


def _inputs(state, cutoff):
    for path in sorted(_path(state, 'players').glob('*.json.gz'), reverse=True):
        raw = _path(state, path.relative_to(state)).read_bytes()
        snapshot = json.loads(gzip.decompress(raw))
        if cutoff - CACHE_AGE <= time(snapshot['as_of']) <= time(snapshot['prepared_at']) < cutoff:
            return snapshot['players'], sha256(raw)
    return [], None


def _roster(players, schedule, cutoff):
    latest = {}
    for row in players:
        gid, player, team = (row[key] for key in ('game_id', 'player_id', 'team_id'))
        game, name = schedule.get(gid), row.get('name')
        receive = time(row['received_at'])
        if (not player or not name or not game or not _final(game, cutoff)
                or team not in (game['home_id'], game['away_id'])
                or max(receive, official.instant(row.get('known_at')) or receive) >= cutoff):
            continue
        tip = time(game['tip_utc'])
        if tip < cutoff - PLAYER_AGE:
            continue
        if player not in latest or tip > latest[player][0]:
            latest[player] = tip, set()
        if tip == latest[player][0]:
            latest[player][1].add((team, name))
    by_team = defaultdict(dict)
    for player, (_, candidates) in latest.items():
        if len(candidates) == 1:
            team, name = next(iter(candidates))
            by_team[team][player] = name
    return by_team


def inspect_probe(root, schedule, at):
    """Audit saved live post linkage independently of forecast admission."""
    state = root / STATE
    batch = official.read_json(_path(state, 'injury-alerts/probe.json'))
    if batch['status'] != 'ok':
        return {'mode': 'diagnostic_only', 'probe_status': batch['status'], 'matched': []}
    received = time(batch['received_at'])
    players, source_sha = _inputs(state, at)
    roster = _roster(players, schedule, at)
    groups = defaultdict(dict)
    for gid, game in schedule.items():
        tip = time(game['tip_utc'])
        if received - timedelta(days=1) <= tip <= received + timedelta(days=2):
            groups[tip][gid] = game
    matches = []
    for tip, games in sorted(groups.items()):
        cutoff = tip - LEAD
        pairs, _ = injury_alerts.match_probe(games, roster, batch, cutoff)
        for gid, rows in pairs.items():
            game = games[gid]
            for row in rows:
                side = 'home' if row['team_id'] == game['home_id'] else 'away'
                matches.append({'game_id': gid, 'tip_utc': game['tip_utc'], 'team': game[f'{side}_name'],
                                'player_id': row['player_id'], 'player': roster[row['team_id']][row['player_id']],
                                'status': row['status'], 'tweet_id': row['tweet_id'],
                                'receipt_before_cutoff': received < cutoff})
    return {'mode': 'diagnostic_only', 'probe_status': batch['status'], 'received_at': batch['received_at'],
            'posts': len(batch['tweets']), 'player_inputs_sha256': source_sha, 'matched': matches}


def _market(root, games, cutoff):
    days = {time(row['tip_utc']).astimezone(EASTERN).date().isoformat() for row in games.values()}
    best = {}
    for (gid, book, kind), stamp, quote in captured_observations(
            [root / name for name in market.REUSE if name != 'nba-slate-preview'], days, games, cutoff - TICK):
        if kind != 'moneyline' or stamp < cutoff - MARKET_AGE or book not in market.OPERATORS:
            continue
        operator = market.OPERATORS[book]
        key = gid, operator
        if key not in best or stamp > best[key][0]:
            prices = quote['prices_american']
            p, _ = no_vig([_american(prices[side]) for side in ('home', 'away')])
            best[key] = stamp, {'book': book, 'operator': operator, 'prices_american': prices,
                                'home_no_vig': p, 'received_at': stamp.isoformat()}
    observations = defaultdict(list)
    for (gid, _), (_, row) in sorted(best.items()):
        observations[gid].append(row)
    return {gid: {'books': rows, 'probability': median(row['home_no_vig'] for row in rows) if len(rows) >= 2 else None}
            for gid, rows in observations.items()}


def _protocol(root, version, now):
    state = root / STATE
    artifact = version_path(root, injury_t15_model.REGIME, version)
    if artifact != root / 'nba-models' / injury_t15_model.REGIME / version:
        raise ValueError('Injury model path must not redirect outside its regime')
    manifest = read_manifest(artifact, injury_t15_model.REGIME, version)
    fixed = {'study': 'nba-injury-t15-v1', 'version': version, 'manifest_sha256': file_sha(artifact / 'manifest.json'),
             'lead_seconds': int(LEAD.total_seconds()), 'request_window_seconds': int(FETCH_WINDOW.total_seconds()),
             'issuance_grace_seconds': int(ISSUE_WINDOW.total_seconds()), 'market_age_seconds': int(MARKET_AGE.total_seconds()),
             'lifetime_tip_attempt_limit': MAX_ATTEMPTS,
             'source_sha256': {mod.name: file_sha(mod) for mod in (Path(__file__), Path(injury_alerts.__file__), Path(injury_t15_model.__file__))}}
    path = _path(state, 'protocol.json')
    if path.exists():
        protocol = official.read_json(path)
        if any(protocol.get(k) != v for k, v in fixed.items()):
            raise ValueError('Injury study protocol or its model changed')
    else:
        if time(manifest['training_cutoff']) >= now:
            raise ValueError('Injury model is not yet eligible')
        protocol = {**fixed, 'started_at': now.isoformat()}
        _put(state, 'protocol.json', protocol)
    return artifact, protocol


def _prediction_path(game):
    return f'predictions/{sha256(encode(market.identity(game)))}.json'


def tick(root, store, version=VERSION, *, token=None, now=live.clock):
    state, at = root / STATE, now()
    if not token and not _path(state, 'protocol.json').is_file():
        return {'mode': 'not_started', 'recorded': 0, 'attempts': 0}
    artifact, protocol = _protocol(root, version, at)
    started = time(protocol['started_at'])
    schedule, _ = live.current_schedule(store, at)
    groups = defaultdict(dict)
    for gid, game in schedule.items():
        if live.pretip(game, at):
            tip = time(game['tip_utc'])
            cutoff = tip - LEAD
            if started <= cutoff and cutoff - FETCH_WINDOW <= at <= cutoff + ISSUE_WINDOW:
                groups[tip][gid] = game
    captured = recorded = 0
    for tip, current in sorted(groups.items()):
        cutoff = tip - LEAD
        observed = now()
        players, players_sha = _inputs(state, min(cutoff, observed))
        batch = injury_alerts.read_batch(state, tip)
        if (token and batch is None and cutoff - FETCH_WINDOW <= observed < cutoff and players_sha
                and injury_alerts.attempt_count(state) < MAX_ATTEMPTS):
            roster = _roster(players, schedule, observed)
            if any(roster.get(team) for g in current.values() for team in (g['home_id'], g['away_id'])):
                batch = injury_alerts.capture(state, tip, cutoff, observed, token)
                captured += batch is not None
        if not cutoff <= now() <= cutoff + ISSUE_WINDOW:
            continue
        source, schedule_sha = live.current_schedule(store, cutoff - TICK)
        games = {gid: source[gid] for gid, game in current.items() if gid in source and live.pretip(source[gid], cutoff)
                 and market.identity(source[gid]) == market.identity(game) and not _path(state, _prediction_path(game)).exists()}
        if not games:
            continue
        evidence = _records(state, 'official') if batch and batch['status'] == 'ok' else ()
        roster = _roster(players, source, cutoff)
        decisions, coverage = injury_alerts.resolve(games, roster, batch, cutoff, official=evidence)
        quotes = _market(root, games, cutoff)
        predictions = injury_t15_model.score(artifact, source, games, players, decisions, cutoff)
        issued = now()
        if not cutoff <= issued <= cutoff + ISSUE_WINDOW:
            continue
        for gid, game in games.items():
            if not live.pretip(current[gid], issued):
                continue
            result = predictions[gid]
            _put(state, _prediction_path(game), {**market._fixture(game), 'cutoff_at': cutoff.isoformat(),
                 'issued_at': issued.isoformat(), 'schedule_sha256': schedule_sha, 'player_inputs_sha256': players_sha,
                 'model_sha256': protocol['manifest_sha256'], 'capture_status': batch['status'] if batch else 'not_captured',
                 'capture_sha256': sha256(encode(batch)) if batch else None, 'decisions': decisions.get(gid, []),
                 'coverage': coverage, 'predictions': result, 'market': quotes.get(gid)})
            recorded += 1
    return {'mode': 'paper_only', 'recorded': recorded, 'attempts': captured}


def confirm(state, schedule, game_id, team_id, player_id, status, published, source, at):
    game = schedule.get(game_id)
    parsed = urlsplit(source)
    if (parsed.scheme != 'https' or parsed.hostname not in {'official.nba.com', 'www.nba.com', 'ak-static.cms.nba.com', 'nba.com'}
            or parsed.username is not None or parsed.port is not None):
        raise ValueError('Supply an official nba.com report or team announcement URL')
    if (not game or not live.pretip(game, at) or team_id not in (game['home_id'], game['away_id'])
            or not player_id.isascii() or not player_id.isdigit() or status not in STATUSES
            or not published <= at < time(game['tip_utc']) - LEAD):
        raise ValueError('Confirmation must match a player and official fixture and arrive before T−15')
    row = {**market._fixture(game), 'team_id': team_id, 'player_id': player_id, 'status': status,
           'published_at': published.isoformat(), 'received_at': at.isoformat(), 'source': source,
           'evidence_type': 'operator_attested_official'}
    return _put(state, f'official/{sha256(encode(row))}.json', row)


def evaluate(schedule, rows, protocol, at, dates=None):
    cutoff_floor = time(protocol['started_at'])
    fixtures = {gid: game for gid, game in schedule.items() if game['status'] not in {'cancelled', 'postponed'}
                and (not dates or time(game['tip_utc']).astimezone(EASTERN).date() in dates)}
    expected = {gid for gid, game in fixtures.items() if cutoff_floor <= time(game['tip_utc']) - LEAD <= at - ISSUE_WINDOW}
    matched = {}
    for row in rows:
        game = market._matching(row, fixtures)
        if not game or row['model_sha256'] != protocol['manifest_sha256']:
            continue
        cutoff, issued = time(row['cutoff_at']), time(row['issued_at'])
        if (cutoff == time(game['tip_utc']) - LEAD and cutoff_floor <= cutoff <= issued <= min(at, cutoff + ISSUE_WINDOW)
                and issued < market._start(game)):
            matched[game['game_id']] = row
    resolved = []
    for gid, row in matched.items():
        game = fixtures[gid]
        if game['status'] in official.FINAL and official.final_clock(game) <= at:
            home, away = official.score_tuple(game)
            resolved.append((row, int(home > away)))

    def changed(row):
        frame = row['predictions']
        return abs(frame['baseline'] - frame['lineup']) > 1e-8

    def measures(resolved, benchmark=False):
        arms = ('baseline', 'lineup', 'market') if benchmark else ('baseline', 'lineup')
        y = np.asarray([label for _, label in resolved])
        result = {}
        for arm in arms:
            p = np.asarray([row['market']['probability'] if arm == 'market' else row['predictions'][arm] for row, _ in resolved])
            result[arm] = _scores(p, y)
        return result

    paired_market = [(r, y) for r, y in resolved if (quote := r['market']) and quote['probability'] is not None]
    return {'mode': 'paper_only', 'expected_after_issuance_window': len(expected), 'missing': sorted(expected - matched.keys()),
            'recorded': len(matched), 'changed': sum(map(changed, matched.values())), 'settled': len(resolved),
            'capture_status': dict(Counter(row['capture_status'] for row in matched.values())),
            'paired': measures(resolved), 'changed_paired': measures([(r, y) for r, y in resolved if changed(r)]),
            'market_paired': measures(paired_market, True),
            'changed_market_paired': measures([(r, y) for r, y in paired_market if changed(r)], True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--version', default=VERSION)
    cli = parser.add_subparsers(dest='command', required=True)
    cli.add_parser('train', help='fit from the pinned historical cache; no provider calls')
    cli.add_parser('prepare', help='seal fresh read-only NBA catalog player evidence')
    cli.add_parser('probe', help='one paid provider schema/account check; never feeds predictions')
    cli.add_parser('inspect-probe', help='match the saved probe to real NBA fixtures without a provider request')
    cli.add_parser('tick', help='run during request and freeze windows; paid requests are opt-in').add_argument(
        '--capture', action='store_true', help='allow one paid call per due shared tip, no pagination/retries')
    cli.add_parser('report').add_argument('--date', nargs='+', type=date.fromisoformat)
    verify = cli.add_parser('confirm', help='record operator-attested NBA announcement or report evidence')
    for flag in ('game', 'team', 'player', 'published-at', 'source'):
        verify.add_argument('--' + flag, required=True)
    verify.add_argument('--status', choices=STATUSES, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    state = root / STATE
    try:
        if any(part.startswith(('nba-holdout', 'nba-pregame-', 'nba-totals-shadow', 'nba-injury-t15', 'nba-models')) for part in root.parts):
            raise ValueError('T−15 must use separate research state')
        needs_token = args.command == 'probe' or getattr(args, 'capture', False)
        token = os.environ.get('GETXAPI_API_KEY') if needs_token else None
        if needs_token and not token:
            raise ValueError('Set GETXAPI_API_KEY in the BallBuddy environment file before enabling capture')
        lock_path = _path(state, '.lock')
        state.mkdir(parents=True, mode=0o700, exist_ok=True)
        if args.command == 'train':
            result = {'manifest': str(injury_t15_model.train(root, args.version))}
        elif args.command == 'prepare':
            result = prepare(root, CloudflareStore())
        elif args.command == 'probe':
            result = injury_alerts.probe(state, live.clock(), token) or {'status': 'probe_attempt_already_claimed'}
        elif args.command == 'inspect-probe':
            at = live.clock()
            schedule, _ = live.current_schedule(CloudflareStore(), at)
            result = inspect_probe(root, schedule, at)
        elif args.command == 'tick':
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = tick(root, CloudflareStore(), args.version, token=token)
        elif args.command == 'confirm':
            at = live.clock()
            schedule, _ = live.current_schedule(CloudflareStore(), at)
            result = {'official_evidence_sha256': confirm(state, schedule, args.game, args.team, args.player,
                                                         args.status, time(args.published_at), args.source, live.clock())}
        elif _path(state, 'protocol.json').exists():
            at = live.clock()
            _, protocol = _protocol(root, args.version, at)
            schedule, digest = live.current_schedule(CloudflareStore(), at)
            result = {'schedule_sha256': digest, 'paid_tip_attempts_claimed': injury_alerts.attempt_count(state),
                      'paid_tip_attempt_limit': MAX_ATTEMPTS,
                      **evaluate(schedule, _records(state, 'predictions'), protocol, at, args.date)}
        else:
            result = {'mode': 'not_started', 'recorded': 0}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
