"""Capture and score NBA points props on paper; no orders or ticket writes."""

import argparse
import fcntl
import json
import re
from collections import Counter, defaultdict
from datetime import timedelta
from math import floor, log
from pathlib import Path
from statistics import mean
from typing import TypedDict

from ballbuddy.ingestion import datasets
from ballbuddy.ingestion.catalog import read_rows
from ballbuddy.ingestion.storage import CloudflareStore, VerifiedCache, sha256
from ballbuddy.markets.pricing import no_vig
from scripts import nba_holdout_evaluate as official, nba_pregame_forecast as live

from . import injury_preview, injury_t15, pregame_market, sgo_preview as sgo

STATE = 'nba-points-props'
VERSION = 'minutes-rate-v1'
BOOKS = ('draftkings', 'fanduel', 'betmgm')  # Fixed comparison priority; never pick a line based on the model.
ODD_ID = re.compile(r'points-([A-Z0-9_]+_NBA)-game-ou-(over|under)')
SIDES = ('over', 'under')
AGE = timedelta(minutes=30)
WINDOW = timedelta(minutes=90)
MIN_GAMES, MAX_GAMES = 8, 20
BUFFER = .03


def _pairs(events, game, received):
    for gid, event_id, tip, event in sgo.matched_events(events, [game], received):
        odds = sgo._object_at(event, 'odds')
        players = sgo._object_at(event, 'players')
        teams = sgo._object_at(event, 'teams')
        team_ids = {side: datasets._text(sgo._object_at(teams, side).get('teamID')) for side in ('home', 'away')}
        if None in team_ids.values() or len(set(team_ids.values())) != 2:
            continue
        player_teams = {team: game[f'{side}_id'] for side, team in team_ids.items()}
        for odd_id in sorted(odds):
            match = ODD_ID.fullmatch(odd_id)
            if not match or match[2] != 'over':
                continue
            pid = match[1]
            player = sgo._object_at(players, pid)
            name = datasets._text(player.get('name'))
            team = player_teams.get(datasets._text(player.get('teamID')))
            if not name or not team or player.get('playerID', pid) != pid:
                continue
            ids = {side: f'points-{pid}-game-ou-{side}' for side in SIDES}
            if any(sgo._object_at(odds, key_id).get(key, value) != value
                   for side, key_id in ids.items() for key, value in (
                       ('playerID', pid), ('statEntityID', pid), ('statID', 'points'),
                       ('periodID', 'game'), ('betTypeID', 'ou'), ('sideID', side))):
                continue
            for pair in sgo.book_pairs(odds, ids, BOOKS, received, AGE):
                yield dict(pair, game_id=gid, tip_utc=tip.isoformat(), provider_event_id=event_id,
                           provider_player_id=pid, player_name=name, team_id=team)


def _request(game, now) -> dict:
    tip = official.instant(game['tip_utc'])
    assert tip is not None
    if not live.pretip(game, now()):
        raise ValueError('No request made: game is no longer pregame')
    events, received, body, filtered = sgo.event_page(dict(
        leagueID='NBA', type='match', started='false', cancelled='false', oddsAvailable='true', limit=20,
        startsAfter=(tip - timedelta(seconds=1)).isoformat(), startsBefore=(tip + timedelta(seconds=1)).isoformat(),
        bookmakerID=','.join(BOOKS), oddID=','.join(f'points-PLAYER_ID-game-ou-{side}' for side in SIDES)), now)
    quotes = list(_pairs(events, game, received))
    return dict(source=sgo.SOURCE, received_at=received.isoformat(), response_sha256=sha256(body),
                events_returned=len(events), plan_filter_reported=filtered,
                paired_quotes_by_book={book: sum(q['bookmaker'] == book for q in quotes) for book in BOOKS}, quotes=quotes)


def _history(state, store, schedule, season, at):
    logs = injury_preview._daily_logs(official.observations(store, at), {season}, at)
    cache = VerifiedCache(state / 'player-partitions', cap=128 * 1024**2)
    rows, sources = [], []
    for observed, ref in logs:
        for row in read_rows(store, {**ref, 'object_key': ref['key']}, cache=cache):
            game = schedule.get(row['game_id'])
            if not game or game['season'] != season or not injury_t15._final(game, at):
                continue
            if ((row['provider'], row['league'], row['season']) != ('nba', 'nba', season)
                    or row['team_id'] not in (game['home_id'], game['away_id'])
                    or official.instant(row['received_at']) != observed):
                raise ValueError('NBA player log identity or receipt mismatch')
            if official.seen_at(row) < at:
                rows.append(row)
        sources.append(ref['sha'])
    return rows, sources


def _samples(rows, schedule, cutoff):
    # One last-known appearance per official player/game; conflicting equal-vintage rows do not train.
    by_key = {}
    for row in rows:
        game = schedule.get(row['game_id'])
        if not game or not injury_t15._final(game, cutoff) or official.seen_at(row) >= cutoff:
            continue
        minutes, points = datasets._number(row.get('minutes')), row.get('points')
        if not minutes or minutes <= 0 or type(points) is not int or points < 0:
            continue
        key = row['player_id'], row['game_id']
        stamp = official.seen_at(row)
        value = (game['tip_utc'], row['game_id'], row['team_id'], minutes, points)
        if key not in by_key or stamp > by_key[key][0]:
            by_key[key] = stamp, {value}
        elif stamp == by_key[key][0]:
            by_key[key][1].add(value)
    history = defaultdict(list)
    for (pid, _), (_, values) in by_key.items():
        if len(values) == 1:
            history[pid].append(next(iter(values)))
    return history

class PointsModel(TypedDict):
    games: int
    expected_minutes: float
    expected_points_per_minute: float
    probabilities: dict[str, float]


def _model(samples, line) -> PointsModel:
    minutes = [sample[3] for sample in samples]
    rates = [sample[4] / sample[3] for sample in samples]
    # ponytail: independent empirical minutes and points/minute; no opponent, lineup, or live inputs.
    counts = Counter(_outcome(floor(duration * rate + .5), line) for duration in minutes for rate in rates)
    return dict(games=len(samples), expected_minutes=mean(minutes), expected_points_per_minute=mean(rates),
                probabilities={side: counts[side] / len(minutes)**2 for side in (*SIDES, 'push')})


def _outcome(points, line):
    return 'over' if points > line else 'under' if points < line else 'push'


def _forecast(quotes, rows, schedule, cutoff):
    roster = injury_preview._reported_roster(rows, schedule, cutoff)
    samples = _samples(rows, schedule, cutoff)
    candidates = defaultdict(list)
    for quote in quotes:
        name = injury_preview.alerts._key(quote['player_name'])
        if pid := roster.get((quote['team_id'], name)):
            candidates[pid].append(quote)
    forecasts = []
    for pid, offers in sorted(candidates.items()):
        if len({q['provider_player_id'] for q in offers}) != 1:
            continue
        quote = min(offers, key=lambda q: BOOKS.index(q['bookmaker']))
        past = sorted((r for r in samples[pid] if r[2] == quote['team_id']),
                      key=lambda r: (official.instant(r[0]), r[1]), reverse=True)[:MAX_GAMES]
        if len(past) < MIN_GAMES:
            continue
        model = _model(past, quote['line'])
        prices = {side: datasets._american(quote['prices_american'][side]) for side in SIDES}
        market_over, _ = no_vig(prices.values())
        probs = model['probabilities']
        decisive = probs['over'] + probs['under']
        model_over = probs['over'] / decisive if decisive else None
        pick = None
        if decisive:
            for side in SIDES:
                price = prices[side]
                assert price is not None  # Both American prices were validated by book_pairs.
                if probs[side] / decisive - BUFFER > 1 / price:
                    ev = probs[side] * price - decisive
                    if pick is None or ev > pick['expected_units']:
                        pick = dict(side=side, decimal=price, expected_units=ev)
        forecasts.append(dict(player_id=pid, quote=quote, model=model, training=[
            dict(tip_utc=tip, game_id=gid, team_id=team, minutes=minutes, points=points)
            for tip, gid, team, minutes, points in past],
                              model_over_if_decisive=model_over, book_over_if_decisive=market_over, paper=pick))
    return forecasts


def capture(root, store, gid, *, probe=False, now=live.clock):
    state = Path(root).resolve() / STATE
    if not re.fullmatch(r'002[0-9]{7}', gid):
        raise ValueError('Expected a ten-digit official NBA regular-season game ID')
    lock = injury_t15._path(state, 'capture.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        path = injury_t15._path(state, f'forecasts/{gid}.json')
        if not probe and path.exists():
            return {'game_id': gid, 'status': 'already captured', 'odds_requests': 0}
        cutoff = now()
        schedule, schedule_sha = live.current_schedule(store, cutoff)
        game = schedule.get(gid)
        if not game or not live.pretip(game, cutoff):
            raise ValueError('Choose an upcoming regular-season game from the fresh official schedule')
        if not probe and pregame_market._start(game) - cutoff > WINDOW:
            raise ValueError('Paper capture opens 90 minutes before tip; use probe for coverage earlier')
        rows, refs = ([], []) if probe else _history(state, store, schedule, game['season'], cutoff)
        if not probe and not rows:
            raise ValueError('No eligible NBA player-log receipts; no odds request made')
        result = _request(game, now)
        quotes = result['quotes']
        receipt = injury_t15._put(state, f'{"probes" if probe else "quotes"}/{gid}-{result["received_at"]}.json',
                                  dict(result, game_id=gid, schedule_sha256=schedule_sha))
        summary = {k: v for k, v in result.items() if k != 'quotes'}
        summary.update(game_id=gid, receipt_sha256=receipt, odds_requests=1, distinct_players=len({q['provider_player_id'] for q in quotes}))
        if probe:
            return summary
        forecasts = _forecast(quotes, rows, schedule, cutoff)
        issued = now()
        if not live.pretip(game, issued):
            return dict(summary, status='tip passed before issuance', forecasts=0)
        if forecasts:
            injury_t15._put(state, f'forecasts/{gid}.json', dict(
                version=VERSION, fixture=pregame_market.identity(game), feature_cutoff=cutoff.isoformat(),
                issued_at=issued.isoformat(), odds_receipt_sha256=receipt, schedule_sha256=schedule_sha,
                player_partition_sha256=refs, forecasts=forecasts))
        return dict(summary, forecasts=len(forecasts))


def _box_refs(store, pending, at):
    latest = {}
    for task in official.observations(store, at):
        request = task['request']
        params = request['params']
        gid = params.get('GameID')
        if (gid not in pending or task['dataset'] != 'teams' or request['endpoint'] != datasets.NBA_BOX
                or params != dict(live.FULL_GAME, GameID=gid)):
            continue
        stamp = official.instant(task['observed_at'])
        if stamp is None or not pregame_market._start(pending[gid]) < stamp <= at:
            continue
        for ref in task['manifests'].values():
            if ref['dataset'] == 'boxscores' and ref['rows'] and (gid not in latest or stamp > latest[gid][0]):
                latest[gid] = stamp, ref
    return latest


def settle(root, store, *, now=live.clock):
    state = Path(root).resolve() / STATE
    pending = {}
    for doc in injury_t15._records(state, 'forecasts'):
        gid = doc['fixture'][0]
        open_rows = [r for r in doc['forecasts']
                     if not injury_t15._path(state, f'settlements/{gid}-{r["player_id"]}.json').exists()]
        if open_rows:
            pending[gid] = dict(doc, forecasts=open_rows)
    if not pending:
        return {'settled': 0}
    at = now()
    schedule, digest = live.current_schedule(store, at)
    finals, results = {}, {}
    for gid, doc in pending.items():
        game = schedule.get(gid)
        if not game or not game.get('tip_utc'):
            if game and game['status'] in official.DISPOSED:
                results[gid] = 'void', {}
            continue
        if game['status'] in official.DISPOSED or pregame_market.identity(game) != doc['fixture']:
            results[gid] = 'void', {}
        elif official.instant(doc['issued_at']) >= pregame_market._start(game):
            results[gid] = 'invalid_timing', {}
        elif game['status'] in official.FINAL and official.final_clock(game) <= at:
            finals[gid] = game
    for gid, (stamp, ref) in (_box_refs(store, finals, at).items() if finals else ()):
        game, doc = finals[gid], pending[gid]
        # A full-game request can still have been captured in progress. Verify the final was known at receipt.
        try:
            as_of_box, schedule_sha = live.current_schedule(store, stamp)
        except live.StaleSchedule:
            continue
        prior = as_of_box.get(gid)
        if (not prior or prior['status'] not in official.FINAL or not prior.get('tip_utc')
                or pregame_market.identity(prior) != doc['fixture'] or official.final_clock(prior) > stamp
                or official.score_tuple(prior) != official.score_tuple(game)):
            continue
        box = defaultdict(list)
        for row in read_rows(store, {**ref, 'object_key': ref['key']}):
            if ((row['game_id'], row['provider'], row['league'], row['season']) != (gid, 'nba', 'nba', game['season'])
                    or row['team_id'] not in (game['home_id'], game['away_id'])
                    or official.instant(row['received_at']) != stamp or official.seen_at(row) > at):
                raise ValueError('Official points settlement box identity or receipt mismatch')
            box[row['player_id'], row['team_id']].append(row)
        for forecast in doc['forecasts']:
            pid, quote = forecast['player_id'], forecast['quote']
            rows = box.get((pid, quote['team_id']), ())
            if len(rows) != 1:
                continue  # Missing/ambiguous participation is not a DNP.
            row = rows[0]
            minutes, points = datasets._number(row.get('minutes')), row.get('points')
            if row.get('dnp') is True and not minutes:
                result, points = 'dnp', None
            elif minutes and minutes > 0 and type(points) is int and points >= 0:
                result = _outcome(points, quote['line'])
            else:
                continue
            results[gid, pid] = result, {'points': points, 'box_sha256': ref['sha'], 'box_received_at': stamp.isoformat(),
                                        'box_schedule_sha256': schedule_sha}
    count = 0
    for gid, doc in pending.items():
        for forecast in doc['forecasts']:
            pid = forecast['player_id']
            path = f'settlements/{gid}-{pid}.json'
            if injury_t15._path(state, path).exists() or not (grade := results.get((gid, pid), results.get(gid))):
                continue
            result, evidence = grade
            injury_t15._put(state, path, dict(evidence, game_id=gid, player_id=pid, outcome=result,
                                             schedule_sha256=digest, settled_at=at.isoformat()))
            count += 1
    return {'settled': count}


def _metrics(pairs):
    if not pairs:
        return None
    bins = defaultdict(list)
    for prob, over in pairs:
        bins[min(int(prob * 10), 9)].append((prob, over))
    return dict(rows=len(pairs), log_loss=mean(-log(max(1e-6, p if y else 1 - p)) for p, y in pairs),
                brier=mean((p - y)**2 for p, y in pairs), calibration=[
        dict(lower=i / 10, upper=(i + 1) / 10, rows=len(group), mean_probability=mean(p for p, _ in group),
             observed_over_rate=mean(y for _, y in group)) for i, group in sorted(bins.items())])


def report(root) -> dict:
    state = Path(root).resolve() / STATE
    model, book, rows = [], [], []
    outcomes, bets = Counter(), Counter()
    units = 0.0
    unpaired = 0
    for doc in injury_t15._records(state, 'forecasts'):
        gid = doc['fixture'][0]
        for row in doc['forecasts']:
            path = injury_t15._path(state, f'settlements/{gid}-{row["player_id"]}.json')
            grade = official.read_json(path) if path.is_file() else {'outcome': 'pending'}
            action = grade['outcome']
            outcomes[action] += 1
            rows.append(dict(row, settlement=grade, issued_at=doc['issued_at']))
            if action in SIDES:
                if (p := row['model_over_if_decisive']) is not None:
                    over = int(action == 'over')
                    model.append((p, over))
                    book.append((row['book_over_if_decisive'], over))
                else:
                    unpaired += 1
            pick = row['paper']
            if pick and action in SIDES:
                won = pick['side'] == action
                bets['win' if won else 'loss'] += 1
                units += pick['decimal'] - 1 if won else -1
            else:
                bets[action if pick else 'pass'] += 1
    risked = bets['win'] + bets['loss']
    model_score, book_score = _metrics(model), _metrics(book)
    delta = (model_score['log_loss'] - book_score['log_loss']) if model_score and book_score else None
    return dict(version=VERSION, outcomes=dict(outcomes), paired=dict(
        rows=len(model), model=model_score, book_no_vig=book_score,
        model_minus_book_log_loss=delta, no_model_direction=unpaired),
        paper=dict(counts=dict(bets), net_units=units, roi=units / risked if risked else None), forecasts=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('probe', 'capture'):
        command = commands.add_parser(name, help='one quota-metered SportsGameOdds request for one official game')
        command.add_argument('--game', required=True)
        command.add_argument('--approve-quota', action='store_true', required=True, help='allow one request; no retry or pagination')
    commands.add_parser('settle', help='grade using saved official NBA boxes; no odds requests')
    commands.add_parser('report', help='read only the local paper study')
    args = parser.parse_args()
    try:
        if args.command == 'report':
            result = report(args.data_root)
        elif args.command == 'settle':
            result = settle(args.data_root, CloudflareStore())
        else:
            result = capture(args.data_root, CloudflareStore(), args.game, probe=args.command == 'probe')
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
