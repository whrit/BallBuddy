"""Issue local NBA pregame forecasts and compare observed sportsbook prices."""

import argparse
import fcntl
import gzip
import json
import math
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.catalog import read_rows
from ballbuddy.ingestion.runner import Ingestion
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from ballbuddy.ingestion.datasets import _american
from ballbuddy.markets.pricing import no_vig, quote_compare
from scripts import nba_sbr_quotes
from scripts import nba_holdout_evaluate as archive
from scripts.nba_holdout_capture import FULL_GAME, SCHEDULE_PARAMS, SEASON, _latest_schedule, datasets

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'data/nba-holdout-2026-12-10'
STATE = ROOT / 'data/nba-pregame-forecasts'
MODEL = 'bayesian-score-residuals-v1'
DRAWS = 10_000
DAY = timedelta(days=1)


def clock():
    return datetime.now(UTC)


def pretip(row, at):
    return (row['status'] == 'scheduled' and at < archive.instant(row['tip_utc'])
            and (not row.get('actual_tip') or at < archive.instant(row['actual_tip'])))


class StaleSchedule(ValueError):
    def __init__(self, ref):
        super().__init__('No official NBA schedule receipt within the last 26 hours')
        self.ref = ref


def current_schedule(store, at):
    ref = _latest_schedule(Ingestion(store), at)
    if not ref or at - archive.instant(ref['observed_at']) > DAY + timedelta(hours=2):
        raise StaleSchedule(ref)
    return _read_schedule(store, ref, at), ref['raw_sha']


def _read_schedule(store, ref, at):
    raw = store.get(ref['raw_key'], ref['raw_sha'])
    if raw is None:
        raise OSError('Published schedule archive missing')
    return _parse_schedule(json.loads(gzip.decompress(raw)), json.loads(ref['request']), ref['observed_at'], at)


def _parse_schedule(payload, task, received, at):
    source = (g for day in payload['leagueSchedule']['gameDates'] for g in day['games']) if 'leagueSchedule' in payload else datasets._result_set(payload, 'SeasonGames')
    clocks = {datasets._nba_id(g.get('gameId')): {
        'known_at': g.get('knownAt') or g.get('known_at'),
        'actual_tip': g.get('actualTipAt') or g.get('actualStartTimeUTC') or g.get('actual_tip'),
        'final_at': g.get('finalAt') or g.get('final_at'),
    } for g in source}
    rows = {}
    for row in datasets.normalize(task, payload, received):
        if row['season_type'] != 'regular' or not row['tip_utc']:
            continue
        row.update(clocks[row['game_id']])
        if archive.seen_at(row) > at:
            continue
        if row['game_id'] in rows:
            raise ValueError(f"Duplicate official fixture: {row['game_id']}")
        rows[row['game_id']] = row
    return rows


def preview_schedule(store, at, now):
    """Board-only live read when the published receipt is missing or stale. Never publish it."""
    try:
        return current_schedule(store, at)[0], at, None, True
    except StaleSchedule as stale:
        task = dict(provider='nba', league='nba', season=SEASON, dataset='games',
                    endpoint=datasets.NBA_SCHEDULE, params=SCHEDULE_PARAMS)
        try:
            status, _, body = datasets.fetch(task)
            received = now()
            if status != 200:
                raise ValueError('NBA Stats schedule request did not succeed')
            rows = _parse_schedule(json.loads(body), task, received.isoformat(), received)
            if not rows:
                raise ValueError('NBA Stats schedule did not contain regular-season fixtures')
        except (RuntimeError, ValueError, OSError, KeyError, TypeError):
            if stale.ref is None:
                raise ValueError('No published NBA schedule and the direct NBA Stats read failed. '
                                 'Check the official schedule collector and try Load slate again.') from None
            rows = _read_schedule(store, stale.ref, at)
            return rows, at, archive.instant(stale.ref['observed_at']), False
        return rows, received, received, True


def calibration(state):
    path = state / 'calibration.json'
    source = {'model': MODEL, 'feature_sha': archive.SEEDS['features.json.gz'],
              'implementation_sha': sha256(Path(bb.__file__).read_bytes())}
    if path.exists():
        data = json.loads(path.read_bytes())
        archive.require(data['source'] == source, 'Calibration provenance changed')
    else:
        doc = json.loads(gzip.decompress(archive.verified_bytes(ARCHIVE, 'features.json.gz')))
        official = {r['game_id']: r for r in json.loads(archive.verified_bytes(ARCHIVE, 'pinned-schedule.json'))
                    if archive.regular_cover(r)}
        _, _, cal = archive.development(doc, official)
        residuals = bb._remaining_points(cal) - bb._reference(cal, 'bayesian')
        fitted = bb._calibrate(cal, residuals)
        data = {'source': source, 'calibration': {'pooled': fitted['pooled'].tolist(), 'support': fitted['support'],
                'buckets': {k: values.tolist() for k, values in fitted['buckets'].items()}}}
        _atomic_write(path, encode(data), create_only=True)
    return archive.residual_calibration(data), sha256(encode(data))


def history(store, schedule, at):
    inputs = json.loads(gzip.decompress(archive.verified_bytes(ARCHIVE, 'verified-inputs.json.gz')))['inputs']
    for kind, rows in inputs.items():
        inputs[kind] = [r for r in rows if r.get('received_at') and archive.seen_at(r) <= at]
    finals = {gid: r for gid, r in schedule.items() if r['status'] == 'final'
              and (tip := archive.instant(r['tip_utc'])) is not None
              and tip.date() >= archive.START and archive.final_clock(r) <= at}
    for row in finals.values():
        archive.score_tuple(row)
        inputs['games'].append(archive.adapt_final(row))
    seen = {}
    if finals:
        tasks = archive.refs_by_game(archive.observations(store, at))
        for gid, game in finals.items():
            for task in sorted(tasks[gid], key=lambda t: (t['observed_at'], t['fingerprint'])):
                if task['request']['params'] != dict(FULL_GAME, GameID=gid):
                    continue
                for ref in task['manifests'].values():
                    dataset = ref['dataset']
                    if dataset not in {'teams', 'boxscores', 'advanced'} or not ref['rows'] or ref['sha'] in seen:
                        continue
                    seen[ref['sha']] = None
                    for row in read_rows(store, {**ref, 'object_key': ref['key']}):
                        archive.require((row['game_id'], row['provider'], row['league'], row['season']) == (gid, 'nba', 'nba', game['season'])
                                        and row['team_id'] in (game['home_id'], game['away_id'])
                                        and archive.instant(row['received_at']) == archive.instant(task['observed_at']),
                                        f'Box score identity or receipt mismatch: {gid}')
                        if archive.seen_at(row) <= at and (dataset != 'advanced' or row['player_id'] is None):
                            inputs['players' if dataset == 'boxscores' else 'teams'].append(archive.adapt_final(row))
    return inputs, {'archived_inputs_sha': archive.SEEDS['verified-inputs.json.gz'],
                    'fresh_finals': len(finals), 'fresh_box_shas': list(seen)}


def forecast_rows(inputs, games, at):
    # Historical game rows feed ratings, but are never themselves forecast targets.
    truth = [{**r, 'schedule_known_at': '9999-01-01T00:00:00+00:00'} for r in inputs['games']]
    targets = [{**g, 'decision_at': at.isoformat(), 'schedule_known_at': archive.seen_at(g).isoformat(),
                'reconstructed': False} for g in games]
    rows = bb.build_features({**inputs, 'games': truth + targets}, 'nba', reconstructed=True, as_of=at)['rows']
    archive.require({r['game_id'] for r in rows} == {g['game_id'] for g in games}, 'Forecast fixture mismatch')
    for row in rows:
        archive.validate_row(row)
        archive.require(row['target'] is None and archive.instant(row['cutoff']) == at,
                        'Forecast includes its own result or the wrong cutoff')
    return rows


def probabilities(scores, line):
    home, away = scores.T
    total = home + away
    result: dict[str, float | dict[str, float]] = {
        'home_win': float((home > away).mean()), 'away_win': float((away > home).mean()),
        'projected_total': float(total.mean()),
    }
    if line is not None:
        result['total'] = {'line': line, 'over': float((total > line).mean()),
                           'under': float((total < line).mean()), 'push': float((total == line).mean())}
    return result


def compare(scores, quotes, cutoff):
    home, away = scores.T
    totals = None
    priced = {}
    comparisons = []
    for quote in quotes:
        receipt = archive.instant(quote['received_at'])
        tip = archive.instant(quote['tip_utc'])
        if receipt is None or tip is None or receipt > cutoff or receipt >= tip:
            continue
        line = quote['line']
        if line not in priced:
            if line is None:
                priced[line] = ({'home': float((home > away).mean()), 'away': float((away > home).mean())}, 0.0)
            else:
                if totals is None:
                    totals = home + away
                priced[line] = ({'over': float((totals > line).mean()), 'under': float((totals < line).mean())},
                                float((totals == line).mean()))
        probabilities_by_side, push = priced[line]
        sides = tuple(probabilities_by_side)
        decimals = [_american(quote['prices_american'][side]) for side in sides]
        fair = no_vig(decimals)
        outcome = {}
        for i, side in enumerate(sides):
            p_win = probabilities_by_side[side]
            p_loss = probabilities_by_side[sides[1 - i]]
            outcome[side] = {'model_probability': p_win, 'book_no_vig_conditional': fair[i],
                             **quote_compare(p_win, p_loss, push, decimal=decimals[i])['sportsbook']}
        comparisons.append({**quote, 'model_push': push, 'comparison': outcome})
    return comparisons


def quote(args, received):
    line = args.total
    if line is not None and (not math.isfinite(line) or not 0 < line <= 500):
        raise ValueError('Total line must be finite and between 0 (exclusive) and 500')
    if not any(x is not None for x in (line, args.book, args.moneyline, args.total_price, args.published_at)):
        return None
    if args.total_price and line is None:
        raise ValueError('Total prices require --total')
    if (args.moneyline or args.total_price or args.published_at) and not args.book:
        raise ValueError('Quote prices or publication time require --book')
    if args.book and (not args.book.strip() or not (line is not None or args.moneyline)):
        raise ValueError('A bookmaker quote must have a book name and a line or moneyline')
    if any(abs(p) < 100 for pair in (args.moneyline, args.total_price) if pair for p in pair):
        raise ValueError('American prices must be at least +100 or at most -100')
    published = archive.instant(args.published_at)
    if published and published > received:
        raise ValueError('Quote publication time cannot be after local receipt')
    return {'kind': 'supplied_quote' if args.book else 'reference_line', 'book': args.book,
            'received_at': received.isoformat(), 'reported_published_at': published.isoformat() if published else None,
            'total_line': line, 'moneyline_american_home_away': args.moneyline,
            'total_american_over_under': args.total_price}


def run(state, store, *, game=None, supplied=None, capture_markets=False, now=clock):
    at = now()
    schedule, schedule_sha = current_schedule(store, at)
    if game and (game not in schedule or not pretip(schedule[game], at)):
        raise ValueError('Requested game is not an official, still-upcoming NBA regular-season fixture')
    upcoming = [schedule[game]] if game else [g for g in schedule.values()
                if pretip(g, at) and archive.instant(g['tip_utc']) <= at + DAY]
    ledger = state / 'predictions'
    names = {g['game_id']: f"{g['game_id']}-{archive.instant(g['tip_utc']):%Y%m%dT%H%M%S}Z" for g in upcoming}
    first = {gid for gid, name in names.items() if not (ledger / (name + '.json')).exists()}
    markets = {}
    if capture_markets and not game:
        due = [g for g in upcoming if g['game_id'] in first or archive.instant(g['tip_utc']) <= at + timedelta(minutes=90)]
        if due:
            markets = nba_sbr_quotes.capture(state, due, now)
            at = now()
    if not game:
        upcoming = [g for g in upcoming if pretip(g, at) and (g['game_id'] in first or g['game_id'] in markets)]
    if not upcoming:
        return []
    cal, cal_sha = calibration(state)
    inputs, sources = history(store, schedule, at)
    games = {g['game_id']: g for g in upcoming}
    rows = forecast_rows(inputs, upcoming, at)
    result = []
    for row, mean in zip(rows, bb._reference(rows, 'bayesian'), strict=True):
        gid = row['game_id']
        fixture = games[gid]
        archive.require(all(map(math.isfinite, mean)), 'Nonfinite pregame score projection')
        scores = bb._draw(mean, cal, row, DRAWS, 42)
        compared = compare(scores, markets.get(gid, ()), at)
        priced = probabilities(scores, supplied['total_line'] if supplied else None)
        issued = now()
        if not pretip(fixture, issued):
            if game:
                raise ValueError('Tipoff passed before the forecast could be issued')
            continue
        entry = {**priced, 'game_id': gid, 'home': fixture['home_name'], 'away': fixture['away_name'],
                 'home_id': row['home_id'], 'away_id': row['away_id'], 'tip_utc': row['tip_utc'],
                 'issued_at': issued.isoformat(), 'feature_cutoff': row['cutoff'], 'model': MODEL,
                 'draws': DRAWS, 'calibration_sha': cal_sha, 'feature_sha': sha256(encode(row['features'])),
                 'inputs': {**sources, 'schedule_sha': schedule_sha,
                            'schedule_received_at': fixture['received_at'], 'schedule_known_at': fixture['known_at']},
                 'line_or_quote': supplied, 'sportsbook_comparisons': compared}
        suffix = f'-{issued:%Y%m%dT%H%M%S%f}Z' if game or gid not in first else ''
        _atomic_write(ledger / (names[gid] + suffix + '.json'), encode(entry), create_only=True)
        result.append(entry)
    return result


def main():
    received = clock()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--upcoming', action='store_true', help='log upcoming forecasts and observed SBR moneyline and totals')
    mode.add_argument('--game', help='official NBA game ID, including leading zeroes')
    parser.add_argument('--total', type=float, help='price the supplied points line; not treated as a sportsbook quote without --book')
    parser.add_argument('--book')
    parser.add_argument('--moneyline', type=int, nargs=2, metavar=('HOME', 'AWAY'))
    parser.add_argument('--total-price', type=int, nargs=2, metavar=('OVER', 'UNDER'))
    parser.add_argument('--published-at', help='optional sportsbook-reported time with UTC offset')
    parser.add_argument('--state', type=Path, default=STATE)
    args = parser.parse_args()
    try:
        supplied = quote(args, received)
        if (args.game and not re.fullmatch(r'002\d{7}', args.game)) or (supplied and not args.game):
            raise ValueError('Supply an official regular-season game ID for a line or quote')
        state = args.state.resolve()
        if state.is_relative_to(ARCHIVE) or ARCHIVE.is_relative_to(state):
            raise ValueError('Forecast state must be separate from frozen holdout state')
        os.umask(0o077)
        state.mkdir(parents=True, exist_ok=True)
        with (state / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = run(state, CloudflareStore(), game=args.game, supplied=supplied, capture_markets=args.upcoming)
        print(json.dumps(entries, allow_nan=False) if args.game else json.dumps(
            {'issued': len(entries), 'with_sportsbook_prices': sum(bool(r['sportsbook_comparisons']) for r in entries)}))
    except ValueError as exc:
        parser.error(str(exc))
    except Exception as exc:
        parser.exit(1, f'Forecast failed ({type(exc).__name__})\n')


if __name__ == '__main__':
    main()
