"""Measure persisted quote coverage without establishing scoring eligibility."""

import json
from collections import defaultdict
from datetime import UTC, timedelta
from itertools import chain
from typing import cast

from ballbuddy.ingestion.storage import CloudflareStore
from scripts import nba_pregame_forecast as live
from scripts.nba_holdout_evaluate import instant
from scripts.nba_sbr_quotes import EASTERN, MARKETS, TRACKED_BOOKS
from scripts.nba_slate_predict import _receipt_time, captured_observations

LEAD = timedelta(minutes=30)
CUTOFFS = {'day_ahead': timedelta(hours=24), 't30': LEAD}
SHADOW_LEAD = timedelta(minutes=90)
_CAPTURE_STATES = ('no_report', 'attempt_failed', 'unresolved', 'fixture_absent', 'fixture_mismatch',
                   'exact_match_missing_pair', 'covered')


def _counts(pairs):
    markets = {market: set() for market in MARKETS}
    books = defaultdict(lambda: dict.fromkeys(MARKETS, 0))
    for gid, book, market in pairs:
        markets[market].add(gid)
        books[book][market] += 1
    return {'games_with_pair': len(set().union(*markets.values())), 'game_book_market_pairs': len(pairs),
            'games_by_market': {market: len(games) for market, games in markets.items()},
            'games_by_book_and_market': dict(sorted(books.items()))}


def _capture_diagnostics(state, day, tips, windows):
    """Add pre-cutoff receipt evidence; legacy successes cannot diagnose missing pairs."""
    # Prefer the strongest evidence seen across overlapping ticks, not just the newest response.
    for path in (state / 'quotes').glob(f'{day}-*.json'):
        try:
            receipt = json.loads(path.read_bytes())
        except (ValueError, FileNotFoundError):
            continue
        if (not isinstance(receipt, dict) or receipt.get('source') != 'sportsbookreview'
                or receipt.get('date_eastern', day) != day or not isinstance(receipt.get('responses'), list)):
            continue
        requested, errors = receipt.get('requested_games'), receipt.get('errors')
        failures = receipt.get('failed_requests')
        for response in chain(receipt['responses'], failures if isinstance(failures, list) else ()):
            if not isinstance(response, dict):
                continue
            market = response.get('market')
            if market == 'scoreboard' and receipt.get('error'):
                markets = MARKETS
            elif isinstance(market, str) and market in MARKETS:
                markets = (market,)
            else:
                continue
            stamp = _receipt_time(response.get('received_at') or response.get('failed_at'))
            if stamp is None:
                continue
            diagnostics = response.get('game_diagnostics')
            for gid, tip in tips.items():
                if isinstance(requested, dict) and _receipt_time(requested.get(gid)) != tip:
                    continue
                if response.get('http_status') != 200 or market == 'scoreboard' or (
                    isinstance(errors, dict) and market in errors
                ):
                    status = 'attempt_failed'
                else:
                    game_diagnostics = diagnostics.get(gid) if isinstance(diagnostics, dict) else None
                    fixture = game_diagnostics.get('fixture') if isinstance(game_diagnostics, dict) else None
                    if fixture == 'exact_match':
                        status = 'exact_match_missing_pair'
                    elif fixture in ('fixture_absent', 'fixture_mismatch'):
                        status = fixture
                    else:
                        status = 'unresolved'
                rank = _CAPTURE_STATES.index(status)
                for name, lead in CUTOFFS.items():
                    cutoff = tip - lead
                    if gid in windows[name] and cutoff - LEAD <= stamp <= cutoff:
                        for key in markets:
                            books = windows[name][gid][key]
                            for book in books:
                                books[book] = max(books[book], rank)


def report(schedule, days, states, at):
    """Summarize official Eastern slates using a mapping of receipt origin to state directory."""
    if at.utcoffset() is None:
        raise ValueError('Coverage as-of timestamp has no UTC offset')
    by_day = {day.isoformat(): {} for day in sorted(set(days))}
    for gid, game in schedule.items():
        if game['status'] in {'cancelled', 'postponed'}:
            continue
        try:
            tip = instant(game.get('tip_utc'))
            if tip is None:
                continue
            day = tip.astimezone(EASTERN).date().isoformat()
            if day in by_day:
                instant(game.get('actual_tip'))
                by_day[day][gid] = tip
        except (ValueError, OverflowError):
            continue

    coverage = {}
    for name, lead in CUTOFFS.items():
        slates = {}
        for day, tips in by_day.items():
            elapsed = sorted(gid for gid, tip in tips.items() if tip - at <= lead)
            slates[day] = {'elapsed_game_ids': elapsed, 'pending_game_ids': sorted(tips.keys() - set(elapsed))}
        coverage[name] = {
            'cutoff_minutes_before_tip': lead // timedelta(minutes=1),
            'diagnostic_window_minutes': LEAD // timedelta(minutes=1),
            'games_elapsed': sum(len(slate['elapsed_game_ids']) for slate in slates.values()),
            'games_pending': sum(len(slate['pending_game_ids']) for slate in slates.values()),
            'slates': slates, 'origins': {},
        }
    categories: dict[str, tuple[str, ...]] = {name: ('by_cutoff', 'late_pretip', 'pending_observed') for name in CUTOFFS}
    categories['t30'] += ('shadow_window',)
    for origin, state in states.items():
        combined = {name: {metric: set() for metric in metrics} for name, metrics in categories.items()}
        daily = {name: {} for name in CUTOFFS}
        for day, tips in by_day.items():
            counts = {name: {metric: set() for metric in metrics} for name, metrics in categories.items()}
            fixtures = {gid: schedule[gid] for gid in tips}
            windows = {
                name: {gid: {market: dict.fromkeys(TRACKED_BOOKS, 0) for market in MARKETS}
                       for gid in coverage[name]['slates'][day]['elapsed_game_ids']}
                for name in CUTOFFS
            }
            if any(windows.values()):
                _capture_diagnostics(state, day, tips, windows)
            for key, stamp, _ in captured_observations([state], [day], fixtures, at):
                tip = tips[key[0]]
                remaining, age = tip - at, tip - stamp
                for name, lead in CUTOFFS.items():
                    if remaining > lead:
                        counts[name]['pending_observed'].add(key)
                    elif age < lead:
                        counts[name]['late_pretip'].add(key)
                    else:
                        counts[name]['by_cutoff'].add(key)
                        gid, book, market = key
                        book = cast(str, book).strip().lower()
                        if age <= lead + LEAD and book in TRACKED_BOOKS:
                            windows[name][gid][market][book] = _CAPTURE_STATES.index('covered')
                        if name == 't30' and age <= SHADOW_LEAD:
                            counts[name]['shadow_window'].add(key)
            for name, metrics in counts.items():
                for metric, pairs in metrics.items():
                    combined[name][metric].update(pairs)
                daily[name][day] = {metric: _counts(pairs) for metric, pairs in metrics.items()}
                daily[name][day]['capture_window'] = {
                    gid: {market: {book: _CAPTURE_STATES[rank] for book, rank in books.items()}
                          for market, books in markets.items()}
                    for gid, markets in windows[name].items()
                }
        for name, metrics in combined.items():
            coverage[name]['origins'][origin] = {
                **{metric: _counts(pairs) for metric, pairs in metrics.items()}, 'by_day': daily[name],
            }

    return {'mode': 'quote_coverage_not_scored', 'as_of_utc': at.astimezone(UTC).isoformat(),
            'shadow_window_minutes_before_tip': [90, 30], **coverage['t30'], 'day_ahead': coverage['day_ahead']}


def run(args):
    at = live.clock()
    today = at.astimezone(EASTERN).date()
    days = args.date or [today + timedelta(days=offset) for offset in (-1, 0, 1)]
    schedule, digest = live.current_schedule(CloudflareStore(), at)
    states = {'live': args.data_root / 'nba-pregame-forecasts', 'preview': args.data_root / 'nba-slate-preview',
              'paper': args.data_root / 'nba-pregame-paper'}
    return {'schedule_sha256': digest, **report(schedule, days, states, at)}
