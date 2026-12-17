"""Record pre-deadline NBA forecasts and hypothetical decisions; never submit orders."""

import fcntl
import json
from datetime import timedelta

from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode
from scripts import nba_pregame_forecast as live, nba_sbr_quotes as sbr
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_slate_predict import captured_observations
from scripts.nba_totals_shadow import required_time as _time

from . import pregame
from .artifacts import read_manifest, version_path
from .coverage import CUTOFFS
from .paper_report import decisions, evaluate

STATE = 'nba-pregame-paper'
VERSION = 'season-v1'
BOOKS = ('fanduel', 'draftkings', 'betmgm')
WINDOW = timedelta(minutes=30)
MODELS = ('bayesian', 'xgb-moneyline', 'xgb-totals', 'pregame-ensemble')


def _protocol(state, version, now):
    fixed = {'model_version': VERSION, 'manifest_sha256': file_sha(version / 'manifest.json'),
             'cutoffs_minutes': {cutoff: lead // timedelta(minutes=1) for cutoff, lead in CUTOFFS.items()},
             'quote_window_minutes': WINDOW // timedelta(minutes=1), 'books': list(BOOKS),
             'review_target_games': 300, 'study': 'nba-pregame-paper-v1'}
    path = state / 'protocol.json'
    if path.exists():
        protocol = json.loads(path.read_bytes())
        if {k: protocol.get(k) for k in fixed} != fixed:
            raise ValueError('Paper protocol or model artifact changed; this study is frozen')
        return protocol
    manifest = read_manifest(version, 'pregame', VERSION)
    if not set(MODELS) <= manifest['models'].keys():
        raise ValueError('The paper study needs all four pregame model artifacts')
    protocol = {**fixed, 'started_at': now.isoformat()}
    _atomic_write(path, encode(protocol), create_only=True)
    return protocol


def _quotes(state, live_state, fixtures, slots, at, started):
    days = sorted({_time(g['tip_utc']).astimezone(sbr.EASTERN).date().isoformat() for g in fixtures.values()})
    latest = {}
    for origin, folder in (('live', live_state), ('paper', state)):
        for key, stamp, offer in captured_observations([folder], days, fixtures, at):
            gid, book, _ = key
            _, cutoff = slots[gid]
            if book not in BOOKS or stamp < max(started, cutoff - WINDOW) or stamp > cutoff:
                continue
            if key not in latest or stamp > latest[key][0]:
                latest[key] = stamp, {**offer, 'origin': origin, 'received_at': stamp.isoformat()}
    by_game = {}
    for key, (_, offer) in sorted(latest.items()):
        by_game.setdefault(key[0], []).append(offer)
    return by_game


def _price_quotes(quotes, forecasts, totals):
    output = []
    for offer in quotes:
        gid = offer['game_id']
        if offer['market'] == 'total':
            models = totals[gid, offer['line']]
        else:
            models = {mid: {'home': forecasts[gid][mid]['home_win'], 'away': forecasts[gid][mid]['away_win']}
                      for mid in ('bayesian', 'xgb-moneyline', 'pregame-ensemble')}
        output.append({**offer, 'models': models})
    return output


def tick(state, live_state, version, store, *, now=live.clock):
    """Collect only in each lead's preceding 30 minutes; never replay a missed deadline."""
    at = now()
    protocol = _protocol(state, version, at)
    began = _time(protocol['started_at'])
    schedule, schedule_sha = live.current_schedule(store, at)
    slots = {gid: (name, cutoff) for gid, game in schedule.items() if live.pretip(game, at)
             for name, lead in CUTOFFS.items() if (cutoff := _time(game['tip_utc']) - lead) > at
             and at >= max(cutoff - WINDOW, began)}
    if not slots:
        return {'recorded': 0, 'games_with_quotes': 0, 'day_ahead_requests_for_games': 0}
    ahead = [schedule[gid] for gid, (name, _) in slots.items() if name == 'day_ahead']
    if ahead:
        sbr.capture(state, ahead, now)
    priced_at = now()
    fixtures = {gid: schedule[gid] for gid, (_, cutoff) in slots.items() if priced_at <= cutoff}
    quotes = _quotes(state, live_state, fixtures, slots, priced_at, began)
    forecasts, totals = {}, {}
    if quotes:
        manifest = read_manifest(version, 'pregame', VERSION)
        if file_sha(version / 'manifest.json') != protocol['manifest_sha256']:
            raise ValueError('Paper model manifest does not match the frozen study')
        lines = ((gid, q['line']) for gid, offers in quotes.items() for q in offers if q['market'] == 'total')
        forecasts, totals = pregame.score_slate(version, manifest, schedule, {gid: fixtures[gid] for gid in quotes},
                                               lines, priced_at, selected=MODELS)
    rows = []
    for gid, game in fixtures.items():
        name, cutoff = slots[gid]
        offers = _price_quotes(quotes.get(gid, ()), forecasts, totals)
        picks = decisions(offers)
        issued = now()
        if not priced_at <= issued <= cutoff:
            continue
        rows.append({**{k: game[k] for k in ('game_id', 'home_id', 'away_id', 'tip_utc')},
                     'cutoff': name, 'cutoff_at': cutoff.isoformat(), 'feature_cutoff': priced_at.isoformat(),
                     'issued_at': issued.isoformat(), 'schedule_sha256': schedule_sha,
                     'model_version': VERSION, 'manifest_sha256': protocol['manifest_sha256'],
                     'quotes': offers, 'decisions': picks})
    if rows:
        _atomic_write(state / 'decisions' / f'{at:%Y%m%dT%H%M%S%f}Z.json', encode(rows), create_only=True)
    return {'recorded': len(rows), 'games_with_quotes': sum(bool(row['quotes']) for row in rows),
            'day_ahead_requests_for_games': len(ahead)}


def run(args):
    root = args.data_root.resolve()
    state = root / STATE
    if args.command == 'paper-tick':
        # Keep our files separate even if a local directory is accidentally linked elsewhere.
        if any(path.resolve() != path for path in (state, state / 'quotes', state / 'decisions')):
            raise ValueError('Paper study directories must not redirect outside their own state')
        state.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (state / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = tick(state, root / 'nba-pregame-forecasts', version_path(root, 'pregame', VERSION), CloudflareStore())
        return {'mode': 'paper_only', **result}
    protocol = json.loads((state / 'protocol.json').read_bytes())
    at = live.clock()
    schedule, digest = live.current_schedule(CloudflareStore(), at)
    days = args.date
    if not days:
        first = _time(protocol['started_at']).astimezone(sbr.EASTERN).date()
        last = at.astimezone(sbr.EASTERN).date() + timedelta(days=2)
        days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    rows = (row for path in sorted((state / 'decisions').glob('*.json')) for row in json.loads(path.read_bytes()))
    return {'schedule_sha256': digest, **evaluate(schedule, rows, days, at, protocol)}
