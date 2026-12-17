"""Paper-only pregame market study. No orders or paid data sources."""

import argparse
import fcntl
import json
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from math import isfinite, log
from pathlib import Path
from statistics import fmean, mean

from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from ballbuddy.markets.pricing import no_vig
from scripts import nba_pregame_forecast as live, nba_sbr_quotes as sbr
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import Blocked, FINAL, final_clock, instant, score_tuple
from scripts.nba_slate_predict import _receipt_time

from . import pregame
from .artifacts import read_manifest, version_path
from .coverage import CUTOFFS
from .paper import WINDOW

STATE = 'nba-pregame-market'
VERSION = 'season-v3-refresh-2026-12-14'
MODEL = 'pregame-ensemble'
CLOSE = 'observed_close'
CLOSE_WINDOW = timedelta(minutes=10)
RECEIPT_GRACE = timedelta(minutes=5)
REUSE = ('nba-pregame-forecasts', 'nba-pregame-paper', 'nba-slate-preview', STATE)
# SBR skins of a known operator count once. Unidentified providers are not independent peers.
OPERATORS = {book: book for book in (*sbr.TRACKED_BOOKS, 'bet365', 'caesars', 'fanatics', 'hardrock')}
OPERATORS.update(bet_rivers_co='betrivers', betrivers='betrivers', sugarhouse='betrivers')
MIN_GAMES, MIN_SLATES, MIN_PEERS = 30, 5, 2
MODE = 'paper_only_observational'


def identity(game):
    return [game['game_id'], instant(game['tip_utc']).isoformat(), game['home_id'], game['away_id']]


def _day(game):
    return instant(game['tip_utc']).astimezone(sbr.EASTERN).date().isoformat()


def _start(game):
    tip = instant(game['tip_utc'])
    return min(tip, instant(game.get('actual_tip')) or tip)


def _bounds(game, slot):
    tip = instant(game['tip_utc'])
    end = _start(game) if slot == CLOSE else tip - CUTOFFS[slot]
    return end - (CLOSE_WINDOW if slot == CLOSE else WINDOW), end


def _in_window(game, slot, stamp, at):
    lower, end = _bounds(game, slot)
    return lower <= stamp <= min(end, at) and stamp < _start(game)


def _sbr_receipts(root, fixtures, at):
    """Read exact fixture matches from the approved SBR parser, retaining the receipt reference."""
    days = {_day(g) for g in fixtures.values()}
    quotes, attempts = defaultdict(list), defaultdict(list)
    for origin in REUSE:
        for day in sorted(days):
            for path in sorted((root / origin / 'quotes').glob(f'{day}-*.json')):
                try:
                    raw = path.read_bytes()
                    report = json.loads(raw)
                except (FileNotFoundError, ValueError):
                    continue
                if (not isinstance(report, dict) or report.get('source') != 'sportsbookreview'
                        or report.get('date_eastern', day) != day):
                    continue
                requested = report.get('requested_games', {})
                responses = report.get('responses', [])
                errors = report.get('errors', {})
                offers = report.get('quotes', [])
                if not (isinstance(requested, dict) and isinstance(responses, list) and isinstance(errors, dict)
                        and isinstance(offers, list)):
                    continue
                received = {(r.get('market'), stamp): r for r in responses if isinstance(r, dict)
                            and isinstance(r.get('market'), str) and (stamp := _receipt_time(r.get('received_at')))
                            and stamp <= at and r.get('http_status') == 200}
                # An own failed attempt is enough to avoid re-polling this fixture's window.
                started = None
                if origin == STATE:
                    try:
                        started = datetime.strptime(path.stem.removeprefix(f'{day}-'), '%Y%m%dT%H%M%S%fZ').replace(tzinfo=UTC)
                    except ValueError:
                        pass
                for gid, tip in requested.items():
                    game = fixtures.get(gid)
                    if not game or _receipt_time(tip) != instant(game['tip_utc']):
                        continue
                    if origin == STATE and started is not None and started <= at:
                        attempts[gid].append((None, started))
                    for market, stamp in received:
                        if market in sbr.MARKETS and market not in errors:
                            attempts[gid].append((market, stamp))
                receipt_hash = None
                for q in offers:
                    if not isinstance(q, dict) or q.get('source') != 'sportsbookreview':
                        continue
                    gid, book, market = (q.get(key) for key in ('game_id', 'bookmaker', 'market'))
                    if not all(isinstance(s, str) for s in (gid, book, market)) or market not in sbr.MARKETS:
                        continue
                    game, book = fixtures.get(gid), book.strip().lower()
                    stamp = _receipt_time(q.get('received_at'))
                    if (not game or _day(game) != day or not book or book == 'consensus'
                            or stamp is None or (market, stamp) not in received or stamp >= _start(game)
                            or _receipt_time(q.get('tip_utc')) != instant(game['tip_utc'])
                            or (requested and _receipt_time(requested.get(gid)) != instant(game['tip_utc']))
                            or not isinstance(q.get('provider_event_id'), (str, int))):
                        continue
                    line, prices = q.get('line'), q.get('prices_american')
                    if market == 'total' and (type(line) not in (int, float) or not 0 < line <= 500):
                        continue
                    if market == 'moneyline' and line is not None:
                        continue
                    sides = sbr.MARKETS[market][1:]
                    if not isinstance(prices, dict) or any(type(prices.get(side)) not in (int, float) for side in sides):
                        continue
                    decimals = {side: _american(prices[side]) for side in sides}
                    if any(value is None or not isfinite(value) or value <= 1 for value in decimals.values()):
                        continue
                    receipt_hash = receipt_hash or sha256(raw)
                    offer = {**q, 'bookmaker': book, 'prices_decimal': decimals, 'receipt': {
                        'origin': origin, 'file': path.name, 'sha256': receipt_hash,
                        'response_body_sha256': received[market, stamp].get('body_sha')}}
                    quotes[gid].append((stamp, offer))
                    attempts[gid].append((market, stamp))
    return quotes, attempts


def _covered(game, slot, attempts, at):
    markets = {market for market, stamp in attempts if _in_window(game, slot, stamp, at)}
    return None in markets or set(sbr.MARKETS) <= markets


def _pairs(game, slot, observations, at):
    latest, peers = {}, defaultdict(dict)
    for stamp, q in observations:
        if not _in_window(game, slot, stamp, at):
            continue
        book, market = q['bookmaker'], q['market']
        key = book, market
        if key not in latest or stamp > latest[key][0]:
            latest[key] = stamp, q
        if slot != CLOSE and (operator := OPERATORS.get(book)):
            group = q['receipt']['sha256'], stamp, q['provider_event_id'], market, q['line']
            # Use one deterministic skin if multiple listings share an operator.
            previous = peers[group].get(operator)
            if previous is None or book < previous['bookmaker']:
                peers[group][operator] = q
    for (book, market), (stamp, q) in sorted(latest.items()):
        if book not in sbr.TRACKED_BOOKS:
            if slot != CLOSE and book in OPERATORS:
                yield {**q, 'role': 'reference_only'}
            continue
        if slot == CLOSE:
            yield q
            continue
        group = q['receipt']['sha256'], stamp, q['provider_event_id'], market, q['line']
        sides = sbr.MARKETS[market][1:]
        references = {peer['bookmaker']: {'operator': operator, 'prices_american': peer['prices_american'],
                      'probability': no_vig([peer['prices_decimal'][side] for side in sides])[0]}
                      for operator, peer in sorted(peers[group].items()) if operator != OPERATORS[book]}
        yield {**q, 'role': 'anchor', 'peers': references,
               'peer_probability': mean(p['probability'] for p in references.values()) if len(references) >= MIN_PEERS else None}


def _key(game, slot=None):
    return sha256(encode([identity(game), slot]))


def _records(state, directory):
    return [json.loads(path.read_bytes()) for path in sorted((state / directory).glob('*.json'))]


def _save(state, directory, key, row):
    _atomic_write(state / directory / f'{key}.json', encode(row), create_only=True)


def _matching(row, schedule):
    game = schedule.get(row['game_id'])
    return game if game and identity(row) == identity(game) and game['status'] not in {'cancelled', 'postponed'} else None


def _entry_valid(row, game):
    return _in_window(game, row['slot'], instant(row['issued_at']), _start(game))


def _label(offer, score):
    if offer['market'] == 'moneyline':
        return int(score[0] > score[1])
    total = sum(score)
    return None if total == offer['line'] else int(total > offer['line'])


def _loss(p, y):
    return -log(max(1e-6, p if y else 1 - p))


def _mixture(rows, settlements, schedule, slate, slot, market, at):
    samples, days = [], set()
    for row in rows:
        if (row['slate'] >= slate or row['slot'] != slot or instant(row['issued_at']) >= at
                or not (game := _matching(row, schedule)) or not _entry_valid(row, game)):
            continue
        key = _key(row)
        settled = settlements.get(key)
        if (not settled or not instant(settled['available_at']) <= instant(settled['recorded_at']) < at):
            continue
        pairs = [(q['ballbuddy_probability'], q['peer_probability'], label) for q in row['offers']
                 if q['market'] == market and q['peer_probability'] is not None and q['ballbuddy_probability'] is not None
                 and (label := _label(q, settled['score'])) is not None]
        if pairs:
            days.add(row['slate'])
            samples.append((key, pairs, settled['recorded_at']))
    result = {'fit_as_of': at.isoformat(), 'games': len(samples), 'slates': len(days),
              'offers': sum(len(pairs) for _, pairs, _ in samples), 'ballbuddy_weight': None}
    if len(samples) >= MIN_GAMES and len(days) >= MIN_SLATES:
        # Weight games equally, not their number of correlated sportsbook offers.
        weight = min((i / 20 for i in range(21)), key=lambda w: (
            mean(mean(_loss(w * p + (1 - w) * m, y) for p, m, y in pairs) for _, pairs, _ in samples), abs(w - .5)))
        result.update(fitted_at=at.isoformat(), ballbuddy_weight=weight, training_sha256=sha256(encode(samples)),
                      latest_settlement_recorded_at=max((stamp for _, _, stamp in samples), key=instant))
    return result


def _settle(state, game, schedule_sha, at):
    if game['status'] not in FINAL:
        return None
    try:
        available, score = final_clock(game), score_tuple(game)
    except (Blocked, KeyError, ValueError):
        return None
    if available > at:
        return None
    row = {**_fixture(game),
           'available_at': available.isoformat(), 'recorded_at': at.isoformat(), 'schedule_sha256': schedule_sha,
           'score': list(score)}
    _save(state, 'settlements', _key(game), row)
    return row


def _fixture(game):
    return dict(zip(('game_id', 'tip_utc', 'home_id', 'away_id'), identity(game), strict=True))


def _protocol(state, version, at):
    fixed = {'study': 'nba-pregame-market-v1', 'version': VERSION, 'model': MODEL,
             'manifest_sha256': file_sha(version / 'manifest.json'), 'anchor_books': list(sbr.TRACKED_BOOKS),
             'operator_ids': OPERATORS, 'min_peers': MIN_PEERS, 'min_fit_games': MIN_GAMES, 'min_fit_slates': MIN_SLATES,
             'reference_only_books': sorted(OPERATORS.keys() - set(sbr.TRACKED_BOOKS)),
             'cutoffs_minutes': {slot: lead // timedelta(minutes=1) for slot, lead in CUTOFFS.items()},
             'entry_window_minutes': WINDOW // timedelta(minutes=1), 'close_window_minutes': CLOSE_WINDOW // timedelta(minutes=1)}
    path = state / 'protocol.json'
    if path.exists():
        protocol = json.loads(path.read_bytes())
        if any(protocol.get(k) != v for k, v in fixed.items()):
            raise ValueError('Market study protocol or model manifest changed')
        return protocol
    protocol = {**fixed, 'started_at': at.isoformat()}
    _atomic_write(path, encode(protocol), create_only=True)
    return protocol


def tick(root, store, *, capture=False, now=live.clock):
    state = root / STATE
    version = version_path(root, 'pregame', VERSION)
    at = now()
    protocol = _protocol(state, version, at)
    schedule, schedule_sha = live.current_schedule(store, at)
    if at < instant(protocol['started_at']):
        raise ValueError('Market tick cannot precede study start')
    rows = _records(state, 'predictions')
    entries = {(_key(row), row['slot']) for row in rows}
    settlements = {_key(row): row for row in _records(state, 'settlements')}
    observed_closes = {_key(row) for row in _records(state, 'closes')}
    active_entries = {_key(row): g for row in rows if (g := _matching(row, schedule)) and _entry_valid(row, g)}
    for key, game in active_entries.items():
        if key not in settlements and (settled := _settle(state, game, schedule_sha, at)):
            settlements[key] = settled
    due, closing = {}, {}
    for gid, game in schedule.items():
        if not live.pretip(game, at):
            continue
        key = _key(game)
        for slot in CUTOFFS:
            if (key, slot) not in entries and _in_window(game, slot, at, at):
                due[gid] = game, slot
        if key in active_entries and _in_window(game, CLOSE, at, at) and at >= _start(game) - RECEIPT_GRACE:
            due[gid] = game, CLOSE
    for key, game in active_entries.items():
        if key not in observed_closes and at >= _start(game) + RECEIPT_GRACE:
            closing[game['game_id']] = game
    fixtures = {**closing, **{gid: game for gid, (game, _) in due.items()}}
    quotes, attempts = _sbr_receipts(root, fixtures, at)
    requests = [game for gid, (game, slot) in due.items() if not _covered(game, slot, attempts[gid], at)] if capture else []
    if requests:
        sbr.capture(state, requests, now)
        at = now()
        quotes, _ = _sbr_receipts(root, fixtures, at)
    for gid, game in closing.items():
        _save(state, 'closes', _key(game), {**_fixture(game), 'recorded_at': at.isoformat(), 'schedule_sha256': schedule_sha,
              'offers': list(_pairs(game, CLOSE, quotes[gid], at))})
    observed = {gid: list(_pairs(game, slot, quotes[gid], at)) for gid, (game, slot) in due.items()
                if slot != CLOSE and _in_window(game, slot, at, at)}
    offers = {gid: anchors for gid, pairs in observed.items() if (anchors := [q for q in pairs if q['role'] == 'anchor'])}
    recorded = 0
    if offers:
        manifest = read_manifest(version, 'pregame', VERSION)
        if file_sha(version / 'manifest.json') != protocol['manifest_sha256']:
            raise ValueError('Model manifest changed during market tick')
        lines = ((gid, q['line']) for gid, pairs in offers.items() for q in pairs if q['market'] == 'total')
        forecasts, totals = pregame.score_slate(version, manifest, schedule, {gid: fixtures[gid] for gid in offers},
                                               lines, at, selected=(MODEL,))
        # Reuse the first forward fit for this slate/lead/market; never update it on that slate.
        fits = {(row['slate'], row['slot'], market): fit for row in rows
                if instant(row['issued_at']) <= at
                for market, fit in row['mixtures'].items()}
        for gid, pairs in offers.items():
            game, slot = due[gid]
            slate = _day(game)
            mixtures = {}
            for q in pairs:
                market = q['market']
                if market == 'moneyline':
                    distribution = forecasts[gid][MODEL]
                    p = distribution['home_win']
                else:
                    distribution = totals[gid, q['line']][MODEL]
                    nonpush = distribution['over'] + distribution['under']
                    p = distribution['over'] / nonpush if nonpush else None
                key = slate, slot, market
                if key not in fits:
                    fits[key] = _mixture(rows, settlements, schedule, *key, at)
                mixtures[market] = fits[key]
                w, peer = fits[key]['ballbuddy_weight'], q['peer_probability']
                q.update(ballbuddy_distribution=distribution, ballbuddy_probability=p,
                         blend_probability=w * p + (1 - w) * peer if w is not None and p is not None and peer is not None else None)
            issued = now()
            if issued < at or not _in_window(game, slot, issued, issued):
                continue
            for q in pairs:
                q['receipt_age_seconds'] = (issued - instant(q['received_at'])).total_seconds()
            _save(state, 'predictions', _key(game, slot), {**_fixture(game), 'slate': slate, 'slot': slot,
                  'cutoff_at': _bounds(game, slot)[1].isoformat(), 'issued_at': issued.isoformat(),
                  'feature_cutoff': at.isoformat(), 'schedule_sha256': schedule_sha, 'model_version': VERSION,
                  'manifest_sha256': protocol['manifest_sha256'], 'mixtures': mixtures, 'offers': pairs,
                  'reference_quotes': [q for q in observed[gid] if q['role'] == 'reference_only']})
            recorded += 1
    return {'mode': MODE, 'recorded': recorded, 'observed_close_records': len(closing), 'capture_fixtures': len(requests)}


def _clv(offer, close):
    if close is None or any(close[k] != offer[k] for k in ('bookmaker', 'market', 'provider_event_id')):
        return {'status': 'missing'}
    if close['line'] != offer['line']:
        return {'status': 'line_changed', 'line_move': close['line'] - offer['line'], 'observed': close}
    return {'status': 'exact', 'observed': close, **({'line_move': 0} if offer['market'] == 'total' else {}),
            'price_clv': {side: {'implied_probability_delta_pp': 100 * (1 / close['prices_decimal'][side] - 1 / entry),
                                 'decimal_odds_ratio_minus_one': entry / close['prices_decimal'][side] - 1}
                          for side, entry in offer['prices_decimal'].items()}}


def _metrics(samples, columns):
    counts = Counter(gid for gid, _, _ in samples)
    result = {'offers': len(samples), 'games': len(counts), 'models': {}}
    if not samples:
        return result
    for i, name in enumerate(columns):
        values = [(ps[i], y, 1 / counts[gid]) for gid, ps, y in samples]
        bins = defaultdict(list)
        for p, y, weight in values:
            bins[min(9, int(p * 10))].append((p, y, weight))
        result['models'][name] = {
            'log_loss': sum(_loss(p, y) * w for p, y, w in values) / len(counts),
            'brier': sum((p - y) ** 2 * w for p, y, w in values) / len(counts),
            'calibration': [{'bin': i, 'offers': len(group), 'mean_forecast': fmean((p for p, _, _ in group), weights=weights),
                             'observed_frequency': fmean((y for _, y, _ in group), weights=weights)}
                            for i, group in sorted(bins.items()) for weights in ([w for _, _, w in group],)]}
    peer = result['models']['peer']
    for name, metrics in result['models'].items():
        if name != 'peer':
            metrics.update({f'{metric}_minus_peer': metrics[metric] - peer[metric] for metric in ('log_loss', 'brier')})
    return result


def evaluate(schedule, rows, close_rows, settlements, protocol, at, days=None):
    started = instant(protocol['started_at'])
    fixtures = {gid: g for gid, g in schedule.items() if g['status'] not in {'cancelled', 'postponed'}
                and (not days or _day(g) in days)}
    closes = {_key(row): row for row in close_rows if instant(row['recorded_at']) <= at}
    finals = {_key(row): row for row in settlements if instant(row['available_at']) <= instant(row['recorded_at']) <= at}
    details, output = [], {}
    for slot in CUTOFFS:
        due = {gid: g for gid, g in fixtures.items() if started <= _bounds(g, slot)[1] <= at}
        matched = {r['game_id']: r for r in rows if r['slot'] == slot and (g := _matching(r, fixtures))
                   and started <= instant(r['issued_at']) <= at and _entry_valid(r, g)}
        coverage = {'past_deadline_games': len(due), 'recorded_games': len(matched),
                    'missing_games': sorted(due.keys() - matched.keys())}
        metrics = {}
        for market in sbr.MARKETS:
            counts, paired, blended, offered_games = Counter(), [], [], set()
            for gid, row in matched.items():
                game = fixtures[gid]
                key = _key(game)
                observed = closes.get(key)
                by_book = {q['bookmaker']: q for q in observed['offers'] if q['market'] == market
                           and _in_window(game, CLOSE, instant(q['received_at']), at)} if observed else {}
                settled = finals.get(key)
                for q in (q for q in row['offers'] if q['market'] == market):
                    counts['offers'] += 1
                    offered_games.add(gid)
                    clv = (_clv(q, by_book.get(q['bookmaker'])) if at >= _start(game) + RECEIPT_GRACE
                           else {'status': 'pending'})
                    counts[f"observed_close_{clv['status']}"] += 1
                    details.append({'game_id': gid, 'tip_utc': row['tip_utc'], 'slot': slot, 'market': market,
                                    'bookmaker': q['bookmaker'], 'line': q['line'], 'entry_prices_american': q['prices_american'],
                                    'entry_received_at': q['received_at'], 'closing_comparison': clv})
                    p, peer, blend = (q[name + '_probability'] for name in ('ballbuddy', 'peer', 'blend'))
                    for name, value in (('model_missing', p), ('peers_missing', peer), ('blend_unavailable', blend)):
                        counts[name] += value is None
                    if settled is None:
                        counts['pending_offers'] += 1
                        continue
                    y = _label(q, settled['score'])
                    if y is None:
                        counts['push_offers'] += 1
                    elif p is not None and peer is not None:
                        paired.append((gid, (peer, p), y))
                        if blend is not None:
                            blended.append((gid, (peer, p, blend), y))
            fields = ('offers', 'model_missing', 'peers_missing', 'blend_unavailable', 'pending_offers', 'push_offers',
                      'observed_close_exact', 'observed_close_line_changed', 'observed_close_missing', 'observed_close_pending')
            metrics[market] = {**dict.fromkeys(fields, 0), **counts, 'games_with_offers': len(offered_games),
                               'recorded_games_without_market': len(matched) - len(offered_games),
                               'paired': _metrics(paired, ('peer', 'ballbuddy')),
                               'paired_with_fit': _metrics(blended, ('peer', 'ballbuddy', 'blend'))}
        output[slot] = {**coverage, 'markets': metrics}
    return {'mode': MODE, 'as_of': at.isoformat(), 'protocol': protocol, 'cutoffs': output, 'closing_comparisons': details,
            'notes': ['Quotes are observed SBR receipts, not confirmed fills or a true closing price.',
                      'Totals probabilities and scores are conditional on no push; exact lines only for price CLV.',
                      'One home/over binary forecast per two-sided pair; metrics weight games equally.',
                      'Summaries are descriptive, not evidence of an edge. Calibration bins have width 0.1.']}


def _receipt_coverage(root, schedule, protocol, at, days):
    started = instant(protocol['started_at'])
    fixtures = {gid: g for gid, g in schedule.items() if g['status'] not in {'cancelled', 'postponed'}
                and (not days or _day(g) in days) and _start(g) >= started
                and _bounds(g, 'day_ahead')[0] <= at}
    observations, _ = _sbr_receipts(root, fixtures, at)
    output = {}
    for slot in (*CUTOFFS, CLOSE):
        count = 0
        books = {book: dict.fromkeys(sbr.MARKETS, 0) for book in sorted(OPERATORS)}
        for gid, game in fixtures.items():
            if not started <= _bounds(game, slot)[1] <= at:
                continue
            count += 1
            for book, market in {(q['bookmaker'], q['market']) for stamp, q in observations[gid]
                                 if q['bookmaker'] in OPERATORS and _in_window(game, slot, stamp, at)}:
                books[book][market] += 1
        def coverage(pairs):
            return {m: {'captured': n, 'missing': count - n} for m, n in pairs.items()}

        output[slot] = {'elapsed_games': count,
                        'anchor_books': {book: coverage(books[book]) for book in sbr.TRACKED_BOOKS},
                        'reference_only_books': {book: coverage(pairs) for book, pairs in books.items()
                                                 if book not in sbr.TRACKED_BOOKS}}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('tick', 'report'):
        sub.add_parser(command).add_argument('--data-root', type=Path, default=Path('data'))
    sub.choices['tick'].add_argument('--capture', action='store_true', help='opt in to approved nonpaid SBR captures')
    sub.choices['report'].add_argument('--date', nargs='+', type=date.fromisoformat, help='Eastern slate dates')
    args = parser.parse_args()
    root = args.data_root.resolve()
    state = root / STATE
    try:
        if args.command == 'tick':
            # Never redirect writes through a linked state, ledger, or lock.
            paths = (state, *(state / name for name in ('quotes', 'predictions', 'closes', 'settlements', '.lock')))
            protected = {*REUSE, 'nba-pregame-shadow', 'nba-totals-shadow', 'nba-moneyline-prospective'}
            if any(p.resolve() != p for p in paths) or any(part in protected or part.startswith('nba-holdout') for part in root.parts):
                raise ValueError('Market study must use separate research state')
            state.mkdir(parents=True, mode=0o700, exist_ok=True)
            with (state / '.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = tick(root, CloudflareStore(), capture=args.capture)
        else:
            at = live.clock()
            schedule, digest = live.current_schedule(CloudflareStore(), at)
            protocol = json.loads((state / 'protocol.json').read_bytes())
            ledgers = [_records(state, name) for name in ('predictions', 'closes', 'settlements')]
            days = {day.isoformat() for day in args.date} if args.date else None
            result = {'schedule_sha256': digest, **evaluate(schedule, *ledgers, protocol, at, days),
                      'receipt_coverage': _receipt_coverage(root, schedule, protocol, at, days)}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
