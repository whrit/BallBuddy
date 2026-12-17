"""Grade two frozen NBA pregame versions on the same captured offers."""

from datetime import timedelta

from scripts.nba_totals_shadow import required_time

from .coverage import CUTOFFS
from .paper_report import (
    CHALLENGERS, EASTERN, LEADS, _distribution, _final, _offer, _outcome, _paired,
    _paper, _reference_rank, _stamp, decisions,
)


def _joint_offers(quotes, probabilities, gid, tip, earliest, features, books, versions):
    if not isinstance(quotes, list) or not isinstance(probabilities, list) or len(quotes) != len(probabilities):
        return None
    baseline, challenger = versions
    offers = []
    for quote, probs in zip(quotes, probabilities, strict=True):
        if not isinstance(quote, dict) or not isinstance(quote.get('market'), str):
            return None
        offer = _offer(quote)
        if (offer is None or quote.get('game_id') != gid or _stamp(quote.get('tip_utc')) != tip
                or quote['bookmaker'] not in books or not earliest <= offer[0] <= features):
            return None
        model = CHALLENGERS[quote['market']]
        if _distribution(quote, model) is None:
            return None
        joint = {**quote, 'models': {baseline: quote['models'][model], challenger: probs, model: probs}}
        if _distribution(joint, challenger) is None:
            return None
        offers.append((offer[0], joint, offer[2]))
    return offers


def _select(pairs, elapsed, lead, started, baseline_started, window, books, versions, manifest):
    selected = {}
    for row, shadow in pairs:
        gid = row.get('game_id')
        if (gid not in elapsed or shadow.get('game_id') != gid or row.get('model_version') != versions[0]
                or row.get('manifest_sha256') != manifest or not row.get('schedule_sha256')):
            continue
        game, tip = elapsed[gid]
        deadline = tip - lead
        if (_stamp(row.get('tip_utc')) != tip or _stamp(row.get('cutoff_at')) != deadline
                or row.get('home_id') != game['home_id'] or row.get('away_id') != game['away_id']):
            continue
        features, issued = (_stamp(row.get(key)) for key in ('feature_cutoff', 'issued_at'))
        shadow_issued = _stamp(shadow.get('issued_at'))
        earliest = max(baseline_started, deadline - window)
        if not (features and issued and shadow_issued and earliest <= features <= issued <= shadow_issued <= deadline
                and started <= issued):
            continue
        rank = issued, features, shadow_issued, row['schedule_sha256']
        if gid in selected and rank <= selected[gid][0]:
            continue
        quotes = row.get('quotes')
        offers = _joint_offers(quotes, shadow.get('probabilities'), gid, tip, earliest, features, books, versions)
        if offers is not None:
            selected[gid] = (rank, quotes, offers)
    return [(gid, quotes, offers) for gid, (_, quotes, offers) in sorted(selected.items())]


def _compare(market, settled, versions):
    report = _paired(market, settled, versions)
    baseline, challenger = (report['models'][version] for version in versions)
    report['challenger_minus_baseline'] = {
        key: {loss: challenger[key][loss] - baseline[key][loss] for loss in ('brier', 'log_loss')}
        if challenger[key] is not None and baseline[key] is not None else None
        for key in ('model', 'model_three_way') if key in baseline
    }
    return report


def _markets(selected, finals, books, versions, target):
    # Build each version's picks once, before grading either market.
    snapshots = [(gid, offers, (decisions(quotes), decisions(offer[1] for offer in offers)))
                 for gid, quotes, offers in selected]
    reports = {}
    for market in CHALLENGERS:
        settled, missing, pending = [], [], []
        by_book = {book: [] for book in sorted(books)}
        bets = {version: [] for version in versions}
        no_bet = {version: [] for version in versions}
        for gid, offers, picks in snapshots:
            score = finals[gid]
            for version, pick in zip(versions, picks, strict=True):
                if (bet := pick[market]) is not None:
                    bets[version].append((gid, bet, score))
                else:
                    no_bet[version].append(gid)
            references = {}
            for offer in offers:
                quote = offer[1]
                book = quote['bookmaker']
                if quote['market'] == market and (book not in references
                        or _reference_rank(offer) < _reference_rank(references[book])):
                    references[book] = offer
            if not references:
                missing.append(gid)
            elif score is None:
                pending.append(gid)
            else:
                primary = min(references.values(), key=_reference_rank)
                for book, offer in references.items():
                    observation = offer, _outcome(market, score, offer[1]['line'])
                    by_book[book].append(observation)
                    if offer is primary:
                        settled.append(observation)
        paired = _compare(market, settled, versions)
        binary = paired['models'][versions[0]]['model']
        reports[market] = {
            'model': CHALLENGERS[market], 'paired': paired,
            'by_book': {book: _compare(market, rows, versions) for book, rows in by_book.items()},
            'paper': {version: {**_paper(market, rows), 'no_bet_game_ids': no_bet[version]}
                      for version, rows in bets.items()},
            'eligible_games': len(snapshots) - len(missing), 'pending_games': len(pending),
            'pending_game_ids': pending, 'missing_quote_games': len(missing), 'missing_quote_game_ids': missing,
            'review_target_met': binary is not None and binary['games'] >= target,
        }
    return reports


def evaluate(schedule, pairs, days, as_of, protocol) -> dict:
    """Use the latest jointly eligible snapshot per fixture and cutoff, never later finals."""
    started = required_time(protocol['started_at'])
    baseline_started = required_time(protocol['baseline_started_at'])
    window = timedelta(minutes=protocol['quote_window_minutes'])
    books = set(protocol['books'])
    versions = protocol['baseline_version'], protocol['challenger_version']
    dates = {day if isinstance(day, str) else day.isoformat() for day in days}
    fixtures = {}
    for gid, game in schedule.items():
        tip = _stamp(game.get('tip_utc'))
        if game['game_id'] == gid and tip is not None and tip.astimezone(EASTERN).date().isoformat() in dates:
            fixtures[gid] = game, tip
    finals = {gid: _final(game, as_of) for gid, (game, _) in fixtures.items()}
    by_cutoff = {cutoff: [] for cutoff in CUTOFFS}
    for row, shadow in pairs:
        if (cutoff := row.get('cutoff')) in by_cutoff:
            by_cutoff[cutoff].append((row, shadow))
    cutoffs = {}
    for cutoff, lead in CUTOFFS.items():
        elapsed, pending, excluded = {}, [], {}
        for gid, (game, tip) in fixtures.items():
            deadline = tip - lead
            actual = _stamp(game.get('actual_tip'))
            if game['status'] in ('cancelled', 'postponed'):
                excluded[gid] = game['status']
            elif deadline < started:
                excluded[gid] = 'pre_protocol'
            elif actual is not None and actual <= deadline:
                excluded[gid] = 'actual_tip_at_or_before_cutoff'
            elif deadline > as_of:
                pending.append(gid)
            else:
                elapsed[gid] = game, tip
        selected = _select(by_cutoff[cutoff], elapsed, lead, started, baseline_started, window,
                           books, versions, protocol['baseline_manifest_sha256'])
        missing = sorted(elapsed.keys() - {gid for gid, _, _ in selected})
        unresolved = sorted(gid for gid in elapsed if finals[gid] is None)
        markets = _markets(selected, finals, books, versions, protocol['review_target_games'])
        cutoffs[cutoff] = {
            'eligible_games': len(elapsed), 'recorded_games': len(selected),
            'resolved_games': sum(finals[gid] is not None for gid, _, _ in selected),
            'pending_games': len(pending), 'pending_game_ids': sorted(pending),
            'missing_record_games': len(missing), 'missing_record_game_ids': missing,
            'excluded_games': dict(sorted(excluded.items())), 'unresolved_game_ids': unresolved,
            'review_target_met': all(report['review_target_met'] for report in markets.values()),
            'markets': markets,
        }
    return {'mode': 'nba_pregame_shadow', 'phase': 'provisional', 'as_of_utc': as_of.isoformat(),
            'days': sorted(dates), 'protocol': {**protocol, 'cutoffs_minutes': LEADS.copy()}, 'cutoffs': cutoffs}
