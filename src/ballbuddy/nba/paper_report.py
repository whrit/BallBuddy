"""Point-in-time NBA paper decisions and paired sportsbook comparisons."""

from collections import defaultdict
from datetime import timedelta
from math import isfinite, log
from statistics import mean

from ballbuddy.ingestion.datasets import _american
from ballbuddy.markets.pricing import no_vig, quote_compare
from scripts.nba_holdout_evaluate import FINAL, Blocked, final_clock, instant, score_tuple
from scripts.nba_sbr_quotes import EASTERN, MARKETS

from .coverage import CUTOFFS

LEADS = {name: lead // timedelta(minutes=1) for name, lead in CUTOFFS.items()}
SIDES = {'moneyline': ('home', 'away'), 'total': ('over', 'under', 'push')}
CHALLENGERS = {'moneyline': 'pregame-ensemble', 'total': 'xgb-totals'}
MODELS = {'moneyline': ('bayesian', 'xgb-moneyline', 'pregame-ensemble'),
          'total': ('bayesian', 'xgb-totals', 'pregame-ensemble')}


def _stamp(value):
    try:
        return instant(value)
    except (Blocked, OverflowError):
        return None


def _offer(quote):
    market, book, line = (quote.get(key) for key in ('market', 'bookmaker', 'line'))
    if (quote.get('source') != 'sportsbookreview' or quote.get('origin') not in ('live', 'paper')
            or market not in SIDES or not isinstance(book, str) or not book.strip()
            or book.strip().lower() == 'consensus'):
        return None
    if (market == 'total' and not (type(line) in (int, float) and 0 < line <= 500)
            or market == 'moneyline' and line is not None):
        return None
    stamp = _stamp(quote.get('received_at'))
    prices = quote.get('prices_american')
    if stamp is None or not isinstance(prices, dict):
        return None
    raw = [prices.get(side) for side in SIDES[market][:2]]
    if any(not isinstance(p, (int, float)) or isinstance(p, bool) or not isfinite(p) for p in raw):
        return None
    first, second = map(_american, raw)
    if first is not None and second is not None:
        return stamp, quote, (first, second)
    return None


def _distribution(quote, model):
    models = quote.get('models')
    probs = models.get(model) if isinstance(models, dict) else None
    if not isinstance(probs, dict):
        return None
    sides = SIDES[quote['market']]
    values = tuple(p for side in sides if isinstance(p := probs.get(side), (int, float))
                   and not isinstance(p, bool) and 0 <= p <= 1)
    if (len(values) == len(sides) and abs(1 - sum(values)) <= 1e-6
            and (quote['market'] != 'total' or float(quote['line']).is_integer() or values[2] == 0)):
        return values
    return None


def _decisions(offers):
    selected: dict[str, dict | None] = dict.fromkeys(SIDES)
    ranks = {}
    for stamp, quote, decimals in offers:
        market = quote['market']
        model = CHALLENGERS[market]
        probs = _distribution(quote, model)
        if probs is None:
            continue
        push = probs[2] if market == 'total' else 0
        for index, (side, decimal) in enumerate(zip(MARKETS[market][1:], decimals, strict=True)):
            ev = quote_compare(probs[index], probs[1 - index], push, decimal=decimal)['sportsbook']['expected_return']
            price = quote['prices_american'][side]
            rank = (-ev, quote['bookmaker'], quote['line'] or 0, index, -stamp.timestamp(), quote['origin'], price)
            if ev > 0 and (market not in ranks or rank < ranks[market]):
                ranks[market] = rank
                selected[market] = {**{key: quote[key] for key in ('bookmaker', 'line', 'received_at', 'source', 'origin')},
                                    'model': model, 'side': side, 'price_american': price, 'price_decimal': decimal,
                                    'expected_return': ev, 'stake_units': 1}
    return selected


def decisions(quotes) -> dict:
    """Choose at most one positive-EV, one-unit paper bet per market."""
    return _decisions(offer for quote in quotes if (offer := _offer(quote)) is not None)


def _final(game, as_of):
    if game['status'] in FINAL and game.get('received_at'):
        try:
            if final_clock(game) <= as_of:
                return score_tuple(game)
        except (Blocked, KeyError, OverflowError):
            pass
    return None


def _outcome(market, score, line):
    if score is None:
        return None
    if market == 'moneyline':
        return 'home' if score[0] > score[1] else 'away'
    total = sum(score)
    return 'over' if total > line else 'under' if total < line else 'push'


def _loss(probability):
    return -log(max(probability, 1e-6))


def _metrics(losses):
    if not losses:
        return None
    brier, log_loss = zip(*losses)
    return {'games': len(losses), 'brier': mean(brier), 'log_loss': mean(log_loss)}


def _paired(market, settled, model_ids=None):
    if model_ids is None:
        model_ids = MODELS[market]
    binary = defaultdict(list)
    baseline = defaultdict(list)
    three_way = defaultdict(list)
    pushes = 0
    for (_, quote, prices), outcome in settled:
        target = SIDES[market].index(outcome)
        pushes += outcome == 'push'
        book = no_vig(prices)[0]
        actual = int(target == 0)
        dists = {model: p for model in model_ids if (p := _distribution(quote, model)) is not None}
        comparable = outcome != 'push' and len(dists) == len(model_ids) and all(p[0] + p[1] > 0 for p in dists.values())
        for model, probs in dists.items():
            if market == 'total':
                three_way[model].append((sum((p - (i == target)) ** 2 for i, p in enumerate(probs)), _loss(probs[target])))
            non_push = probs[0] + probs[1]
            if comparable:
                p = probs[0] / non_push
                binary[model].append(((p - actual) ** 2, _loss(probs[target] / non_push)))
                baseline[model].append(((book - actual) ** 2, _loss(book if actual else 1 - book)))
    models = {}
    for model in model_ids:
        forecast, book = _metrics(binary[model]), _metrics(baseline[model])
        models[model] = {'model': forecast, 'book_no_vig': book,
                         'model_minus_book': {k: forecast[k] - book[k] for k in ('brier', 'log_loss')} if forecast and book else None}
        if market == 'total':
            models[model]['model_three_way'] = _metrics(three_way[model])
    return {'resolved_games': len(settled), 'pushes': pushes, 'models': models}


def _paper(market, bets):
    results = []
    for gid, bet, score in bets:
        outcome = _outcome(market, score, bet['line'])
        result, profit = ('unresolved', None) if outcome is None else (
            ('push', 0) if outcome == 'push' else
            ('win', bet['price_decimal'] - 1) if outcome == bet['side'] else ('loss', -1))
        results.append({**bet, 'game_id': gid, 'result': result, 'profit_units': profit})
    counts = {result: sum(bet['result'] == result for bet in results) for result in ('win', 'loss', 'push', 'unresolved')}
    settled = counts['win'] + counts['loss'] + counts['push']
    profit = sum(bet['profit_units'] for bet in results if bet['profit_units'] is not None)
    return {'bets': results, 'wins': counts['win'], 'losses': counts['loss'], 'pushes': counts['push'],
            'unresolved': counts['unresolved'], 'settled_stake_units': settled,
            'profit_units': profit, 'roi': profit / settled if settled else None}


def _reference_rank(offer):
    stamp, quote, _ = offer
    return -stamp.timestamp(), quote['bookmaker'], quote['line'] or 0, quote['origin']


def _markets(selected, finals, books):
    markets = {}
    for market in SIDES:
        paired, bets, missing, no_bet = [], [], [], []
        by_book = {book: [] for book in sorted(books or ())}
        for gid, (_, offers, picks) in selected.items():
            score = finals[gid]
            bet = picks[market]
            if bet is None:
                no_bet.append(gid)
            else:
                bets.append((gid, bet, score))
            references = {}
            for offer in offers:
                quote = offer[1]
                if quote['market'] != market:
                    continue
                book = quote['bookmaker']
                if book not in references or _reference_rank(offer) < _reference_rank(references[book]):
                    references[book] = offer
            if not references:
                missing.append(gid)
            elif score is not None:
                reference = min(references.values(), key=_reference_rank)
                paired.append((reference, _outcome(market, score, reference[1]['line'])))
                for book, offer in references.items():
                    by_book.setdefault(book, []).append((offer, _outcome(market, score, offer[1]['line'])))
            else:
                for book in references:
                    by_book.setdefault(book, [])
        markets[market] = {'paired': _paired(market, paired), 'by_book': {book: _paired(market, rows)
                           for book, rows in sorted(by_book.items())}, 'paper': _paper(market, bets),
                           'missing_quote_game_ids': sorted(missing), 'no_bet_game_ids': sorted(no_bet)}
    return markets


def _eligible_records(records, fixtures, lead, started, as_of, window, books, protocol):
    selected = {}
    for row in records:
        gid = row['game_id']
        if (gid not in fixtures or row.get('model_version') != protocol['model_version']
                or row.get('manifest_sha256') != protocol.get('manifest_sha256')):
            continue
        game, tip = fixtures[gid]
        deadline = tip - lead
        if (_stamp(row.get('tip_utc')) != tip or _stamp(row.get('cutoff_at')) != deadline
                or row.get('home_id') != game['home_id'] or row.get('away_id') != game['away_id']
                or not row.get('schedule_sha256')):
            continue
        issued, features = (_stamp(row.get(key)) for key in ('issued_at', 'feature_cutoff'))
        earliest = max(started, deadline - window)
        if not (issued and features and earliest <= features <= issued <= min(deadline, as_of)):
            continue
        rank = issued, features, row['schedule_sha256']
        if gid in selected and rank <= selected[gid][0]:
            continue
        quotes = row.get('quotes')
        if not isinstance(quotes, list):
            continue
        offers = []
        for quote in quotes:
            offer = _offer(quote)
            if (offer is None or quote['game_id'] != gid or _stamp(quote.get('tip_utc')) != tip
                    or not earliest <= offer[0] <= features or (books is not None and quote['bookmaker'] not in books)
                    or not all(_distribution(quote, model) is not None for model in MODELS[quote['market']])):
                break
            offers.append(offer)
        else:
            picks = _decisions(offers)
            if row.get('decisions') == picks:
                selected[gid] = rank, offers, picks
    return dict(sorted(selected.items()))


def evaluate(schedule, records, days, as_of, protocol) -> dict:
    """Grade only eligible logged decisions using the latest official fixture identities."""
    started = instant(protocol['started_at'])
    window_minutes = protocol.get('quote_window_minutes', 30)
    window = timedelta(minutes=window_minutes)
    target = protocol.get('review_target_games', 300)
    books = None if 'books' not in protocol else set(protocol['books'])
    dates = sorted({day if isinstance(day, str) else day.isoformat() for day in days})
    date_set = set(dates)
    fixtures = {}
    for gid, game in schedule.items():
        tip = _stamp(game.get('tip_utc'))
        if game['game_id'] == gid and tip is not None and tip.astimezone(EASTERN).date().isoformat() in date_set:
            fixtures[gid] = game, tip
    finals = {gid: _final(game, as_of) for gid, (game, _) in fixtures.items()}
    by_cutoff = {cutoff: [] for cutoff in LEADS}
    for row in records:
        if row.get('cutoff') in by_cutoff:
            by_cutoff[row['cutoff']].append(row)
    cutoffs = {}
    for cutoff, minutes in LEADS.items():
        lead = timedelta(minutes=minutes)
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
        selected = _eligible_records(by_cutoff[cutoff], elapsed, lead, started, as_of, window, books, protocol)
        unresolved = sorted(gid for gid in elapsed if finals[gid] is None)
        resolved = sum(finals[gid] is not None for gid in selected)
        markets = _markets(selected, finals, books)
        for market, report in markets.items():
            paired = report['paired']['models'][CHALLENGERS[market]]['model']
            report['review_target_met'] = paired is not None and paired['games'] >= target
        cutoffs[cutoff] = {'eligible_games': len(elapsed), 'recorded_games': len(selected), 'resolved_games': resolved,
                           'review_target_met': all(report['review_target_met'] for report in markets.values()),
                           'excluded_games': dict(sorted(excluded.items())),
                           'missing_record_game_ids': sorted(elapsed.keys() - selected.keys()),
                           'unresolved_game_ids': unresolved, 'pending_game_ids': sorted(pending),
                           'markets': markets}
    return {'mode': 'nba_pregame_paper', 'phase': 'provisional', 'as_of_utc': as_of.isoformat(), 'days': dates,
            'protocol': {**protocol, 'quote_window_minutes': window_minutes, 'review_target_games': target,
                         'cutoffs_minutes': LEADS.copy()}, 'cutoffs': cutoffs}
