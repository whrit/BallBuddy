"""Review the fixed prospective NBA moneyline cohort using existing capture ledgers."""

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from statistics import mean

from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode
from ballbuddy.markets.pricing import no_vig
from scripts.nba_holdout_evaluate import final_clock, instant, score_tuple
from scripts.nba_pregame_forecast import MODEL, ROOT, STATE, clock, current_schedule

START = datetime(2026, 12, 12, tzinfo=UTC)
END = datetime(2027, 1, 12, tzinfo=UTC)
REVIEW_AT = END + timedelta(days=2)
LEAD = timedelta(minutes=30)
CALIBRATION_SHA = '3369edede81b42bc5acb3a16f5380586f1f4c5055ff0b8994ef422ae7613f30a'
OUTPUT = ROOT / 'data/nba-moneyline-prospective/review.json'
PROTOCOL = {
    'scheduled_tip_start_inclusive': START.isoformat(), 'scheduled_tip_end_exclusive': END.isoformat(),
    'review_at_utc': REVIEW_AT.isoformat(), 'cutoff_minutes_before_scheduled_tip': LEAD // timedelta(minutes=1),
    'model': MODEL, 'calibration_sha': CALIBRATION_SHA,
    'book': 'Latest complete SBR moneyline by local receipt; alphabetical bookmaker breaks receipt ties.',
    'metrics': 'Paired binary log loss (outcome probability floored at 1e-6) and Brier; delta is Bayesian minus book.',
}


def latest_forecasts(state, fixtures):
    selected = {}
    for path in sorted((state / 'predictions').glob('*.json')):
        gid = path.name.split('-', 1)[0]
        if gid not in fixtures:
            continue
        game, tip, cutoff = fixtures[gid]
        row = json.loads(path.read_bytes())
        if (row['game_id'] != gid or row['model'] != MODEL or row['calibration_sha'] != CALIBRATION_SHA
                or instant(row['tip_utc']) != tip or (row['home_id'], row['away_id']) != (game['home_id'], game['away_id'])):
            continue
        issued = instant(row['issued_at'])
        if not instant(row['feature_cutoff']) <= issued <= cutoff:
            continue
        if not 0 <= row['home_win'] <= 1:
            raise ValueError(f'Invalid home-win probability in {path.name}')
        if gid not in selected or issued > selected[gid][0]:
            selected[gid] = issued, {'issued_at': row['issued_at'], 'file': path.name, 'home_win': row['home_win']}
    return selected


def latest_quotes(state, fixtures):
    selected = {}
    for path in sorted((state / 'quotes').glob('????-??-??-*.json')):
        report = json.loads(path.read_bytes())
        if report.get('source') != 'sportsbookreview':
            continue
        receipts = {instant(r['received_at']) for r in report['responses']
                    if r['market'] == 'moneyline' and r['http_status'] == 200}
        for row in report['quotes']:
            gid = row['game_id']
            if gid not in fixtures or row['market'] != 'moneyline' or row['source'] != 'sportsbookreview':
                continue
            _, tip, cutoff = fixtures[gid]
            receipt = instant(row['received_at'])
            if receipt is None or receipt > cutoff or receipt not in receipts or instant(row['tip_utc']) != tip:
                continue
            book = row['bookmaker']
            if not isinstance(book, str) or not book.strip() or book.lower() == 'consensus':
                continue
            prices = row['prices_american']
            decimals = [_american(prices.get(side)) for side in ('home', 'away')]
            if None in decimals:
                continue
            previous = selected.get(gid)
            if previous is None or receipt > previous[0] or (receipt == previous[0] and book < previous[1]['bookmaker']):
                selected[gid] = receipt, {'received_at': row['received_at'], 'file': path.name, 'bookmaker': book,
                                          'prices_american': prices, 'home_no_vig': no_vig(decimals)[0]}
    return selected


def evaluate(state, schedule, schedule_sha):
    fixtures, excluded = {}, {}
    for gid, game in schedule.items():
        tip = instant(game['tip_utc'])
        if not START <= tip < END:
            continue
        cutoff = tip - LEAD
        actual = instant(game.get('actual_tip'))
        if game['status'] in {'cancelled', 'postponed'}:
            excluded[gid] = game['status']
        elif actual is not None and actual <= cutoff:
            excluded[gid] = 'actual_tip_at_or_before_cutoff'
        else:
            fixtures[gid] = game, tip, cutoff
    forecasts, quotes = latest_forecasts(state, fixtures), latest_quotes(state, fixtures)
    missing = {'forecast': [], 'moneyline_pair': [], 'official_final': []}
    games, scored = [], []
    for gid, (game, tip, cutoff) in sorted(fixtures.items(), key=lambda item: (item[1][1], item[0])):
        forecast, quote = forecasts.get(gid), quotes.get(gid)
        final = score_tuple(game) if game['status'] == 'final' and final_clock(game) <= REVIEW_AT else None
        for key, value in (('forecast', forecast), ('moneyline_pair', quote), ('official_final', final)):
            if value is None:
                missing[key].append(gid)
        games.append({'game_id': gid, 'home_id': game['home_id'], 'away_id': game['away_id'], 'tip_utc': tip.isoformat(),
                      'cutoff': cutoff.isoformat(), 'forecast': forecast[1] if forecast else None,
                      'quote': quote[1] if quote else None, 'final_score': final})
        if final and forecast and quote:
            scored.append((final[0] > final[1], forecast[1]['home_win'], quote[1]['home_no_vig']))

    def metrics(column):
        return {'log_loss': mean(-math.log(max(1e-6, row[column] if row[0] else 1 - row[column])) for row in scored),
                'brier': mean((row[column] - row[0]) ** 2 for row in scored)}

    bayes, book = (metrics(1), metrics(2)) if scored else (None, None)
    return {'protocol': PROTOCOL, 'schedule_sha256': schedule_sha, 'eligible_games': len(fixtures), 'paired_games': len(scored),
            'missing_counts': {key: len(ids) for key, ids in missing.items()}, 'missing_game_ids': missing,
            'excluded_games': excluded, 'bayesian': bayes, 'book_no_vig': book,
            'bayesian_minus_book': {k: bayes[k] - book[k] for k in bayes} if scored else None, 'games': games}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', action='store_true', help='seal the paired review after the protocol review time')
    args = parser.parse_args()
    if not args.review:
        print(json.dumps(PROTOCOL, indent=2))
        return
    if clock() < REVIEW_AT:
        parser.error(f'Review locked until {REVIEW_AT.isoformat()}')
    if not OUTPUT.exists():
        schedule, digest = current_schedule(CloudflareStore(), REVIEW_AT)
        _atomic_write(OUTPUT, encode(evaluate(STATE, schedule, digest)), create_only=True)
    result = json.loads(OUTPUT.read_bytes())
    print(json.dumps({k: v for k, v in result.items() if k != 'games'}, indent=2))


if __name__ == '__main__':
    main()
