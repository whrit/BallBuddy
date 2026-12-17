import unittest
from datetime import UTC, datetime, timedelta
from math import log

from ballbuddy.nba.pregame_shadow_report import evaluate


TIP = datetime(2026, 1, 3, 20, tzinfo=UTC)
DEADLINE = TIP - timedelta(minutes=30)
AS_OF = TIP + timedelta(hours=3)
BASELINE = 'season-v1'
CHALLENGER = 'season-v2-tuned'
PROTOCOL = {
    'started_at': (DEADLINE - timedelta(minutes=5)).isoformat(),
    'baseline_started_at': (TIP - timedelta(days=2)).isoformat(),
    'baseline_version': BASELINE, 'baseline_manifest_sha256': 'baseline-pin',
    'challenger_version': CHALLENGER, 'challenger_manifest_sha256': 'challenger-pin',
    'books': ['draftkings', 'fanduel'], 'quote_window_minutes': 30, 'review_target_games': 1,
}


def clock(offset):
    return (DEADLINE + timedelta(minutes=offset)).isoformat()


def fixture(gid, **overrides):
    return {'game_id': gid, 'home_id': 'home', 'away_id': 'away', 'tip_utc': TIP.isoformat(),
            'status': 'final', 'home_points': 111, 'away_points': 109,
            'received_at': AS_OF.isoformat(), **overrides}


def total(book, line, offset, price, baseline, challenger):
    return ('total', book, line, offset, price, dict(zip(('over', 'under', 'push'), baseline)),
            dict(zip(('over', 'under', 'push'), challenger)))


def pair(gid, *offers, issued=-3, shadow_issued=-2):
    quotes, probabilities = [], []
    for market, book, line, offset, price, baseline, challenger in offers:
        model, first, second = ('xgb-totals', 'over', 'under') if market == 'total' else (
            'pregame-ensemble', 'home', 'away')
        quotes.append({'game_id': gid, 'tip_utc': TIP.isoformat(), 'source': 'sportsbookreview',
                       'origin': 'paper', 'market': market, 'bookmaker': book, 'line': line,
                       'received_at': clock(offset), 'prices_american': {first: price, second: -110},
                       'models': {model: baseline}})
        probabilities.append(challenger)
    return ({'game_id': gid, 'home_id': 'home', 'away_id': 'away', 'tip_utc': TIP.isoformat(),
             'cutoff': 't30', 'cutoff_at': DEADLINE.isoformat(), 'schedule_sha256': 'fixture-receipt',
             'model_version': BASELINE, 'manifest_sha256': 'baseline-pin',
             'issued_at': clock(issued), 'feature_cutoff': clock(issued - 1), 'quotes': quotes},
            {'game_id': gid, 'issued_at': clock(shadow_issued), 'probabilities': probabilities})


def t30(schedule, pairs, as_of=AS_OF, protocol=PROTOCOL):
    return evaluate(schedule, iter(pairs), [TIP.date()], as_of, protocol)['cutoffs']['t30']


class PregameShadowReportTests(unittest.TestCase):
    def test_same_reference_line_and_prices_with_separate_paper_decisions(self):
        exact = total('draftkings', 220, -7, 150, (.50, .20, .30), (.20, .55, .25))
        latest = total('fanduel', 218, -6, -110, (.55, .30, .15), (.80, .15, .05))
        moneyline = ('moneyline', 'fanduel', None, -6, -110, {'home': .6, 'away': .4},
                     {'home': .4, 'away': .6})
        report = t30({'g': fixture('g')}, [pair('g', latest, moneyline, exact)])
        totals = report['markets']['total']
        paired = totals['paired']
        self.assertEqual((1, 1, 0), (report['recorded_games'], paired['resolved_games'], paired['pushes']))
        base, tuned = (paired['models'][version] for version in (BASELINE, CHALLENGER))
        self.assertAlmostEqual(-log(.55 / .85), base['model']['log_loss'])
        self.assertAlmostEqual(-log(.80 / .95), tuned['model']['log_loss'])
        self.assertAlmostEqual(-log(.50), base['book_no_vig']['log_loss'])
        self.assertEqual(base['book_no_vig'], tuned['book_no_vig'])
        self.assertAlmostEqual(log(.55 / .85) - log(.80 / .95),
                               paired['challenger_minus_baseline']['model']['log_loss'])
        self.assertAlmostEqual(log(.55) - log(.80),
                               paired['challenger_minus_baseline']['model_three_way']['log_loss'])
        exact_line = totals['by_book']['draftkings']
        self.assertEqual(1, exact_line['pushes'])
        self.assertIsNone(exact_line['challenger_minus_baseline']['model'])
        self.assertAlmostEqual(-log(.25), exact_line['models'][CHALLENGER]['model_three_way']['log_loss'])
        base_paper, tuned_paper = (totals['paper'][version] for version in (BASELINE, CHALLENGER))
        self.assertEqual([(220, 150, 'push')],
                         [(bet['line'], bet['price_american'], bet['result']) for bet in base_paper['bets']])
        self.assertEqual((1, 0), (base_paper['settled_stake_units'], base_paper['profit_units']))
        self.assertEqual([(218, -110, 'win')],
                         [(bet['line'], bet['price_american'], bet['result']) for bet in tuned_paper['bets']])
        self.assertAlmostEqual(100 / 110, tuned_paper['roi'])
        sides = report['markets']['moneyline']
        self.assertEqual(['home', 'away'], [sides['paper'][version]['bets'][0]['side']
                                           for version in (BASELINE, CHALLENGER)])
        self.assertTrue(report['review_target_met'])

    def test_selects_latest_joint_snapshot_and_breaks_reference_ties_by_book(self):
        over = (.7, .3, 0)
        under = (.3, .7, 0)
        older = pair('g', total('fanduel', 219.5, -7, 120, over, under), issued=-4, shadow_issued=0)
        valid = pair('g', total('fanduel', 221.5, -5, 120, over, under),
                     total('draftkings', 218.5, -5, 120, over, under))
        offer = total('fanduel', 230.5, -4, 200, over, under)
        mismatched = pair('g', offer, issued=-2, shadow_issued=-1)
        mismatched[1]['probabilities'].append({'over': .3, 'under': .7, 'push': 0})
        late = pair('g', offer, issued=-1, shadow_issued=1)
        premature = pair('g', offer, issued=-1, shadow_issued=-2)
        after_features = pair('g', total('fanduel', 230.5, -1, 200, over, under), issued=-1, shadow_issued=0)
        missing = pair('missing', offer, issued=-1, shadow_issued=1)
        report = t30({gid: fixture(gid) for gid in ('g', 'missing')},
                     [late, mismatched, older, premature, valid, after_features, missing])
        self.assertEqual((2, 1, 1), (report['eligible_games'], report['recorded_games'], report['missing_record_games']))
        self.assertEqual(['missing'], report['missing_record_game_ids'])
        paired = report['markets']['total']['paired']
        self.assertEqual(1, paired['models'][BASELINE]['model']['games'])
        self.assertAlmostEqual(-log(.7), paired['models'][BASELINE]['model']['log_loss'])
        self.assertAlmostEqual(-log(.3), paired['models'][CHALLENGER]['model']['log_loss'])

    def test_rejects_conflicting_fixtures_pins_and_pre_protocol_clocks(self):
        offer = total('fanduel', 218.5, -6, -110, (.6, .4, 0), (.4, .6, 0))
        for side, changes in (
            (0, {'home_id': 'old-home'}), (0, {'tip_utc': clock(31)}),
            (0, {'cutoff_at': clock(-1)}), (0, {'manifest_sha256': 'new-pin'}),
            (0, {'issued_at': clock(-6), 'feature_cutoff': clock(-6)}),
            (1, {'game_id': 'other'}),
        ):
            with self.subTest(changes=changes):
                record = pair('g', offer)
                record[side].update(changes)
                self.assertEqual(['g'], t30({'g': fixture('g')}, [record])['missing_record_game_ids'])
        protocol = {**PROTOCOL, 'baseline_started_at': clock(-5)}
        report = t30({'g': fixture('g')}, [pair('g', offer)], protocol=protocol)
        self.assertEqual(['g'], report['missing_record_game_ids'])

    def test_final_is_gated_by_actual_receipt_and_cutoff_by_as_of(self):
        final = fixture('g', final_at=(AS_OF - timedelta(minutes=4)).isoformat(),
                        known_at=(AS_OF - timedelta(minutes=3)).isoformat(),
                        received_at=(AS_OF + timedelta(seconds=1)).isoformat())
        offer = total('fanduel', 219.5, -7, 130, (.7, .3, 0), (.3, .7, 0))
        records = [pair('g', offer)]
        before_cutoff = t30({'g': final}, records, DEADLINE - timedelta(seconds=1))
        self.assertEqual((0, 1), (before_cutoff['eligible_games'], before_cutoff['pending_games']))
        self.assertEqual(['g'], before_cutoff['pending_game_ids'])
        still_pending = t30({'g': final}, records)
        self.assertEqual(['g'], still_pending['unresolved_game_ids'])
        totals = still_pending['markets']['total']
        self.assertEqual((1, 1, 0), (totals['eligible_games'], totals['pending_games'], totals['paired']['resolved_games']))
        self.assertEqual([1, 1], [totals['paper'][version]['unresolved'] for version in (BASELINE, CHALLENGER)])
        resolved = t30({'g': final}, records, AS_OF + timedelta(seconds=1))['markets']['total']
        self.assertEqual((0, 1), (resolved['pending_games'], resolved['paired']['resolved_games']))
        self.assertEqual([1, 0], [resolved['paper'][version]['wins'] for version in (BASELINE, CHALLENGER)])
