import unittest
from datetime import UTC, datetime, timedelta
from math import log

from ballbuddy.nba.paper_report import decisions, evaluate


class PaperReportTests(unittest.TestCase):
    def test_paper_settlement_uses_logged_line_and_pairs_latest_reference(self):
        tip = datetime(2026, 1, 3, 20, tzinfo=UTC)
        as_of = tip + timedelta(hours=3)
        schedule = {
            gid: {'game_id': gid, 'home_id': 'home', 'away_id': 'away', 'status': 'final',
                  'tip_utc': tip.isoformat(), 'home_points': 111, 'away_points': 109,
                  'received_at': (as_of + timedelta(minutes=delay)).isoformat()}
            for gid, delay in [('resolved', 0), ('future_final', 1)]
        }

        def record(gid, cutoff, *offers, issued_offset=-1):
            deadline = tip - timedelta(minutes={'day_ahead': 1440, 't30': 30}[cutoff])
            quotes = [
                {'game_id': gid, 'tip_utc': tip.isoformat(), 'source': 'sportsbookreview', 'origin': 'paper',
                 'bookmaker': book, 'market': 'total', 'line': line,
                 'received_at': (deadline + timedelta(minutes=offset)).isoformat(),
                 'prices_american': {'over': price, 'under': -110},
                 'models': dict.fromkeys(('bayesian', 'xgb-totals', 'pregame-ensemble'),
                                         dict(zip(('over', 'under', 'push'), probs)))}
                for book, line, price, offset, probs in offers
            ]
            return {'game_id': gid, 'home_id': 'home', 'away_id': 'away', 'tip_utc': tip.isoformat(),
                    'cutoff': cutoff, 'cutoff_at': deadline.isoformat(), 'schedule_sha256': 'fixture-receipt',
                    'model_version': 'season-v1', 'manifest_sha256': 'fixture-manifest',
                    'issued_at': (deadline + timedelta(minutes=issued_offset)).isoformat(),
                    'feature_cutoff': (deadline + timedelta(minutes=issued_offset - 1)).isoformat(),
                    'quotes': quotes, 'decisions': decisions(quotes)}

        exact = ('draftkings', 220, 150, -6, (0.50, 0.20, 0.30))
        reference = ('fanduel', 218, -110, -3, (0.55, 0.30, 0.15))
        late = ('fanduel', 218, 500, 1, (0.55, 0.30, 0.15))
        records = [record('resolved', 't30', exact, reference),
                   record('resolved', 't30', late, issued_offset=2),
                   record('resolved', 't30', late, issued_offset=0),
                   record('future_final', 't30', exact),
                   record('resolved', 'day_ahead', reference)]
        protocol = {'started_at': (tip - timedelta(days=2)).isoformat(), 'model_version': 'season-v1',
                    'manifest_sha256': 'fixture-manifest', 'books': ['draftkings', 'fanduel']}
        cutoffs = evaluate(schedule, iter(records), [tip.date()], as_of, protocol)['cutoffs']
        t30 = cutoffs['t30']['markets']['total']
        paper = t30['paper']
        resolved = next(bet for bet in paper['bets'] if bet['game_id'] == 'resolved')
        self.assertEqual(('draftkings', 220, 150, 'push'),
                         (resolved['bookmaker'], resolved['line'], resolved['price_american'], resolved['result']))
        self.assertEqual((1, 0, 0, 1),
                         (paper['settled_stake_units'], paper['profit_units'], paper['roi'], paper['unresolved']))
        self.assertEqual(['future_final'], cutoffs['t30']['unresolved_game_ids'])
        self.assertAlmostEqual(100 / 110, cutoffs['day_ahead']['markets']['total']['paper']['roi'])
        self.assertIsNone(cutoffs['t30']['markets']['moneyline']['paper']['roi'])

        scores = t30['paired']['models']['xgb-totals']
        self.assertEqual(1, scores['model']['games'])
        self.assertAlmostEqual(-log(0.55 / 0.85), scores['model']['log_loss'])
        self.assertAlmostEqual(-log(0.5), scores['book_no_vig']['log_loss'])
        self.assertAlmostEqual(-log(0.55), scores['model_three_way']['log_loss'])
        pushes = t30['by_book']['draftkings']
        self.assertEqual(1, pushes['pushes'])
        self.assertIsNone(pushes['models']['xgb-totals']['book_no_vig'])
        self.assertAlmostEqual(-log(0.30), pushes['models']['xgb-totals']['model_three_way']['log_loss'])
