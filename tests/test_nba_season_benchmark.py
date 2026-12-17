import unittest
from datetime import UTC, datetime, timedelta

from scripts import nba_season_benchmark as bench
from scripts.nba_season_features import SEASONS, build_rows


class SeasonBenchmarkTests(unittest.TestCase):
    def test_replay_honors_delayed_final_and_keeps_offseason_out_of_rest(self):
        first = datetime(2024, 4, 1, 22, tzinfo=UTC)
        opener = first + timedelta(days=191)

        def game(gid, season, tip, points=120, final=None):
            return dict(game_id=gid, season=season, league='nba', status='final', tip_utc=tip.isoformat(),
                        home_id='H', away_id='A', home_points=points, away_points=105,
                        final_at=final.isoformat() if final else None, received_at='2026-10-25T12:00:00Z')

        old = game('old', '2023-24', first)
        one = game('one', '2024-25', opener, 130, opener + timedelta(days=1, hours=2))
        two = game('two', '2024-25', opener + timedelta(days=1), 110)
        three = game('three', '2024-25', opener + timedelta(days=2))
        _, a, b, c = build_rows([three, two, old, one], {})
        self.assertIsNone(a['features']['home_rest_days'])
        self.assertEqual(0, a['features']['home_season_games'])
        self.assertNotEqual(115, a['features']['bayes_home'])  # The previous season still informs the rating.
        self.assertEqual(2, b['season_game_number']['home'])
        self.assertEqual(0, b['features']['home_season_games'])  # Previous tip, but result not yet eligible.
        self.assertEqual(1, c['features']['home_rest_days'])
        self.assertEqual(2, c['features']['home_season_games'])
        self.assertEqual(120, c['features']['home_season_ppg'])
        for target in (a, b, c):
            self.assertLess(target['cutoff'], target['tip_utc'])
        with self.assertRaisesRegex(ValueError, 'Protected holdout'):
            build_rows([game('holdout', '2026-27', datetime(2026, 10, 26, tzinfo=UTC))], {})

    def test_folds_do_not_fit_delayed_labels_or_warmup_and_pool_when_thin(self):
        rows = []
        for season in SEASONS:
            records = [dict(season=season, cutoff=f'{season[:4]}-10-20', label_at=f'{season[:4]}-10-21',
                            features={'bayes_home': 109, 'bayes_away': 100}, score=[0, 0], target=[110, 100],
                            season_game_number={'home': 10, 'away': 11}, game_id=season, bucket='pregame')]
            if season == SEASONS[1]:
                records.append({**records[0], 'label_at': '2023-10-20', 'game_id': 'late'})
            rows.extend(records)
        fold_runs = list(bench.folds(rows))
        self.assertEqual(3, len(fold_runs))
        train, cal, test = fold_runs[0]
        self.assertEqual([SEASONS[1]], [r['game_id'] for r in train])
        self.assertEqual([SEASONS[2]], [r['game_id'] for r in test])
        reference, opening, n = bench.residual_pools(cal)
        self.assertEqual(1, n)
        self.assertIs(reference, opening)
        self.assertFalse(bench.opening({'season_game_number': {'home': 11, 'away': 11}}))

    def test_thirty_one_matched_opening_lines_do_not_train_totals(self):
        priced = dict(total_line=210.5, target=[110, 100], date='2025-10-26')
        selected, probabilities, report = bench.totals_challenger([priced] * 31, [priced] * 31, [])
        self.assertEqual(31, len(selected))
        self.assertIsNone(probabilities)
        self.assertEqual('insufficient_matched_line_support', report['status'])
