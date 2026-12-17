import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ballbuddy.ingestion.storage import encode
from ballbuddy.nba import historical_challengers as lab
from ballbuddy.nba.pregame_lab_features import build as prior_build


class HistoricalChallengerTests(unittest.TestCase):
    def test_fold_weights_are_earlier_only_and_test_games_are_paired_once(self):
        rows = []
        for year in range(2016, 2025):
            for n in range(4):
                tip = datetime(year, 11, n + 1, 23, tzinfo=UTC)
                rows.append({'game_id': f'{year}-{n}', 'season': f'{year}-{(year + 1) % 100:02d}',
                             'tip_utc': tip.isoformat(), 'cutoff': (tip - lab.LEAD).isoformat(),
                             'label_at': (tip + timedelta(days=1)).isoformat(),
                             'target': [100 + n, 102], 'features': {'rank': n}})
        rows[23]['label_at'] = rows[24]['cutoff']  # label simultaneous with first held-out cutoff
        with TemporaryDirectory() as folder:
            report, predictions = lab._evaluate(Path(folder), rows, ('2022-23', '2023-24'), lineup=False)
        first = report['folds']['2022-23']
        second = report['folds']['2023-24']
        self.assertEqual(23, first['training_games'])
        self.assertEqual(24, second['training_games'])
        self.assertEqual('2022-23', second['training_seasons'][-1])
        self.assertLess(first['last_training_label'], first['validation_first_cutoff'])
        self.assertLess(first['effective_training_games'], first['training_games'])
        self.assertEqual({r['game_id'] for r in rows[24:32]}, {r['game_id'] for r in predictions})
        self.assertEqual(8, len(predictions))
        self.assertEqual(8, report['challenger_minus_baseline']['paired_games'])
        self.assertEqual(4, sum(b['games'] for b in first['recency_six_season']['calibration']['bins']))
        reference = datetime(2024, 1, 1, tzinfo=UTC)
        tips = [{'tip_utc': (reference - timedelta(days=d)).isoformat()} for d in (30, 30 + lab.HALF_LIFE_DAYS)]
        weights = lab._recency_weights(tips, (0, 1), reference)
        self.assertAlmostEqual(2, weights[0] / weights[1])

    def test_fresh_refits_leave_next_season_out_and_reject_early_prediction(self):
        rows = []
        for year in range(2019, 2026):
            for i in range(2):
                tip = datetime(year, 11, i + 1, tzinfo=UTC)
                rows.append({'season': f'{year}-{(year + 1) % 100:02d}', 'tip_utc': tip.isoformat(),
                             'label_at': (tip + timedelta(days=1)).isoformat(),
                             'target': [100 + i, 100], 'features': {'rating': i}})
        with TemporaryDirectory() as folder:
            artifact = Path(folder)
            models = lab._refit_history(artifact, rows)
            for model in models.values():
                self.assertEqual(12, model['training_games'])
                self.assertEqual('2024-25', model['training_seasons'][-1])
            (artifact / 'manifest.json').write_bytes(encode({
                'format': 1, 'regime': lab.REGIME, 'version': artifact.name,
                'models': models, 'source_sha256': lab.shadow.source_pins(), 'files': lab.artifact_hashes(artifact),
            }))
            prediction_rows = {'fresh-game': {'features': {'rating': 0.5}}}
            with self.assertRaisesRegex(ValueError, 'not eligible'):
                lab.score_refit(artifact, prediction_rows, lab.REFIT_CUTOFF)
            forecasts = lab.score_refit(artifact, prediction_rows, lab.REFIT_CUTOFF + timedelta(days=1))
            self.assertEqual(set(lab.HISTORY_ARMS), set(forecasts['fresh-game']))
            self.assertTrue(all(0 <= p <= 1 for p in forecasts['fresh-game'].values()))

    def test_lineup_report_and_box_use_only_t30_information(self):
        tip = datetime(2024, 2, 1, 2, tzinfo=UTC)
        cutoff = tip - timedelta(minutes=30)

        def game(gid, game_tip):
            return {'game_id': gid, 'season': '2023-24', 'status': 'final', 'tip_utc': game_tip.isoformat(),
                    'home_id': 'h', 'away_id': 'a', 'home_points': 110, 'away_points': 100,
                    'neutral': False, 'final_at': None}

        def box(gid, when, minutes):
            return {'game_id': gid, 'team_id': 'h', 'player_id': 'player', 'minutes': minutes,
                    'plus_minus': 5, 'known_at': when.isoformat(), 'reconstructed': True,
                    'dnp': False, 'starter': None}

        def report(when, status, team='h', player='player'):
            return {'game_id': 'target', 'published_at': when.isoformat(), 'team_id': team,
                    'player_id': player, 'status': status}

        games = [game('previous', tip - timedelta(days=2)), game('target', tip)]
        prior = box('previous', tip - timedelta(days=1, hours=8), 29)
        same_game = box('target', tip + timedelta(hours=9), 48)
        timely = [report(cutoff - timedelta(minutes=10), 'out'), report(cutoff, 'questionable'),
                  report(cutoff, 'out', team='a', player=None)]
        future = report(cutoff + timedelta(seconds=1), 'available')
        team, rows = lab._build(games, [prior, same_game], [*timely, future])
        self.assertEqual((team, rows), lab._build(games, [prior], timely))
        old_team, old_rows = prior_build(games, [prior], timely)
        self.assertEqual(old_team, team)
        target = rows[-1]
        self.assertEqual(target['features'], {k: v for k, v in old_rows['t30'][-1]['features'].items()
                                             if k in target['features']})
        self.assertEqual(cutoff.isoformat(), target['report_published_at'])
        self.assertEqual(['linked', 'unlinked_or_unsupported'], target['report_states'])
        supported, unsupported = target['reports']
        self.assertEqual(0.5, supported[0][0])
        self.assertIsNone(unsupported)
        self.assertEqual(0.0, lab._scenarios(target['reports'], 'target')[0][0][0])
        self.assertGreater(supported[0][1], 0)

    def test_unknown_stays_missing_not_a_zero_absence(self):
        players = {'p': {'minutes': 30, 'impact': 2}}
        for listings in ([], [{'player_id': None, 'status': 'not_submitted'}],
                         [{'player_id': 'p', 'status': 'unsupported'}],
                         [{'player_id': 'p', 'status': 'out'}, {'player_id': 'p', 'status': 'probable'}],
                         [{'player_id': 'unknown', 'status': 'out'}]):
            with self.subTest(listings=listings):
                _, unknown = lab._linked_report(listings, players)
                self.assertEqual([((None,) * 4, 1)], lab._scenarios((unknown, None), 'g'))
        _, known = lab._linked_report([{'player_id': 'p', 'status': 'available'}], players)
        self.assertEqual([((0.0, 0.0, None, None), 1)], lab._scenarios((known, None), 'g'))

    def test_average_probabilities_not_features_or_unweighted_scenarios(self):
        rows = [{'game_id': 'g', 'reports': (((0.1, 34, 0.3), (1.0, 12, -0.2)), None)},
                {'game_id': 'u', 'reports': (None, None)}]
        x, weights, counts = lab._expanded(np.asarray([[2.], [3.]]), rows, [0, 1])
        p = np.where(np.isnan(x[:, 1]), 0.7, np.where(x[:, 1] >= 40, 0.2, 0.8))
        np.testing.assert_allclose([0.74, 0.7], lab._average(p, weights, counts))
        self.assertTrue(np.isnan(x[:, -2:]).all())
        self.assertEqual((12, 46, 0), tuple(np.nan_to_num(x[:, 1])))

    def test_large_scenario_set_is_bounded_deterministic_and_preserves_marginals(self):
        reports = (tuple((0.1, float(2 ** i), 0.0) for i in range(7)), None)
        states = lab._scenarios(reports, 'g')
        self.assertEqual(states, lab._scenarios(reports, 'g'))
        self.assertLess(len(states), 2 ** 7)
        for i in range(7):
            marginal = sum(weight for state, weight in states if int(state[0]) & (1 << i))
            self.assertAlmostEqual(0.1, marginal)
