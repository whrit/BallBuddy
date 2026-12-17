import json
import unittest
from datetime import UTC, datetime, timedelta

from scripts import nba_archive_baselines as baselines
from scripts import nba_archive_score_compare as score_compare


class ArchiveScoreComparisonTests(unittest.TestCase):
    def test_reproduces_saved_scores_and_compares_the_same_games(self):
        first = datetime(2025, 1, 1, 20, tzinfo=UTC)
        rows = []
        for i in range(25):
            for j in range(3):
                tip = first + timedelta(days=i, minutes=j)
                rows.append(dict(feature_family='ballbuddy', game_id=f'{i}-{j}', tip_utc=tip.isoformat(),
                    feature_cutoff_utc=(tip - timedelta(hours=1)).isoformat(), total_line=210 if j == 1 else 210.5,
                    home_id='H', away_id='A', home_points=100 + 5 * j + int(j == 1), away_points=105 - int(j == 1),
                    features_json=json.dumps({'bayes_home': 105 + 2 * j, 'bayes_away': 106, 'margin': 2 * j - 1})))
        split, names = baselines.prepare(rows, 'ballbuddy')
        old_metrics, old_model = baselines.train_compare(split, names)
        prior = {**old_model, 'provenance': {'metrics': old_metrics}}
        report, _, predictions = score_compare.compare(split, names, prior)
        for arm in ('saved_linear', 'bayesian', 'ridge'):
            self.assertEqual([r['game_id'] for r in split[2]], [r['game_id'] for r in predictions[arm]])
            self.assertEqual(15, report[arm]['matched_totals_games'])
            self.assertEqual(0, predictions[arm][0]['under_push_over'][1])
        self.assertAlmostEqual(old_metrics['projected_total_mae'], report['saved_linear']['projected_total_mae'])
        self.assertLess(report['ridge']['projected_total_mae'], report['bayesian']['projected_total_mae'])
        prior['provenance']['metrics']['projected_total_mae'] += 1
        with self.assertRaisesRegex(ValueError, 'does not reproduce'):
            score_compare.compare(split, names, prior)
