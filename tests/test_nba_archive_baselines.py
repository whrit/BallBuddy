import json
import unittest
from datetime import UTC, datetime, timedelta

from scripts import nba_archive_baselines as baselines


class ArchiveBaselineTests(unittest.TestCase):
    def test_whole_date_folds_and_synthetic_paired_totals(self):
        first = datetime(2025, 1, 1, 20, tzinfo=UTC)
        rows = []
        for i in range(25):
            for j in range(3):
                tip = first + timedelta(days=i, minutes=j)
                rows.append(dict(feature_family='lagged_team', game_id=f'{i}-{j}', tip_utc=tip.isoformat(),
                    feature_cutoff_utc=(tip - timedelta(hours=1)).isoformat(), total_line=210 if j == 1 else 210.5,
                    features_json=json.dumps({'rating': i / 25, 'offense': None if j == 1 else 10 + j}),
                    home_points=100 + 5 * j + int(j == 1), away_points=105 - int(j == 1)))
        with self.assertRaisesRegex(ValueError, 'Protected holdout'):
            baselines.prepare([*rows, {**rows[0], 'tip_utc': '2026-10-26T00:00:00Z'}], 'lagged_team')
        split, names = baselines.prepare(rows, 'lagged_team')
        train, cal, test = split
        self.assertLess(train[-1]['label_at'], cal[0]['cutoff'])
        self.assertLess(cal[-1]['label_at'], test[0]['cutoff'])
        metrics, _ = baselines.train_compare(split, names)
        self.assertEqual(15, metrics['matched_totals_games'])
        self.assertLess(metrics['projected_total_mae'], 4)
        self.assertLess(metrics['line_aware_totals']['log_loss'], 1.2)
