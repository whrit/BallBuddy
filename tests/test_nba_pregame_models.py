import gzip
import json
import unittest
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.nba import pregame
from ballbuddy.nba.__main__ import _predict, _train


def _rows():
    at = datetime(2022, 10, 1, tzinfo=UTC)
    history = pregame.shadow.replay([], {}, at)
    rows = []
    for season in pregame.SEASONS[1:]:
        for i in range(9):
            tip = datetime(int(season[:4]), 11, i + 1, tzinfo=UTC)
            target = [(110, 100), (107, 113), (125, 105)][i % 3]
            row = dict(game_id=f'{season}-{i}', season=season, tip_utc=tip.isoformat(),
                       cutoff=(tip - timedelta(minutes=30)).isoformat(), label_at=(tip + timedelta(hours=8)).isoformat(),
                       home_id='H', away_id='A', target=target, score=[0, 0], bucket='pregame', total_line=220)
            game = pregame.shadow.game_record(row, (0, 0))
            features = pregame.pregame_features(history, game, season)
            features.update(bayes_home=target[0] - 3, bayes_away=target[1] + 2)
            rows.append({**row, 'features': features})
    return rows


class PregameModelsTest(unittest.TestCase):
    def test_held_out_labels_cannot_change_the_fitted_blend(self):
        rows = _rows()
        with TemporaryDirectory() as tmp, patch.multiple(pregame.bench, TOTAL_MIN_TRAIN=1, TOTAL_MIN_PER_CLASS=1):
            root = Path(tmp)
            source = root / 'features.json.gz'
            args = Namespace(features=source, regime='pregame', version='original', model=['pregame-ensemble'], tune_xgb=False)
            source.write_bytes(gzip.compress(json.dumps(rows).encode()))
            first = _train(root / args.version, pregame, args)
            for row in rows:
                if row['season'] == pregame.SEASONS[-1]:
                    row['target'] = [170, 130]
            args.version = 'different-holdout'
            source.write_bytes(gzip.compress(json.dumps(rows).encode()))
            other = _train(root / args.version, pregame, args)
            blend = 'pregame-ensemble'
            self.assertEqual(first['files'], other['files'])
            self.assertNotEqual(first['metrics'][blend]['total'], other['metrics'][blend]['total'])
            (root / args.version / 'bayesian.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                _predict(root / args.version, pregame, args)

    def test_tuning_keeps_whole_slates_and_ignores_unavailable_and_held_out_labels(self):
        rows = _rows()
        validation = [r for r in rows if r['season'] == '2023-24']
        first, middle = validation[0], validation[2]
        self.assertEqual('2022-23', rows[8]['season'])
        rows[8]['label_at'] = first['cutoff']
        same_slate = {**middle, 'game_id': 'same-slate'}
        for key in ('tip_utc', 'cutoff', 'label_at'):
            same_slate[key] = (datetime.fromisoformat(middle[key]) + timedelta(hours=1)).isoformat()
        rows.append(same_slate)
        with TemporaryDirectory() as tmp, patch.multiple(pregame.bench, TOTAL_MIN_TRAIN=1, TOTAL_MIN_PER_CLASS=1):
            root = Path(tmp)
            source = root / 'features.json.gz'
            args = Namespace(features=source, regime='pregame', version='tuned', model=['pregame-ensemble'], tune_xgb=True)
            source.write_bytes(gzip.compress(json.dumps(rows).encode()))
            first_fit = _train(root / args.version, pregame, args)
            for row in rows:
                if row['season'] in ('2024-25', '2025-26'):
                    row['target'] = [170, 130]
            source.write_bytes(gzip.compress(json.dumps(rows).encode()))
            args.version = 'changed-later-labels'
            second_fit = _train(root / args.version, pregame, args)
        self.assertEqual(first_fit['tuning'], second_fit['tuning'])
        self.assertEqual(set(first_fit['tuning']), {'xgb-moneyline', 'xgb-totals'})
        for result in first_fit['tuning'].values():
            self.assertEqual(len(result['trials']), 12)
            self.assertEqual(result['folds'][0]['training_games'], 8)
            self.assertEqual([f['validation_games'] for f in result['folds']], [4, 3, 3])
            self.assertTrue(all(f['training_last_label'] < f['validation_first_cutoff'] for f in result['folds']))
        for name in ('xgb-moneyline.ubj', 'xgb-totals.ubj'):
            self.assertEqual(first_fit['files'][name], second_fit['files'][name])
