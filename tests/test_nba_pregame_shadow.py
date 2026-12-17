import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.ingestion.storage import encode
from ballbuddy.nba import paper, pregame_shadow as shadow


class ShadowCollectionTests(unittest.TestCase):
    def test_scores_exact_baseline_lines_without_mutating_or_backfilling(self):
        before = datetime(2026, 12, 12, 23, tzinfo=UTC)
        deadline = before + timedelta(minutes=5)
        game = {'game_id': 'g', 'status': 'scheduled', 'tip_utc': (deadline + paper.CUTOFFS['t30']).isoformat(),
                'home_id': 'H', 'away_id': 'A'}
        model = shadow.VERSION
        protocol = {'started_at': before.isoformat(), 'quote_window_minutes': 30, 'baseline_version': paper.VERSION,
                    'baseline_manifest_sha256': 'base', 'challenger_manifest_sha256': 'tuned'}
        row = {**game, 'cutoff': 't30', 'cutoff_at': deadline.isoformat(), 'schedule_sha256': 'schedule',
               'feature_cutoff': before.isoformat(), 'issued_at': before.isoformat(), 'model_version': paper.VERSION,
               'manifest_sha256': 'base', 'quotes': [{'market': 'total', 'line': 220}, {'market': 'total', 'line': 220.5}]}
        whole = {'over': .45, 'under': .45, 'push': .10}
        half = {'over': .4, 'under': .6, 'push': 0}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / paper.STATE / 'decisions'
            source.mkdir(parents=True)
            state = root / shadow.STATE
            path = root / model
            original = encode([row])
            first = source / (before.strftime(shadow.BATCH_FORMAT) + '.json')
            first.write_bytes(original)

            def score(_path, _manifest, schedule, fixtures, lines, feature_cutoff, **_):
                self.assertEqual(list(lines), [('g', 220), ('g', 220.5)])
                self.assertEqual(schedule, fixtures)
                self.assertEqual(feature_cutoff, before)
                return {}, {('g', 220): {'xgb-totals': whole}, ('g', 220.5): {'xgb-totals': half}}

            with patch.object(shadow, '_protocol', return_value=(path, protocol)), \
                 patch.object(shadow, 'read_manifest', return_value={}), \
                 patch.object(shadow, 'file_sha', return_value='tuned'), \
                 patch.object(shadow, 'current_schedule', return_value=({'g': game}, 'schedule')) as load, \
                 patch.object(shadow.pregame, 'score_slate', side_effect=score):
                at = before + timedelta(minutes=1)
                self.assertEqual(shadow.tick(root, state, None, now=lambda: at)['recorded'], 1)
                load.assert_called_once_with(None, before)
                baseline, companion = next(shadow._join(source, state / 'predictions', protocol))
                self.assertEqual(baseline, row)
                self.assertEqual(companion['probabilities'], [whole, half])
                self.assertEqual(first.read_bytes(), original)
                second = source / (at.strftime(shadow.BATCH_FORMAT) + '.json')
                second.write_bytes(encode([{**row, 'issued_at': at.isoformat(), 'feature_cutoff': at.isoformat()}]))
                load.return_value = ({'g': game}, 'different-schedule')
                missed = shadow.tick(root, state, None, now=lambda: at + timedelta(seconds=1))
                self.assertEqual((0, 1), (missed['recorded'], missed['mismatched_schedule_batches']))
                self.assertEqual(shadow.tick(root, state, None, now=lambda: deadline)['recorded'], 0)
                self.assertEqual(len(list((state / 'predictions').glob('*.json'))), 1)
                first.write_bytes(original + b'\n')
                with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                    next(shadow._join(source, state / 'predictions', protocol))
