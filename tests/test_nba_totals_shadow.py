import json
import math
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts import nba_totals_shadow as shadow


class TotalsShadowTests(unittest.TestCase):
    def test_receipt_locked_forecast_and_review_on_same_line(self):
        tip = shadow.START + timedelta(hours=2)
        deadline = tip - shadow.LEAD
        at = deadline - timedelta(minutes=5)
        gid = '0022600001'
        game = dict(game_id=gid, tip_utc=tip.isoformat(), season='2026-27', status='scheduled', home_id='H', away_id='A')
        received = (at - timedelta(minutes=10)).isoformat()
        valid = dict(game_id=gid, tip_utc=tip.isoformat(), source='sportsbookreview', market='total', bookmaker='alpha',
                     line=220.5, received_at=received, prices_american={'under': -110, 'over': -110})
        prices = [dict(valid, bookmaker='zeta'), valid, dict(valid, bookmaker='aardvark', line=245.5)]
        kept = prices[:2]
        filename = '2026-12-11-capture.json'
        baseline = {**game, 'issued_at': (at - timedelta(minutes=8)).isoformat(), 'feature_cutoff': (at - timedelta(minutes=9)).isoformat(),
                    'model': shadow.MODEL, 'calibration_sha': shadow.CALIBRATION_SHA, 'inputs': {'schedule_sha': 'official'},
                    'sportsbook_comparisons': [dict(p, receipt_file=filename, model_push=0, comparison={
                        'under': {'model_probability': 0.4}, 'over': {'model_probability': 0.6}}) for p in prices]}
        model = SimpleNamespace(predict_proba=lambda x: np.array([[0.63, 0.10, 0.27]]) if x[0, -1] == 220.5 else np.array([[0.3, 0.1, 0.6]]))
        pregame = shadow.features.pregame_features(shadow.replay([], {}, at), shadow.game_record(game, (0, 0)), game['season'])
        manifest = {'model_sha256': 'frozen', 'features': sorted(pregame)}
        settlement = dict(game, status='final', home_points=106, away_points=108, received_at=(tip + timedelta(hours=3)).isoformat())
        with TemporaryDirectory() as tmp:
            live = Path(tmp) / 'live'
            state = Path(tmp) / 'shadow'
            (live / 'predictions').mkdir(parents=True)
            (live / 'quotes').mkdir()
            ref = live / 'predictions' / f'{gid}-{tip:%Y%m%dT%H%M%S}Z.json'
            ref.write_text(json.dumps(baseline))
            receipt = live / 'quotes' / filename
            receipt.write_text(json.dumps({'source': 'sportsbookreview', 'quotes': kept, 'responses': [
                {'market': 'total', 'http_status': 200, 'received_at': received}]}))

            def run(clock, digest='official'):
                return shadow.tick(state, live, load_schedule=lambda cutoff: ({gid: game}, digest),
                                   load_model=lambda: (manifest, model, []), now=clock)

            self.assertEqual(0, run(lambda: at, digest='changed'))
            self.assertEqual(0, run(iter([at, deadline + timedelta(microseconds=1)]).__next__))
            self.assertEqual(0, run(lambda: deadline + timedelta(microseconds=1)))
            self.assertEqual(1, run(lambda: at))
            self.assertEqual(0, run(lambda: at))
            report = shadow.evaluate(state, live, {gid: settlement}, manifest)
            self.assertEqual(shadow.file_sha(receipt), report['paired'][0]['quote_receipt_sha256'])
            self.assertEqual(shadow.file_sha(ref), report['paired'][0]['bayesian_sha256'])
        paired, = report['paired']
        self.assertEqual('alpha', paired['quote']['bookmaker'])
        self.assertEqual(220.5, paired['quote']['line'])
        self.assertEqual(0, paired['xgboost'][1])
        self.assertAlmostEqual(-math.log(0.7), report['all_lines']['xgboost']['log_loss'])
        self.assertAlmostEqual(-math.log(0.4), report['all_lines']['bayesian']['log_loss'])
        self.assertAlmostEqual(math.log(2), report['fractional_lines']['metrics']['book_no_vig']['log_loss'])
        self.assertFalse(report['reached_target'])
        self.assertFalse(report['missing_totals_quote'])

    def test_live_replay_requires_both_the_real_receipt_and_scoring_embargo(self):
        tip = shadow.START - timedelta(days=1)
        game = dict(game_id='earlier', tip_utc=tip.isoformat(), season='2026-27', status='final', home_id='H', away_id='A',
                    home_points=101, away_points=100, received_at=(tip + timedelta(hours=3)).isoformat())
        schedule = {'earlier': game}
        self.assertNotIn('earlier', shadow.replay([], schedule, tip + timedelta(hours=5)).completed)
        self.assertIn('earlier', shadow.replay([], schedule, tip + timedelta(days=1)).completed)
