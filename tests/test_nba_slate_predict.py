import json
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts import nba_slate_predict as slate


class SlatePreviewTests(unittest.TestCase):
    def test_eastern_slates_and_totals_only_when_priced(self):
        at = datetime(2026, 12, 11, 4, tzinfo=UTC)
        tip = datetime(2026, 12, 13, 2, tzinfo=UTC)
        games = {gid: dict(game_id=gid, tip_utc=tip.isoformat(), status='scheduled', season='2026-27',
                           home_id='H', away_id='A', home_name='Home', away_name='Away') for gid in ('priced', 'unpriced')}
        games['finished'] = {**games['priced'], 'game_id': 'finished', 'status': 'final'}
        slates = slate.select_slates(games, [date(2026, 12, 11), date(2026, 12, 12)], at)
        self.assertEqual([], slates['2026-12-11'])
        fixtures = {g['game_id']: g for g in slates['2026-12-12']}
        self.assertEqual(['priced', 'unpriced'], list(fixtures))
        history = slate.shadow.replay([], {}, at)
        names = sorted(slate.pregame_features(history, slate.shadow.game_record(fixtures['priced'], (0, 0)), '2026-27'))
        ml = SimpleNamespace(predict_proba=lambda x: np.tile([0.3, 0.7], (len(x), 1)))
        uo = SimpleNamespace(predict_proba=lambda x: np.array([[0.25, 0.25, 0.5]]) if x[:, -1].tolist() == [220.5] else self.fail('Wrong totals line or cohort'))
        rows = [dict(game_id=gid, bucket='pregame', score=[0, 0], features={'bayes_home': 110, 'bayes_away': 109})
                for gid in reversed(fixtures)]
        cal = {'buckets': {}, 'pooled': np.array([[0, 0]])}
        manual = slate.manual_totals(['priced=220.5'], fixtures)
        result = slate.predict(fixtures, manual, history, rows, cal, names, ml, uo)
        self.assertEqual(0.7, result['unpriced']['xgboost']['home_win'])
        self.assertIsNone(result['unpriced']['xgboost']['total'])
        self.assertNotIn('total', result['unpriced']['bayesian'])
        self.assertEqual(219, result['unpriced']['bayesian']['projected_total'])
        self.assertEqual(1, result['priced']['bayesian']['total']['under'])
        self.assertAlmostEqual(2 / 3, result['priced']['xgboost']['total']['over'])
        self.assertEqual(0, result['priced']['xgboost']['total']['push'])
        for entered in (['finished=221'], ['priced=nan'], ['priced=220', 'priced=221']):
            with self.assertRaises(ValueError):
                slate.manual_totals(entered, fixtures)

    def test_only_real_preissue_receipts_match_a_scheduled_game(self):
        at = datetime(2026, 12, 12, 19, tzinfo=UTC)
        tip = at + timedelta(hours=2)
        stamp = at - timedelta(minutes=5)
        quote = dict(game_id='g', market='total', source='sportsbookreview', bookmaker='book', line=221.5,
                     received_at=stamp.isoformat(), tip_utc=tip.isoformat(), prices_american={'over': -110, 'under': -110})
        future = (at + timedelta(seconds=1)).isoformat()
        report = {'source': 'sportsbookreview', 'quotes': [quote, dict(quote, line=225, received_at=future),
            dict(quote, line=227, bookmaker='aardvark', tip_utc=(tip + timedelta(hours=1)).isoformat())],
            'responses': [dict(market='total', http_status=200, received_at=t) for t in (stamp.isoformat(), future)]}
        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / 'quotes').mkdir()
            (state / 'quotes/2026-12-12-receipt.json').write_text(json.dumps(report))
            selected = slate.captured_totals(state, ['2026-12-12'], {'g': {'tip_utc': tip.isoformat()}}, at)
        self.assertEqual(221.5, selected['g']['line'])
        self.assertEqual(5, selected['g']['age_minutes'])
