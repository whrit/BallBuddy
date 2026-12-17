import json
import math
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import nba_moneyline_prospective as review


class ProspectiveMoneylineTests(unittest.TestCase):
    def test_uses_latest_complete_pretip_pair_and_scores_only_common_games(self):
        tip = review.START
        cutoff = tip - review.LEAD
        earlier = cutoff - timedelta(seconds=1)
        later = cutoff + timedelta(microseconds=1)
        final = dict(tip_utc=tip.isoformat(), home_id='H', away_id='A', status='final',
                     received_at=(tip + timedelta(hours=3)).isoformat(), home_points=110, away_points=101)
        schedule = {gid: dict(final, game_id=gid) for gid in ('paired', 'unquoted', 'unforecast', 'unsettled', 'early', 'moved', 'end')}
        schedule['unsettled']['status'] = 'in_progress'
        schedule['early']['actual_tip'] = cutoff.isoformat()
        schedule['end']['tip_utc'] = review.END.isoformat()

        def quote(gid, time, book='alpha', prices=None, **changes):
            return dict({'game_id': gid, 'tip_utc': tip.isoformat(), 'market': 'moneyline', 'source': 'sportsbookreview',
                         'bookmaker': book, 'received_at': time.isoformat(),
                         'prices_american': {'home': -200, 'away': 150} if prices is None else prices}, **changes)

        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / 'predictions').mkdir()
            (state / 'quotes').mkdir()
            for gid, stamp, p in [('paired', earlier, 0.1), ('paired', cutoff, 0.7), ('paired', later, 0.01),
                                  ('unquoted', cutoff, 0.99), ('unsettled', cutoff, 0.01), ('moved', cutoff, 0.8)]:
                row = dict(game_id=gid, model=review.MODEL, calibration_sha=review.CALIBRATION_SHA, home_id='H', away_id='A',
                           tip_utc=(tip if gid != 'moved' else tip + timedelta(hours=1)).isoformat(),
                           issued_at=stamp.isoformat(), feature_cutoff=stamp.isoformat(), home_win=p)
                (state / 'predictions' / f'{gid}-{stamp.timestamp()}.json').write_text(json.dumps(row))
            rows = [quote('paired', earlier, prices={'home': 100, 'away': 100}),
                    quote('paired', cutoff, book='zeta', prices={'home': -500, 'away': 350}), quote('paired', cutoff),
                    quote('paired', later, book='alpha', prices={'home': 100, 'away': 100}),
                    quote('unquoted', cutoff, prices={'home': -110}), quote('unquoted', cutoff, market='total'),
                    quote('unquoted', cutoff - timedelta(minutes=1)),  # No matching HTTP receipt.
                    quote('unforecast', cutoff), quote('unsettled', cutoff),
                    quote('moved', cutoff, tip_utc=(tip + timedelta(hours=1)).isoformat())]
            report = {'source': 'sportsbookreview', 'quotes': rows, 'responses': [
                {'market': 'moneyline', 'http_status': 200, 'received_at': at.isoformat()} for at in (earlier, cutoff, later)]}
            (state / 'quotes' / '2026-12-12-receipt.json').write_text(json.dumps(report))
            (state / 'quotes' / 'archived-sbr-replay.json').write_text(json.dumps([quote('unquoted', cutoff)]))
            result = review.evaluate(state, schedule, 'official-digest')

        self.assertEqual(5, result['eligible_games'])
        self.assertEqual(1, result['paired_games'])
        self.assertEqual({'forecast': ['moved', 'unforecast'], 'moneyline_pair': ['moved', 'unquoted'],
                          'official_final': ['unsettled']}, result['missing_game_ids'])
        self.assertEqual({'early': 'actual_tip_at_or_before_cutoff'}, result['excluded_games'])
        paired = next(game for game in result['games'] if game['game_id'] == 'paired')
        self.assertEqual(cutoff.isoformat(), paired['forecast']['issued_at'])
        self.assertEqual(cutoff.isoformat(), paired['quote']['received_at'])
        self.assertEqual('alpha', paired['quote']['bookmaker'])
        self.assertAlmostEqual(-math.log(0.7), result['bayesian']['log_loss'])
        self.assertAlmostEqual(0.09, result['bayesian']['brier'])
        self.assertAlmostEqual(-math.log(0.625), result['book_no_vig']['log_loss'])
        self.assertAlmostEqual(0.09 - 0.375**2, result['bayesian_minus_book']['brier'])

    def test_no_common_games_produces_no_metrics(self):
        with TemporaryDirectory() as tmp:
            result = review.evaluate(Path(tmp), {}, 'digest')
        self.assertEqual(0, result['paired_games'])
        self.assertIsNone(result['bayesian_minus_book'])
