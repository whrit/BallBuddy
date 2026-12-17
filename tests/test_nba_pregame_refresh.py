import unittest
from datetime import UTC, datetime, timedelta

from scripts.nba_pregame_refresh import SEASON, _recent_rows, result_embargo


class PregameRefreshTests(unittest.TestCase):
    def test_late_finals_do_not_change_prior_features_and_late_quotes_are_rejected(self):
        first_tip = datetime(2026, 12, 11, 1, tzinfo=UTC)

        def game(number, tip, label):
            return {'game_id': f'002260{number:04}', 'season': SEASON, 'home_id': 'H', 'away_id': 'A',
                    'tip_utc': tip.isoformat(), 'actual_tip': None, 'neutral': False, 'target': [115, 107],
                    'archival_clock': False, 'label_at': label.isoformat(),
                    'replay_at': max(label, result_embargo(tip)).isoformat()}

        second_tip = first_tip + timedelta(days=1)
        cutoff = second_tip - timedelta(minutes=30)
        first = game(1, first_tip, cutoff + timedelta(seconds=1))
        second = game(2, second_tip, second_tip + timedelta(hours=8))
        third_tip = second_tip + timedelta(days=1)
        third = game(3, third_tip, third_tip + timedelta(hours=8))
        quote = {'line': 221.5, 'book': 'fanduel', 'received_at': cutoff.isoformat()}
        snapshot = {'as_of': (third_tip + timedelta(hours=12)).isoformat(), 'games': [third, second, first],
                    'totals': {second['game_id']: quote}}
        before, current, after = _recent_rows([], snapshot)
        self.assertEqual(0, before['features']['home_season_games'])
        self.assertEqual(0, current['features']['home_season_games'])
        self.assertEqual(2, after['features']['home_season_games'])
        self.assertEqual(221.5, current['total_line'])
        quote['received_at'] = (cutoff + timedelta(microseconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, 'Invalid T−30 total'):
            _recent_rows([], snapshot)
