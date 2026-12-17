import unittest
from datetime import UTC, datetime, timedelta

from ballbuddy.nba import pregame_lab as lab
from ballbuddy.nba.pregame_lab_features import build
from ballbuddy.nba.pregame_lab_players import _games_by_year, _published_at


class PregameLabTests(unittest.TestCase):
    def test_whole_season_windows_have_identical_test_rows_and_embargo_training_labels(self):
        tip = datetime(2023, 10, 24, 23, tzinfo=UTC)
        seasons = [f'{year}-{(year + 1) % 100:02d}' for year in range(2017, 2024)]
        cutoff = tip - timedelta(minutes=30)
        rows = [{'season': season, 'cutoff': cutoff.replace(year=year).isoformat(),
                 'label_at': (cutoff.replace(year=year) + timedelta(days=1)).isoformat()}
                for season, year in zip(seasons, range(2017, 2024), strict=True)]
        rows.insert(-1, {**rows[-2], 'label_at': cutoff.isoformat()})
        for years in lab.WINDOWS:
            train, validation, used, first = lab._indices(rows, seasons, '2023-24', years)
            self.assertEqual((len(rows) - 1,), tuple(validation))
            self.assertEqual(years, len(train))
            self.assertEqual(seasons[-years - 1:-1], used)
            self.assertEqual(cutoff, first)

    def test_rotation_and_status_use_only_history_available_at_each_deadline(self):
        tip = datetime(2024, 2, 1, 2, tzinfo=UTC)

        def game(gid, at, home_points, away_points):
            return {'game_id': gid, 'season': '2023-24', 'status': 'final', 'tip_utc': at.isoformat(),
                    'home_id': 'h', 'away_id': 'a', 'home_points': home_points, 'away_points': away_points,
                    'neutral': False, 'final_at': None}

        def box(gid, pid, minutes, plus_minus, when):
            return {'game_id': gid, 'team_id': 'h', 'player_id': pid, 'minutes': minutes, 'plus_minus': plus_minus,
                    'starter': True, 'dnp': False, 'known_at': when.isoformat(), 'reconstructed': True}

        def status(team, pid, value, hours_before):
            return {'game_id': 'target', 'team_id': team, 'player_id': pid, 'status': value,
                    'published_at': (tip - timedelta(hours=hours_before)).isoformat()}

        old = game('old', tip - timedelta(days=3), 110, 100)
        previous = game('previous', tip - timedelta(hours=25), 80, 110)
        previous['final_at'] = (tip - timedelta(hours=19)).isoformat()
        target = game('target', tip, 120, 103)
        prior = [box('old', 'player', 28, 5, tip - timedelta(days=2)),
                 box('previous', 'player', 40, -20, tip - timedelta(hours=24))]
        future_box = box('target', 'player', 48, 90, tip + timedelta(hours=8))
        statuses = [status('h', 'player', 'questionable', 25), status('a', None, 'not_submitted', 25),
                    status('h', 'player', 'out', 1), status('a', None, 'out', 1),
                    status('h', 'player', 'available', .25), status('h', 'player', 'available', 0)]
        games = [target, previous, old]
        _, rows = build(games, [*prior, future_box], statuses)
        _, without_target_box = build(games, prior, statuses)
        self.assertEqual(rows, without_target_box)
        day, late = (next(r for r in rows[horizon] if r['game_id'] == 'target') for horizon in ('day_ahead', 't30'))
        self.assertEqual(0, day['features']['home_listed_out_minutes'])
        self.assertGreater(day['features']['home_listed_uncertain_minutes'], 0)
        self.assertEqual(1, day['availability_teams'])
        self.assertEqual(1, day['unsubmitted_teams'])
        self.assertEqual(110, day['features']['home_season_ppg'])
        self.assertEqual(95, late['features']['home_season_ppg'])
        self.assertLess(day['features']['home_listed_uncertain_impact'], 0)
        self.assertGreater(late['features']['home_listed_out_impact'], 0)
        self.assertEqual(0, late['features']['home_listed_uncertain_minutes'])
        self.assertGreater(late['features']['home_listed_out_minutes'], 0)
        self.assertIsNone(late['features']['away_listed_out_minutes'])
        self.assertEqual((2, 1, 1), (late['availability_teams'], late['linked_listings'], late['unlinked_listings']))
        self.assertEqual((tip - timedelta(hours=1)).isoformat(), late['report_published_at'])

    def test_archive_box_clock_and_invalid_report_minutes(self):
        gid = '0022300001'
        tip = datetime(2023, 11, 4, 17, tzinfo=UTC)
        season_game = {'league': 'nba', 'season_type': 'regular', 'status': 'final', 'season': '2023-24',
                       'game_id': gid, 'tip_utc': tip.isoformat(), 'home_id': '1610612737', 'away_id': '1610612738',
                       'final_at': None, 'neutral': False}
        joined = _games_by_year([season_game])[2024][gid]
        self.assertEqual((tip + timedelta(hours=8)).isoformat(), joined[3])
        self.assertIsNone(_published_at(datetime(2023, 11, 5, 1, 30)))
        self.assertIsNone(_published_at(datetime(2024, 3, 10, 2, 30)))
        self.assertIsNone(_published_at(datetime(2024, 3, 10, 3, 30, 1)))
        self.assertEqual('2024-03-10T07:30:00+00:00', _published_at(datetime(2024, 3, 10, 3, 30)))
