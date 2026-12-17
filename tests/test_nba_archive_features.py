import json
import sqlite3
import unittest
from contextlib import closing

from scripts import nba_archive_features as archive


def _game(gid, tip, *, home='1', away='2', status='final', season='2024-25'):
    return dict(game_id=gid, tip_utc=tip, league='nba', season=season, season_type='regular', status=status,
                home_id=home, away_id=away, home_points=105, away_points=101, received_at='2026-12-01T00:00:00Z')


def _snapshot(db, day, gp, points):
    columns = ', '.join(archive.TEAM_STATS)
    db.execute(f'CREATE TABLE "{day}" (TEAM_ID INTEGER, {columns})')
    for team, ppg in zip((1, 2), points, strict=True):
        values = [gp if name == 'GP' else ppg if name == 'PTS' else 1.0 for name in archive.TEAM_STATS]
        params = (team, *values)
        db.execute(f'INSERT INTO "{day}" VALUES ({",".join("?" for _ in params)})', params)


class ArchiveFeatureTests(unittest.TestCase):
    def test_source_must_be_previous_eastern_date_and_reconcile_gp_points_and_finals(self):
        previous = _game('previous', '2024-10-23T00:30:00Z')
        target = _game('target', '2024-10-24T00:30:00Z')
        boundary = _game('boundary', '2026-10-26T00:30:00Z', season='2026-27')
        unresolved = _game('unfinished', '2024-10-23T01:30:00Z', home='3', away='4', status='scheduled')
        late_final = unresolved | {'status': 'final', 'final_at': '2024-10-24T00:30:00Z'}
        for day, gp, points, extra, issue in (
            ('2024-10-22', 1, (105, 101), [], None),
            ('2024-10-22', 2, (105, 101), [], 'team_gp_mismatch'),
            ('2024-10-22', 1, (106, 101), [], 'team_points_mismatch'),
            ('2024-10-22', 1, (105, 101), [late_final], 'snapshot_date_final_not_pretip'),
            ('2024-10-22', 1, (105, 101), [unresolved], 'unfinished_game_on_snapshot_date'),
            ('2024-10-23', 1, (105, 101), [], 'missing_previous_date_table'),
        ):
            with self.subTest(issue=issue), closing(sqlite3.connect(':memory:')) as db:
                _snapshot(db, day, gp, points)
                rows, report = archive._build_training([target, boundary, previous, *extra], [], {}, db)
                self.assertEqual(1, report['counts']['at_or_after_utc_tip_cutoff'])
                if issue:
                    self.assertEqual([], rows)
                    self.assertIn('target', report['exclusions'][issue]['game_ids'])
                else:
                    self.assertEqual(['target'], [row['game_id'] for row in rows])
                    row = rows[0]
                    self.assertEqual('lagged_team', row['feature_family'])
                    self.assertEqual('2024-10-22', row['feature_snapshot_date_eastern'])
                    self.assertEqual('2024-10-23T04:00:00+00:00', row['feature_cutoff_utc'])
                    self.assertEqual(105, json.loads(row['features_json'])['home_pts'])
                    self.assertIsNone(row.get('home_ml_american'))
                    self.assertEqual(0, report['by_family']['lagged_team']['with_odds'])
