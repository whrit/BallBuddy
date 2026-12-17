import gzip
import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ballbuddy.ingestion.storage import encode, sha256
from ballbuddy.nba import injury_t15_model as study
from ballbuddy.nba.artifacts import artifact_hashes


class Model:
    def __init__(self, lineup):
        self.lineup = lineup

    def predict_proba(self, x):
        p = np.where(x[:, -4] > 0, .20, .80) if self.lineup else np.full(len(x), .61)
        return np.column_stack((1 - p, p))

    def save_model(self, path):
        path.write_bytes(encode(self.lineup))


def fixture(gid, tip, *, season='2026-27', final=False):
    row = {'game_id': gid, 'season': season, 'league': 'nba', 'provider': 'nba', 'season_type': 'regular',
           'home_id': 'h', 'away_id': 'a', 'neutral': False, 'tip_utc': tip.isoformat(),
           'status': 'final' if final else 'scheduled',
           'received_at': (tip + timedelta(hours=3) if final else tip - timedelta(days=1)).isoformat()}
    if final:
        row.update(home_points=105, away_points=101)
    return row


def box(gid, player, received, *, team='h', **extra):
    return {'game_id': gid, 'player_id': player, 'team_id': team, 'minutes': 32, 'plus_minus': 6,
            'dnp': False, 'received_at': received.isoformat(), **extra}


def decision(status, *, player='p0', corroborated=False):
    return {'player_id': player, 'team_id': 'h', 'status': status, 'corroborated': corroborated}


class InjuryT15ModelTests(unittest.TestCase):
    def test_absence_is_relative_to_expected_bench_and_terminal_out_is_capped(self):
        estimates = {f'p{i}': {'minutes': 36, 'impact': 6} for i in range(5)}
        estimates.update({'bench1': {'minutes': 20, 'impact': 4}, 'bench2': {'minutes': 8, 'impact': -3}})
        report, missed = study._report([decision('out')], estimates)
        self.assertEqual(0, missed)
        self.assertEqual((.75, 36), report[0][:2])
        self.assertAlmostEqual(36 * (6 - 2) / 240, report[0][2])
        confirmed, _ = study._report([decision('out', corroborated=True)], estimates)
        self.assertEqual(1, confirmed[0][0])
        no_bench = {pid: row for pid, row in estimates.items() if pid.startswith('p')}
        self.assertEqual((None, 1), study._report([decision('out', corroborated=True)], no_bench))
        self.assertEqual((None, 1), study._report([decision('available')], estimates))

    def test_historical_cutoff_keeps_t16_report_but_not_t14_correction(self):
        tip = datetime(2024, 12, 14, 2, tzinfo=UTC)
        old = fixture('old', tip - timedelta(days=2), season='2024-25', final=True)
        target = fixture('target', tip, season='2024-25', final=True)
        players = [box('old', f'p{i}', tip + timedelta(days=1), reconstructed=True,
                       known_at=(tip - timedelta(days=1)).isoformat()) for i in range(6)]
        statuses = [{**decision(status), 'game_id': 'target', 'published_at': (tip - timedelta(minutes=lead)).isoformat()}
                    for lead, status in ((16, 'questionable'), (14, 'out'))]
        _, row = study._training_rows([old, target], players, statuses)
        self.assertEqual((tip - timedelta(minutes=15)).isoformat(), row['cutoff'])
        self.assertEqual((tip - timedelta(minutes=16)).isoformat(), row['report_published_at'])
        self.assertEqual(.5, row['reports'][0][0][0])
        self.assertEqual(6, row['rotation_players']['home'])

    def test_live_uses_real_receipts_latest_cutoff_and_baseline_fallback(self):
        tip = datetime(2026, 12, 14, 2, tzinfo=UTC)
        cutoff = tip - study.LEAD
        prior_tip = tip - timedelta(days=1)
        prior = fixture('prior', prior_tip, final=True)
        embargoed = fixture('embargoed', tip - timedelta(hours=6), final=True)
        target = fixture('target', tip)
        barely_late_schedule = {**fixture('late', tip), 'received_at': cutoff.isoformat()}
        schedule = {row['game_id']: row for row in (prior, embargoed, target, barely_late_schedule)}
        games = {row['game_id']: row for row in (target, barely_late_schedule)}
        players = [box('prior', f'p{i}', prior_tip + timedelta(hours=4)) for i in range(5)]
        players += [box('prior', 'at-boundary', cutoff), box('prior', 'late', tip),
                    box('target', 'current-box', cutoff - timedelta(hours=1)),
                    box('embargoed', 'before-embargo', cutoff - timedelta(hours=1)),
                    box('prior', 'dnp-only', cutoff - timedelta(hours=1), dnp=True),
                    box('prior', 'wrong-team', cutoff - timedelta(hours=1), team='other')]
        archived = {'game_id': 'archived', 'label_at': (tip - timedelta(days=3)).isoformat(),
                    'season': target['season'], 'home_id': 'h', 'away_id': 'a',
                    'tip_utc': (tip - timedelta(days=4)).isoformat(), 'target': [110, 100],
                    'features': {'neutral': False}}
        compressed = gzip.compress(encode([archived]), mtime=0)
        with TemporaryDirectory() as folder, patch.object(study.shadow, 'TRAINING_SHA', sha256(compressed)):
            root = Path(folder)
            archive = root / study.shadow.TRAINING.relative_to(study.shadow.ROOT / 'data')
            archive.parent.mkdir(parents=True)
            archive.write_bytes(compressed)
            artifact = root / 'nba-models' / study.REGIME / 'season-v1'
            artifact.mkdir(parents=True)
            history = study._live_history([archived], schedule, players, cutoff, {target['season']})
            history.advance(cutoff)
            features, _ = study._rotation_inputs(history, target)
            self.assertEqual(2, features['home_season_games'])
            columns = sorted(features)
            for arm, name in study.MODEL_FILES.items():
                Model(arm == 'lineup').save_model(artifact / name)
            manifest = artifact / 'manifest.json'
            manifest.write_bytes(encode({'format': 1, 'regime': study.REGIME, 'version': artifact.name,
                                         'training_cutoff': '2025-07-01T00:00:00+00:00', 'cutoff_minutes': 15,
                                         'source_sha256': study._source_pins(), 'live_archive_sha256': sha256(compressed),
                                         'models': {'baseline': {'artifact': 'refit-baseline.ubj', 'features': columns},
                                                    'lineup': {'artifact': 'refit-lineup.ubj', 'features':
                                                               [*columns, *study.historical.ABSENCE_KEYS]}},
                                         'files': artifact_hashes(artifact)}))
            decisions = {'target': [decision('questionable')]}
            with patch.object(study, 'load', side_effect=lambda path: Model(json.loads(path.read_bytes()))):
                result = study.score(manifest, schedule, games, players, decisions, cutoff)
                self.assertEqual({'target'}, set(result))
                missed = result['target']
                self.assertEqual(5, missed['rotation_players']['home'])
                self.assertEqual(1, missed['unmodeled_players'])
                self.assertEqual(missed['baseline'], missed['lineup'])
                players.append(box('prior', 'bench', cutoff - timedelta(microseconds=1)))
                supported = study.score(artifact, schedule, games, players, decisions, cutoff)['target']
                self.assertEqual(6, supported['rotation_players']['home'])
                self.assertEqual(2, supported['scenarios'])
                self.assertAlmostEqual(.5, supported['lineup'])
                unknown = study.score(artifact, schedule, games, players, {}, cutoff)['target']
                self.assertEqual(unknown['baseline'], unknown['lineup'])
                self.assertFalse(study.score(artifact, schedule, games, players, decisions, tip))
                self.assertFalse(study.score(artifact, schedule, games, players, decisions,
                                             cutoff - timedelta(microseconds=1)))

    def test_refit_is_immutable_and_validation_games_are_earlier_only(self):
        rows = []
        for season in study.lab.PLAYER_SEASONS:
            for n in range(2):
                tip = datetime(int(season[:4]), 12, n + 1, 1, tzinfo=UTC)
                rows.append({'game_id': f'{season}-{n}', 'season': season, 'cutoff': (tip - study.LEAD).isoformat(),
                             'tip_utc': tip.isoformat(), 'label_at': (tip + timedelta(hours=8)).isoformat(),
                             'target': [101 if n else 99, 100], 'features': {'feature': n},
                             'reports': (((.5, 30, .2),), None), 'actionable_players': 1,
                             'unmodeled_players': 0, 'report_published_at': None})
        rows[3]['label_at'] = rows[4]['cutoff']
        with TemporaryDirectory() as folder, patch.object(study, '_training_sources', return_value=([], [], [], {})), \
                patch.object(study, '_training_rows', return_value=iter(rows)), \
                patch.object(study, '_fit_pair', return_value=(Model(False), Model(True))):
            path = study.train(Path(folder), 'season-v1')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                study.train(Path(folder), 'season-v1')
            manifest = json.loads(path.read_bytes())
            self.assertEqual(3, manifest['folds']['2023-24']['training_games'])
            self.assertEqual(8, manifest['training_games'])
            self.assertLess(manifest['folds']['2023-24']['last_training_label'], rows[4]['cutoff'])
            paired = json.loads(gzip.decompress((path.parent / 'paired-predictions.json.gz').read_bytes()))
            self.assertEqual([(row['game_id'], row['cutoff']) for row in rows[4:]],
                             [(row['game_id'], row['cutoff']) for row in paired])
