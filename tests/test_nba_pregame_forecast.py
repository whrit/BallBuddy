import gzip
import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import nba_pregame_forecast as forecast


class PregameForecastTests(unittest.TestCase):
    def test_preview_recovers_from_stale_catalog_without_changing_the_study_gate(self):
        at = datetime(2026, 12, 16, 18, tzinfo=UTC)
        received = at + timedelta(seconds=2)
        published = at - timedelta(hours=27)
        tip = at + timedelta(hours=4)
        gid = '0022600401'
        schedule = {'leagueSchedule': {'seasonYear': forecast.SEASON, 'gameDates': [{'games': [{
            'gameId': gid, 'gameStatus': 1, 'gameDateTimeUTC': tip.isoformat(),
            'homeTeam': {'teamId': 1610612749, 'teamCity': 'Milwaukee', 'teamName': 'Bucks'},
            'awayTeam': {'teamId': 1610612763, 'teamCity': 'Memphis', 'teamName': 'Grizzlies'},
        }]}]}}
        raw = json.dumps(schedule).encode()
        task = dict(provider='nba', league='nba', season=forecast.SEASON, dataset='games',
                    endpoint=forecast.datasets.NBA_SCHEDULE, params=forecast.SCHEDULE_PARAMS)
        ref = {'raw_key': 'stored', 'raw_sha': 'checksum', 'observed_at': published.isoformat(),
               'request': json.dumps(task)}
        store = SimpleNamespace(get=lambda key, digest: gzip.compress(raw))
        with patch.object(forecast, '_latest_schedule', return_value=ref) as latest, \
             patch.object(forecast, 'Ingestion'), patch.object(forecast.datasets, 'fetch') as fetch:
            with self.assertRaisesRegex(ValueError, 'last 26 hours'):
                forecast.current_schedule(store, at)
            fetch.assert_not_called()
            fetch.return_value = 200, {}, raw
            rows, clock, stamp, confirmed = forecast.preview_schedule(store, at, lambda: received)
            self.assertEqual((received, received, True), (clock, stamp, confirmed))
            self.assertEqual((tip.isoformat(), received.isoformat()), (rows[gid]['tip_utc'], rows[gid]['received_at']))
            fetch.assert_called_once_with(task)
            fetch.return_value = 503, {}, b''
            rows, clock, stamp, confirmed = forecast.preview_schedule(store, at, lambda: received)
            self.assertEqual((at, published, False), (clock, stamp, confirmed))
            self.assertEqual(published.isoformat(), rows[gid]['received_at'])
            latest.return_value = None
            with self.assertRaisesRegex(ValueError, 'direct NBA Stats read failed'):
                forecast.preview_schedule(store, at, lambda: received)

    def test_integer_push_half_point_and_quote_validation(self):
        scores = np.asarray([[110, 109], [109, 111], [112, 109]])
        result = forecast.probabilities(scores, 220)
        self.assertEqual((2 / 3, 1 / 3, 220), (result['home_win'], result['away_win'], result['projected_total']))
        self.assertEqual({'line': 220, 'over': 1 / 3, 'under': 1 / 3, 'push': 1 / 3}, result['total'])
        self.assertEqual({'line': 220.5, 'over': 1 / 3, 'under': 2 / 3, 'push': 0.0},
                         forecast.probabilities(scores, 220.5)['total'])
        self.assertNotIn('total', forecast.probabilities(scores, None))
        now = datetime(2026, 12, 12, 22, tzinfo=UTC)
        args = dict(total=220.5, book=None, moneyline=None, total_price=None, published_at=None)
        reference = forecast.quote(SimpleNamespace(**args), now)
        assert reference is not None
        self.assertEqual('reference_line', reference['kind'])
        quote = forecast.quote(SimpleNamespace(**(args | {'book': 'Test book', 'total_price': [-110, -110],
            'moneyline': [-130, 120], 'published_at': '2026-12-12T16:59:00-05:00'})), now)
        assert quote is not None
        self.assertEqual('2026-12-12T21:59:00+00:00', quote['reported_published_at'])
        self.assertEqual(now.isoformat(), quote['received_at'])
        for change, reason in (({'total': float('nan')}, 'finite'), ({'moneyline': [-110, 105]}, 'require --book'),
                               ({'book': 'Test book', 'published_at': '2026-12-12T22:01:00+00:00'}, 'after local receipt')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                forecast.quote(SimpleNamespace(**(args | change)), now)

    def test_issuance_is_pretip_and_automatic_log_is_idempotent(self):
        cutoff = datetime(2026, 12, 12, 22, tzinfo=UTC)
        tip = cutoff + timedelta(hours=1)
        gid = '0022609999'
        game = dict(game_id=gid, league='nba', season='2026-27', status='scheduled', tip_utc=tip.isoformat(),
                    home_id='H', away_id='A', home_name='Home', away_name='Away', known_at=None,
                    received_at=(cutoff - timedelta(hours=2)).isoformat())
        cal = {'buckets': {}, 'pooled': np.zeros((1, 2))}
        quote = {'total_line': 220, 'received_at': (cutoff - timedelta(seconds=1)).isoformat()}
        with TemporaryDirectory() as tmp, patch.object(forecast, 'current_schedule', return_value=({gid: game}, 'schedule')), \
                patch.object(forecast, 'calibration', return_value=(cal, 'calibration')), \
                patch.object(forecast, 'history', return_value=({'games': [], 'players': [], 'teams': []}, {})):
            state = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Tipoff passed'):
                forecast.run(state, None, game=gid, supplied=quote, now=iter([cutoff, tip]).__next__)
            self.assertEqual([], list(state.glob('predictions/*.json')))
            issued = cutoff + timedelta(seconds=3)
            priced, = forecast.run(state, None, game=gid, supplied=quote, now=iter([cutoff, issued]).__next__)
            self.assertEqual(quote, priced['line_or_quote'])
            self.assertEqual(cutoff.isoformat(), priced['feature_cutoff'])
            self.assertEqual(issued.isoformat(), priced['issued_at'])
            self.assertAlmostEqual(1, sum(priced['total'][k] for k in ('over', 'under', 'push')))
            automatic, = forecast.run(state, None, now=lambda: issued)
            self.assertIsNone(automatic['line_or_quote'])
            self.assertEqual([], forecast.run(state, None, now=lambda: issued))
            self.assertCountEqual([automatic, priced], [json.loads(p.read_bytes()) for p in state.glob('predictions/*.json')])
            with self.assertRaisesRegex(ValueError, 'still-upcoming'):
                forecast.run(state, None, game=gid, now=lambda: tip)
