import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from scripts import nba_pregame_forecast as forecast, nba_sbr_quotes as sbr


class SbrQuotesTests(unittest.TestCase):
    def test_empty_upstream_odds_tables_mark_the_requested_fixture_absent(self):
        game = {'game_id': 'missing', 'status': 'scheduled', 'home_name': 'Cleveland Cavaliers',
                'away_name': 'San Antonio Spurs', 'tip_utc': '2026-12-16T01:00:00Z'}
        at = datetime(2026, 12, 16, 0, 55, tzinfo=UTC)
        diagnostics = {}
        self.assertEqual([], sbr.market_rows({'pageProps': {'oddsTables': []}}, [game], 'moneyline',
                                             at, diagnostics=diagnostics))
        self.assertEqual({'missing': {'fixture': 'fixture_absent'}}, diagnostics)

    def test_capture_uses_each_market_receipt_and_never_keeps_posttip_quotes(self):
        tip = datetime(2026, 12, 11, 3, 30, tzinfo=UTC)
        gid = '0022601226'
        fixture = {'game_id': gid, 'status': 'scheduled', 'home_name': 'LA Clippers',
                   'away_name': 'Houston Rockets', 'tip_utc': tip.isoformat()}
        event = {'gameId': 123, 'status': '6', 'gameStatusText': '22:30 ET', 'startDate': tip.isoformat(),
                 'homeTeam': {'fullName': 'Los Angeles Clippers'}, 'awayTeam': {'fullName': 'Houston Rockets'}}
        view = {'sportsbook': 'book', 'currentLine': {'homeOdds': 120, 'awayOdds': -140,
                                                    'total': 220, 'overOdds': -110, 'underOdds': -110}}
        rows = [{'gameView': event, 'oddsViews': [view, {'sportsbook': 'one-sided', 'currentLine': {'homeOdds': -110}},
                                                 {'sportsbook': 'opener', 'openingLine': view['currentLine']}]},
                {'gameView': {**event, 'gameStatusText': 'Q1'}, 'oddsViews': [{**view, 'sportsbook': 'live'}]}]
        payload = {'pageProps': {'oddsTables': [{'oddsTableModel': {'gameRows': []}},
                                                {'oddsTableModel': {'gameRows': rows}}]}}
        started = tip - timedelta(seconds=3)
        receipts = iter([started, started, started + timedelta(seconds=1), tip])
        page = '<script id="__NEXT_DATA__" type="application/json">{"buildId":"build-1"}</script>'
        client = MagicMock()
        client.__enter__.return_value.get.side_effect = [
            SimpleNamespace(text=page, content=page.encode(), status_code=200, raise_for_status=lambda: None),
            *[SimpleNamespace(json=lambda: payload, content=json.dumps(payload).encode(), status_code=200,
                              raise_for_status=lambda: None) for _ in range(2)],
        ]
        with TemporaryDirectory() as tmp, patch.object(sbr.httpx, 'Client', return_value=client):
            state = Path(tmp)
            capture = sbr.capture(state, [fixture], receipts.__next__)
            quote, = capture[gid]
            self.assertEqual('moneyline', quote['market'])
            self.assertEqual((tip - timedelta(seconds=2)).isoformat(), quote['received_at'])
            self.assertIsNone(quote['provider_quote_at'])
            report = json.loads((state / 'quotes' / quote['receipt_file']).read_bytes())
            self.assertEqual(tip.isoformat(), report['responses'][-1]['received_at'])
            self.assertEqual({'home': 120, 'away': -140}, report['quotes'][0]['prices_american'])
            self.assertEqual(3, client.__enter__.return_value.get.call_count)

    def test_comparison_excludes_future_receipts_and_accounts_for_pushes(self):
        cutoff = datetime(2026, 12, 11, 3, tzinfo=UTC)
        scores = np.asarray([[110, 108], [111, 109], [113, 108], [114, 108]])
        offer = {'line': 220, 'market': 'total', 'prices_american': {'over': 100, 'under': -120},
                 'received_at': (cutoff - timedelta(seconds=1)).isoformat(),
                 'tip_utc': (cutoff + timedelta(minutes=5)).isoformat()}
        later = {**offer, 'received_at': (cutoff + timedelta(seconds=1)).isoformat()}
        result, = forecast.compare(scores, [later, offer], cutoff)
        self.assertEqual(0.25, result['model_push'])
        self.assertEqual(0.50, result['comparison']['over']['model_probability'])
        self.assertEqual(0.25, result['comparison']['over']['expected_return'])
        self.assertEqual(0.50, result['comparison']['over']['break_even_conditional'])
        self.assertAlmostEqual(1, sum(r['book_no_vig_conditional'] for r in result['comparison'].values()))
