import json
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from ballbuddy.nba.coverage import report
from scripts import nba_sbr_quotes as sbr


class QuoteCoverageTests(unittest.TestCase):
    def test_fixed_deadline_uses_exact_same_receipt_pairs_and_separates_origins(self):
        tip = datetime(2026, 12, 13, 2, tzinfo=UTC)  # Dec 12 in New York
        before, shadow_start, cutoff, late, at = (tip + timedelta(minutes=m) for m in (-91, -90, -30, -29, -25))
        day_ahead = tip - timedelta(hours=24)
        pending_tip = tip + timedelta(hours=1)
        day = date(2026, 12, 12)
        schedule = {'a': {'tip_utc': tip.isoformat(), 'status': 'scheduled'},
                    'b': {'tip_utc': tip.isoformat(), 'status': 'scheduled'},
                    'c': {'tip_utc': pending_tip.isoformat(), 'status': 'scheduled'},
                    'invalid': {'tip_utc': tip.replace(tzinfo=None).isoformat(), 'status': 'scheduled'}}

        def quote(gid, stamp, *, book='one', market='moneyline', event_tip=tip):
            return {'source': 'sportsbookreview', 'market': market, 'game_id': gid, 'tip_utc': event_tip.isoformat(),
                    'bookmaker': book, 'received_at': stamp.isoformat(),
                    'line': 220.5 if market == 'total' else None,
                    'prices_american': {'over': -110, 'under': -110} if market == 'total' else {'home': -110, 'away': 100}}

        def receipt(state, name, quotes, *responses):
            (state / 'quotes').mkdir(parents=True, exist_ok=True)
            (state / 'quotes' / f'{day}-{name}.json').write_text(json.dumps({
                'source': 'sportsbookreview', 'date_eastern': day.isoformat(), 'quotes': quotes,
                'responses': [{'market': market, 'received_at': stamp.isoformat(), 'http_status': status}
                              for market, stamp, status in responses],
            }))

        with TemporaryDirectory() as tmp:
            states = {origin: Path(tmp) / origin for origin in ('live', 'preview', 'paper')}
            live, preview, paper = states.values()
            receipt(live, 'shadow-start', [quote('a', shadow_start, market='total')], ('total', shadow_start, 200))
            receipt(live, 'earlier', [quote('a', before, book='two')], ('moneyline', before, 200))
            receipt(live, 'cutoff', [quote('a', cutoff), quote('a', cutoff), quote('a', cutoff, market='total'),
                                    {**quote('b', cutoff), 'prices_american': {'home': -110}},
                                    {**quote('b', cutoff, book='two'), 'prices_american': {'away': 100}},
                                    quote('b', cutoff, book='wrong-tip', event_tip=pending_tip),
                                    quote('b', cutoff, market='total'), quote('c', cutoff, event_tip=pending_tip)],
                    ('moneyline', cutoff, 200), ('total', cutoff, 503))
            receipt(live, 'unrelated-response', [], ('total', cutoff, 200))
            future = at + timedelta(seconds=1)
            receipt(live, 'late', [quote('a', late), quote('b', late), quote('b', future, book='future')],
                    ('moneyline', late, 200), ('moneyline', future, 200))
            receipt(preview, 'only', [quote('b', cutoff)], ('moneyline', cutoff, 200))
            receipt(paper, 'day-ahead', [quote('a', day_ahead), quote('a', day_ahead, market='total')],
                    ('moneyline', day_ahead, 200), ('total', day_ahead, 200))
            early = report(schedule, [day], states, day_ahead)
            result = report(schedule, [day], states, at)

        self.assertEqual((2, 1), (result['games_elapsed'], result['games_pending']))
        self.assertEqual({'elapsed_game_ids': ['a', 'b'], 'pending_game_ids': ['c']}, result['slates'][day.isoformat()])
        live = result['origins']['live']
        self.assertEqual({'games_with_pair': 1, 'game_book_market_pairs': 3,
                          'games_by_market': {'moneyline': 1, 'total': 1},
                          'games_by_book_and_market': {'one': {'moneyline': 1, 'total': 1},
                                                       'two': {'moneyline': 1, 'total': 0}}}, live['by_cutoff'])
        self.assertEqual(2, live['shadow_window']['game_book_market_pairs'])
        self.assertEqual(2, live['late_pretip']['games_with_pair'])
        self.assertEqual(2, live['late_pretip']['game_book_market_pairs'])
        self.assertEqual(1, live['pending_observed']['games_with_pair'])
        self.assertEqual(1, result['origins']['preview']['by_cutoff']['games_with_pair'])

        early = early['day_ahead']
        self.assertEqual({'elapsed_game_ids': ['a', 'b'], 'pending_game_ids': ['c']},
                         early['slates'][day.isoformat()])
        self.assertEqual((2, 1), (early['games_elapsed'], early['games_pending']))
        late_day_ahead = result['day_ahead']
        self.assertEqual((3, 0), (late_day_ahead['games_elapsed'], late_day_ahead['games_pending']))
        self.assertEqual(0, late_day_ahead['origins']['live']['by_cutoff']['game_book_market_pairs'])
        self.assertEqual(5, late_day_ahead['origins']['live']['late_pretip']['game_book_market_pairs'])
        self.assertEqual(0, late_day_ahead['origins']['preview']['by_cutoff']['games_with_pair'])
        self.assertEqual({'one': {'moneyline': 1, 'total': 1}}, early['origins']['paper']['by_day'][day.isoformat()]
                         ['by_cutoff']['games_by_book_and_market'])

    def test_capture_window_distinguishes_failure_fixture_match_and_quote_pair(self):
        tip = datetime(2026, 12, 13, 2, tzinfo=UTC)
        day = date(2026, 12, 12)
        cutoff = tip - timedelta(minutes=30)
        window_start = cutoff - timedelta(minutes=30)
        start = window_start - timedelta(seconds=1)
        schedule = {
            gid: {'game_id': gid, 'home_name': home, 'away_name': 'Kings',
                  'tip_utc': tip.isoformat(), 'status': 'scheduled'}
            for gid, home in [('exact', 'Suns'), ('wrong-tip', 'Celtics'), ('live', 'Nets'),
                              ('absent', 'Heat'), ('not-requested', 'Bulls')]
        }

        def row(gid, *, stamp=tip, status_text='21:00 ET', odds=()):
            return {'gameView': {'gameId': gid, 'status': 6, 'gameStatusText': status_text,
                                 'startDate': stamp.isoformat(), 'homeTeam': {'fullName': schedule[gid]['home_name']},
                                 'awayTeam': {'fullName': 'Kings'}},
                    'oddsViews': odds}

        payload = {'pageProps': {'oddsTables': [{'oddsTableModel': {'gameRows': [
            row('exact', odds=[{'sportsbook': 'fanduel', 'currentLine': {'homeOdds': -120, 'awayOdds': 110}},
                               {'sportsbook': 'draftkings', 'currentLine': {'homeOdds': -120}},
                               {'sportsbook': 'betmgm', 'openingLine': {'homeOdds': -120, 'awayOdds': 110}}]),
            row('wrong-tip', stamp=tip + timedelta(minutes=5)),
            row('live', status_text='Q1'),
            {'gameView': {'status': 0, 'homeTeam': 'ignored non-pregame row'}},
        ]}}]}}
        page = '<script id="__NEXT_DATA__">{"buildId":"example"}</script>'
        client = MagicMock()
        client.__enter__.return_value.get.side_effect = [
            SimpleNamespace(text=page, content=page.encode(), status_code=200, raise_for_status=lambda: None),
            SimpleNamespace(json=lambda: payload, content=json.dumps(payload).encode(), status_code=200,
                            raise_for_status=lambda: None),
            httpx.ReadTimeout('SBR timed out'),
        ]
        with TemporaryDirectory() as tmp, patch.object(sbr.httpx, 'Client', return_value=client):
            state = Path(tmp)
            stamps = iter([start, start, window_start, cutoff])
            captured = sbr.capture(state, [g for gid, g in schedule.items() if gid != 'not-requested'], stamps.__next__)
            quote, = captured['exact']
            receipt = json.loads((state / 'quotes' / quote['receipt_file']).read_bytes())
            result = report(schedule, [day], {'paper': state}, cutoff)

        self.assertEqual(3, client.__enter__.return_value.get.call_count)
        self.assertEqual({'fixture': 'exact_match',
                          'books': {'fanduel': 'accepted', 'draftkings': 'no_valid_pair', 'betmgm': 'no_valid_pair'}},
                         receipt['responses'][1]['game_diagnostics']['exact'])
        capture_window = result['origins']['paper']['by_day'][day.isoformat()]['capture_window']
        self.assertEqual({'fanduel': 'covered', 'draftkings': 'exact_match_missing_pair',
                          'betmgm': 'exact_match_missing_pair'}, capture_window['exact']['moneyline'])
        self.assertEqual('fixture_mismatch', capture_window['wrong-tip']['moneyline']['fanduel'])
        self.assertEqual('fixture_mismatch', capture_window['live']['moneyline']['fanduel'])
        self.assertEqual('fixture_absent', capture_window['absent']['moneyline']['fanduel'])
        self.assertEqual('attempt_failed', capture_window['exact']['total']['fanduel'])
        self.assertEqual('no_report', capture_window['not-requested']['total']['fanduel'])
        day_ahead = result['day_ahead']['origins']['paper']['by_day'][day.isoformat()]['capture_window']
        self.assertEqual('no_report', day_ahead['exact']['moneyline']['fanduel'])

    def test_legacy_success_is_unresolved_only_in_the_cutoff_window(self):
        tip = datetime(2026, 12, 13, 2, tzinfo=UTC)
        day = date(2026, 12, 12)
        schedule = {'a': {'tip_utc': tip.isoformat(), 'status': 'scheduled'}}
        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / 'quotes').mkdir()
            (state / 'quotes' / f'{day}-legacy.json').write_text(json.dumps({
                'source': 'sportsbookreview', 'date_eastern': day.isoformat(), 'quotes': [],
                'responses': [
                    {'market': market, 'received_at': (tip - timedelta(minutes=age)).isoformat(), 'http_status': 200}
                    for market, age in [('moneyline', 30), ('total', 61), ('total', 29), ('total', 24 * 60 + 30)]
                ],
            }))
            result = report(schedule, [day], {'paper': state}, tip)

        t30 = result['origins']['paper']['by_day'][day.isoformat()]['capture_window']['a']
        day_ahead = result['day_ahead']['origins']['paper']['by_day'][day.isoformat()]['capture_window']['a']
        self.assertEqual(('unresolved', 'no_report'), (t30['moneyline']['fanduel'], t30['total']['fanduel']))
        self.assertEqual(('no_report', 'unresolved'),
                         (day_ahead['moneyline']['fanduel'], day_ahead['total']['fanduel']))
