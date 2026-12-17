import json
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from ballbuddy import dashboard_nba as board

AT = datetime(2026, 12, 12, 23, tzinfo=UTC)
DAY = date(2026, 12, 12)
TIP = datetime(2026, 12, 13, 2, tzinfo=UTC)
GAME = dict(game_id='0022600341', tip_utc=TIP.isoformat(), status='scheduled', season='2026-27',
            home_id='1610612763', away_id='1610612749', home_name='Memphis Grizzlies', away_name='Milwaukee Bucks')
GID = GAME['game_id']


def odds_event():
    return dict(sport_key='basketball_nba', id='odds-event', commence_time=TIP.isoformat(),
                home_team=GAME['home_name'], away_team=GAME['away_name'], bookmakers=[
                    dict(key='draftkings', last_update=(AT - timedelta(minutes=2)).isoformat(), markets=[
                        dict(key='h2h', last_update=(AT - timedelta(minutes=3)).isoformat(), outcomes=[
                            dict(name=GAME['away_name'], price=145), dict(name=GAME['home_name'], price=-165)]),
                        dict(key='totals', outcomes=[
                            dict(name='Under', point=221, price=-115), dict(name='Over', point=221, price=-105)]),
                    ]),
                ])


def sgo_event():
    odds = {odd_id: {'byBookmaker': {'draftkings': {
        'available': True, 'odds': price, 'lastUpdatedAt': (AT - timedelta(minutes=age)).isoformat()}}}
            for odd_id, price, age in (
                ('points-home-game-ml-home', '-165', 3), ('points-away-game-ml-away', '+145', 1),
                ('points-all-game-ou-over', '-105', 2), ('points-all-game-ou-under', '-115', 1))}
    for side in ('over', 'under'):
        odds[f'points-all-game-ou-{side}']['byBookmaker']['draftkings']['overUnder'] = '221'
    return dict(leagueID='NBA', type='match', eventID='sgo-1', status=dict(started=False, startsAt=TIP.isoformat()),
                teams={side: {'names': {'long': GAME[f'{side}_name']}} for side in ('home', 'away')}, odds=odds)


def quote(book, market, minutes, line=None, **changes):
    return dict(source='sportsbookreview', bookmaker=book, game_id=GID, market=market, line=line,
                received_at=(AT - timedelta(minutes=minutes)).isoformat(), tip_utc=TIP.isoformat(),
                provider_quote_at=None, prices_american=dict(home=-135, away=115) if market == 'moneyline'
                else dict(over=-105, under=-115)) | changes


def receipt(state, suffix, quotes, responses=None):
    folder = state / 'quotes'
    folder.mkdir(parents=True, exist_ok=True)
    if responses is None:
        responses = [dict(market=q['market'], received_at=q['received_at'], http_status=200) for q in quotes]
    (folder / f'{DAY}-{suffix}.json').write_text(json.dumps(dict(
        source='sportsbookreview', date_eastern=DAY.isoformat(), quotes=quotes, responses=responses)))


def populate(root):
    receipt(root / 'nba-pregame-forecasts', 'original', [
        quote('fanduel', 'moneyline', 35), quote('fanduel', 'total', 12, 218.5),
        quote('draftkings', 'total', 6, 219,
              prices_american=dict(over=-118, under=102)), quote('betmgm', 'total', 45, 219.5),
    ])
    receipt(root / 'nba-pregame-market', 'study', [quote('draftkings', 'moneyline', 8)])
    receipt(root / 'nba-slate-preview', 'recent', [quote('fanduel', 'total', 4, 219)])


def manifest(*_):
    return {'source_sha256': board.pregame.shadow.source_pins(), 'features': ['bayes_away', 'bayes_home'],
            'data_sha256': 'fixture',
            'models': {mid: {'training_cutoff': '2025-04-01T00:00:00Z'} for mid in board.pregame.MODELS}}


def load_model(spec, _path):
    if spec.file == 'bayesian.json':
        return {'pooled': [[0, 0]], 'draws': 128, 'seed': 42}
    if spec.file == 'pregame-ensemble.json':
        return {'moneyline': 0.5, 'total': 0.5}
    if spec.file == 'xgb-moneyline.ubj':
        return SimpleNamespace(predict_proba=lambda x: np.tile([0.37, 0.63], (len(x), 1)))

    def totals(x):
        by_line = {219: [0.25, 0.20, 0.55], 219.5: [0.32, 0.20, 0.48], 221: [0.70, 0.15, 0.15]}
        lines = x[:, -1].tolist()
        if len(lines) != len(set(lines)):
            raise AssertionError('Each posted line must be scored exactly once for the fixture')
        return np.array([by_line[line] for line in lines])

    return SimpleNamespace(predict_proba=totals)


class NbaBoardTests(unittest.TestCase):
    def test_receipts_reject_mismatched_selections_without_erasing_older_quotes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, preview = root / 'nba-pregame-forecasts', root / 'nba-slate-preview'
            populate(root)
            (preview / f'{DAY}-broken.json').write_text('{')
            receipt(preview, 'invalid', [
                quote('fanduel', 'total', 2, 223.5, prices_american={'over': -110}),
                quote('fanduel', 'total', 1, 224, tip_utc=(TIP + timedelta(hours=1)).isoformat()),
                quote('fanduel', 'total', 0, 225, received_at='bad clock'),
                quote('betmgm', 'total', -1, 226),
                quote('consensus', 'total', 1, 227),
                quote('betmgm', 'moneyline', 0, prices_american={'home': -110, 'away': '110'}),
                quote('fanduel', 'total', 0, 228, received_at=TIP.isoformat()),
            ])
            wrong_market = quote('draftkings', 'total', 0, 229)
            receipt(preview, 'wrong-market', [wrong_market], [
                dict(market='moneyline', received_at=wrong_market['received_at'], http_status=200),
                dict(market='total', received_at=wrong_market['received_at'], http_status=503),
            ])
            fixtures = {GID: GAME}
            day = [DAY.isoformat()]
            sources = [live, preview, root / 'nba-pregame-market']
            selected = board.slate.captured_quotes(sources, day, fixtures, AT)
            after_tip = board.slate.captured_quotes(sources, day, fixtures, TIP)
        self.assertEqual(5, len(selected))
        self.assertEqual(219, selected[GID, 'fanduel', 'total']['line'])
        self.assertEqual(219, selected[GID, 'draftkings', 'total']['line'])
        self.assertEqual(219.5, selected[GID, 'betmgm', 'total']['line'])
        self.assertEqual((AT - timedelta(minutes=35)).isoformat(), selected[GID, 'fanduel', 'moneyline']['received_at'])
        self.assertEqual(219, after_tip[GID, 'fanduel', 'total']['line'])
        self.assertNotIn((GID, 'betmgm', 'moneyline'), selected)

    def test_refresh_keeps_saved_receipts_on_empty_response_and_reprices_new_quotes(self):
        with TemporaryDirectory() as tmp, patch.object(board, 'CloudflareStore'), \
             patch.object(board.slate.live, 'clock', return_value=AT) as clock, \
             patch.object(board.slate.live, 'current_schedule', return_value=({GID: GAME}, 'schedule')) as schedule, \
             patch.object(board, 'read_manifest', side_effect=manifest), \
             patch.object(board.pregame, '_read_rows', return_value=([], 'fixture')), \
             patch.object(board.pregame, 'pregame_features', return_value={'bayes_home': 110, 'bayes_away': 109}), \
             patch.object(board.pregame.Model, 'load', load_model), \
             patch.object(board, '_player_forecasts', return_value={}), \
             patch.object(board.sgo_preview, 'getenv', return_value='test-sgo-key'), \
             patch.object(board.odds_preview, 'getenv', return_value='test-odds-key'), \
             patch.object(board.odds_preview.datasets, 'fetch') as fetch:
            sgo_response = {'success': True, 'data': []}

            def provider(task):
                if task['provider'] == board.sgo_preview.SOURCE:
                    return 200, {}, json.dumps(sgo_response).encode()
                return 200, {'x-requests-last': '2'}, json.dumps([odds_event()]).encode()

            fetch.side_effect = provider
            root = Path(tmp)
            populate(root)
            dashboard = Path(__file__).resolve().parents[1] / 'src/ballbuddy/dashboard.py'
            app = AppTest.from_file(str(dashboard)).run()
            schedule.assert_called_once()
            schedule.reset_mock()
            app.sidebar.text_input[0].set_value(str(root)).run()
            self.assertFalse(app.exception)
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('Milwaukee Bucks at Memphis Grizzlies', html)
            self.assertIn('FanDuel</th><th scope="col">DraftKings</th><th scope="col">BetMGM', html)
            self.assertIn('<td>219</td><td>219</td><td>219.5</td>', html)
            self.assertIn('<td>-105 / -115</td><td>-118 / +102</td><td>-105 / -115</td>', html)
            self.assertIn('<td>0.0% / 0.0% / 100.0%</td><td>0.0% / 0.0% / 100.0%</td><td>0.0% / 100.0% / 0.0%</td>', html)
            self.assertIn('<td>55.0% / 25.0% / 20.0%</td><td>55.0% / 25.0% / 20.0%</td><td>60.0% / 40.0% / 0.0%</td>', html)
            self.assertIn('aria-label="Projected winners by model"', html)
            self.assertIn('<strong>Memphis Grizzlies</strong><span>81.5%</span>', html)
            self.assertIn('Paper candidate · Memphis Grizzlies', html)
            self.assertIn('<dt>Best price</dt><dd>-135 · DraftKings</dd>', html)
            self.assertIn('<dt>Quote age</dt><dd>8m</dd>', html)
            self.assertIn('<td>27.5% / 12.5% / 60.0%</td><td>27.5% / 12.5% / 60.0%</td><td>30.0% / 70.0% / 0.0%</td>', html)
            self.assertIn('<strong>Stale</strong> · Dec 12, 5:25 PM ET · 35m ago', html)
            self.assertIn('Dec 12, 5:56 PM ET · 4m ago', html)
            self.assertIn('No quote', html)
            app.selectbox(key='nba_board_market').select('Game total').run()
            app.selectbox(key='nba_board_model').select('XGBoost').run()
            app.multiselect(key='nba_board_books').set_value(['draftkings']).run()
            schedule.assert_called_once()
            fetch.assert_not_called()
            filtered = next(item.proto.body for item in app.get('html') if '<article class="bb-slate">' in item.proto.body)
            self.assertFalse(any('Projected winners by model' in item.proto.body for item in app.get('html')))
            for hidden in ('Moneyline', 'Bayesian', 'Pregame ensemble', 'FanDuel', 'BetMGM'):
                self.assertNotIn(hidden, filtered)
            app.button(key='nba_board_refresh').click().run()
            fetch.assert_called_once()
            request = fetch.call_args.args[0]
            self.assertEqual('/v2/events/', request['endpoint'])
            self.assertEqual('fanduel,draftkings,betmgm', request['params']['bookmakerID'])
            self.assertEqual('false', request['params']['started'])
            self.assertEqual(set(sgo_event()['odds']), set(request['params']['oddID'].split(',')))
            self.assertIn(filtered, [item.proto.body for item in app.get('html')])
            self.assertTrue(any('SportsGameOdds refresh returned no usable' in e.value for e in app.warning))
            fetch.reset_mock()
            clock.return_value = AT + timedelta(seconds=1)
            app.button(key='nba_board_odds_fallback').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(['sportsgameodds', 'odds'], [call.args[0]['provider'] for call in fetch.call_args_list])
            request = fetch.call_args_list[-1].args[0]
            self.assertEqual('/v4/sports/basketball_nba/odds', request['endpoint'])
            self.assertEqual({'regions': 'us', 'bookmakers': 'fanduel,draftkings,betmgm', 'markets': 'h2h,totals',
                              'oddsFormat': 'american', 'dateFormat': 'iso', 'commenceTimeFrom': '2026-12-13T02:00:00Z',
                              'commenceTimeTo': '2026-12-13T02:00:00Z'}, request['params'])
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('<td>221</td>', html)
            self.assertIn('<td>15.0% / 70.0% / 15.0%</td>', html)
            self.assertIn('Odds API · updated Dec 12, 5:58 PM ET', html)
            self.assertIn('Received Dec 12, 6:00 PM ET', html)
            self.assertTrue(any('SportsGameOdds returned no usable quotes. Used 2 API credits.' in e.value for e in app.caption))
            self.assertFalse(board.slate.captured_quotes([root / board.odds_preview.STATE], [DAY.isoformat()],
                                                        {GID: GAME}, clock.return_value))

            app.selectbox(key='nba_board_market').select('Both').run()
            self.assertIn('-165 · DraftKings · Odds API', '\n'.join(item.proto.body for item in app.get('html')))
            clock.return_value = AT + timedelta(minutes=28)
            app.button(key='nba_board_load').click().run()
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('No fresh moneyline quote', html)
            self.assertNotIn('Estimated edge', html)
            self.assertIn('Stale</strong> · Odds API · updated Dec 12, 5:57 PM ET', html)
            self.assertEqual(2, fetch.call_count)
            clock.return_value = AT + timedelta(seconds=2)
            fetch.reset_mock()
            sgo_response['data'] = [sgo_event()]
            app.selectbox(key='nba_board_market').select('Game total').run()
            app.button(key='nba_board_odds_fallback').click().run()
            fetch.assert_called_once()
            self.assertEqual('sportsgameodds', fetch.call_args.args[0]['provider'])
            refreshed = next(item.proto.body for item in app.get('html') if '<article class="bb-slate">' in item.proto.body)
            self.assertIn('<td>221</td>', refreshed)
            self.assertIn('<td>15.0% / 70.0% / 15.0%</td>', refreshed)
            self.assertTrue(any('1 moneyline and 1 total book quotes' in e.value for e in app.caption))
            app.selectbox(key='nba_board_market').select('Both').run()
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('<dt>Best price</dt><dd>-165 · DraftKings · SportsGameOdds</dd>', html)
            self.assertIn('SportsGameOdds · updated Dec 12, 5:57 PM ET', html)
            self.assertFalse(board.slate.captured_quotes([root / board.sgo_preview.STATE], [DAY.isoformat()],
                                                        {GID: GAME}, clock.return_value))
            app.date_input(key='nba_board_day').set_value(DAY + timedelta(days=1)).run()
            self.assertFalse(any('<article class="bb-slate">' in item.proto.body for item in app.get('html')))
            self.assertTrue(any('No upcoming NBA' in e.value for e in app.info))
            app.button(key='nba_board_odds_fallback').click().run()
            fetch.assert_called_once()

    def test_odds_api_rejects_ambiguous_and_incomplete_offers(self):
        api = board.odds_preview
        for defect in ('wrong league', 'different tip', 'reversed teams', 'duplicate fixture', 'different event IDs',
                       'partial', 'different total lines', 'old update', 'future update', 'misformatted update', 'tip passed'):
            with self.subTest(defect=defect):
                event = odds_event()
                book = event['bookmakers'][0]
                moneyline, total = book['markets']
                games, events, when = [GAME], [event], AT
                if defect == 'wrong league':
                    event['sport_key'] = 'basketball_ncaab'
                elif defect == 'different tip':
                    event['commence_time'] = (TIP + timedelta(seconds=1)).isoformat()
                elif defect == 'reversed teams':
                    event['away_team'], event['home_team'] = event['home_team'], event['away_team']
                elif defect == 'duplicate fixture':
                    games.append(dict(GAME, game_id='0022600342'))
                elif defect == 'different event IDs':
                    events.append(dict(event, id='other-event', bookmakers=[]))
                elif defect == 'partial':
                    away, home = moneyline['outcomes']
                    book['markets'] = [dict(moneyline, outcomes=[away])]
                    event['bookmakers'].append(dict(book, key='fanduel', markets=[dict(moneyline, outcomes=[home])]))
                elif defect == 'different total lines':
                    book['markets'] = [total]
                    total['outcomes'][1]['point'] = 220.5
                elif defect == 'tip passed':
                    when = TIP
                    moneyline['last_update'] = total['last_update'] = TIP.isoformat()
                else:
                    stamp = {'old update': (AT - timedelta(minutes=31)).isoformat(),
                             'future update': (AT + timedelta(seconds=1)).isoformat(), 'misformatted update': 'now'}[defect]
                    moneyline['last_update'] = total['last_update'] = stamp
                self.assertEqual([], api._pairs(events, games, board.BOOKS, when, board.STALE))

    def test_sgo_pairs_are_open_exact_and_use_the_older_side_clock(self):
        api = board.sgo_preview
        accepted = list(api._pairs([sgo_event()], [GAME], board.BOOKS, AT, board.STALE))
        self.assertEqual(['moneyline', 'total'], [q['market'] for q in accepted])
        self.assertEqual((AT - timedelta(minutes=3)).isoformat(), accepted[0]['provider_quote_at'])
        self.assertEqual({'home': -165, 'away': 145}, accepted[0]['prices_american'])
        self.assertEqual(221, accepted[1]['line'])
        for defect in ('wrong tip', 'reversed', 'live', 'duplicate', 'closed', 'cross-book', 'different total',
                       'stale', 'future', 'absent clock'):
            with self.subTest(defect=defect):
                event = sgo_event()
                over = event['odds']['points-all-game-ou-over']['byBookmaker']
                if defect == 'wrong tip':
                    event['status']['startsAt'] = (TIP + timedelta(seconds=1)).isoformat()
                elif defect == 'reversed':
                    teams = event['teams']
                    teams['home'], teams['away'] = teams['away'], teams['home']
                elif defect == 'live':
                    event['status']['live'] = True
                elif defect == 'closed':
                    over['draftkings']['available'] = False
                elif defect == 'cross-book':
                    over['fanduel'] = over.pop('draftkings')
                elif defect == 'different total':
                    over['draftkings']['overUnder'] = '221.5'
                elif defect in ('stale', 'future', 'absent clock'):
                    stamp = {'stale': AT - timedelta(minutes=31), 'future': AT + timedelta(seconds=1),
                             'absent clock': None}[defect]
                    over['draftkings']['lastUpdatedAt'] = stamp and stamp.isoformat()
                events = [event, dict(event, eventID='sgo-2')] if defect == 'duplicate' else [event]
                rows = list(api._pairs(events, [GAME], board.BOOKS, AT, board.STALE))
                self.assertNotIn('total', [q['market'] for q in rows])
                if defect in ('wrong tip', 'reversed', 'live', 'duplicate'):
                    self.assertEqual([], rows)

    def test_sgo_limits_and_partial_pages_do_not_retry_or_expose_provider_body(self):
        api = board.sgo_preview
        with TemporaryDirectory() as tmp, patch.object(api, 'getenv', return_value='test-key'), \
             patch.object(api.datasets, 'fetch') as fetch:
            for status, body, message in ((429, b'private quota response', 'object limit'),
                                          (403, b'private auth response', 'HTTP 403'),
                                          (200, b'{"success":true,"nextCursor":"private-cursor","data":[]}', 'incomplete slate')):
                with self.subTest(status=status):
                    fetch.reset_mock(return_value=True)
                    fetch.return_value = status, {}, body
                    with self.assertRaisesRegex(board.odds_preview.Unavailable, message) as error:
                        api.capture(Path(tmp), DAY, [GAME], board.BOOKS, lambda: AT, board.STALE)
                    self.assertNotIn('private', str(error.exception))
                    fetch.assert_called_once()

    def test_sgo_uses_header_auth_and_does_not_persist_the_key(self):
        api = board.sgo_preview
        raw = json.dumps({'success': True, 'data': [sgo_event()], 'notice': 'provider text'}).encode()
        with TemporaryDirectory() as tmp, patch.dict('os.environ', {api.KEY: 'sgo-fixture-key'}), \
             patch.object(api.datasets, '_fetch', return_value=(200, {}, raw)) as wire:
            root = Path(tmp)
            quotes, message = api.capture(root, DAY, [GAME], board.BOOKS, lambda: AT, board.STALE)
            self.assertEqual({'moneyline', 'total'}, {q['market'] for q in quotes})
            self.assertIn('plan filtering', message)
            self.assertNotIn('provider text', message)
            wire.assert_awaited_once()
            url, params, headers = wire.call_args.args
            self.assertEqual('https://api.sportsgameodds.com/v2/events/', url)
            self.assertEqual('sgo-fixture-key', headers['x-api-key'])
            self.assertNotIn('sgo-fixture-key', str(params))
            receipt_path, = (root / api.STATE / 'quotes').glob('*.json')
            self.assertNotIn('sgo-fixture-key', receipt_path.read_text())

    def test_stale_unconfirmed_schedule_never_spends_odds_quota(self):
        with TemporaryDirectory() as tmp, patch.object(board, 'CloudflareStore'), \
             patch.object(board.slate.live, 'clock', return_value=AT), \
             patch.object(board.slate.live, 'preview_schedule', return_value=({GID: GAME}, AT, AT - timedelta(days=2), False)), \
             patch.object(board.sgo_preview.datasets, 'fetch') as fetch, patch.object(board.pregame, 'score_slate') as score:
            app = AppTest.from_string(f'from pathlib import Path\nfrom ballbuddy.dashboard_nba import render\nrender(Path({tmp!r}))').run()
            app.button(key='nba_board_odds_fallback').click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any('forecasts and quote requests are paused' in w.value for w in app.warning))
            self.assertIn('Milwaukee Bucks at Memphis Grizzlies', '\n'.join(e.proto.body for e in app.get('html')))
            fetch.assert_not_called()
            score.assert_not_called()

    def test_odds_api_fallback_failures_keep_the_saved_board(self):
        api = board.odds_preview
        with TemporaryDirectory() as tmp, patch.object(board, 'CloudflareStore'), \
             patch.object(board.slate.live, 'clock', return_value=AT), \
             patch.object(board.slate.live, 'current_schedule', return_value=({GID: GAME}, 'schedule')), \
             patch.object(board, 'read_manifest', side_effect=ValueError('model unavailable')), \
             patch.object(board, '_player_forecasts', return_value={}), \
             patch.object(board.sgo_preview, 'getenv', return_value=''), \
             patch.object(api, 'getenv') as key, patch.object(api.datasets, 'fetch') as fetch:
            root = Path(tmp)
            populate(root)
            for token, response, message in (
                ('', None, 'ODDS_API_KEY is not configured'),
                ('test-key', (429, {}, b'internal-error-body'), 'HTTP 429'),
                ('test-key', RuntimeError('internal-error-body'), 'Odds API request failed'),
                ('test-key', (200, {}, b'internal-error-body'), 'Could not read or save'),
                ('test-key', (200, {'x-requests-last': '0'}, b'[]'), 'Used 0 API credits'),
            ):
                with self.subTest(message=message):
                    key.return_value = token
                    fetch.reset_mock()
                    fetch.side_effect = response if isinstance(response, RuntimeError) else None
                    fetch.return_value = response
                    _, _, quotes, _, _, refresh, *_ = board.load_board(root, DAY, True, 'season-v1',
                                                                     allow_odds_fallback=True)
                    self.assertFalse(refresh.counts)
                    self.assertIn(message, refresh.detail)
                    self.assertNotIn('internal-error-body', refresh.detail)
                    self.assertIn('SPORTS_ODDS_API_KEY_HEADER is not configured', refresh.detail)
                    self.assertEqual(1 if token else 0, fetch.call_count)
                    self.assertEqual(quote('draftkings', 'moneyline', 8), quotes[GID, 'draftkings', 'moneyline'])

    def test_missing_cloud_setting_names_the_setting_without_starting_a_read(self):
        with patch.object(board, 'CloudflareStore', side_effect=RuntimeError('Set R2_BUCKET first')), \
             patch.object(board.slate.live, 'current_schedule') as schedule:
            app = AppTest.from_string(
                'from pathlib import Path\nfrom ballbuddy.dashboard_nba import render\nrender(Path("data"))'
            ).run()
            self.assertIn('`R2_BUCKET` is missing', app.error[0].value)
            schedule.assert_not_called()

    def test_forecast_identifies_away_favorites_and_does_not_pick_at_displayed_even_odds(self):
        forecasts = {GID: {'pregame-ensemble': {'home_win': .335, 'away_win': .665},
                           'bayesian': {'home_win': .5001, 'away_win': .4999}}}
        table = board._slate_forecasts([GAME], forecasts, ['Pregame ensemble', 'Bayesian', 'XGBoost'], {}, ['fanduel'], AT)
        self.assertIn('<strong>Milwaukee Bucks</strong><span>66.5%</span>', table)
        self.assertIn('<strong>Toss-up</strong><span>50.0% each</span>', table)
        self.assertIn('<td><span>Unavailable</span></td>', table)
        self.assertIn('No saved moneyline quote', table)

    def test_paper_screen_can_prefer_underdog_and_pass_on_stale_or_thin_prices(self):
        score = {'home_win': .70, 'away_win': .30}
        fresh = (GID, 'draftkings', 'moneyline')
        stale = (GID, 'fanduel', 'moneyline')
        offers = {
            fresh: quote('draftkings', 'moneyline', 30, prices_american=dict(home=-300, away=300)),
            stale: quote('fanduel', 'moneyline', 31, prices_american=dict(home=-600, away=450)),
        }
        cell = board._paper_price(GAME, score, offers, ['draftkings', 'fanduel'], AT)
        self.assertIn('Paper candidate · Milwaukee Bucks', cell)
        self.assertIn('+300 · DraftKings', cell)
        self.assertIn('25.0%', cell)
        self.assertIn('+20.0% return', cell)
        offers.pop(fresh)
        cell = board._paper_price(GAME, score, offers, ['fanduel'], AT)
        self.assertIn('<strong>Pass</strong><span>No fresh moneyline quote', cell)
        self.assertNotIn('Estimated edge', cell)
        self.assertNotIn('+450', cell)
        offers[fresh] = quote('draftkings', 'moneyline', 2, prices_american=dict(home=-300, away=250))
        cell = board._paper_price(GAME, score, offers, ['draftkings'], AT)
        self.assertIn('Pass · Milwaukee Bucks', cell)
        self.assertIn('+5.0% return', cell)

    def test_parlay_uses_distinct_games_and_rejects_thin_or_stale_ticket_prices(self):
        other = dict(GAME, game_id='0022600342', home_name='Atlanta Hawks', away_name='Boston Celtics')
        all_predictions = {g['game_id']: {'pregame-ensemble': {'home_win': .60, 'away_win': .40}}
                           for g in (GAME, other)}
        player = dict(team='Memphis Grizzlies', player_name='Ja Morant', player_id='ja',
                      reported_status='Day-To-Day', status='questionable', updated_at=AT, reason='Ankle')
        players = {GID: board.PlayerForecast(.25, .33, 'ESPN preview', [player]),
                   other['game_id']: board.PlayerForecast(.8, None, 'Preview')}
        with patch.object(board, 'load_board', return_value=(AT, [GAME, other], {}, all_predictions, {}, None, None, players, None, None, True)), \
             patch.object(board.slate.live, 'clock', return_value=AT) as clock:
            app = AppTest.from_string(
                'from pathlib import Path\nfrom ballbuddy.dashboard_nba import render\nrender(Path("data"))'
            ).run()
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('<th scope="col">Player rotation</th><th scope="col">Injury-adjusted</th>', html)
            self.assertIn('<strong>Milwaukee Bucks</strong><span>75.0%</span>', html)
            self.assertIn('<strong>Milwaukee Bucks</strong><span>67.0%</span><span>ESPN preview</span>', html)
            self.assertIn('<span>80.0%</span><span>Preview</span><span>Rotation only · no usable injury inputs</span>', html)
            self.assertIn('<td>Ja Morant</td><td>Day-To-Day</td><td>Questionable</td>', html)
            app.selectbox(key='nba_parlay_first').select((GID, 'home')).run()
            second = app.selectbox(key='nba_parlay_second')
            self.assertEqual(['Boston Celtics to win · 9:00 PM ET', 'Atlanta Hawks to win · 9:00 PM ET'], second.options)
            second.select((other['game_id'], 'home')).run()
            price_key = f'nba_parlay_price_{GID}_home_{other["game_id"]}_home'
            age_key = f'nba_parlay_age_{GID}_home_{other["game_id"]}_home'
            app.text_input(key=price_key).set_value('170')
            app.text_input(key=age_key).set_value('0')
            app.button(key='nba_parlay_check').click().run()
            self.assertIn('Enter signed American odds', app.error[0].value)
            app.text_input(key=price_key).set_value('+170')
            app.button(key='nba_parlay_check').click().run()
            html = '\n'.join(item.proto.body for item in app.get('html'))
            self.assertIn('<td>37.0%</td><td>36.0%</td><td>2.78</td><td>-2.8%</td>', html)
            self.assertTrue(any('**Pass**' in line.value for line in app.markdown))
            app.text_input(key=price_key).set_value('+180')
            app.button(key='nba_parlay_check').click().run()
            self.assertTrue(any('**Pass**' in line.value for line in app.markdown))
            app.text_input(key=price_key).set_value('+300')
            app.text_input(key=age_key).set_value('5')
            app.button(key='nba_parlay_check').click().run()
            self.assertTrue(any('**Paper candidate**' in line.value for line in app.markdown))
            app.text_input(key=age_key).set_value('6')
            app.button(key='nba_parlay_check').click().run()
            self.assertTrue(any('quote is older than 5 minutes' in line.value for line in app.markdown))
            app.text_input(key=age_key).set_value('0')
            clock.return_value = AT + timedelta(minutes=31)
            app.button(key='nba_parlay_check').click().run()
            self.assertTrue(any('forecast is older than 30 minutes' in line.value for line in app.markdown))
            clock.return_value = TIP
            app.run()
            self.assertFalse(any(w.label == 'Check paper price' for w in app.button))

    def test_hedge_calculator_compares_cashout_and_both_lose_without_a_live_slate(self):
        with patch.object(board, 'load_board', return_value=(AT, [], {}, {}, {}, None, None, {}, None, None, True)) as load, \
             patch.object(board.slate.live, 'clock', return_value=AT):
            app = AppTest.from_string(
                'from pathlib import Path\nfrom ballbuddy.dashboard_nba import render\nrender(Path("data"))'
            ).run()
            status = app.selectbox(key='nba_hedge_status')
            status.select('Won (or original is a single)').run()
            for key, value in {'stake': '10', 'payout': '30', 'odds': '+100', 'age': '5', 'cashout': '13.25'}.items():
                app.text_input(key=f'nba_hedge_{key}').set_value(value)
            app.button(key='nba_hedge_compare').click().run()
            self.assertFalse(app.exception)

            def outcomes():
                return next((e.proto.body for e in app.get('html') if 'aria-label="Hedge outcomes"' in e.proto.body), '')

            self.assertIn('Full hedge</th><td>$15.00</td><td>$5.00</td><td>$5.00</td>', outcomes())
            self.assertIn('Partial hedge (50%)</th><td>$7.50</td><td>$12.50</td><td>-$2.50</td>', outcomes())
            self.assertIn('Cash out</th><td>$0.00</td><td>$3.25</td><td>$3.25</td>', outcomes())
            self.assertNotIn('Both tickets lose', outcomes())
            app.selectbox(key='nba_hedge_status').select('Still unresolved')
            app.button(key='nba_hedge_compare').click().run()
            self.assertIn('<th scope="col">Both tickets lose</th>', outcomes())
            self.assertIn('Full hedge</th><td>$15.00</td><td>$5.00</td><td>$5.00</td><td>-$25.00</td>', outcomes())
            self.assertIn('Cash out</th><td>$0.00</td><td>$3.25</td><td>$3.25</td><td>$3.25</td>', outcomes())
            app.text_input(key='nba_hedge_age').set_value('6')
            app.button(key='nba_hedge_compare').click().run()
            self.assertIn('enter a quote age of 0–5', app.error[0].value)
            self.assertEqual('', outcomes())
            app.text_input(key='nba_hedge_age').set_value('0')
            app.text_input(key='nba_hedge_payout').set_value('10')
            app.button(key='nba_hedge_compare').click().run()
            self.assertIn('winning payout must include stake plus profit', app.error[0].value)
            app.selectbox(key='nba_hedge_status').select('Lost').run()
            self.assertTrue(any('already lost' in e.value for e in app.info))
            self.assertEqual('', outcomes())
            load.assert_called_once()

    def test_hedge_can_lock_in_a_loss_and_checks_both_sides_of_cent_rounding(self):
        for payout, odds, full in ((1200, -400, ('Full hedge', 960, -760, -760)),
                                   (3001, 125, ('Full hedge', 1334, 667, 668))):
            with self.subTest(odds=odds):
                self.assertEqual(full, board._hedge_payoffs(1000, payout, odds, 50, None, False)[2])

    def test_espn_preview_uses_matching_statuses_and_can_update_the_dashboard_past_cutoff(self):
        old_tip = AT - timedelta(hours=1)
        old = dict(GAME, game_id='prior', status='final', tip_utc=old_tip.isoformat(),
                   received_at=(AT - timedelta(minutes=1)).isoformat())
        game = dict(GAME, season='2026-27')
        model = board.injury_t15.injury_t15_model
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            artifact = board.version_path(root, model.REGIME, board.injury_t15.VERSION)
            artifact.mkdir(parents=True)
            (artifact / 'manifest.json').write_text(json.dumps({
                'training_cutoff': (AT - timedelta(days=1)).isoformat()}))

            def espn_row(name, note, *, status='Day-To-Day', code='GTD', return_date=None):
                return dict(athlete={'displayName': name}, shortComment=note, status=status, date=AT.isoformat(),
                            details={'fantasyStatus': {'abbreviation': code}, 'returnDate': return_date})

            teams = {'memphis grizzlies': [
                espn_row('Ja Morant', "Morant is doubtful for Saturday's game against the Bucks."),
                espn_row('Jaren Jackson Jr.', 'Will be evaluated before tip.'),
                espn_row('Brandon Clarke', "Clarke has been ruled out for Saturday's game against Boston.",
                         status='Out', code='OUT', return_date='2026-12-27'),
                espn_row('Zach Edey', 'Recovering from surgery.', status='Out', code='OUT', return_date='2026-12-27'),
                espn_row('Santi Aldama', 'Recovering from surgery.', status='Out', code='OUT', return_date=DAY.isoformat()),
                espn_row('Unmatched Player', "Ruled out for Saturday's game against Milwaukee.", status='Out', code='OUT'),
            ]}
            roster = {(game['home_id'], name): name for name in ('ja morant', 'jaren jackson jr.', 'brandon clarke',
                                                                 'zach edey', 'santi aldama')}
            received = AT + timedelta(seconds=5)
            score = {GID: {'baseline': .58, 'lineup': .61, 'actionable_players': 2,
                           'rotation_players': {'home': 1, 'away': 1}}}
            with patch.object(board.injury_preview, '_player_inputs', return_value=([], 'inputs')), \
                 patch.object(board.injury_preview, '_reported_roster', return_value=roster), \
                 patch.object(board.espn_injuries, 'fetch', return_value=(received, game['season'], teams)) as fetch, \
                 patch.object(model, 'score', return_value=score) as scorer:
                schedule, games = {GID: game, 'prior': old}, {GID: game}
                points = board._player_forecasts(root, None, schedule, games, AT)
                self.assertEqual(.61, points[GID].adjusted)
                self.assertEqual('ESPN preview · 6:00 PM ET', points[GID].source)
                self.assertEqual({GID: game}, scorer.call_args.args[1])
                decisions = scorer.call_args.args[4][GID]
                self.assertEqual([('Ja Morant', 'doubtful', False), ('Zach Edey', 'out', False)],
                                 [(row['player_name'], row['status'], row['corroborated']) for row in decisions])
                cutoff = TIP - board.injury_t15.LEAD
                self.assertEqual(cutoff, scorer.call_args.args[-1])
                fetch.assert_called_once()
                frozen = root / board.results.STATE / 'forecasts' / f'{board.pregame_market._key(game)}.json'
                frozen.parent.mkdir(parents=True)
                saved = json.dumps({**game, 'issued_at': cutoff.isoformat(), 'actionable_players': 0,
                                    'probabilities': {'injury_baseline': .58, 'injury': .58}})
                frozen.write_text(saved)
                fetch.return_value = (cutoff + timedelta(seconds=5), game['season'], teams)
                with patch.object(board.slate.live, 'current_schedule', return_value=(schedule, 'schedule')):
                    late = board._player_forecasts(root, None, schedule, games, cutoff)[GID]
                self.assertEqual(.61, late.adjusted)
                self.assertIn('ESPN preview', late.source)
                self.assertEqual(saved, frozen.read_text())
                self.assertEqual(cutoff, scorer.call_args.args[-1])
                fetch.return_value = (TIP, game['season'], teams)
                score[GID].update(actionable_players=0, lineup=.58)
                self.assertIsNone(board._player_forecasts(root, None, schedule, games, AT)[GID].adjusted)
                self.assertEqual({}, scorer.call_args.args[4])
                fetch.side_effect = board.httpx.ConnectError('offline')
                fallback = board._player_forecasts(root, None, schedule, games, AT)[GID]
                self.assertEqual((.58, None), (fallback.baseline, fallback.adjusted))
                self.assertIn('ESPN unavailable', fallback.source)
                fetch.reset_mock()
                with patch.object(board.slate.live, 'current_schedule', return_value=(schedule, 'schedule')):
                    board._player_forecasts(root, None, schedule, games, TIP)
                with patch.object(board.results, '_injuries', return_value=(
                        {GID: {'status': 'official_report'}}, {GID: [{'status': 'available'}]})):
                    official = board._player_forecasts(root, None, schedule, games, AT)[GID]
                fetch.assert_not_called()
                self.assertIn('Official NBA preview', official.source)
                self.assertEqual({GID: [{'status': 'available'}]}, scorer.call_args.args[4])

    def test_parlay_stress_is_bounded_at_extreme_leg_probabilities(self):
        joint, base, stressed = board._parlay_edges(0, 1, 5)
        self.assertEqual((0, -1, -1), (joint, base, stressed))
        joint, base, stressed = board._parlay_edges(.99, .99, 2)
        self.assertAlmostEqual(.9801, joint)
        self.assertLess(stressed, base)
        self.assertAlmostEqual(.84, stressed)
