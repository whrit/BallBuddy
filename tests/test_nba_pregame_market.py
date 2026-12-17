import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.ingestion.storage import encode, sha256
from ballbuddy.nba import pregame_market as market

TIP = datetime(2026, 12, 16, 1, tzinfo=UTC)


def game(gid='g', tip=TIP):
    return {'game_id': gid, 'tip_utc': tip.isoformat(), 'home_id': 'H', 'away_id': 'A', 'status': 'scheduled'}


def receipt(root, origin, fixture, stamp, totals, *, suffix=''):
    day = market._day(fixture)
    directory = root / origin / 'quotes'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{day}-{stamp:%Y%m%dT%H%M%S%f}Z{suffix}.json'
    quotes = [{'source': 'sportsbookreview', 'game_id': fixture['game_id'], 'provider_event_id': 123,
               'bookmaker': book, 'market': 'total', 'line': line, 'received_at': stamp.isoformat(),
               'tip_utc': fixture['tip_utc'], 'prices_american': {'over': over, 'under': under}}
              for book, line, over, under in totals]
    path.write_bytes(encode({'source': 'sportsbookreview', 'date_eastern': day,
                            'requested_games': {fixture['game_id']: fixture['tip_utc']},
                            'responses': [{'market': kind, 'http_status': 200, 'received_at': stamp.isoformat()}
                                          for kind in market.sbr.MARKETS], 'quotes': quotes}))
    return path


class PregameMarketTests(unittest.TestCase):
    def test_reused_windows_frozen_entry_and_later_exact_or_moved_close(self):
        fixture = game()
        schedule = {'g': fixture}
        day_ahead = TIP - timedelta(hours=24, minutes=5)
        t30 = TIP - timedelta(minutes=31)
        close = TIP - timedelta(minutes=2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = market.version_path(root, 'pregame', market.VERSION)
            version.mkdir(parents=True)
            (version / 'model').write_bytes(b'pinned')
            (version / 'manifest.json').write_bytes(encode({'format': 1, 'regime': 'pregame', 'version': market.VERSION,
                                                           'files': {'model': sha256(b'pinned')}, 'models': {}}))
            state = root / market.STATE
            earlier = receipt(root, 'nba-pregame-paper', fixture, day_ahead, [('fanduel', 220, -110, -110)])
            peer_rows = [('fanduel', 220, 120, -130), ('draftkings', 221, -110, -110), ('bet365', 220, -110, -110),
                         ('sugarhouse', 220, -110, -110), ('bet_rivers_co', 220, -110, -110), ('caesars', 221, -110, -110)]
            used = receipt(root, 'nba-pregame-forecasts', fixture, t30, peer_rows)
            receipt(root, 'nba-pregame-forecasts', fixture, TIP - timedelta(minutes=29), [('fanduel', 244, -110, -110)])
            receipt(root, 'nba-pregame-forecasts', fixture, close - timedelta(minutes=1), [('fanduel', 220, -120, 105)])
            receipt(root, 'nba-pregame-forecasts', fixture, close, [('fanduel', 222, -120, 105), ('draftkings', 221, -120, 105)])
            receipt(root, 'nba-pregame-forecasts', fixture, TIP, [('draftkings', 240, -130, 120)])
            totals = {('g', line): {market.MODEL: {'over': .54, 'under': .36, 'push': .1}} for line in (220, 221)}
            with patch.object(market.live, 'current_schedule', return_value=(schedule, 'schedule')), \
                 patch.object(market.sbr, 'capture') as capture, \
                 patch.object(market.pregame, 'score_slate', return_value=({}, totals)):
                market.tick(root, None, capture=True, now=lambda: day_ahead)
                market.tick(root, None, capture=True, now=lambda: t30)
                market.tick(root, None, capture=True, now=lambda: t30 + timedelta(seconds=5))
                market.tick(root, None, capture=True, now=lambda: close)
                self.assertFalse(market._records(state, 'closes'))
                market.tick(root, None, now=lambda: TIP + timedelta(minutes=6))
                capture.assert_not_called()
            rows = {row['slot']: row for row in market._records(state, 'predictions')}
            self.assertEqual(set(rows), {'day_ahead', 't30'})
            self.assertEqual(rows['day_ahead']['offers'][0]['receipt']['file'], earlier.name)
            t30_offers = {q['bookmaker']: q for q in rows['t30']['offers']}
            fan = t30_offers['fanduel']
            self.assertEqual(fan['receipt']['file'], used.name)
            self.assertEqual(set(fan['peers']), {'bet365', 'bet_rivers_co'})
            self.assertEqual(fan['peers']['bet365']['prices_american'], {'over': -110, 'under': -110})
            self.assertEqual({q['bookmaker'] for q in rows['t30']['reference_quotes']},
                             {'bet365', 'bet_rivers_co', 'sugarhouse', 'caesars'})
            self.assertAlmostEqual(fan['ballbuddy_probability'], .60)
            self.assertEqual(fan['receipt_age_seconds'], 0)
            self.assertIsNone(t30_offers['draftkings']['peer_probability'])
            self.assertFalse({'price_clv', 'observed_close'} & fan.keys())
            report = market.evaluate(schedule, rows.values(), market._records(state, 'closes'), [],
                                     {'started_at': day_ahead.isoformat()}, TIP + timedelta(minutes=6))
            closes = {q['bookmaker']: q['closing_comparison'] for q in report['closing_comparisons'] if q['slot'] == 't30'}
            self.assertEqual(closes['fanduel']['line_move'], 2)
            self.assertNotIn('price_clv', closes['fanduel'])
            self.assertEqual(closes['draftkings']['status'], 'exact')
            self.assertGreater(closes['draftkings']['price_clv']['over']['implied_probability_delta_pp'], 0)
            self.assertEqual(report['cutoffs']['t30']['markets']['total']['peers_missing'], 1)
            coverage = market._receipt_coverage(root, schedule, {'started_at': day_ahead.isoformat()}, TIP, None)
            self.assertEqual(coverage['t30']['reference_only_books']['bet365']['total'], {'captured': 1, 'missing': 0})
            self.assertEqual(coverage['day_ahead']['anchor_books']['draftkings']['total'], {'captured': 0, 'missing': 1})

    def test_opt_in_capture_requests_only_uncovered_fixtures_once(self):
        old, new = game('covered'), game('uncovered')
        at = TIP - timedelta(minutes=39)
        schedule = {g['game_id']: g for g in (old, new)}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = market.version_path(root, 'pregame', market.VERSION)
            version.mkdir(parents=True)
            (version / 'manifest.json').write_bytes(b'{}')
            receipt(root, 'nba-pregame-forecasts', old, at, [])

            def failed_capture(state, fixtures, clock):
                target, = fixtures
                path = receipt(root, state.name, target, clock(), [])
                path.write_bytes(encode({'source': 'sportsbookreview', 'requested_games': {target['game_id']: target['tip_utc']},
                                         'error': 'ReadTimeout', 'responses': [], 'quotes': []}))

            with patch.object(market.live, 'current_schedule', return_value=(schedule, 'schedule')), \
                 patch.object(market.sbr, 'capture', side_effect=failed_capture) as capture:
                market.tick(root, None, now=lambda: at)
                capture.assert_not_called()
                market.tick(root, None, capture=True, now=lambda: at)
                market.tick(root, None, capture=True, now=lambda: at + timedelta(minutes=3))
                self.assertEqual(capture.call_args.args[1], [new])
                capture.assert_called_once()

    def test_earlier_actual_tip_identity_and_no_after_cutoff_issuance(self):
        fixture = game()
        window_end = TIP - timedelta(minutes=30)
        started = window_end - timedelta(minutes=30)
        offer = {'market': 'total', 'line': 222.5, 'ballbuddy_probability': .8, 'peer_probability': .55}
        row = {**fixture, 'slate': market._day(fixture), 'slot': 't30', 'offers': [offer]}
        valid = {**row, 'issued_at': window_end.isoformat()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt(root, 'nba-pregame-forecasts', fixture, TIP - timedelta(minutes=6), [('fanduel', 220, -110, -110)])
            fixture['actual_tip'] = (TIP - timedelta(minutes=7)).isoformat()
            seen, _ = market._sbr_receipts(root, {'g': fixture}, TIP)
            self.assertNotIn('g', seen)
        self.assertTrue(market._entry_valid(valid, fixture))
        self.assertFalse(market._entry_valid({**row, 'issued_at': (window_end + timedelta(microseconds=1)).isoformat()}, fixture))
        result = market.evaluate({'g': {**fixture, 'home_id': 'different'}}, [valid], [], [],
                                 {'started_at': started.isoformat()}, TIP)
        self.assertEqual(result['cutoffs']['t30']['missing_games'], ['g'])

    def test_mixture_uses_prior_slates_and_availability_with_minimum_support(self):
        schedule, rows, settlements = {}, [], {}
        as_of = TIP + timedelta(days=3)
        examples = [(TIP - timedelta(days=day), TIP + timedelta(hours=2), .90, .51) for day in range(5) for _ in range(6)]
        examples += [(as_of - timedelta(hours=4), as_of - timedelta(hours=1), .01, .99),
                     (TIP - timedelta(days=1), as_of, .01, .99)]
        for i, (tip, settled, p, peer) in enumerate(examples):
            fixture = game(str(i), tip)
            schedule[str(i)] = fixture
            rows.append({**fixture, 'slate': market._day(fixture), 'slot': 't30',
                         'issued_at': (tip - timedelta(minutes=31)).isoformat(),
                         'offers': [{'market': 'total', 'line': 215.5, 'ballbuddy_probability': p, 'peer_probability': peer}]})
            settlements[market._key(fixture)] = {'available_at': settled.isoformat(), 'recorded_at': settled.isoformat(), 'score': [110, 108]}
        args = settlements, schedule, market._day(game(tip=as_of)), 't30', 'total', as_of
        self.assertIsNone(market._mixture(rows[1:], *args)['ballbuddy_weight'])
        fit = market._mixture(rows, *args)
        self.assertEqual((fit['games'], fit['slates'], fit['offers'], fit['ballbuddy_weight']), (30, 5, 30, 1))
        self.assertEqual(fit['fitted_at'], as_of.isoformat())

    def test_paired_cohorts_exclude_pushes_and_weight_games_equally(self):
        first, second = game('a'), game('b')
        at = TIP + timedelta(hours=3)
        quoted = (TIP - timedelta(minutes=32)).isoformat()
        final = {'available_at': at.isoformat(), 'recorded_at': at.isoformat(), 'score': [111, 109]}
        q = {'market': 'total', 'bookmaker': 'fanduel', 'line': 219.5, 'received_at': quoted,
             'prices_american': {'over': 120, 'under': -130}, 'ballbuddy_probability': .75, 'peer_probability': .5,
             'blend_probability': None}
        rows = [{**first, 'slot': 't30', 'issued_at': quoted, 'offers': [q, {**q, 'bookmaker': 'betmgm'},
                                                                       {**q, 'bookmaker': 'draftkings', 'line': 220}]},
                {**second, 'slot': 't30', 'issued_at': quoted,
                 'offers': [{**q, 'line': 220.5, 'blend_probability': .6}, {**q, 'peer_probability': None}]}]
        output = market.evaluate({'a': first, 'b': second}, rows, [], [{**k, **final} for k in (first, second)],
                                 {'started_at': (TIP - timedelta(days=2)).isoformat()}, at)
        totals = output['cutoffs']['t30']['markets']['total']
        self.assertEqual((totals['offers'], totals['push_offers'], totals['peers_missing']), (5, 1, 1))
        self.assertEqual((totals['paired']['offers'], totals['paired']['games']), (3, 2))
        self.assertAlmostEqual(totals['paired']['models']['ballbuddy']['brier'], (.25**2 + .75**2) / 2)
        triad = totals['paired_with_fit']
        self.assertEqual((triad['offers'], triad['games']), (1, 1))
        self.assertAlmostEqual(triad['models']['blend']['brier'], .6**2)
        self.assertAlmostEqual(triad['models']['ballbuddy']['brier'], .75**2)
