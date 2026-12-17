import json
import unittest
from datetime import UTC, datetime, timedelta
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.nba import points_props as props

TIP = datetime(2026, 12, 17, 0, 30, tzinfo=UTC)
AT = TIP - timedelta(minutes=30)
FINAL = TIP + timedelta(hours=3)
GAME = dict(game_id='0022600380', tip_utc=TIP.isoformat(), status='scheduled', season='2026-27',
            home_id='1610612738', home_name='Boston Celtics', away_id='1610612752', away_name='New York Knicks')
GID = GAME['game_id']
PLAYERS = {str(i): f'Player Name{i}' for i in range(1, 7)}


def event() -> dict:
    odds = {}
    players = {}
    for pid, name in PLAYERS.items():
        player = f'PLAYER_{pid}_1_NBA'
        players[player] = dict(name=name, teamID='BOS_NBA')
        for side in props.SIDES:
            key = f'points-{player}-game-ou-{side}'
            line = 10 if pid == '2' else 15.5
            offer = dict(available=True, overUnder=str(line), odds='-110',
                         lastUpdatedAt=(AT - timedelta(minutes=2 if side == 'over' else 1)).isoformat())
            odds[key] = dict(oddID=key, statEntityID=player, sideID=side, byBookmaker={
                'draftkings': offer, 'fanduel': dict(offer, overUnder='18.5')})
    return dict(eventID='nba-provider-380', leagueID='NBA', type='match', odds=odds, players=players,
                status=dict(started=False, startsAt=TIP.isoformat()), teams={
                    'home': dict(teamID='BOS_NBA', names={'long': GAME['home_name']}),
                    'away': dict(teamID='NYK_NBA', names={'long': GAME['away_name']})})


def row(game, pid, minutes, points, stamp, **extras):
    return dict(game_id=game['game_id'], player_id=pid, name=PLAYERS.get(pid, PLAYERS['6']),
                provider='nba', league='nba', season=game['season'], team_id=game['home_id'],
                minutes=minutes, points=points, received_at=stamp.isoformat(), **extras)


def history():
    schedule, logs = {GID: GAME}, []
    stamp = AT - timedelta(seconds=1)
    for i in range(9):
        gid = f'00226000{i + 1:02}'
        tip = TIP - timedelta(days=2 + i)
        past = dict(GAME, game_id=gid, tip_utc=tip.isoformat(), status='final',
                    received_at=(tip + timedelta(hours=4)).isoformat())
        schedule[gid] = past
        for pid in PLAYERS:
            logs.append(row(past, pid, 20 if i % 2 else 40, 20 if i < 8 else 99, stamp,
                            known_at=(AT + timedelta(seconds=1) if i == 8 else stamp).isoformat()))
        # Two official IDs with the same normalized name and team: never guess.
        logs.append(row(past, '99', 20, 11, stamp))
    return schedule, logs, stamp


class PointsPropsTest(unittest.TestCase):
    def test_requires_same_player_book_line_and_pretip_clocks(self):
        for defect in ('line', 'book', 'stale', 'future', 'naive', 'player', 'unlisted', 'partial', 'after tip'):
            with self.subTest(defect=defect):
                payload = event()
                key = 'points-PLAYER_1_1_NBA-game-ou-under'
                odds = payload['odds'][key]
                books = odds['byBookmaker']
                offer = books.pop('draftkings')
                books.clear()
                payload['odds'][key.replace('under', 'over')]['byBookmaker'].pop('fanduel')
                books['betmgm' if defect == 'book' else 'draftkings'] = offer
                if defect == 'line':
                    offer['overUnder'] = '16.5'
                elif defect in ('stale', 'future', 'naive'):
                    offer['lastUpdatedAt'] = {'stale': (AT - timedelta(minutes=31)).isoformat(),
                                              'future': (AT + timedelta(seconds=1)).isoformat(),
                                              'naive': AT.replace(tzinfo=None).isoformat()}[defect]
                elif defect == 'player':
                    odds['statEntityID'] = 'OTHER_1_NBA'
                elif defect == 'unlisted':
                    del payload['players']['PLAYER_1_1_NBA']
                elif defect == 'partial':
                    del payload['odds'][key]
                received = TIP if defect == 'after tip' else AT
                pairs = list(props._pairs([payload], GAME, received))
                self.assertNotIn('PLAYER_1_1_NBA', {p['provider_player_id'] for p in pairs})
        q = next(props._pairs([event()], GAME, AT))
        self.assertEqual(15.5, q['line'])
        self.assertEqual((AT - timedelta(minutes=2)).isoformat(), q['provider_quote_at'])
        self.assertEqual(AT.isoformat(), q['received_at'])

    def test_probe_and_frozen_forward_grades(self):
        schedule, logs, stamp = history()
        final = dict(GAME, status='final', received_at=FINAL.isoformat(), home_points=101, away_points=100)
        log_ref = dict(dataset='players', rows=len(logs), sha='logs', key='log-key')
        log_task = dict(dataset='players', season=GAME['season'], observed_at=stamp.isoformat(),
                        request={'params': {'SeasonType': 'Regular Season'}}, manifests={'season': log_ref})
        box_ref = dict(dataset='boxscores', rows=4, sha='box', key='box-key')
        def box(when):
            return dict(dataset='teams', observed_at=when.isoformat(), manifests={'game': box_ref},
                        request={'endpoint': props.datasets.NBA_BOX, 'params': dict(props.live.FULL_GAME, GameID=GID)})

        body = json.dumps({'success': True, 'data': [event()], 'notice': 'provider diagnostic'}).encode()
        with TemporaryDirectory() as root, patch.dict('os.environ', {props.sgo.KEY: 'test-key'}), \
             patch.object(props.sgo.datasets, '_fetch', return_value=(200, {}, body)) as wire, \
             patch.object(props.live, 'current_schedule', side_effect=lambda _, at: (
                 dict(schedule, **{GID: final}) if at >= FINAL else schedule, 'schedule-sha')), \
             patch.object(props.official, 'observations', return_value=[log_task]) as observe, \
             patch.object(props, 'read_rows', return_value=logs) as read:
            probe = props.capture(root, None, GID, probe=True, now=lambda: AT)
            self.assertEqual({'draftkings': 6, 'fanduel': 6, 'betmgm': 0}, probe['paired_quotes_by_book'])
            self.assertTrue(probe['plan_filter_reported'])
            self.assertEqual([], props.report(root)['forecasts'])
            read.assert_not_called()
            url, params, headers = wire.call_args.args
            self.assertNotIn('test-key', url + str(params))
            self.assertEqual('test-key', headers['x-api-key'])
            self.assertEqual('points-PLAYER_ID-game-ou-over,points-PLAYER_ID-game-ou-under', params['oddID'])
            wire.reset_mock()
            # A response that arrives at tip cannot become a forecast even if the offers are still open.
            self.assertEqual(0, props.capture(root, None, GID, now=iter([AT, AT, TIP, TIP]).__next__)['forecasts'])
            issued = props.capture(root, None, GID, now=lambda: AT)
            self.assertEqual(5, issued['forecasts'])
            self.assertEqual(0, props.capture(root, None, GID, now=lambda: AT)['odds_requests'])
            self.assertEqual(2, wire.await_count)
            saved = props.report(root)['forecasts']
            self.assertEqual({'under': .25, 'over': .75, 'push': 0}, saved[0]['model']['probabilities'])
            self.assertEqual(['draftkings'] * 5, [r['quote']['bookmaker'] for r in saved])
            self.assertEqual(8, len(saved[0]['training']))
            self.assertEqual({'under': 0, 'over': .75, 'push': .25}, saved[1]['model']['probabilities'])
            box_at = FINAL + timedelta(minutes=1)
            observe.return_value = [box(FINAL - timedelta(minutes=1))]
            self.assertEqual({'settled': 0}, props.settle(root, None, now=lambda: box_at))
            observe.return_value = [box(box_at)]
            read.return_value = [row(final, '1', 30, 20, box_at), row(final, '2', 30, 10, box_at),
                                 row(final, '3', None, None, box_at, dnp=True), row(final, '5', 9, 0, box_at)]
            self.assertEqual({'settled': 4}, props.settle(root, None, now=lambda: box_at))
            self.assertEqual({'settled': 0}, props.settle(root, None, now=lambda: box_at + timedelta(seconds=1)))
            report = props.report(root)
            self.assertEqual({'over': 1, 'push': 1, 'dnp': 1, 'pending': 1, 'under': 1}, report['outcomes'])
            self.assertEqual(2, report['paired']['model']['rows'])
            self.assertEqual(2, report['paired']['book_no_vig']['rows'])
            self.assertAlmostEqual(.69314718056, report['paired']['book_no_vig']['log_loss'])
            self.assertEqual(.5, report['paired']['model']['calibration'][0]['observed_over_rate'])
            self.assertEqual({'win': 1, 'push': 1, 'dnp': 1, 'pending': 1, 'loss': 1}, report['paper']['counts'])
