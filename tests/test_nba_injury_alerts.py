import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from ballbuddy.nba import injury_alerts as alerts


TIP = datetime(2026, 11, 28, 2, 30, tzinfo=UTC)  # November 27, 9:30 PM Eastern
CUTOFF = TIP - timedelta(minutes=15)
NOW = TIP - timedelta(minutes=16)
UID = '1234567'
TOKEN = 'fake-provider-secret'
GAME = {'game_id': '101', 'home_id': '10', 'home_name': 'Portland Trail Blazers',
        'away_id': '20', 'away_name': 'Golden State Warriors', 'tip_utc': TIP}
GAMES = {'101': GAME}
ROSTER = {'10': {'99': 'Hansen Yang'}, '20': {'98': 'Jordan Example'}}
FEED = ('NBA Injury Update: 𝐇𝐚𝐧𝐬𝐞𝐧 𝐘𝐚𝐧𝐠 (Portland Trail Blazers) 𝐒𝐭𝐚𝐭𝐮𝐬 𝐂𝐡𝐚𝐧𝐠𝐞: '
        'Questionable → 𝐎𝐮𝐭 | Reason: Injury /Illness - Left Ankle Sprain '
        '#Warriors @ #Blazers | 11/27 9:30PM (ET) #DubNation #RipCity')


def raw(text=FEED, tid=1, published=NOW, **extra):
    return {'id': str(tid), 'text': text, 'createdAt': published.strftime('%a %b %d %H:%M:%S %z %Y'),
            'source': 'fixture client', 'author': {'id': UID, 'userName': alerts.ACCOUNT}, **extra}


def payload(*tweets, **extra):
    return {'userName': alerts.ACCOUNT, 'userId': UID, 'has_more': True, 'next_cursor': 'unread',
            'tweets': list(tweets), **extra}


def batch(*tweets, received=NOW):
    return {'tip_utc': TIP.isoformat(), 'cutoff': CUTOFF.isoformat(), 'received_at': received.isoformat(),
            **alerts._normalize(payload(*tweets), None)}


def official(status, published=NOW, received=NOW, **extra):
    return {'game_id': '101', 'team_id': '10', 'player_id': '99', 'tip_utc': TIP.isoformat(),
            'status': status, 'published_at': published.isoformat(), 'received_at': received.isoformat(),
            'source': 'https://official.nba.com/example.pdf', **extra}


class InjuryCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict('os.environ', {}, clear=True))
        self.clock = self.enterContext(patch.object(alerts, '_now', return_value=NOW))
        self.client_type = httpx.Client
        self.requests = []
        self.respond = lambda _: httpx.Response(200, json=payload(raw()))
        self.enterContext(patch.object(httpx, 'Client', side_effect=self.client))

    def client(self, **kwargs):
        def handle(request):
            self.requests.append(request)
            return self.respond(request)
        return self.client_type(transport=httpx.MockTransport(handle), **kwargs)

    def capture(self, tip=TIP, now=NOW):
        return alerts.capture(self.temp, tip, tip - timedelta(minutes=15), now, TOKEN)

    def test_shared_tip_is_counted_once_and_following_tip_uses_pinned_id(self):
        with ThreadPoolExecutor(max_workers=2) as threads:
            first, second = [future.result() for future in [threads.submit(self.capture) for _ in range(2)]]
        self.assertEqual(1, len(self.requests))
        self.assertEqual(first, second)
        self.assertEqual('ok', first['status'])
        self.assertEqual({'userName': alerts.ACCOUNT}, dict(self.requests[0].url.params))
        self.assertEqual(f'Bearer {TOKEN}', self.requests[0].headers['Authorization'])
        self.assertEqual(64, len(first['sha256']))
        self.assertEqual(NOW.isoformat(), first['received_at'])
        self.assertEqual(FEED, first['tweets'][0]['text'])
        self.assertEqual(first, alerts.read_batch(self.temp, TIP))
        later = timedelta(minutes=30)
        self.clock.return_value = NOW + later
        self.assertEqual('ok', self.capture(TIP + later, NOW + later)['status'])
        self.assertEqual({'userId': UID}, dict(self.requests[1].url.params))
        self.assertEqual(2, alerts.attempt_count(self.temp))

    def test_attempt_failure_is_durable_and_provider_error_is_never_logged(self):
        self.respond = lambda _: httpx.Response(429, text=TOKEN)
        failed = self.capture()
        self.assertEqual('http_error', failed['status'])
        self.assertEqual(429, failed['http_status'])
        self.respond = lambda _: httpx.Response(200, json=payload(raw()))
        self.assertEqual(failed, self.capture())
        self.assertEqual(1, len(self.requests))
        self.assertEqual(1, alerts.attempt_count(self.temp))
        self.assertNotIn(TOKEN, ''.join(path.read_text() for path in Path(self.temp).rglob('*') if path.is_file()))
        self.assertEqual({}, alerts.resolve(GAMES, ROSTER, failed, CUTOFF, [official('out')])[0])

    def test_interrupted_receipt_does_not_retry(self):
        def interrupt(_):
            raise KeyboardInterrupt
        self.respond = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.capture()
        self.assertIsNone(alerts.read_batch(self.temp, TIP))
        self.assertIsNone(self.capture())
        self.assertEqual(1, len(self.requests))
        self.assertEqual(1, alerts.attempt_count(self.temp))

    def test_cutoff_checks_actual_request_and_full_receipt_clocks(self):
        self.assertIsNone(self.capture(now=TIP - timedelta(minutes=18)))
        self.assertIsNone(self.capture(now=CUTOFF))
        self.clock.return_value = CUTOFF
        self.assertIsNone(self.capture())  # stale argument cannot authorize the request
        self.assertEqual([], self.requests)
        self.clock.side_effect = [NOW, NOW, NOW, CUTOFF]
        result = self.capture()
        self.assertEqual('late', result['status'])
        self.assertEqual(CUTOFF.isoformat(), result['received_at'])
        self.assertEqual({}, alerts.resolve(GAMES, ROSTER, result, CUTOFF)[0])
        self.assertEqual(result, alerts.read_batch(self.temp, TIP))
        self.assertEqual(1, len(self.requests))

    def test_wrong_account_and_wrong_author_never_bootstrap_ping(self):
        self.respond = lambda _: httpx.Response(200, json=payload(raw(), userName='Imposter'))
        self.assertEqual('wrong_account', self.capture()['status'])
        later = timedelta(minutes=30)
        self.clock.return_value = NOW + later
        self.respond = lambda _: httpx.Response(200, json=payload(raw(author={'id': '32', 'userName': alerts.ACCOUNT})))
        self.assertEqual('wrong_author', self.capture(TIP + later, NOW + later)['status'])
        self.assertEqual({'userName': alerts.ACCOUNT}, dict(self.requests[1].url.params))
        self.assertFalse((Path(self.temp) / 'injury-alerts' / 'account.json').exists())

    def test_independently_configured_pin_cannot_switch_silently(self):
        with patch.dict('os.environ', {'GETXAPI_NBA_INJURY_USER_ID': UID}):
            self.assertEqual('ok', self.capture()['status'])
        self.assertEqual({'userId': UID}, dict(self.requests[0].url.params))
        later = timedelta(minutes=30)
        self.clock.return_value = NOW + later
        with patch.dict('os.environ', {'GETXAPI_NBA_INJURY_USER_ID': '32'}):
            self.assertEqual('pin_conflict', self.capture(TIP + later, NOW + later)['status'])
        self.assertEqual(1, len(self.requests))

    def test_probe_is_separate_once_only_and_can_pin_for_a_later_capture(self):
        result = alerts.probe(self.temp, NOW, TOKEN)
        self.assertEqual({'status': 'ok', 'posts': 1, 'malformed_posts': 0, 'http_status': 200}, result)
        self.assertEqual(result, alerts.probe(self.temp, NOW, TOKEN))
        self.assertEqual(1, len(self.requests))
        self.assertEqual(0, alerts.attempt_count(self.temp))
        self.assertIsNone(alerts.read_batch(self.temp, TIP))
        saved = json.loads((Path(self.temp) / 'injury-alerts' / 'probe.json').read_text())
        self.assertEqual(FEED, saved['tweets'][0]['text'])
        decisions, stats = alerts.resolve(GAMES, ROSTER, {**saved, 'tip_utc': TIP, 'cutoff': CUTOFF}, CUTOFF)
        self.assertEqual({}, decisions)
        self.assertEqual('probe_ineligible', stats['batch_status'])
        self.assertEqual('ok', self.capture()['status'])
        self.assertEqual({'userId': UID}, dict(self.requests[1].url.params))
        self.assertEqual(1, alerts.attempt_count(self.temp))

    def test_http_probe_failure_spends_the_only_probe_attempt(self):
        self.respond = lambda _: httpx.Response(429, text=TOKEN)
        failed = alerts.probe(self.temp, NOW, TOKEN)
        self.respond = lambda _: httpx.Response(200, json=payload(raw()))
        self.assertEqual({'status': 'http_error', 'posts': 0, 'malformed_posts': 0, 'http_status': 429}, failed)
        self.assertEqual(failed, alerts.probe(self.temp, NOW, TOKEN))
        self.assertEqual(1, len(self.requests))
        self.assertEqual(0, alerts.attempt_count(self.temp))


class InjuryEvidenceTests(unittest.TestCase):
    def resolve(self, *tweets, games=GAMES, roster=ROSTER, received=NOW, reports=()):
        return alerts.resolve(games, roster, batch(*tweets, received=received), CUTOFF, reports)

    def test_structured_update_uses_arrow_and_binds_date_time_and_home_away(self):
        decisions, _ = self.resolve(raw())
        row, = decisions['101']
        self.assertEqual(('99', '10', 'out', False),
                         (row['player_id'], row['team_id'], row['status'], row['corroborated']))
        for text in (FEED.replace('11/27', '11/26'), FEED.replace('9:30PM', '9:00PM'),
                     FEED.replace('#Warriors @ #Blazers', '#Blazers @ #Warriors'),
                     FEED.replace('Portland Trail Blazers', 'Golden State Warriors')):
            with self.subTest(text=text):
                result, stats = self.resolve(raw(text))
                self.assertEqual({}, result)
                self.assertEqual(1, stats['unlinked'])

    def test_real_format_new_addition_and_mavs_alias(self):
        game = {**GAME, 'home_name': 'Dallas Mavericks', 'away_name': 'Milwaukee Bucks'}
        text = ('NBA Injury Update: 𝐇𝐚𝐧𝐬𝐞𝐧 𝐘𝐚𝐧𝐠 (Dallas Mavericks)\n'
                '𝐍𝐞𝐰 𝐀𝐝𝐝𝐢𝐭𝐢𝐨𝐧 | Status: 𝐐𝐮𝐞𝐬𝐭𝐢𝐨𝐧𝐚𝐛𝐥𝐞 | Reason: G League - Two-Way\n'
                '#Bucks @ #Mavs | 11/27 9:30PM (ET)\n#FearTheDeer #MFFL')
        decisions, _ = self.resolve(raw(text), games={'101': game})
        self.assertEqual('questionable', decisions['101'][0]['status'])
        probe = dict(batch(raw(text), received=TIP), kind='probe')
        self.assertEqual({}, alerts.resolve({'101': game}, ROSTER, probe, CUTOFF)[0])
        self.assertEqual('questionable', alerts.match_probe({'101': game}, ROSTER, probe, CUTOFF)[0]['101'][0]['status'])

    def test_direct_update_does_not_link_wrong_opponent_or_ambiguous_roster(self):
        result, _ = self.resolve(raw('Hansen Yang (left ankle sprain) is questionable tonight vs. Warriors'))
        self.assertEqual('questionable', result['101'][0]['status'])
        result, stats = self.resolve(raw('Warriors: Hansen Yang is out'), raw('Hansen Yang is out vs. Lakers', tid=2))
        self.assertEqual({}, result)
        self.assertEqual(2, stats['unlinked'])
        for roster in ({**ROSTER, '30': {'97': 'Hansen Yang'}}, {**ROSTER, '30': {'99': 'Hansen Yang'}}):
            result, _ = self.resolve(raw('Hansen Yang ruled out'), roster=roster)
            self.assertEqual({}, result)
        competing = {**GAMES, '102': {**GAME, 'game_id': '102', 'away_id': '30', 'away_name': 'Sacramento Kings',
                                      'tip_utc': TIP + timedelta(minutes=30)}}
        result, _ = self.resolve(raw('Hansen Yang ruled out'), games=competing)
        self.assertEqual({}, result)
        result, _ = self.resolve(raw(), games=competing)
        self.assertEqual('out', result['101'][0]['status'])

    def test_latest_unknown_or_conflicting_valid_update_wins_in_any_order(self):
        older = raw('Hansen Yang ruled out', published=NOW - timedelta(minutes=3))
        for correction in ('Hansen Yang status unknown', 'Hansen Yang out or available'):
            decisions, _ = self.resolve(raw(correction, tid=2), older)
            row, = decisions['101']
            self.assertEqual(('unknown', '2'), (row['status'], row['tweet_id']))
        decisions, stats = self.resolve(raw('Hansen Yang available'), raw('Hansen Yang out', tid=2))
        self.assertEqual('unknown', decisions['101'][0]['status'])
        self.assertEqual(['1', '2'], decisions['101'][0]['tweet_ids'])
        self.assertEqual(1, stats['conflicts'])

    def test_unsafe_phrasings_and_quoted_updates_are_not_used(self):
        decisions, stats = self.resolve(
            raw('Hansen Yang not ruled out'), raw('Hansen Yang may be out', tid=2),
            raw('Rumor: Hansen Yang is out', tid=3), raw(FEED, tid=4, quoted_tweet={'id': '30'}),
            raw(FEED, tid=5, retweeted_tweet={'id': '31'}), raw('Hansen Yang (ankle) is out?', tid=6),
            raw('Hansen Yang ruled out, Jordan Example available', tid=7), raw(tid='bad'),
        )
        self.assertEqual({}, decisions)
        self.assertEqual(2, stats['indirect'])
        self.assertEqual(1, stats['malformed_posts'])
        self.assertEqual(5, stats['unlinked'] + stats['unresolved_text'])

    def test_publication_and_receipt_are_independent_cutoffs(self):
        for published in (CUTOFF, NOW + timedelta(seconds=1), CUTOFF - timedelta(hours=8, seconds=1)):
            result, stats = self.resolve(raw(published=published))
            self.assertEqual({}, result)
            self.assertEqual(1, stats['rejected_clocks'])
        result, stats = self.resolve(raw(published=NOW - timedelta(minutes=3)), received=CUTOFF)
        self.assertEqual({}, result)
        self.assertEqual(1, stats['rejected_clocks'])

    def test_only_latest_valid_same_game_official_report_corroborates(self):
        newer = official('out')
        older = official('available', published=NOW - timedelta(minutes=2))
        contrary = official('available')
        result, stats = self.resolve(raw(), reports=(newer, older, official('available', received=CUTOFF),
                                                    official('available', team_id='20'),
                                                    official('available', tip_utc=(TIP + timedelta(minutes=30)).isoformat())))
        row, = result['101']
        self.assertTrue(row['corroborated'])
        self.assertEqual(newer['source'], row['official_evidence'][0]['source'])
        self.assertEqual(3, stats['official_rejected'])
        result, _ = self.resolve(raw(), reports=(older,))
        self.assertEqual(('out', False), (result['101'][0]['status'], result['101'][0]['corroborated']))
        for reports in ((contrary,), (newer, contrary)):
            result, stats = self.resolve(raw(), reports=reports)
            row, = result['101']
            self.assertEqual('unknown', row['status'])
            self.assertFalse(row['corroborated'])
            self.assertEqual(1, stats['conflicts'])
