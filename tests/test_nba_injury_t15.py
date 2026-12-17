import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ballbuddy.ingestion.storage import encode
from ballbuddy.nba import injury_preview as preview
from ballbuddy.nba import injury_t15 as study, pregame_market as market

TIP = datetime(2026, 12, 16, 1, tzinfo=UTC)
CUTOFF = TIP - study.LEAD


def game(gid, tip=TIP, home='H', away='A', **extra):
    return dict(game_id=gid, tip_utc=tip.isoformat(), home_id=home, away_id=away, status='scheduled') | extra


def final(gid, tip=TIP, **extra):
    recv = tip + timedelta(hours=9)
    return game(gid, tip, status='final', received_at=recv.isoformat(), home_points=110, away_points=100, **extra)


class InjuryPreviewTests(unittest.TestCase):
    def test_all_season_days_up_to_cutoff_restore_a_long_term_injury(self):
        season = '2026-27'
        old = final('old', TIP - timedelta(days=49), season=season)
        recent = final('recent', TIP - timedelta(days=2), season=season)
        before = (CUTOFF - timedelta(hours=1)).isoformat()

        def receipt(at, **days):
            return {'dataset': 'players', 'season': season, 'observed_at': at,
                    'request': {'params': {'SeasonType': 'Regular Season'}}, 'manifests': {
                        day: {'dataset': 'players', 'rows': 1, 'key': ref, 'sha': ref} for day, ref in days.items()}}

        def row(fixture, pid, name, **kwargs):
            return {'player_id': pid, 'game_id': fixture['game_id'], 'name': name, 'team_id': 'H',
                    'league': 'nba', 'provider': 'nba', 'season': season, 'received_at': before, **kwargs}

        logs = {'old': [row(old, '12', 'Anthony Edwards', minutes=33, plus_minus=8)],
                'recent': [row(recent, '13', 'Active Player'), row(recent, '14', 'Future Identity',
                                                                 known_at=CUTOFF.isoformat())]}
        observations = [receipt(before, oct='old', dec='recent'), receipt(CUTOFF.isoformat(), oct='too late')]
        schedule = {g['game_id']: g for g in (old, recent)}
        with TemporaryDirectory() as tmp, patch.object(study, '_inputs', return_value=([], None)), \
             patch.object(study.official, 'observations', return_value=observations), \
             patch.object(study, 'read_rows', side_effect=lambda _, ref, **kw: iter(logs[ref['key']])):
            players, _ = preview._player_inputs(Path(tmp).resolve(), None, schedule, {season}, CUTOFF)
        roster = preview._reported_roster(players, schedule, CUTOFF)
        self.assertEqual({('H', 'anthony edwards'): '12', ('H', 'active player'): '13'}, roster)
        other = {**logs['old'][0], 'game_id': 'recent', 'team_id': 'A'}
        self.assertNotIn(('H', 'anthony edwards'), preview._reported_roster([*players, other], schedule, CUTOFF))


class InjuryStudyTests(unittest.TestCase):
    def test_two_games_share_one_capture_and_freeze_on_the_original_cutoff(self):
        prior = final('prev', TIP - timedelta(days=2))
        games = {g['game_id']: g for g in (game('first'), game('second', home='B', away='C'), prior)}
        players = [dict(game_id='prev', player_id='12', team_id='H', name='A Player', received_at=prior['received_at'])]
        batch = {'status': 'ok', 'received_at': (CUTOFF - timedelta(seconds=30)).isoformat(), 'tweets': []}
        decisions = {'first': [{'player_id': '12', 'team_id': 'H', 'status': 'out', 'corroborated': True}]}
        points = {'first': {'baseline': .6, 'lineup': .52}, 'second': {'baseline': .45, 'lineup': .45}}
        clock = Mock(return_value=CUTOFF - timedelta(minutes=1))
        protocol = {'started_at': (CUTOFF - timedelta(hours=2)).isoformat(), 'manifest_sha256': 'frozen'}
        with TemporaryDirectory() as tmp, patch.object(study, '_protocol', return_value=(Path('model'), protocol)), \
             patch.object(study, '_inputs', return_value=(players, 'rotations')), \
             patch.object(study.live, 'current_schedule', return_value=(games, 'schedule')) as calendar, \
             patch.object(study.injury_alerts, 'read_batch', side_effect=[None, batch, batch]), \
             patch.object(study.injury_alerts, 'attempt_count', return_value=0), \
             patch.object(study.injury_alerts, 'capture', return_value=batch) as capture, \
             patch.object(study.injury_alerts, 'resolve', return_value=(decisions, {'matched': 1})) as resolve, \
             patch.object(study.injury_t15_model, 'score', return_value=points) as score:
            root = Path(tmp).resolve()
            self.assertEqual(1, study.tick(root, None, token='test-token', now=clock)['attempts'])
            self.assertEqual(0, study.tick(root, None, token='test-token', now=clock)['attempts'])
            capture.assert_called_once_with(root / study.STATE, TIP, CUTOFF, clock.return_value, 'test-token')
            score.assert_not_called()
            clock.return_value = CUTOFF + timedelta(seconds=15)
            self.assertEqual(2, study.tick(root, None, token='test-token', now=clock)['recorded'])
            calendar.assert_called_with(None, CUTOFF - study.TICK)
            self.assertEqual(CUTOFF, resolve.call_args.args[3])
            self.assertEqual(CUTOFF, score.call_args.args[-1])
            rows = {r['game_id']: r for r in study._records(root / study.STATE, 'predictions')}
            self.assertEqual(points['first'], rows['first']['predictions'])
            self.assertEqual([], rows['second']['decisions'])
            self.assertEqual(clock.return_value.isoformat(), rows['first']['issued_at'])
            clock.return_value = CUTOFF + study.ISSUE_WINDOW + study.TICK
            self.assertEqual(0, study.tick(root, None, token='test-token', now=clock)['recorded'])
            score.assert_called_once()

    def test_roster_uses_current_team_and_drops_equal_tip_conflicts(self):
        old, new, conflict, late = (final('old', TIP - timedelta(days=5)),
            final('new', TIP - timedelta(days=3), home='B'), final('other', TIP - timedelta(days=3), home='C'),
            final('late', TIP - timedelta(hours=12), home='D'))
        schedule = {g['game_id']: g for g in (old, new, conflict, late)}
        def appearance(g, player, **extra):
            return dict(game_id=g['game_id'], player_id=player, name=player,
                        team_id=g['home_id'], received_at=g['received_at']) | extra
        roster = study._roster([appearance(old, 'moved'), appearance(new, 'moved'), appearance(late, 'moved',
                               received_at=CUTOFF.isoformat()), appearance(new, 'conflicted'), appearance(conflict, 'conflicted')],
                               schedule, CUTOFF)
        self.assertEqual({'B': {'moved': 'moved'}}, dict(roster))

    def test_fresh_moneyline_benchmark_never_uses_cutoff_or_future_quotes(self):
        fixture = game('first')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / market.REUSE[0] / 'quotes'
            folder.mkdir(parents=True)
            day = TIP.astimezone(study.EASTERN).date().isoformat()
            def receipt(index, stamp, books, tip=TIP):
                stamp = stamp.isoformat()
                raw = {'source': 'sportsbookreview', 'date_eastern': day,
                       'responses': [{'market': 'moneyline', 'received_at': stamp, 'http_status': 200}],
                       'quotes': [{**fixture, 'tip_utc': tip.isoformat(), 'source': 'sportsbookreview', 'market': 'moneyline',
                                   'bookmaker': book, 'line': None, 'received_at': stamp,
                                   'prices_american': {'home': -125, 'away': 125}} for book in books]}
                (folder / f'{day}-{index}.json').write_bytes(encode(raw))
            receipt(1, CUTOFF - timedelta(minutes=3), ('fanduel', 'draftkings'))
            receipt(2, CUTOFF, ('betmgm',))
            receipt(3, CUTOFF - timedelta(seconds=15), ('caesars',), TIP + timedelta(minutes=2))
            receipt(4, CUTOFF - timedelta(minutes=11), ('fanatics',))
            p = study._market(root, {'first': fixture}, CUTOFF)['first']
        self.assertEqual(['draftkings', 'fanduel'], [row['book'] for row in p['books']])
        self.assertAlmostEqual(5 / 9, p['probability'])

    def test_report_scores_only_identical_settled_eligible_games_and_subsets(self):
        at = TIP + timedelta(days=1)
        values = [final('a'), final('b'), final('late', actual_tip=(CUTOFF + timedelta(seconds=5)).isoformat())]
        def forecast(fixture, p):
            return {**market._fixture(fixture), 'cutoff_at': CUTOFF.isoformat(), 'issued_at': (CUTOFF + timedelta(seconds=10)).isoformat(),
                    'predictions': {'baseline': .5, 'lineup': p}, 'market': {'probability': .6} if p != .5 else None,
                    'model_sha256': 'pinned', 'capture_status': 'ok'}
        protocol = {'started_at': (CUTOFF - timedelta(hours=1)).isoformat(), 'manifest_sha256': 'pinned'}
        result = study.evaluate({g['game_id']: g for g in values}, [forecast(values[0], .7),
                                forecast(values[1], .5), forecast(values[2], .7)], protocol, at)
        self.assertEqual(['late'], result['missing'])
        self.assertEqual(2, result['paired']['baseline']['games'])
        self.assertEqual(1, result['changed_paired']['lineup']['games'])
        self.assertEqual(1, result['market_paired']['market']['games'])
        self.assertLess(result['changed_market_paired']['lineup']['log_loss'], result['changed_market_paired']['baseline']['log_loss'])

    def test_official_confirmation_cannot_be_timestamped_at_the_deadline(self):
        with TemporaryDirectory() as tmp:
            state = Path(tmp).resolve()
            url = 'https://official.nba.com/nba-injury-report/'
            seen = CUTOFF - timedelta(minutes=1)
            study.confirm(state, {'first': game('first')}, 'first', 'H', '12', 'out', seen, url, seen)
            row, = study._records(state, 'official')
            self.assertEqual(seen.isoformat(), row['received_at'])
            self.assertEqual(TIP.isoformat(), row['tip_utc'])
            with self.assertRaisesRegex(ValueError, 'before T−15'):
                study.confirm(state, {'first': game('first')}, 'first', 'H', '12', 'out', seen, url, CUTOFF)
            with self.assertRaisesRegex(ValueError, 'official nba.com'):
                study.confirm(state, {'first': game('first')}, 'first', 'H', '12', 'out', seen, 'https://nba.com.example/a', seen)
