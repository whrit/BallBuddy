import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ballbuddy.nba import results as r

TIP = datetime(2026, 12, 15, 2, tzinfo=UTC)
CUTOFF = TIP - r.study.LEAD
GAME = {'game_id': '0022600363', 'tip_utc': TIP.isoformat(), 'season': '2026-27', 'neutral': False,
        'home_id': 'H', 'away_id': 'A', 'home_name': 'Home', 'away_name': 'Away', 'status': 'scheduled',
        'received_at': (CUTOFF - timedelta(hours=1)).isoformat()}
GID = GAME['game_id']


def quote(cutoff, book, home=-110, away=-110):
    return dict(game_id=GID, tip_utc=TIP.isoformat(), market='moneyline', bookmaker=book, source='sportsbookreview',
                provider_event_id=1, received_at=cutoff.isoformat(), prices_american={'home': home, 'away': away})


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.state = self.root / r.STATE
        self.schedule = {GID: GAME}
        self.protocol = {'started_at': (CUTOFF - timedelta(hours=1)).isoformat(), 'manifest_sha256': {}}
        self.enterContext(patch.object(r, '_protocol', return_value=((Path('v3'), Path('injury')), self.protocol)))
        self.calendar = self.enterContext(patch.object(r.study.live, 'current_schedule', side_effect=self.schedule_at))
        self.enterContext(patch.object(r.preview, '_player_inputs', return_value=([], 'input-sha')))
        self.enterContext(patch.object(r, 'read_manifest', return_value={}))
        self.v3 = self.enterContext(patch.object(r.pregame, 'score_slate', return_value=(
            {GID: {'pregame-ensemble': {'home_win': .65}, 'xgb-moneyline': {'home_win': .5}}}, {})))
        self.injury = self.enterContext(patch.object(r.study.injury_t15_model, 'score', return_value=(
            {GID: {'baseline': .52, 'lineup': .52, 'actionable_players': 0}})))

    def schedule_at(self, _, at):
        return self.schedule, f'schedule:{at.isoformat()}'

    def make_quotes(self, *quotes):
        day = r.market._day(GAME)
        r.study._put(self.root, f'nba-pregame-forecasts/quotes/{day}-sample.json', {
            'date_eastern': day, 'source': 'sportsbookreview', 'quotes': list(quotes),
            'responses': [{'market': 'moneyline', 'http_status': 200, 'received_at': q['received_at']} for q in quotes]})

    def test_one_frozen_comparison_includes_passes_and_only_uses_pretip_inputs(self):
        recent = CUTOFF - timedelta(minutes=1)
        self.make_quotes(quote(recent, 'draftkings'), quote(recent, 'fanduel', -115, 105),
                         quote(CUTOFF, 'draftkings', -800, 700), quote(recent, 'betrivers'),
                         quote(recent, 'sugarhouse'), quote(CUTOFF - r.QUOTE_AGE - r.study.TICK, 'betmgm'))
        self.assertEqual(0, r.tick(self.root, None, now=lambda: recent)['recorded'])
        clock = Mock(return_value=CUTOFF + timedelta(seconds=10))
        self.assertEqual(1, r.tick(self.root, None, now=clock)['recorded'])
        self.assertEqual(0, r.tick(self.root, None, now=clock)['recorded'])
        self.v3.assert_called_once()
        self.assertEqual(CUTOFF, self.v3.call_args.args[-1])
        self.assertEqual(CUTOFF, self.injury.call_args.args[-1])
        row, = r.report(self.root)['forecasts']
        self.assertEqual('pending', row['status'])
        self.assertEqual('missing_report', row['injury_status'])
        self.assertEqual({'betrivers', 'draftkings', 'fanduel'}, {q['operator'] for q in row['quotes']})
        self.assertTrue(all(q['received_at'] == recent.isoformat() for q in row['quotes']))
        self.assertEqual(median(q['home_no_vig'] for q in row['quotes']), row['probabilities']['market'])
        self.assertIsNone(row['paper']['xgboost'])
        self.assertEqual('home', row['paper']['ensemble']['side'])
        final_at = TIP + timedelta(hours=3)
        self.schedule[GID] = {**GAME, 'received_at': final_at.isoformat(), 'status': 'final',
                              'home_points': 124, 'away_points': 106}
        r.tick(self.root, None, now=lambda: final_at)
        result = r.report(self.root)
        final, = result['forecasts']
        self.assertEqual(([124, 106], 'Home', 'final'), (final['score'], final['winner'], final['status']))
        self.assertEqual(row['probabilities'], final['probabilities'])
        xgb = result['metrics']['market_paired']['xgboost']
        self.assertEqual((1, .25, 1.), (xgb['games'], xgb['brier'], xgb['calibration']['home_win_rate']))
        self.assertAlmostEqual(.693147, xgb['log_loss'], places=6)
        self.assertEqual(0, result['metrics']['injury_evidence_paired']['injury']['games'])
        self.assertEqual(1, result['paper']['xgboost']['passes'])
        self.assertAlmostEqual(100 / 110, result['paper']['ensemble']['roi'])

    def test_missed_window_and_reschedule_dont_backfill_or_grade_wrong_game(self):
        late = CUTOFF + r.study.ISSUE_WINDOW + r.study.TICK
        clock = Mock(side_effect=[CUTOFF, CUTOFF, late])
        self.assertEqual(0, r.tick(self.root, None, now=clock)['recorded'])
        self.assertFalse(r.report(self.root)['forecasts'])
        self.assertEqual(0, r.tick(self.root, None, now=lambda: late)['recorded'])
        issued = CUTOFF + timedelta(seconds=10)
        self.assertEqual(1, r.tick(self.root, None, now=lambda: issued)['recorded'])
        moved = TIP + timedelta(days=1)
        self.schedule[GID] = {**GAME, 'tip_utc': moved.isoformat()}
        r.tick(self.root, None, now=lambda: late)
        row, = r.report(self.root)['forecasts']
        self.assertEqual(('rescheduled', None, None), (row['status'], row['winner'], row['probabilities']['market']))

    def test_report_receipt_exact_cutoff_is_late_and_conflicts_remain_unknown(self):
        before = CUTOFF - timedelta(minutes=1)
        payload = {'source': 'https://official.nba.com/injury', 'published_at': before.isoformat(),
                   'games': {GID: [['Away', 'Player', 'out', 'official']]}}
        self.assertEqual(1, r.add_injury_report(self.root, None, payload, now=lambda: before))
        with self.assertRaises(ValueError):
            r.add_injury_report(self.root, None, payload, now=lambda: CUTOFF)
        rows = r.study._records(self.state, 'official-injuries')
        records, decisions = r._injuries(rows, self.schedule, {('A', 'player'): '12'}, CUTOFF)
        self.assertEqual('official_report', records[GID]['status'])
        self.assertEqual('12', decisions[GID][0]['player_id'])
        contrary = {**rows[0], 'entries': [['Away', 'Player', 'available', 'official']]}
        late = {**contrary, 'received_at': CUTOFF.isoformat()}
        self.assertEqual((records, decisions),
                         r._injuries([*rows, late], self.schedule, {('A', 'player'): '12'}, CUTOFF))
        self.assertEqual(({GID: {'status': 'conflicting_reports'}}, {}),
                         r._injuries([*rows, contrary], self.schedule, {}, CUTOFF))
