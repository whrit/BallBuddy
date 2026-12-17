import unittest
from collections import defaultdict
from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

SPEC = spec_from_file_location('nba_holdout_evaluate', Path(__file__).resolve().parents[1] / 'scripts' / 'nba_holdout_evaluate.py')
h = module_from_spec(SPEC)
SPEC.loader.exec_module(h)


def fixture(gid, tip, receipt, status, **extra):
    return dict(game_id=gid, league='nba', season='2026-27', season_type='regular', provider='nba',
                home_id='H', away_id='A', tip_utc=tip.isoformat(), received_at=receipt.isoformat(),
                status=status, source=receipt.isoformat(), neutral=False, **extra)


class HoldoutTest(unittest.TestCase):
    def test_whole_dates_and_gap(self):
        start = h.START
        watermark = h.midnight(start + 5 * h.DAY)
        for last_count, total in ((6, 300), (8, 302)):
            with self.subTest(last_count=last_count):
                days = {start: list(range(294)), start + 2 * h.DAY: list(range(last_count)),
                        start + 3 * h.DAY: ['not included']}
                games, dates, gap, ready = h.cohort(start, watermark, days, lambda _, ids: ids)
                self.assertTrue(ready)
                self.assertIsNone(gap)
                self.assertEqual(total, len(games))
                self.assertEqual([294, 0, last_count], [d['games'] for d in dates])

        def checked(day, ids):
            if day == start + h.DAY:
                raise h.Blocked('unresolved fixture')
            return ids

        games, dates, gap, ready = h.cohort(start, watermark, days, checked)
        self.assertFalse(ready)
        self.assertEqual((294, 1, 'unresolved fixture'), (len(games), len(dates), gap))

    def test_actual_receipt_and_postponement(self):
        tip = h.midnight(h.START) + timedelta(hours=18)
        watermark = h.midnight(h.START + 2 * h.DAY)
        scheduled = fixture('g', tip, tip - timedelta(days=1), 'scheduled')
        final = fixture('g', tip, tip + timedelta(hours=3), 'final')
        after = fixture('g', tip, tip + timedelta(hours=1), 'scheduled', known_at=(tip - timedelta(days=1)).isoformat())
        result = lambda rows, latest={'g'}: h.qualify({'g': rows}, latest, {}, defaultdict(list), (set(), {}, {}), watermark)
        self.assertIn('Missing actual pretip', result([after, final])[2])
        self.assertIn('disappeared', result([scheduled, final], set())[2])
        self.assertEqual(1, len(result([scheduled, final])[0]))
        decision = tip - timedelta(hours=2)
        decision_final = {**final, 'decision_at': decision.isoformat()}
        rows = result([scheduled, decision_final])[0]
        self.assertEqual(decision.isoformat(), rows[0]['schedule']['decision_at'])
        later = tip + h.DAY
        postpone = fixture('g', tip, tip - timedelta(hours=1), 'postponed')
        moved = fixture('g', later, tip + timedelta(hours=1), 'scheduled')
        played = fixture('g', later, later + timedelta(hours=2), 'final')
        games, dates, gap, _ = result([scheduled, postpone, moved, played])
        self.assertIsNone(gap)
        self.assertEqual([0, 1], [d['games'] for d in dates])
        self.assertEqual(later.isoformat(), games[0]['schedule']['tip_utc'])

    def test_source_coverage_and_final_revision_clocks(self):
        tip = h.midnight(h.START) + timedelta(hours=10)
        known = tip + timedelta(hours=2)
        original = fixture('first', tip, known, 'final', known_at=known.isoformat(), home_points=109, away_points=101)
        correction = {**original, 'received_at': (known + timedelta(hours=1)).isoformat(), 'home_points': 110}
        conflicting = {**correction, 'home_points': 112}
        final_time = (known + timedelta(hours=4)).isoformat()
        future = {**correction, 'final_at': final_time}
        snapshots = lambda *rows: [{'games': [r]} for r in rows]
        history, labels = h.replay_revisions(snapshots(original, correction, future), {}, known + timedelta(hours=2))
        self.assertEqual(110, labels['first']['home_points'])
        self.assertNotIn('known_at', history[0])
        with self.assertRaisesRegex(h.Blocked, 'equal-clock'):
            h.replay_revisions(snapshots(original, correction, conflicting), {}, known + timedelta(hours=2))
        second_tip = tip + h.DAY
        future_schedule = fixture('second', second_tip, tip, 'scheduled')
        future_final = fixture('second', second_tip, second_tip + timedelta(hours=2), 'final')
        prior_schedule = fixture('first', tip, tip - h.DAY, 'scheduled')
        result = h.qualify({'first': [prior_schedule, original], 'second': [future_schedule, future_final]},
                           {'first', 'second'}, {}, defaultdict(list), (set(), {}, {}), h.midnight(h.START + 2 * h.DAY))
        self.assertEqual(1, len(result[0]))
        self.assertIn('Unverified prior team/player/advanced', result[2])

    def test_causal_forecast_and_date_weighted_metrics(self):
        tip = h.midnight(h.START) + timedelta(hours=18)
        early = fixture('history', tip - h.DAY, tip - timedelta(hours=16), 'final', home_points=105, away_points=94)
        selected = [{'schedule': h.schedule_for([fixture('test', tip, tip - h.DAY, 'scheduled')], tip)}]
        own = fixture('test', tip, tip + timedelta(hours=3), 'final', home_points=202, away_points=91)
        fresh = {'games': [early, own], 'players': [], 'teams': []}
        forecasts = h.forecasts_for(selected, {'games': [], 'players': [], 'teams': []}, {}, fresh)
        row = forecasts[0]
        self.assertEqual((tip - h.US).isoformat(), row['cutoff'])
        self.assertEqual(2.0, row['logistic_design'][-1])
        self.assertTrue(h.zero_odds(row))
        self.assertNotIn('target', row)
        targets = [{**row, 'target': [100, 90]}, {**row, 'target': [90, 100]},
                   {**row, 'date': (h.START + h.DAY).isoformat(), 'target': [100, 90]}]
        result = h.paired_metrics(targets, [.5, .5, .5], [1., 0., .5])
        self.assertAlmostEqual(-1 / 6, result['brier']['logistic_minus_bayesian'])
        self.assertEqual([-.25, 0.], result['brier']['paired_date_95_percentile'])
        self.assertEqual('inconclusive', result['primary_interpretation'])

    def test_frozen_predictor_replays_without_labels(self):
        from ballbuddy import intelligence as bb

        first = h.midnight(h.START) - 30 * h.DAY
        rows, official = [], {}
        for i in range(20):
            tip = first + i * h.DAY
            gid = str(i)
            official[gid] = fixture(gid, tip, tip - h.DAY, 'scheduled')
            side = 1 if i % 2 else -1
            fields = dict(bayes_margin=side * 10, bayes_home=100 + side * 5, bayes_away=100 - side * 5)
            fields.update({f'{s}_{k}': None for s in ('home', 'away') for k in bb._TEAM})
            rows.append(dict(game_id=gid, cutoff=tip.isoformat(), label_at=(tip + timedelta(hours=2)).isoformat(),
                             home_id='H', away_id='A', score=[0, 0], bucket='pregame', features=fields,
                             target=[100 + side * 4, 100 - side * 4]))
        params = h.fit_predictor(rows, rows[:10], rows[10:], official)
        params = h.json.loads(h.encode(params))
        forecast = [{k: v for k, v in row.items() if k not in {'target', 'label_at'}} for row in rows[:2]]
        for row in forecast:
            row['logistic_design'] = [row['features']['bayes_margin'], 0., 0., 0., 0.]
        h.freeze_probabilities(forecast, params)
        self.assertLess(forecast[0]['p_logistic'], forecast[1]['p_logistic'])
        self.assertEqual([0., 1.], [r['p_bayesian'] for r in forecast])


if __name__ == '__main__':
    unittest.main()
