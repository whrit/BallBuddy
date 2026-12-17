import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ballbuddy import dashboard_results as page

SCORE = {'games': 1, 'log_loss': .5, 'brier': .2, 'calibration': {
    'mean_probability': .6, 'home_win_rate': 1., 'bias': -.4, 'ece': .4,
    'bins': [{'lower': .6, 'upper': .7, 'games': 1, 'mean_probability': .6, 'home_win_rate': 1.}]}}
REPORT = {
    'protocol': {'started_at': '2026-12-01T00:00:00Z', 'pregame_version': 'v1', 'injury_version': 'i1'},
    'forecasts': [{'game_id': 'G1', 'home_name': 'Memphis Grizzlies', 'away_name': 'Milwaukee Bucks',
                   'cutoff_at': '2026-12-13T01:45:00Z', 'issued_at': '2026-12-13T01:45:01Z',
                   'tip_utc': '2026-12-13T02:00:00Z',
                   'probabilities': {'ensemble': .6, 'xgboost': .58, 'injury_baseline': .55, 'injury': None,
                                     'market': None},
                   'injury_status': 'fallback', 'actionable_players': 0, 'score': [110, 101],
                   'winner': 'Memphis Grizzlies', 'status': 'final'}],
    'metrics': {'all_models': {'ensemble': SCORE}, 'market_paired': {}, 'injury_evidence_paired': {
        'ensemble': {'games': 0}}},
    'paper': {'ensemble': {'bets': [{'game_id': 'G1', 'side': 'home', 'bookmaker': 'fanduel',
                                     'price_american': -120, 'result': 'win', 'profit_units': .833,
                                     'selection': 'Memphis Grizzlies'}],
                           'wins': 1, 'losses': 0, 'pushes': 0, 'voids': 0, 'unresolved': 0, 'profit_units': .833,
                           'roi': .833, 'passes': 0}}}
LEDGER = {'tickets': [{'sportsbook': 'fanduel', 'ticket_id': 'T1', 'accepted_at': '2026-12-13T01:00:00Z',
                       'odds_american': 150, 'currency': 'USD', 'stake_cents': 1000,
                       'legs': [{'game_id': 'G1', 'selection': 'Memphis Grizzlies'}], 'result': 'loss',
                       'payout_cents': 0, 'profit_cents': -1000, 'settled_at': '2026-12-13T05:00:00Z'}],
          'by_currency': {'USD': {'wins': 0, 'losses': 1, 'pushes': 0, 'voids': 0, 'pending': 0,
                                  'profit_cents': -1000}},
          'hedge_groups': []}


def app():
    from pathlib import Path
    from ballbuddy.dashboard_results import render
    render(Path('unused'))


def run(report, ledger):
    with patch.object(page.results, 'report', return_value=report), \
         patch.object(page.result_tickets, 'read_tickets', return_value=ledger):
        return AppTest.from_function(app).run()


class ResultsTabTests(unittest.TestCase):
    def test_sections_keep_paper_units_apart_from_real_ticket_money(self):
        at = run(REPORT, LEDGER)
        self.assertFalse(at.exception)
        forecasts, paper, tickets = at.tabs
        text = lambda tab: ' '.join(str(t.value.to_string()) for t in tab.table)
        self.assertIn('Milwaukee Bucks at Memphis Grizzlies', text(forecasts))
        self.assertIn('110–101', text(forecasts))
        self.assertIn('83.3%', text(paper))
        self.assertNotIn('USD', text(paper))
        self.assertIn('-10.00 USD', text(tickets))
        self.assertNotIn('units', text(tickets))

    def test_empty_state_explains_nothing_recorded(self):
        at = run({'protocol': None, 'forecasts': [], 'metrics': {}, 'paper': {}},
                 {'tickets': [], 'by_currency': {}, 'hedge_groups': []})
        self.assertFalse(at.exception)
        self.assertEqual(2, len(at.info))
        self.assertIn('No confirmed tickets recorded.', [c.value for c in at.caption])

    def test_linked_payoffs_appear_only_with_confirmed_tickets(self):
        group = {'original': {'sportsbook': 'fanduel', 'ticket_id': 'T1'},
                 'hedges': [{'sportsbook': 'draftkings', 'ticket_id': 'T2'}],
                 'stake_cents': 2500, 'currency': 'USD', 'pending': 0, 'profit_cents': 500}
        app = run(REPORT, {**LEDGER, 'hedge_groups': [group]})
        self.assertFalse(app.exception)
        forecasts, paper, tickets = app.tabs
        combined = tickets.table[-1].value.to_string()
        self.assertIn('fanduel · T1', combined)
        self.assertIn('draftkings · T2', combined)
        self.assertIn('25.00 USD', combined)
        self.assertIn('5.00 USD', combined)
        self.assertNotIn('draftkings · T2', ''.join(t.value.to_string() for tab in (forecasts, paper) for t in tab.table))


if __name__ == '__main__':
    unittest.main()
