import io
import json

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.nba import result_tickets as rt

PARLAY = {'sportsbook': 'DraftKings', 'ticket_id': 'DK-1', 'accepted_at': '2026-12-14T19:00:00-05:00',
          'odds_american': 264, 'currency': 'USD', 'stake': '10.00',
          'legs': [{'game_id': '0022600401', 'selection': 'BOS ML'}, {'game_id': '0022600402', 'selection': 'NYK ML'}]}
SINGLE = {**PARLAY, 'ticket_id': 'DK-2', 'odds_american': -110, 'stake': '11', 'legs': PARLAY['legs'][:1]}


def _cli(root, payload, *args):
    with patch('sys.stdin', io.StringIO(json.dumps(payload))):
        rt.main(['--data-root', str(root), *args])


def _settle(ticket_id, result, payout):
    return {'sportsbook': 'DraftKings', 'ticket_id': ticket_id, 'settled_at': '2026-12-15T03:00:00Z',
            'result': result, 'payout': payout}


class ConfirmedTicketTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_book_payouts_and_currency_ledgers(self):
        _cli(self.root, PARLAY, 'record', '--confirmed')
        _cli(self.root, PARLAY, 'record', '--confirmed')
        _cli(self.root, SINGLE, 'record', '--confirmed')
        _cli(self.root, _settle('DK-1', 'win', '37.50'), 'settle', '--confirmed')
        for suffix, currency, outcome, payout in (('3', 'USD', 'loss', '0'), ('4', 'CAD', 'push', '11'),
                                                  ('5', 'CAD', 'void', '11')):
            rt.record(self.root, {**SINGLE, 'ticket_id': f'DK-{suffix}', 'currency': currency})
            rt.settle(self.root, _settle(f'DK-{suffix}', outcome, payout))
        out = rt.read_tickets(self.root)
        parlay, single, *_ = out['tickets']
        self.assertEqual(('DK-1', 3750, 2750), (parlay['ticket_id'], parlay['payout_cents'], parlay['profit_cents']))
        self.assertEqual('2026-12-15T00:00:00+00:00', parlay['accepted_at'])
        self.assertEqual(2, len(parlay['legs']))
        self.assertEqual(('pending', 1100, None), (single['result'], single['stake_cents'], single['profit_cents']))
        self.assertEqual({'USD': {'wins': 1, 'losses': 1, 'pushes': 0, 'voids': 0, 'pending': 1, 'profit_cents': 1650},
                          'CAD': {'wins': 0, 'losses': 0, 'pushes': 1, 'voids': 1, 'pending': 0, 'profit_cents': 0}},
                         out['by_currency'])

    def test_invalid_tickets_and_conflicting_settlements_fail_closed(self):
        rt.record(self.root, PARLAY)
        rt.settle(self.root, _settle('DK-1', 'loss', '0'))
        rt.settle(self.root, _settle('DK-1', 'loss', '0.00'))
        with self.assertRaises(ValueError):
            rt.record(self.root, {**PARLAY, 'stake': '20.00'})
        with self.assertRaises(ValueError):
            rt.settle(self.root, _settle('DK-1', 'push', '10.00'))
        with self.assertRaises(ValueError):
            rt.settle(self.root, _settle('missing', 'push', '10.00'))
        for invalid in ({'odds_american': 99}, {'odds_american': 110.0}, {'stake': '1.005'}, {'stake': 11},
                        {'currency': 'usd'}, {'accepted_at': '2026-12-14T19:00:00'}, {'legs': []},
                        {'legs': [{'game_id': '1'}]}, {'extra': 1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rt.record(self.root, {**SINGLE, **invalid})
        rt.record(self.root, SINGLE)
        for result, payout in (('win', '11.00'), ('loss', '1.00'), ('void', '0'), ('push', '21.00')):
            with self.subTest(result=result), self.assertRaises(ValueError):
                rt.settle(self.root, _settle('DK-2', result, payout))
        with self.assertRaises(ValueError):
            rt.settle(self.root, {**_settle('DK-2', 'void', '11'), 'settled_at': '2026-12-14T23:59:59Z'})
        with self.assertRaises(SystemExit):
            _cli(self.root, SINGLE, 'record')
        self.assertEqual({'tickets': [], 'by_currency': {}, 'hedge_groups': []}, rt.read_tickets(self.root / 'empty'))

    def test_hedge_link_reports_combined_settled_pnl_once_across_books(self):
        original = {'sportsbook': PARLAY['sportsbook'], 'ticket_id': PARLAY['ticket_id']}
        hedge = {**SINGLE, 'sportsbook': 'FanDuel', 'ticket_id': 'FD-1', 'stake': '10', 'odds_american': 100,
                 'accepted_at': '2026-12-14T21:00:00-05:00', 'hedge_of': original,
                 'legs': [dict(PARLAY['legs'][1], selection='ORL ML')]}
        with self.assertRaisesRegex(ValueError, 'Original ticket must already be recorded'):
            rt.record(self.root, hedge)
        rt.record(self.root, PARLAY)
        for change, reason in (
            ({'currency': 'CAD'}, 'same currency'),
            ({'accepted_at': '2026-12-14T18:00:00-05:00'}, 'precedes original'),
            ({'legs': PARLAY['legs']}, 'single bet'),
            ({'legs': [{'game_id': 'wrong', 'selection': 'ORL ML'}]}, 'opposite selection'),
            ({'legs': PARLAY['legs'][1:]}, 'opposite selection'),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                rt.record(self.root, {**hedge, **change})
        _cli(self.root, hedge, 'record', '--confirmed')
        other = {**hedge, 'sportsbook': 'DraftKings', 'ticket_id': 'DK-3', 'stake': '5'}
        rt.record(self.root, other)
        with self.assertRaisesRegex(ValueError, 'not another hedge'):
            rt.record(self.root, {**other, 'ticket_id': 'DK-4',
                                  'hedge_of': {'sportsbook': 'FanDuel', 'ticket_id': 'FD-1'}})
        rt.settle(self.root, _settle('DK-1', 'win', '30.00'))
        rt.settle(self.root, _settle('DK-3', 'loss', '0'))
        pending, = rt.read_tickets(self.root)['hedge_groups']
        self.assertEqual((2500, 1, None), (pending['stake_cents'], pending['pending'], pending['profit_cents']))
        rt.settle(self.root, {**_settle('FD-1', 'loss', '0'), 'sportsbook': 'FanDuel'})
        out = rt.read_tickets(self.root)
        group, = out['hedge_groups']
        self.assertEqual({'original': original,
                          'hedges': [{'sportsbook': 'DraftKings', 'ticket_id': 'DK-3'},
                                     {'sportsbook': 'FanDuel', 'ticket_id': 'FD-1'}],
                          'currency': 'USD', 'stake_cents': 2500, 'pending': 0, 'profit_cents': 500}, group)
        self.assertEqual(500, out['by_currency']['USD']['profit_cents'])
        self.assertNotIn('hedge_of', out['tickets'][0])
