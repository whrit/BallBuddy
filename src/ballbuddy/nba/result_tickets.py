"""Record user-confirmed sportsbook tickets and book settlements. Local files only; no fetches, orders, or identity."""

import argparse
import json
import re
import sys
from pathlib import Path

from ballbuddy.ingestion.storage import encode, sha256
from scripts import nba_holdout_evaluate as official

STATE = 'nba-results'
RESULTS = ('win', 'loss', 'push', 'void')
MONEY = re.compile(r'[0-9]+(\.[0-9]{1,2})?')
TICKET = {'sportsbook', 'ticket_id', 'accepted_at', 'odds_american', 'currency', 'stake', 'legs'}
SETTLEMENT = {'sportsbook', 'ticket_id', 'settled_at', 'result', 'payout'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value, name):
    _require(isinstance(value, str) and value.strip() == value and value, f'{name} must be a nonempty trimmed string')
    return value


def _cents(value, name):
    _require(isinstance(value, str) and MONEY.fullmatch(value), f'{name} must be a decimal string with at most 2 places')
    whole, _, fraction = value.partition('.')
    return int(whole) * 100 + int(fraction.ljust(2, '0'))


def _stamp(value, name):
    _require(isinstance(value, str), f'{name} must be an ISO timestamp')
    try:
        if (stamp := official.instant(value)) is not None:
            return stamp
    except ValueError as exc:
        raise ValueError(f'{name} must be an ISO timestamp with a UTC offset') from exc
    raise ValueError(f'{name} must be an ISO timestamp with a UTC offset')


def _fields(payload, keys):
    _require(isinstance(payload, dict) and set(payload) == keys, f'Payload keys must be exactly {sorted(keys)}')
    return payload


def _paths(root, sportsbook, ticket_id):
    state = Path(root).resolve() / STATE
    _require(state.resolve() == state, 'Results state must not redirect through a symlink')
    # Hashed names keep arbitrary book IDs out of the filesystem path.
    name = sha256(encode([sportsbook, ticket_id])) + '.json'
    tickets, settlements = state / 'tickets', state / 'ticket-settlements'
    paths = tickets / name, settlements / name
    _require(all(path.resolve() == path for path in paths), 'Results state must not redirect through a symlink')
    return paths


def ticket(payload):
    linked = isinstance(payload, dict) and 'hedge_of' in payload
    p = _fields(payload, TICKET | {'hedge_of'} if linked else TICKET)
    odds = p['odds_american']
    _require(type(odds) is int and abs(odds) >= 100, 'odds_american must be a signed integer with magnitude >= 100')
    _require(isinstance(p['currency'], str) and re.fullmatch(r'[A-Z]{3}', p['currency']), 'currency must be three uppercase letters')
    stake = _cents(p['stake'], 'stake')
    _require(stake > 0, 'stake must be positive')
    legs = p['legs']
    _require(isinstance(legs, list) and legs, 'legs must be a nonempty array')
    legs = [_fields(leg, {'game_id', 'selection'}) for leg in legs]
    legs = [{k: _text(leg[k], k) for k in ('game_id', 'selection')} for leg in legs]
    row = {'sportsbook': _text(p['sportsbook'], 'sportsbook'), 'ticket_id': _text(p['ticket_id'], 'ticket_id'),
           'accepted_at': _stamp(p['accepted_at'], 'accepted_at').isoformat(), 'odds_american': odds,
           'currency': p['currency'], 'stake_cents': stake, 'legs': legs}
    if linked:
        parent = _fields(p['hedge_of'], {'sportsbook', 'ticket_id'})
        row['hedge_of'] = {k: _text(parent[k], k) for k in ('sportsbook', 'ticket_id')}
    return row


def settlement(payload, recorded):
    p = _fields(payload, SETTLEMENT)
    result, payout, stake = p['result'], _cents(p['payout'], 'payout'), recorded['stake_cents']
    settled_at = _stamp(p['settled_at'], 'settled_at')
    _require(result in RESULTS, f'result must be one of {RESULTS}')
    _require(settled_at >= _stamp(recorded['accepted_at'], 'accepted_at'), 'settled_at precedes accepted_at')
    _require({'win': payout > stake, 'loss': payout == 0}.get(result, payout == stake),
             f'payout {payout} cents is inconsistent with {result} on stake {stake} cents')
    return {'sportsbook': recorded['sportsbook'], 'ticket_id': recorded['ticket_id'],
            'settled_at': settled_at.isoformat(), 'result': result, 'payout_cents': payout}


def record(root, payload):
    row = ticket(payload)
    path, _ = _paths(root, row['sportsbook'], row['ticket_id'])
    if 'hedge_of' in row:
        parent, _ = _paths(root, **row['hedge_of'])
        _require(parent != path and parent.is_file(), 'Original ticket must already be recorded')
        original = official.read_json(parent)
        _require('hedge_of' not in original, 'Link to the original ticket, not another hedge')
        _require(original['currency'] == row['currency'], 'Hedge and original must use the same currency')
        _require(_stamp(original['accepted_at'], 'accepted_at') <= _stamp(row['accepted_at'], 'accepted_at'),
                 'Hedge accepted_at precedes original ticket')
        _require(len(row['legs']) == 1, 'A linked hedge must be a single bet')
        leg = row['legs'][0]
        matches = [p for p in original['legs'] if p['game_id'] == leg['game_id']]
        _require(len(matches) == 1 and matches[0]['selection'].casefold() != leg['selection'].casefold(),
                 'Hedge must be the opposite selection on one original leg')
    return {'recorded': 'ticket', 'sha256': official.archive(path, row)}


def settle(root, payload):
    _fields(payload, SETTLEMENT)
    path, dest = _paths(root, _text(payload['sportsbook'], 'sportsbook'), _text(payload['ticket_id'], 'ticket_id'))
    _require(path.is_file(), 'Ticket must be recorded before settlement')
    return {'recorded': 'settlement', 'sha256': official.archive(dest, settlement(payload, official.read_json(path)))}


def read_tickets(root):
    tickets_dir, settlements_dir = (path.parent for path in _paths(root, '', ''))
    rows, by_currency = [], {}
    for path in sorted(tickets_dir.glob('*.json')):
        row = official.read_json(path)
        done = settlements_dir / path.name
        s = official.read_json(done) if done.is_file() else None
        row.update(result=s['result'] if s else 'pending', settled_at=s and s['settled_at'],
                   payout_cents=s and s['payout_cents'], profit_cents=s and s['payout_cents'] - row['stake_cents'])
        rows.append(row)
        totals = by_currency.setdefault(row['currency'], dict.fromkeys(
            ('wins', 'losses', 'pushes', 'voids', 'pending', 'profit_cents'), 0))
        totals[{'win': 'wins', 'loss': 'losses', 'push': 'pushes', 'void': 'voids'}.get(row['result'], 'pending')] += 1
        totals['profit_cents'] += row['profit_cents'] or 0
    rows.sort(key=lambda r: (r['accepted_at'], r['sportsbook'], r['ticket_id']))
    groups = {}
    for row in rows:
        if (link := row.get('hedge_of')) is not None:
            groups.setdefault((link['sportsbook'], link['ticket_id']), []).append(row)
    hedges = []
    if groups:
        by_id = {(row['sportsbook'], row['ticket_id']): row for row in rows}
        for key, extra in groups.items():
            original = by_id[key]
            group = [original, *extra]
            pending = sum(r['profit_cents'] is None for r in group)
            hedges.append({'original': extra[0]['hedge_of'],
                           'hedges': [{k: r[k] for k in ('sportsbook', 'ticket_id')} for r in extra],
                           'currency': original['currency'], 'stake_cents': sum(r['stake_cents'] for r in group),
                           'pending': pending,
                           'profit_cents': None if pending else sum(r['profit_cents'] for r in group)})
    return {'tickets': rows, 'by_currency': by_currency, 'hedge_groups': hedges}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m ballbuddy.nba.result_tickets')
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('record', 'settle'):
        sub.add_parser(name).add_argument('--confirmed', action='store_true', required=True,
                                          help='Attest the stdin JSON was copied from a placed/settled book ticket')
    args = parser.parse_args(argv)
    try:
        payload = json.load(sys.stdin)
        result = (record if args.command == 'record' else settle)(args.data_root, payload)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
