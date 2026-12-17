"""Read-only Results tab: frozen forecasts, paper outcomes and confirmed real tickets, kept apart."""
import json

import pandas as pd
import streamlit as st

from ballbuddy.nba import result_tickets, results

ARMS = {'ensemble': 'Ensemble', 'xgboost': 'XGBoost', 'injury_baseline': 'Injury baseline',
        'injury': 'Injury', 'market': 'Market (no vig)'}
GROUPS = {'all_models': 'All final model forecasts, including passes',
          'market_paired': 'Paired with market quote',
          'injury_evidence_paired': 'Paired with market and actionable injuries'}
READ_ERRORS = (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError)


def _pct(p):
    return '—' if p is None else f'{p:.1%}'


def _num(x, digits=3):
    return '—' if x is None else f'{x:.{digits}f}'


def _money(cents, currency):
    if cents is None:
        return '—'
    whole, part = divmod(abs(cents), 100)
    return f"{'-' if cents < 0 else ''}{whole:,}.{part:02d} {currency}"


def _table(rows, empty):
    if rows:
        st.table(pd.DataFrame(rows).set_index(list(rows[0])[0]))
    elif empty:
        st.caption(empty)


def _forecasts(report):
    protocol, rows = report['protocol'], report['forecasts']
    st.caption(f"Protocol started {protocol['started_at']} · Pregame {protocol['pregame_version']} · "
               f"Injury {protocol['injury_version']}. Each forecast was frozen at its cutoff, before tip, "
               'and never revised. Probabilities are for the home team. — means that arm had no input at cutoff.')
    if not rows:
        st.info('No forecasts frozen yet.')
        return
    missing = {arm: sum(r['probabilities'].get(arm) is None for r in rows) for arm in ARMS}
    st.caption(f'{len(rows)} forecasts · ' + ' · '.join(
        f'{label}: {missing[arm]} without coverage' for arm, label in ARMS.items()) + ' · '
        + ' · '.join(f'{status}: {n}' for status, n in pd.Series(
            [r['injury_status'] or 'none' for r in rows]).value_counts().items()) + ' (injury status)')
    _table([{'Cutoff (UTC)': r['cutoff_at'], 'Issued (UTC)': r['issued_at'], 'Tip (UTC)': r['tip_utc'],
             'Fixture': f"{r['away_name']} at {r['home_name']}",
             **{label: _pct(r['probabilities'].get(arm)) for arm, label in ARMS.items()},
             'Injury status': r['injury_status'] or '—',
             'Actionable players': r['actionable_players'],
             'Final': '—' if r['score'] is None else f"{r['score'][0]}–{r['score'][1]}",
             'Winner': r['winner'] or '—', 'Status': r['status']} for r in rows], '')


def _metrics(metrics):
    st.caption('Scored on final games only. The paired groups compare the market and models on identical games. '
               'Lower log loss and Brier are better.')
    for group, label in GROUPS.items():
        st.markdown(f'**{label}**')
        _table([{'Model': ARMS.get(arm, arm), 'Games': s['games'], 'Log loss': _num(s.get('log_loss')),
                 'Brier': _num(s.get('brier')), 'ECE': _num(s.get('calibration', {}).get('ece')),
                 'Bias': _num(s.get('calibration', {}).get('bias'))}
                for arm, s in metrics.get(group, {}).items()], 'No scored games in this group yet.')
    options = [(g, a) for g in GROUPS for a, s in metrics.get(g, {}).items() if s['games']]
    if not options:
        return
    group, arm = st.selectbox('Calibration bins', options, key='results_calibration',
                              format_func=lambda o: f'{ARMS.get(o[1], o[1])} · {GROUPS[o[0]]}')
    _table([{'Forecast band': f"{b['lower']:.0%}–{b['upper']:.0%}", 'Games': b['games'],
             'Mean forecast': _pct(b['mean_probability']), 'Observed home win rate': _pct(b['home_win_rate'])}
            for b in metrics[group][arm]['calibration']['bins'] if b['games']], '')


def _paper(paper):
    st.caption('Hypothetical one-unit bets the frozen rules would have made at cutoff prices. No money was staked; '
               'these units and ROI never count toward real ticket results below.')
    _table([{'Model': ARMS[arm], 'Bets': len(p['bets']), 'W–L–P': f"{p['wins']}–{p['losses']}–{p['pushes']}",
             'Voids': p['voids'], 'Unresolved': p['unresolved'], 'Passes': p['passes'],
             'Profit (units)': _num(p['profit_units'], 2), 'ROI': _pct(p['roi'])}
            for arm, p in paper.items()], 'No paper bets recorded yet.')
    bets = [{'Model': ARMS[arm], 'Game': b['game_id'], 'Selection': b['selection'], 'Book': b['bookmaker'],
             'Price': f"{b['price_american']:+g}", 'Result': b['result'],
             'Profit (units)': _num(b['profit_units'], 2)} for arm, p in paper.items() for b in p['bets']]
    if bets:
        with st.expander(f'Paper bet detail ({len(bets)})'):
            _table(bets, '')


def _tickets(ledger):
    st.caption('Only tickets confirmed placed at a sportsbook. Stakes, payouts and profit are the recorded '
               'figures, by currency; never converted or mixed with paper units.')
    _table([{'Currency': cur, 'W–L–P': f"{s['wins']}–{s['losses']}–{s['pushes']}", 'Voids': s['voids'],
             'Pending': s['pending'], 'Profit': _money(s['profit_cents'], cur)}
            for cur, s in ledger.get('by_currency', {}).items()], '')
    _table([{'Ticket': t['ticket_id'], 'Sportsbook': t['sportsbook'], 'Accepted': t['accepted_at'],
             'Legs': '; '.join(f"{leg['selection']} ({leg['game_id']})" for leg in t['legs']),
             'Odds': f"{t['odds_american']:+g}", 'Stake': _money(t['stake_cents'], t['currency']),
             'Result': t['result'] or 'pending', 'Payout': _money(t['payout_cents'], t['currency']),
             'Profit': _money(t['profit_cents'], t['currency']), 'Settled': t['settled_at'] or '—'}
            for t in ledger.get('tickets', [])], 'No confirmed tickets recorded.')
    if groups := ledger.get('hedge_groups'):
        st.caption('Linked hedges · Combined profit appears after the original and every linked ticket settle.')

        def label(t):
            return f"{t['sportsbook']} · {t['ticket_id']}"

        _table([{'Original ticket': label(g['original']), 'Hedge tickets': '; '.join(map(label, g['hedges'])),
                 'Combined stake': _money(g['stake_cents'], g['currency']), 'Pending tickets': g['pending'],
                 'Combined profit': _money(g['profit_cents'], g['currency'])} for g in groups], '')


def render(root):
    st.caption('Read-only. This tab reads saved local results; it makes no requests and writes nothing.')
    try:
        report = results.report(root)
    except READ_ERRORS as exc:
        st.warning(f'Could not read saved forecast results ({exc}).')
        report = None
    try:
        ledger = result_tickets.read_tickets(root)
    except READ_ERRORS as exc:
        st.warning(f'Could not read the ticket ledger ({exc}).')
        ledger = None
    forecasts, paper, tickets = st.tabs(['Forecasts & model comparison', 'Paper bets (hypothetical)',
                                         'Real tickets (confirmed)'])
    with forecasts:
        if report is None or report['protocol'] is None:
            st.info('No results protocol started yet, so no forecasts have been frozen.')
        else:
            _forecasts(report)
            _metrics(report['metrics'])
    with paper:
        if report is None or not report['forecasts']:
            st.info('No paper results yet.')
        else:
            _paper(report['paper'])
    with tickets:
        if ledger is None:
            st.info('No ticket ledger available.')
        else:
            _tickets(ledger)
