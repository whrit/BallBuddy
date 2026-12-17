"""Read-only NBA slate previews with isolated, on-demand quote capture."""

from collections import Counter, defaultdict
from datetime import timedelta
from functools import cache
from html import escape
from math import sqrt
from re import fullmatch
from typing import NamedTuple

import httpx
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore
from ballbuddy.markets.pricing import no_vig, odds_break_even
from ballbuddy.nba import espn_injuries, injury_preview, injury_t15, odds_preview, pregame, pregame_market, results, sgo_preview
from ballbuddy.nba.artifacts import read_manifest, version_path
from ballbuddy.nba.result_tickets import _cents
from scripts import nba_slate_predict as slate
from scripts.nba_sbr_quotes import EASTERN
from scripts.nba_holdout_evaluate import read_json

BOOKS = {'fanduel': 'FanDuel', 'draftkings': 'DraftKings', 'betmgm': 'BetMGM'}
QUOTE_LABELS = {odds_preview.SOURCE: 'Odds API', sgo_preview.SOURCE: sgo_preview.LABEL}
MODELS = {
    'Bayesian': ('bayesian', 'bayesian'),
    'XGBoost': ('xgb-moneyline', 'xgb-totals'),
    'Pregame ensemble': ('pregame-ensemble', 'pregame-ensemble'),
}
DEFAULT_VERSION = 'season-v1'
STALE = timedelta(minutes=30)
PLAYER_MODELS = ('Player rotation', 'Injury-adjusted')
PAPER_BUFFER = .03
TICKET_QUOTE_AGE = 5
PARLAY_STRESS_CORRELATION = -.10
READ_ERRORS = (ValueError, OSError, RuntimeError, httpx.HTTPError, BotoCoreError, ClientError)
CLOUD_SETTINGS = {'CF_ACCOUNT_ID', 'CF_D1_DATABASE_ID', 'CF_D1_TOKEN',
                  'R2_BUCKET', 'R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY'}
START_DASHBOARD = ('env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \\\n'
                   '  uv run --offline --locked --extra research streamlit run src/ballbuddy/dashboard.py \\\n'
                   '  --server.address 127.0.0.1')

STYLE = """<style>
.bb-hero, .bb-table-wrap {
    --bb-rule: color-mix(in srgb, currentColor 15%, transparent);
    border: 1px solid var(--bb-rule); border-radius: .65rem;
}
.bb-hero {
    position: relative; overflow: hidden; padding: 1.15rem 1.45rem;
    background: color-mix(in srgb, #508bdf 10%, transparent);
}
.bb-hero h1 { position: relative; margin: 0; padding: .18rem 0 .35rem; font-size: clamp(1.9rem, 4vw, 2.9rem); line-height: 1.08; letter-spacing: -.055em; }
.bb-hero p { position: relative; max-width: 48ch; margin: 0; font-size: .95rem; }
.bb-hero b { font-size: .7rem; letter-spacing: .14em; font-weight: 700; }
.bb-court {
    position: absolute; right: 1.6rem; top: 50%; transform: translateY(-50%);
    width: min(23%, 14rem); aspect-ratio: 2.1; opacity: .25; border: 1px solid; border-radius: .2rem;
    background: linear-gradient(currentColor, currentColor) center / 1px 100% no-repeat;
}
.bb-court::before, .bb-court::after { content: ""; position: absolute; border: 1px solid; }
.bb-court::before { inset: 26% -1px; border-right-width: 1.6rem; border-left-width: 1.6rem; opacity: .35; }
.bb-court::after { top: 50%; left: 50%; width: 19%; aspect-ratio: 1; border-radius: 50%; transform: translate(-50%, -50%); }
.bb-table-wrap { overflow: auto; }
.bb-table-wrap:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
.bb-table-wrap table {
    width: 100%; border: 0; border-collapse: collapse; font-size: .88rem;
    font-variant-numeric: tabular-nums;
}
.bb-table-wrap td, .bb-table-wrap th {
    border: 0; border-bottom: 1px solid var(--bb-rule); padding: .65rem .85rem;
    text-align: left; vertical-align: top;
}
.bb-table-wrap thead, .bb-table-wrap .bb-market {
    background: color-mix(in srgb, currentColor 5%, transparent);
}
.bb-table-wrap thead th { font-weight: 650; white-space: nowrap; }
.bb-table-wrap tbody:last-child tr:last-child > * { border-bottom: 0; }
.bb-forecast table { min-width: 35rem; }
.bb-forecast tbody th { font-weight: 550; }
.bb-forecast th:first-child { width: 32%; }
.bb-forecast td { min-width: 8.75rem; }
.bb-forecast td strong, .bb-forecast td span, .bb-forecast .bb-time { display: block; }
.bb-forecast .bb-time, .bb-forecast td span { font-size: .8rem; font-weight: 450; opacity: .85; }
.bb-forecast .bb-ensemble { background: color-mix(in srgb, #508bdf 10%, transparent); }
.bb-forecast td.bb-ensemble strong { font-weight: 750; }
.bb-forecast .bb-paper { min-width: 14rem; }
.bb-paper dd { margin: 0; font-weight: 600; }
.bb-paper dt { opacity: .85; }
.bb-paper dl {
    display: grid; grid-template-columns: auto 1fr; gap: .15rem .65rem;
    margin: .35rem 0 0; padding: 0; font-size: .76rem; line-height: 1.35;
}
.bb-slate h3 { padding: 0 0 .4rem; font-size: 1.3rem; letter-spacing: -.03em; }
.bb-slate .bb-meta { font-size: .82rem; margin: 0 0 .35rem; }
.bb-slate .bb-price { font-weight: 700; }
.bb-slate .bb-receipt td { font-size: .8rem; }
.bb-slate .bb-table-wrap td { min-width: 8.25rem; }
@media (max-width: 660px) {
    .bb-court { display: none; }
    .bb-hero { padding-inline: 1rem; }
}
</style>"""
HERO = """
<header class="bb-hero">
    <div class="bb-court" aria-hidden="true"></div>
    <b>PREGAME RESEARCH</b>
    <h1>NBA slate board</h1>
    <p>See who each model favors, then compare the forecast with each sportsbook.</p>
</header>
"""


class PlayerForecast(NamedTuple):
    baseline: float
    adjusted: float | None
    source: str
    espn: list | None = None


def _player_forecasts(root, store, schedule, games, at):
    model = injury_t15.injury_t15_model
    artifact = version_path(root, model.REGIME, injury_t15.VERSION)
    scores, groups = {}, defaultdict(dict)
    today = at.astimezone(EASTERN).date().isoformat()
    for gid, game in games.items():
        for path, label in ((root / results.STATE / 'forecasts' / f'{pregame_market._key(game)}.json', 'Frozen T−15'),
                            (injury_preview.preview_path(root, game), 'Saved preview')):
            if not path.is_file():
                continue
            row = read_json(path)
            issued = injury_t15.time(row['issued_at'])
            if pregame_market.identity(row) != pregame_market.identity(game) or not (
                    issued <= at and slate.live.pretip(game, issued)):
                continue
            if label == 'Frozen T−15':
                p = row['probabilities']
                baseline, adjusted, actionable = p['injury_baseline'], p['injury'], row['actionable_players']
            else:
                p = row['predictions']
                baseline, adjusted, actionable = p['baseline'], p['lineup'], p['actionable_players']
            scores[gid] = PlayerForecast(baseline, adjusted if actionable else None, f'{label} · {_time(issued)}')
            break
        if gid not in scores or (pregame_market._day(game) == today and scores[gid].adjusted is None):
            groups[injury_t15.time(game['tip_utc']) - injury_t15.LEAD][gid] = game

    manifest = artifact / 'manifest.json'
    if not groups or not manifest.is_file():
        return scores
    trained = injury_t15.time(read_json(manifest)['training_cutoff'])
    state = root / results.STATE
    reports = injury_t15._records(state, 'official-injuries')
    seasons = {g['season'] for g in games.values()}

    @cache
    def evidence(as_of):
        source = schedule if as_of == at else slate.live.current_schedule(store, as_of)[0]
        # Keep historical features on the T−15 clock (or earlier). Dashboard
        # injury decisions can be newer, but this preview is never written to Results.
        source = {gid: g for gid, g in source.items() if g['status'] != 'final' or
                  max(model.seen_at(g) + model.AFTER_RECEIPT, model.final_clock(g), model.result_embargo(
                      max(injury_t15.time(g['tip_utc']), injury_t15.official.instant(g.get('actual_tip'))
                          or injury_t15.time(g['tip_utc'])))) <= as_of}
        players, _ = injury_preview._player_inputs(root, store, source, seasons, as_of)
        return source, players

    @cache
    def roster(as_of):
        source, players = evidence(as_of)
        return injury_preview._reported_roster(players, source, as_of)

    @cache
    def espn_snapshot():
        try:
            return espn_injuries.fetch()
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    for cutoff, fixtures in groups.items():
        as_of = min(at, cutoff - injury_t15.TICK)
        if trained >= as_of:
            continue
        source, players = evidence(as_of)
        official, decisions = results._injuries(reports, fixtures, roster(as_of) if reports else {}, at)
        inputs = {}
        for gid, game in fixtures.items():
            if gid in official or pregame_market._day(game) != today or not slate.live.pretip(game, at):
                continue
            snapshot = espn_snapshot()
            if snapshot is None:
                inputs[gid] = f'Preview · {_time(as_of)} · ESPN unavailable', None
                continue
            received, season, teams = snapshot
            if season != game['season'] or not slate.live.pretip(game, received):
                continue
            try:
                rows = espn_injuries.listings(teams, game, roster(as_of), received)
            except (ValueError, KeyError, TypeError):
                inputs[gid] = f'Preview · {_time(as_of)} · ESPN unavailable', None
                continue
            decisions[gid] = [row for row in rows if row['status'] and row['player_id'] is not None]
            inputs[gid] = f'ESPN preview · {_time(received)}', rows
        output = model.score(artifact, source, fixtures, players, decisions, cutoff)
        for gid, p in output.items():
            if all(p['rotation_players'].values()):
                label = 'Official NBA preview' if gid in official and gid in decisions else 'Preview'
                source_label, rows = inputs.get(gid, (f'{label} · {_time(as_of)}', None))
                scores[gid] = PlayerForecast(p['baseline'], p['lineup'] if p['actionable_players'] else None,
                                             source_label, rows)
    return scores


class QuoteRefresh(NamedTuple):
    source: str
    counts: Counter[str]
    detail: str = ''


def load_board(root, day, refresh, version, *, allow_odds_fallback=False):
    at = slate.live.clock()
    store = CloudflareStore()
    schedule, at, schedule_receipt, confirmed = slate.live.preview_schedule(store, at, slate.live.clock)
    schedule_note = None
    if schedule_receipt is not None:
        stamp = f'{schedule_receipt.astimezone(EASTERN):%b %d}, {_time(schedule_receipt)}'
        schedule_note = (f'Official NBA schedule read directly at {stamp}; the published receipt is stale or missing.'
                         if confirmed else f'NBA Stats refresh failed. Showing the saved schedule from {stamp} for '
                         'reference only; forecasts and quote requests are paused. Try Load slate again.')
    day_key = day.isoformat()
    games = slate.select_slates(schedule, [day], at)[day_key]
    state = root / 'nba-slate-preview'
    refreshed = None
    if refresh and games and confirmed:
        try:
            offers, detail = sgo_preview.capture(root, day, games, BOOKS, slate.live.clock, STALE)
        except odds_preview.Unavailable as exc:
            offers, detail = [], str(exc)
        except (OSError, ValueError, OverflowError):
            offers, detail = [], 'Could not read or save the SportsGameOdds response.'
        at = slate.live.clock()
        games = [g for g in games if slate.live.pretip(g, at)]
        active = {g['game_id'] for g in games}
        refreshed = QuoteRefresh(sgo_preview.LABEL, Counter(q['market'] for q in offers if q['game_id'] in active), detail)
        if allow_odds_fallback and games and not refreshed.counts:
            primary = 'SportsGameOdds returned no usable quotes.'
            if detail:
                primary += f' {detail}'
            try:
                offers, used = odds_preview.capture(root, day, games, BOOKS, slate.live.clock, STALE)
                detail = f'Used {used} API credits.' if used is not None else 'API credit usage not reported.'
            except odds_preview.Unavailable as exc:
                offers, detail = [], str(exc)
            except (OSError, ValueError, OverflowError):
                offers, detail = [], 'Could not read or save the Odds API response.'
            at = slate.live.clock()
            games = [g for g in games if slate.live.pretip(g, at)]
            active = {g['game_id'] for g in games}
            refreshed = QuoteRefresh('Odds API fallback', Counter(q['market'] for q in offers if q['game_id'] in active),
                                     f'{primary} {detail}')
    fixtures = {g['game_id']: g for g in games}
    quotes = {key: quote for key, quote in slate.captured_quotes(
        [root / name for name in ('nba-pregame-market', 'nba-pregame-forecasts', 'nba-pregame-paper', state.name)],
        [day_key], fixtures, at
    ).items() if key[1] in BOOKS}
    for provider in (sgo_preview, odds_preview):
        for key, quote in slate.captured_quotes([root / provider.STATE], [day_key], fixtures, at,
                                               source=provider.SOURCE).items():
            if key[1] in BOOKS and (key not in quotes or _quote_clock(quote) > _quote_clock(quotes[key])):
                quotes[key] = quote
    predictions, totals, players, model_error, player_error = {}, {}, {}, None, None
    if fixtures and confirmed:
        try:
            path = version_path(root, 'pregame', version)
            manifest = read_manifest(path, 'pregame', version)
            lines = ((gid, q['line']) for (gid, _, market), q in quotes.items() if market == 'total')
            predictions, totals = pregame.score_slate(path, manifest, schedule, fixtures, lines, at)
        except READ_ERRORS as exc:
            model_error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        try:
            players = _player_forecasts(root.resolve(), store, schedule, fixtures, at)
        except (*READ_ERRORS, KeyError, TypeError) as exc:
            player_error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    return at, games, quotes, predictions, totals, refreshed, model_error, players, player_error, schedule_note, confirmed


def _load_error(exc):
    if isinstance(exc, RuntimeError):
        words = str(exc).split()
        if len(words) == 3 and words[0] == 'Set' and words[1] in CLOUD_SETTINGS and words[2] == 'first':
            st.error(f"Schedule access is not configured: `{words[1]}` is missing from the dashboard process.")
            st.markdown("If your read-only credentials are in a local environment file, restart from the checkout:")
            st.code(START_DASHBOARD, language='bash')
            return
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
        message = 'Cloudflare denied the schedule read. Check the dashboard’s read-only account and credentials.'
    elif isinstance(exc, ClientError) and exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') in (401, 403):
        message = 'R2 denied the schedule read. Check read access to the configured bucket and prefix.'
    elif isinstance(exc, ValueError):
        message = str(exc)
    else:
        message = 'Check the D1 catalog and R2 connection, then try again.'
    st.error(f'Could not load the NBA slate. {message}')


def _quote_clock(quote):
    stamp = quote.get('provider_quote_at') if quote['source'] in QUOTE_LABELS else None
    return slate.shadow.required_time(stamp or quote['received_at'])


def _paper_price(game, score, quotes, books, now):
    if not score:
        return '<strong>Pass</strong><span>Model unavailable</span>'
    if not books:
        return '<strong>Pass</strong><span>No sportsbooks selected</span>'
    best = None
    stale = False
    for book in books:
        quote = quotes.get((game['game_id'], book, 'moneyline'))
        if not quote:
            continue
        age = now - _quote_clock(quote)
        if age < timedelta(0):
            continue
        if age > STALE:
            stale = True
            continue
        for side in ('home', 'away'):
            american = quote['prices_american'][side]
            decimal = _american(american)
            probability = score[f'{side}_win']
            edge = probability * decimal - 1
            break_even = odds_break_even(decimal)
            qualifies = probability - PAPER_BUFFER > break_even
            rank = qualifies, edge, -age
            if best is None or rank > best[0]:
                best = rank, book, side, american, break_even, probability, age, quote['source']
    if best is None:
        reason = 'No fresh moneyline quote · saved prices below' if stale else 'No saved moneyline quote'
        return f'<strong>Pass</strong><span>{reason}</span>'
    (candidate, edge, _), book, side, american, break_even, probability, age, source = best
    decision = 'Paper candidate' if candidate else 'Pass'
    reason = '' if candidate else '<span>Does not clear the 3 pp buffer</span>'
    team = escape(game[f'{side}_name'])
    origin = f' · {QUOTE_LABELS[source]}' if source in QUOTE_LABELS else ''
    return (f'<strong>{decision} · {team}</strong>{reason}<dl>'
            f'<dt>Best price</dt><dd>{american:+g} · {BOOKS[book]}{origin}</dd>'
            f'<dt>Break-even</dt><dd>{break_even:.1%}</dd>'
            f'<dt>Model probability</dt><dd>{probability:.1%}</dd>'
            f'<dt>Estimated edge</dt><dd>{edge:+.1%} return</dd>'
            f'<dt>Quote age</dt><dd>{escape(_elapsed(age))}</dd></dl>')


def _favorite(game, home):
    if f'{home:.1%}' == '50.0%':
        return '<strong>Toss-up</strong><span>50.0% each</span>'
    side = 'home' if home > .5 else 'away'
    return f'<strong>{escape(game[f"{side}_name"])}</strong><span>{max(home, 1 - home):.1%}</span>'


def _slate_forecasts(games, predictions, models, quotes, books, now, players=None):
    primary = models[0]
    parts = [
        '<div class="bb-table-wrap bb-forecast" role="region" aria-label="Slate forecasts" tabindex="0">'
        '<table aria-label="Projected winners by model"><thead><tr>'
        '<th scope="col">Matchup · Tip ET</th>',
        *(f'<th scope="col"{" class=bb-ensemble" if model == "Pregame ensemble" else ""}>{model}</th>'
          + ('<th scope="col">Moneyline · Paper only</th>' if model == primary else '') for model in models),
        *(f'<th scope="col">{label}</th>' for label in PLAYER_MODELS if players is not None),
        '</tr></thead><tbody>',
    ]
    for game in games:
        forecast = predictions.get(game['game_id'], {})
        match = escape(f"{game['away_name']} at {game['home_name']}")
        tip = _time(slate.shadow.required_time(game['tip_utc']))
        parts.append(f'<tr><th scope="row">{match}<span class="bb-time">{tip}</span></th>')
        for model in models:
            score = forecast.get(MODELS[model][0])
            value = '<span>Unavailable</span>' if score is None else _favorite(game, score['home_win'])
            style = ' class="bb-ensemble"' if model == 'Pregame ensemble' else ''
            parts.append(f'<td{style}>{value}</td>')
            if model == primary:
                parts.append(f'<td class="bb-paper">{_paper_price(game, score, quotes, books, now)}</td>')
        if players is not None:
            if (player := players.get(game['game_id'])) is None:
                parts.append('<td><span>Unavailable</span></td><td><span>Unavailable</span></td>')
            else:
                parts.append(f'<td>{_favorite(game, player.baseline)}</td>')
                chance = player.baseline if player.adjusted is None else player.adjusted
                fallback = '<span>Rotation only · no usable injury inputs</span>' if player.adjusted is None else ''
                parts.append(f'<td>{_favorite(game, chance)}<span>{escape(player.source)}</span>{fallback}</td>')
        parts.append('</tr>')
    return ''.join(parts) + '</tbody></table></div>'

def _time(stamp):
    return stamp.astimezone(EASTERN).strftime('%I:%M %p ET').lstrip('0')


def _espn_listings(games, players):
    for game in games:
        forecast = players.get(game['game_id'])
        if forecast is None or forecast.espn is None:
            continue
        with st.expander(f"ESPN injury listings · {game['away_name']} at {game['home_name']}"):
            st.caption(f'{forecast.source} · Unofficial. A missing listing does not mean a player is available. '
                       'The model may lack rotation data even for a matched player.')
            if not forecast.espn:
                st.write('No ESPN injury listings for these teams.')
                continue
            lines = []
            for row in forecast.espn:
                status = row['status']
                model_input = ('Not used' if status is None else status.title() if row['player_id'] is not None
                               else 'No roster match')
                updated = f'{row["updated_at"].astimezone(EASTERN):%b %d}, {_time(row["updated_at"])}'
                lines.append('<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in
                             (row['team'], row['player_name'], row['reported_status'], model_input,
                              updated, row['reason'])) + '</tr>')
            st.html('<div class="bb-table-wrap" role="region" aria-label="ESPN injury listings" tabindex="0">'
                    '<table><thead><tr><th scope="col">Team</th><th scope="col">Player</th>'
                    '<th scope="col">ESPN status</th><th scope="col">Model input</th>'
                    '<th scope="col">Updated</th><th scope="col">ESPN note</th></tr></thead><tbody>'
                    + ''.join(lines) + '</tbody></table></div>')


def _injury_previews(root, day):
    rows = [read_json(path) for path in (root / injury_preview.STATE / day.isoformat()).glob('*.json')]
    if not rows:
        return
    st.subheader('Injury model previews')
    st.caption('Saved pregame snapshots, not T−15 study entries. Baseline and lineup probabilities use the injury model; '
               'the default slate and parlay models are unchanged.')
    for row in sorted(rows, key=lambda row: (row['tip_utc'], row['away_name'])):
        p = row['predictions']
        home = row['home_name']
        with st.expander(f"{row['away_name']} at {home} · {home} win {p['baseline']:.1%} → {p['lineup']:.1%}"):
            report, issued = (_time(slate.shadow.required_time(row[key]))
                              for key in ('report_published_at', 'issued_at'))
            st.caption(f'Official NBA report: {report} · Preview issued: {issued} · '
                       f'{p["actionable_players"]} modeled absences')
            lines = []
            for player in row['decisions']:
                status = player['status'].title()
                if player['player_id'] is None:
                    status += ' · no roster match'
                lines.append('<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in
                             (player['team'], player['player_name'], status, player['reason'])) + '</tr>')
            st.html('<div class="bb-table-wrap" role="region" aria-label="Reported player statuses" tabindex="0">'
                    '<table><thead><tr><th scope="col">Team</th><th scope="col">Player</th>'
                    '<th scope="col">Status</th><th scope="col">Reason</th></tr></thead><tbody>'
                    + ''.join(lines) + '</tbody></table></div>')


def _elapsed(age):
    minutes = int(age.total_seconds() // 60)
    return '<1m' if minutes < 1 else f'{minutes}m' if minutes < 60 else f'{minutes // 60}h {minutes % 60}m'


def _receipt(quote, now):
    stamp = slate.shadow.required_time(quote['received_at'])
    age = now - _quote_clock(quote)
    status = '<strong>Stale</strong> · ' if age > STALE else ''
    if label := QUOTE_LABELS.get(quote['source']):
        updated = _quote_clock(quote).astimezone(EASTERN)
        return (f'{status}{label} · updated {updated:%b %d}, {_time(updated)} · {escape(_elapsed(age))} ago'
                f'<br>Received {stamp.astimezone(EASTERN):%b %d}, {_time(stamp)}')
    return f'{status}{stamp.astimezone(EASTERN):%b %d}, {_time(stamp)} · {escape(_elapsed(age))} ago · SBR archive'


def _pct(values):
    return ' / '.join(f'{p:.1%}' for p in values)


def _model_pct(forecast, sides):
    return _pct(forecast[side] for side in sides) if forecast else '<span class="bb-missing">Unavailable</span>'


def _matchup(game, quotes, prediction, totals, books, markets, models, now):
    gid = game['game_id']
    match = escape(f"{game['away_name']} at {game['home_name']}")
    game_id = escape(gid, quote=True)
    tip = _time(slate.shadow.required_time(game['tip_utc']))
    body = [f'<article class="bb-slate"><p class="bb-meta">{tip} · Game {game_id}</p>',
            f'<h3 id="bb-game-{game_id}">{match}</h3>']
    bayes = prediction.get('bayesian')
    if 'total' in markets and 'Bayesian' in models and bayes:
        body.append(f'<p class="bb-meta">Bayesian projected total: <strong>{bayes["projected_total"]:.1f}</strong></p>')
    book_headers = ''.join(f'<th scope="col">{BOOKS[book]}</th>' for book in books)
    body.append(f'<div class="bb-table-wrap" role="region" tabindex="0" aria-labelledby="bb-game-{game_id}">'
                f'<table aria-labelledby="bb-game-{game_id}"><thead><tr><th scope="col">Market</th>{book_headers}</tr></thead>')
    for market in markets:
        placed = [quotes.get((gid, book, market)) for book in books]
        total = market == 'total'
        sides = ('over', 'under') if total else ('away', 'home')
        title = 'Game total' if total else 'Moneyline'
        order = 'Over / Under' if total else 'Away / Home'

        def row(label, cells, style=''):
            body.append(f'<tr class="{style}"><th scope="row">{label}</th>'
                        + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')

        body.append(f'<tbody><tr><th class="bb-market" scope="rowgroup" colspan="{len(books) + 1}">{title} · {order}</th></tr>')
        if total:
            row('Posted line', (str(q['line']) if q else '—' for q in placed), 'bb-price')
        prices = [tuple(q['prices_american'][side] for side in sides) if q else None for q in placed]
        row('American odds', (' / '.join(f'{p:+}' for p in pair) if pair else '<span class="bb-missing">No quote</span>'
                              for pair in prices), 'bb-price')
        row('Book no-vig', (_pct(no_vig(_american(p) for p in pair)) if pair else '—' for pair in prices))
        if total:
            for model in models:
                row(f'{model} · O / U / Push', (
                    _model_pct(totals.get((gid, q['line']), {}).get(MODELS[model][1]), (*sides, 'push'))
                    if q else '—' for q in placed
                ), 'bb-model')
        row('Quote received', (_receipt(q, now) if q else '—' for q in placed), 'bb-receipt')
        body.append('</tbody>')
    body.append('</table></div></article>')
    return ''.join(body)


def _parlay_edges(first, second, price):
    joint = first * second
    low_a, low_b = max(0, first - PAPER_BUFFER), max(0, second - PAPER_BUFFER)
    variance = low_a * (1 - low_a) * low_b * (1 - low_b)
    # ponytail: illustrative stress, not an estimated dependence model or confidence bound.
    stressed = max(0, low_a + low_b - 1, low_a * low_b + PARLAY_STRESS_CORRELATION * sqrt(variance))
    return joint, joint * price - 1, stressed * price - 1


def _parlay_checker(games, predictions, model, version, at, now):
    with st.expander('Two-leg parlay checker · Paper only'):
        st.caption(f'{model} · {version}. Two moneyline legs from different games on this slate. '
                   'Use the price shown on the actual ticket. Results assume both games settle normally; '
                   'voids, refunds, and same-game parlays are not priced.')
        scores = {g['game_id']: score for g in games if (score := predictions.get(g['game_id'], {}).get(MODELS[model][0]))}
        if len(scores) < 2:
            st.info('Load a slate with forecasts for at least two upcoming games.')
            return
        picks = {(g['game_id'], side): f'{g[f"{side}_name"]} to win · {_time(slate.shadow.required_time(g["tip_utc"]))}'
                 for g in games if g['game_id'] in scores for side in ('away', 'home')}

        def label(pick):
            return picks[pick] if pick else 'Select a team'

        left, right = st.columns(2)
        first = left.selectbox('Leg 1', list(picks), index=None, format_func=label, key='nba_parlay_first')
        second = right.selectbox('Leg 2', [pick for pick in picks if first and pick[0] != first[0]], index=None,
                                 format_func=label, key='nba_parlay_second', disabled=first is None)
        if not first or not second:
            return
        p, q = (scores[gid][side + '_win'] for gid, side in (first, second))
        st.caption(f'Leg 1 model probability: {p:.1%} · Leg 2 model probability: {q:.1%}')
        key = f'{first[0]}_{first[1]}_{second[0]}_{second[1]}'
        left, right = st.columns(2)
        raw = left.text_input('Ticket odds (American)', placeholder='+270', key=f'nba_parlay_price_{key}').strip()
        age = right.text_input('Ticket quote age (minutes)', placeholder='0 if just checked', key=f'nba_parlay_age_{key}').strip()
        if not st.button('Check paper price', key='nba_parlay_check'):
            return
        price = _american(raw) if fullmatch(r'[+-][0-9]+', raw) else None
        if price is None or price <= 1:
            st.error('Enter signed American odds of at least 100 in magnitude, e.g. +270 or -125.')
            return
        if not fullmatch(r'[0-9]{1,5}', age):
            st.error('Enter the quote age in whole minutes from 0 to 99,999.')
            return
        joint, edge, stressed = _parlay_edges(p, q, price)
        reasons = []
        if int(age) > TICKET_QUOTE_AGE:
            reasons.append(f'quote is older than {TICKET_QUOTE_AGE} minutes')
        if now - at > STALE:
            reasons.append(f'forecast is older than {STALE // timedelta(minutes=1)} minutes; load the slate again')
        if stressed <= 0:
            reasons.append('return does not stay positive under the stress test')
        st.markdown('**Pass** — ' + '; '.join(reasons) if reasons else '**Paper candidate** — not a betting recommendation.')
        fair = f'{1 / joint:.2f}' if joint else 'No finite price'
        st.html('<div class="bb-table-wrap" tabindex="0" role="region" aria-label="Paper parlay pricing">'
                '<table><thead><tr><th scope="col">Ticket</th><th scope="col">Break-even</th>'
                '<th scope="col">Both win (independent)</th><th scope="col">Fair odds (decimal)</th>'
                '<th scope="col">Est. return</th><th scope="col">Stressed return</th></tr></thead>'
                f'<tbody><tr><td>{raw} · {int(age)}m old</td><td>{odds_break_even(price):.1%}</td>'
                f'<td>{joint:.1%}</td><td>{fair}</td><td>{edge:+.1%}</td><td>{stressed:+.1%}</td></tr>'
                '</tbody></table></div>')
        st.caption(f'Stress test subtracts {PAPER_BUFFER * 100:g} percentage points from each leg and assumes '
                   f'{PARLAY_STRESS_CORRELATION:.2f} outcome correlation where feasible. This is not a confidence bound.')


def _hedge_payoffs(stake, payout, odds, partial, cashout, unresolved):
    # Exact cent arithmetic. Estimate book payouts rounded half up; check both sides of the stake rounding.
    num, den = (odds + 100, 100) if odds > 0 else (100 - odds, -odds)

    def net(amount):
        gross = (2 * amount * num + den) // (2 * den)
        both_lose = (-stake - amount,) if unresolved else ()
        return (payout - stake - amount, gross - stake - amount, *both_lose)

    floor = payout * den // num
    full = max((floor, floor + 1), key=lambda amount: (min(net(amount)[:2]), -amount))
    small = full * partial // 100
    rows = [('Hold', 0, *net(0)), (f'Partial hedge ({partial}%)', small, *net(small)),
            ('Full hedge', full, *net(full))]
    if cashout is not None:
        rows.append(('Cash out', 0, *((cashout - stake,) * (3 if unresolved else 2))))
    return rows


def _hedge_calculator():
    with st.expander('Hedge calculator · Paper only'):
        st.caption('Compare a placed cash moneyline or two-leg parlay with a bet on the opposite team in the same game. '
                   'Use full-game prices with the same settlement rules. Estimates exclude voids, boosts, and free bets. '
                   'Nothing is placed or saved.')
        status = st.selectbox('Other parlay leg', ('Won (or original is a single)', 'Still unresolved', 'Lost'),
                              index=None, key='nba_hedge_status')
        if status is None:
            return
        if status == 'Lost':
            st.info('The original parlay has already lost. An opposite-side bet would be a new bet, not a hedge.')
            return
        unresolved = status == 'Still unresolved'
        if unresolved:
            st.warning('If the other leg loses and your original pick wins this game, both tickets lose.')
        left, right = st.columns(2)
        stake = left.text_input('Original stake ($)', key='nba_hedge_stake')
        payout = right.text_input('Original payout if it wins ($, including stake)', key='nba_hedge_payout')
        odds = left.text_input('Opposite team moneyline (American)', placeholder='e.g. +100 or -125', key='nba_hedge_odds').strip()
        age = right.text_input('Opposite quote age (minutes)', placeholder='0 if just checked', key='nba_hedge_age').strip()
        partial = left.number_input('Partial hedge (% of full stake)', min_value=1, max_value=99, value=50, step=1,
                                    key='nba_hedge_partial')
        cashout = right.text_input('Book cash-out offer ($, optional)', key='nba_hedge_cashout').strip()
        if not st.button('Compare hedge outcomes', key='nba_hedge_compare'):
            return
        if not fullmatch(r'[+-][0-9]{1,8}', odds) or abs(int(odds)) < 100:
            st.error('Enter signed opposite-side odds, e.g. +100 or -125.')
            return
        if not fullmatch(r'[0-9]{1,5}', age) or int(age) > TICKET_QUOTE_AGE:
            st.error(f'Check the current sportsbook price and enter a quote age of 0–{TICKET_QUOTE_AGE} whole minutes.')
            return
        try:
            s = _cents(stake.strip(), 'Original stake')
            r = _cents(payout.strip(), 'Original payout')
            offer = _cents(cashout, 'Cash-out offer') if cashout else None
            if not 0 < s < r:
                raise ValueError('Original stake must be positive and the winning payout must include stake plus profit.')
        except ValueError as exc:
            st.error(str(exc))
            return
        rows = _hedge_payoffs(s, r, int(odds), partial, offer, unresolved)
        headers = ['Strategy', 'Add now', 'Original ticket wins', 'Opposite team wins']
        if unresolved:
            headers.append('Both tickets lose')

        def dollars(value):
            whole, cents = divmod(abs(value), 100)
            return f"{'-' if value < 0 else ''}${whole:,}.{cents:02d}"

        head = ''.join(f'<th scope="col">{label}</th>' for label in headers)
        body = ''.join(f'<tr><th scope="row">{label}</th>' + ''.join(f'<td>{dollars(n)}</td>' for n in values) + '</tr>'
                       for label, *values in rows)
        st.html('<div class="bb-table-wrap" tabindex="0" role="region" aria-label="Hedge outcomes">'
                f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
        st.caption('Outcomes show net profit or loss after both stakes. Full hedge balances the first two outcomes '
                   'to the nearest cent; it does not cover a both-lose outcome. Cash-out assumes you accept it at the entered amount.')


def render(root):
    st.html(STYLE + HERO)
    now = slate.live.clock()
    date_col, version_col, load, refresh = st.columns([1, 1.4, 1, 1.65], vertical_alignment='bottom')
    day = date_col.date_input('Slate date (Eastern)', now.astimezone(EASTERN).date(), key='nba_board_day')
    available = sorted(p.parent.name for p in (root / 'nba-models' / 'pregame').glob('*/manifest.json'))
    versions = available or [DEFAULT_VERSION]
    version = version_col.selectbox('Model version', versions,
                                    index=versions.index(DEFAULT_VERSION) if DEFAULT_VERSION in versions else 0,
                                    key='nba_board_version')
    load_clicked = load.button('Load slate', key='nba_board_load', type='primary', width='stretch')
    refresh_clicked = refresh.button('Refresh SportsGameOdds', key='nba_board_refresh', width='stretch',
                                     help='One request for the upcoming slate. Returned events count toward the plan quota.')
    with st.expander('Odds API fallback'):
        st.caption('Try SportsGameOdds first. If it has no usable book quotes, request NBA moneylines and totals once from '
                   'The Odds API (up to 2 credits). Neither provider runs automatically or feeds Results.')
        fallback_clicked = st.button('Refresh with fallback · up to 2 credits', key='nba_board_odds_fallback')
    _hedge_calculator()
    try:
        _injury_previews(root, day)
    except (*READ_ERRORS, KeyError, TypeError):
        st.warning('Could not read the saved injury previews for this slate.')
    key = (root.resolve(), day, version)
    saved = st.session_state.get('nba_board_snapshot')
    if load_clicked or refresh_clicked or fallback_clicked or st.session_state.get('nba_board_attempt') != key:
        st.session_state['nba_board_attempt'] = key
        try:
            with st.spinner('Reading the NBA slate and preview models…'):
                saved = (key, load_board(root, day, refresh_clicked or fallback_clicked, version,
                                         allow_odds_fallback=fallback_clicked))
            st.session_state['nba_board_snapshot'] = saved
        except READ_ERRORS as exc:
            _load_error(exc)
            if not saved or saved[0] != key:
                return
    if not saved or saved[0] != key:
        st.info('Choose a date and model version, then load the slate. No sportsbook request is made by Load slate.')
        return
    at, games, quotes, predictions, totals, refreshed, model_error, players, player_error, schedule_note, confirmed = saved[1]
    if schedule_note:
        (st.caption if confirmed else st.warning)(schedule_note)
    now = slate.live.clock()
    games = [g for g in games if slate.live.pretip(g, now)]
    if refreshed is not None:
        source, counts, detail = refreshed
        if counts:
            st.caption(f"Last {source} refresh: {counts['moneyline']} moneyline and {counts['total']} total book quotes."
                       f' Unmatched prices keep their original receipt times. {detail}')
        else:
            st.warning(f'{source} refresh returned no usable moneyline or total quotes. '
                       f'Saved prices keep their original receipt times. {detail}')
    if not games:
        st.info('No upcoming NBA regular-season games on this Eastern date.')
        return
    first_tip = _time(slate.shadow.required_time(games[0]['tip_utc']))
    timing = 'upcoming' if confirmed else 'listed on saved schedule'
    st.caption(f'{len(games)} {timing} · First tip {first_tip} · Read {_time(at)} · Pregame preview, not scored')
    with st.expander('Display filters'):
        market_col, model_col, books_col = st.columns([1, 1, 2])
        market = market_col.selectbox('Market', ['Both', 'Moneyline', 'Game total'], key='nba_board_market')
        model = model_col.selectbox('Model', ['All', *MODELS], key='nba_board_model')
        selected = books_col.multiselect('Sportsbooks', list(BOOKS), default=list(BOOKS),
                                         format_func=BOOKS.__getitem__, key='nba_board_books')
    if model_error:
        st.warning(f'Model forecasts unavailable ({model_error}). Check the trained pregame version under the selected data directory.')
    books = [book for book in BOOKS if book in selected]
    markets = {'Both': ('moneyline', 'total'), 'Moneyline': ('moneyline',), 'Game total': ('total',)}[market]
    models = ['Pregame ensemble', 'XGBoost', 'Bayesian'] if model == 'All' else [model]
    if 'moneyline' in markets:
        st.subheader('Slate forecasts')
        st.caption(f'Paper screen uses {models[0]} and the selected books. It ranks qualifying offers on either team by '
                   'estimated return, or shows the best fresh comparison if none qualify. A quote must be at most '
                   f'{STALE // timedelta(minutes=1)} minutes old and clear break-even after a {PAPER_BUFFER * 100:g} '
                   'percentage-point probability haircut. No bets placed.')
        if model == 'All':
            st.caption(f'Player columns: {injury_t15.VERSION} · Moneyline only. Same-day previews check ESPN'
                       ' until tip when no official injury forecast is available. “Rotation only” does not mean'
                       ' everyone is healthy. ESPN is unofficial and never feeds the frozen study.')
            if player_error:
                st.warning(f'Player forecasts unavailable ({player_error}). The team models are unchanged.')
        st.html(_slate_forecasts(games, predictions, models, quotes, books, now, players if model == 'All' else None))
        if model == 'All':
            _espn_listings(games, players)
        _parlay_checker(games, predictions, models[0], version, at, now)
    st.subheader('Matchup detail')
    if not books:
        st.info('Select at least one sportsbook in Display filters to see quote comparisons.')
        return
    by_id = {game['game_id']: game for game in games}
    game_id = (next(iter(by_id)) if len(by_id) == 1 else st.selectbox(
        'Matchup', list(by_id), format_func=lambda gid: f"{by_id[gid]['away_name']} at {by_id[gid]['home_name']}",
        key='nba_board_game'))
    game = by_id[game_id]
    if not any((game_id, book, market) in quotes for book in books for market in markets):
        st.info('No saved quotes for this matchup and selection. Model win probabilities are independent of quotes.')
    st.html(_matchup(game, quotes, predictions.get(game_id, {}), totals, books, markets, models, now))
    st.caption('Book probabilities remove the vig. Totals use each book’s posted line. Quote receipts are marked stale after 30 minutes.')
