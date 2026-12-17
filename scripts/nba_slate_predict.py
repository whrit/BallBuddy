"""Train a direct moneyline model or preview upcoming NBA slates without logging forecasts."""

import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from xgboost import XGBClassifier

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from scripts import nba_pregame_forecast as live, nba_season_benchmark as bench, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import matrix
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import instant, residual_calibration
from scripts.nba_sbr_quotes import EASTERN, MARKETS
from scripts.nba_season_features import SEASONS, pregame_features

ARTIFACT = live.ROOT / 'data/nba-slate-preview/xgb-moneyline-v1'


def train_moneyline():
    if ARTIFACT.exists():
        raise ValueError('Moneyline artifact already exists; it will not be overwritten')
    training = [r for r in shadow.training_rows() if r['season'] in SEASONS[1:]]
    names = sorted(training[0]['features'])
    target = np.asarray([int(r['target'][0] > r['target'][1]) for r in training])
    model = XGBClassifier(**bench.TREE_PARAMS, objective='binary:logistic').fit(matrix(training, names), target)
    ARTIFACT.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACT.parent) as tmp:
        out = Path(tmp) / ARTIFACT.name
        out.mkdir()
        model.save_model(out / 'model.ubj')
        manifest = {'model_sha256': file_sha(out / 'model.ubj'), 'feature_artifact_sha256': shadow.TRAINING_SHA,
                    'source_sha256': shadow.source_pins(), 'features': names, 'training_games': len(training),
                    'training_seasons': sorted({r['season'] for r in training}), 'parameters': bench.TREE_PARAMS,
                    'market_inputs': False, 'target': 'home win'}
        _atomic_write(out / 'manifest.json', encode(manifest))
        out.rename(ARTIFACT)
    return manifest


def load_tree(path, manifest):
    if (manifest['feature_artifact_sha256'] != shadow.TRAINING_SHA or manifest['source_sha256'] != shadow.source_pins()
            or manifest['model_sha256'] != file_sha(path)):
        raise ValueError('Saved model or feature provenance does not match the preview')
    model = XGBClassifier(n_jobs=bench.TREE_PARAMS['n_jobs'])
    model.load_model(path)
    return model


def select_slates(schedule, days, at):
    by_day = {day.isoformat(): [] for day in sorted(set(days))}
    for game in sorted(schedule.values(), key=lambda r: (r['tip_utc'], r['game_id'])):
        tip = shadow.required_time(game['tip_utc'])
        day = tip.astimezone(EASTERN).date().isoformat()
        if day in by_day and live.pretip(game, at):
            by_day[day].append(game)
    return by_day


def manual_totals(values, fixtures):
    lines = {}
    for value in values:
        gid, _, entered = value.partition('=')
        if gid not in fixtures or gid in lines:
            raise ValueError(f'Manual total must name one upcoming game in the selected slates: {gid!r}')
        line = float(entered)
        if not 0 < line <= 500:
            raise ValueError('Total must be greater than 0 and at most 500')
        lines[gid] = {'line': line, 'source': 'manual_reference'}
    return lines


def _receipt_time(value):
    try:
        return instant(value)
    except (ValueError, OverflowError):
        return None


def captured_observations(states, dates, fixtures, at, *, source='sportsbookreview'):
    """Yield valid local pretip quote pairs with their original receipt clocks."""
    by_day = {}
    for gid, game in fixtures.items():
        tip = instant(game['tip_utc'])
        if tip is not None:
            day = tip.astimezone(EASTERN).date().isoformat()
            by_day.setdefault(day, {})[gid] = tip, instant(game.get('actual_tip')) or tip
    for state in states:
        for day in dates:
            tips = by_day.get(day)
            if not tips:
                continue
            for path in sorted((state / 'quotes').glob(f'{day}-*.json')):
                try:
                    report = json.loads(path.read_bytes())
                except (ValueError, FileNotFoundError):
                    continue
                if (not isinstance(report, dict) or report.get('source') != source
                        or report.get('date_eastern', day) != day):
                    continue
                responses, quotes = report.get('responses'), report.get('quotes')
                if not isinstance(responses, list) or not isinstance(quotes, list):
                    continue
                received = {(r['market'], _receipt_time(r.get('received_at'))) for r in responses
                            if isinstance(r, dict) and isinstance(r.get('market'), str)
                            and r.get('http_status') == 200}
                for quote in quotes:
                    if not isinstance(quote, dict) or quote.get('source') != source:
                        continue
                    gid, book, market = (quote.get(k) for k in ('game_id', 'bookmaker', 'market'))
                    if (not all(isinstance(s, str) for s in (gid, book, market))
                            or gid not in tips or not book.strip() or book.strip().lower() == 'consensus'
                            or market not in MARKETS):
                        continue
                    tip, start = tips[gid]
                    stamp = _receipt_time(quote.get('received_at'))
                    if (stamp is None or stamp > at or stamp >= min(tip, start)
                            or (market, stamp) not in received or _receipt_time(quote.get('tip_utc')) != tip):
                        continue
                    if source != 'sportsbookreview':
                        updated = _receipt_time(quote.get('provider_quote_at'))
                        if updated is None or updated > stamp:
                            continue
                    line, prices = quote.get('line'), quote.get('prices_american')
                    if market == 'total':
                        if type(line) not in (int, float) or not 0 < line <= 500:
                            continue
                    elif line is not None:
                        continue
                    sides = MARKETS[market][1:]
                    if not isinstance(prices, dict) or any(
                        type(prices.get(s)) not in (int, float) or _american(prices[s]) is None for s in sides
                    ):
                        continue
                    yield (gid, book, market), stamp, quote


def captured_quotes(states, dates, fixtures, at, *, source='sportsbookreview'):
    """Latest complete pretip pair for each (official game ID, book, market)."""
    best = {}
    for key, stamp, quote in captured_observations(states, dates, fixtures, at, source=source):
        evidence_at = stamp if source == 'sportsbookreview' else shadow.required_time(quote['provider_quote_at'])
        if key not in best or evidence_at > best[key][0]:
            best[key] = evidence_at, {**quote, 'received_at': stamp.isoformat()}
    return {key: quote for key, (_, quote) in best.items()}


def captured_totals(state, dates, fixtures, at):
    best = {}
    for (gid, book, market), quote in captured_quotes([state], dates, fixtures, at).items():
        if market != 'total':
            continue
        stamp = instant(quote['received_at'])
        rank = -stamp.timestamp(), book
        if gid not in best or rank < best[gid][0]:
            best[gid] = rank, {'line': quote['line'], 'source': quote['source'], 'bookmaker': book,
                               'received_at': stamp.isoformat(), 'age_minutes': round((at - stamp).total_seconds() / 60, 1)}
    return {gid: value for gid, (_, value) in best.items()}


def _predict_lines(fixtures, lines, history, bayes_rows, cal, names, ml, uo):
    rows = {}
    for gid, game in fixtures.items():
        observed = pregame_features(history, shadow.game_record(game, (0, 0)), game['season'])
        if sorted(observed) != names:
            raise ValueError('Upcoming game feature order differs from the trained schema')
        rows[gid] = {'features': observed}
    home = ml.predict_proba(matrix(list(rows.values()), names))[:, 1]
    odds_free_win = {gid: float(p) for gid, p in zip(rows, home, strict=True)}
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in odds_free_win.values()):
        raise ValueError('Invalid moneyline probabilities')
    priced = list(dict.fromkeys(lines))
    tree_totals = {}
    if priced:
        values = bench.predict_totals(uo, [{**rows[gid], 'total_line': line} for gid, line in priced], names)
        tree_totals = {key: dict(zip(('under', 'push', 'over'), p.tolist(), strict=True))
                       for key, p in zip(priced, values, strict=True)}
    totals = {}
    by_game = {}
    for gid, line in priced:
        by_game.setdefault(gid, []).append(line)
    output = {}
    for row, mu in zip(bayes_rows, bb._reference(bayes_rows, 'bayesian'), strict=True):
        gid = row['game_id']
        game = fixtures[gid]
        scores = bb._draw(mu, cal, row, live.DRAWS, 42)
        output[gid] = {'game_id': gid, 'tip_eastern': shadow.required_time(game['tip_utc']).astimezone(EASTERN).isoformat(),
                       'away': game['away_name'], 'home': game['home_name'], 'bayesian': live.probabilities(scores, None),
                       'xgboost': {'home_win': odds_free_win[gid], 'away_win': 1 - odds_free_win[gid]}}
        if gid in by_game:
            points = scores.sum(axis=1)
            for line in by_game[gid]:
                totals[gid, line] = {'bayesian': {'line': line, 'over': float((points > line).mean()),
                    'under': float((points < line).mean()), 'push': float((points == line).mean())},
                    'xgboost': tree_totals[gid, line]}
    return output, totals


def _single_reference(output, totals, lines):
    for gid, game in output.items():
        ref = game['total_reference'] = lines.get(gid)
        game['xgboost']['total'] = None
        if ref:
            for model, dist in totals[gid, ref['line']].items():
                game[model]['total'] = dist
    return output


def predict(fixtures, lines, history, bayes_rows, cal, names, ml, uo):
    output, totals = _predict_lines(fixtures, ((gid, q['line']) for gid, q in lines.items()),
                                     history, bayes_rows, cal, names, ml, uo)
    return _single_reference(output, totals, lines)


def score_slate(store, schedule, fixtures, lines, at):
    """Read the pinned preview artifacts and score each distinct (game ID, total line)."""
    if not fixtures:
        return {}, {}, {}
    lines = tuple(lines)
    ml_meta = json.loads((ARTIFACT / 'manifest.json').read_bytes())
    uo_meta = shadow.frozen_manifest()
    if ml_meta['features'] != uo_meta['features']:
        raise ValueError('Moneyline and totals models disagree on the independent input schema')
    ml = load_tree(ARTIFACT / 'model.ubj', ml_meta)
    uo = load_tree(shadow.ARTIFACT / 'model.ubj', uo_meta) if lines else None
    cal_doc = json.loads((live.STATE / 'calibration.json').read_bytes())
    if sha256(encode(cal_doc)) != shadow.CALIBRATION_SHA:
        raise ValueError('Live Bayesian calibration does not match the pinned baseline')
    history = shadow.replay(shadow.training_rows(), schedule, at)
    evidence, _ = live.history(store, schedule, at)
    bayes_rows = live.forecast_rows(evidence, list(fixtures.values()), at)
    output, totals = _predict_lines(fixtures, lines, history, bayes_rows, residual_calibration(cal_doc), ml_meta['features'], ml, uo)
    return output, totals, {'xgb_moneyline': ml_meta['model_sha256'], 'xgb_totals': uo_meta['model_sha256'],
                            'bayesian_calibration': shadow.CALIBRATION_SHA}


def preview(store, at, days, manual):
    schedule, schedule_sha = live.current_schedule(store, at)
    by_day = select_slates(schedule, days, at)
    fixtures = {g['game_id']: g for games in by_day.values() for g in games}
    lines = manual_totals(manual, fixtures)
    result = {'mode': 'preview_not_scored', 'as_of_utc': at.isoformat(), 'schedule_sha256': schedule_sha,
              'slates': {day: [] for day in by_day}}
    if fixtures:
        lines = captured_totals(live.STATE, by_day, fixtures, at) | lines
        output, totals, hashes = score_slate(store, schedule, fixtures, ((gid, q['line']) for gid, q in lines.items()), at)
        games = _single_reference(output, totals, lines)
        result['slates'] = {day: [games[g['game_id']] for g in games_on_day] for day, games_on_day in by_day.items()}
        result['model_sha256'] = hashes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--train-moneyline', action='store_true', help='fit the local XGBoost winner model once')
    mode.add_argument('--date', type=date.fromisoformat, nargs='+', help='Eastern date(s); default is the next two calendar days')
    parser.add_argument('--total', action='append', default=[], metavar='GAME_ID=LINE', help='manual total for a game; repeatable')
    args = parser.parse_args()
    if args.train_moneyline and args.total:
        parser.error('--total applies only to slate previews')
    try:
        if args.train_moneyline:
            result = train_moneyline()
        else:
            at = live.clock()
            today = at.astimezone(EASTERN).date()
            days = args.date or [today + timedelta(days=i) for i in (1, 2)]
            result = preview(CloudflareStore(), at, days, args.total)
        print(json.dumps(result, indent=2, allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
