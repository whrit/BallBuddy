"""Season-aware pregame probabilities; never writes the live or evaluation ledgers."""

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Callable

import numpy as np

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import CloudflareStore, encode, sha256
from scripts import nba_pregame_forecast as live, nba_season_benchmark as bench
from scripts import nba_slate_predict as slate, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import losses, matched, total_target
from scripts.nba_season_features import DEV_STOP, SEASONS, pregame_features
from scripts.nba_totals_shadow import required_time as _time

from . import pregame_xgb as xgb


def _fit_bayesian(rows, _):
    pool = bb._calibrate(rows, bb._remaining_points(rows) - bb._reference(rows, 'bayesian'))
    return {'pooled': pool['pooled'].tolist(), 'games': len(rows), 'draws': live.DRAWS, 'seed': 42}


def _bayesian(model, rows, priced, _names):
    calibration = {'pooled': np.asarray(model['pooled']), 'buckets': {}}
    by_game = defaultdict(list)
    for i, row in enumerate(priced):
        by_game[row['game_id']].append((i, row['total_line']))
    probabilities, projected = [], []
    totals = np.empty((len(priced), 3))
    for row, mu in zip(rows, bb._reference(rows, 'bayesian'), strict=True):
        sample = bb._draw(mu, calibration, row, model['draws'], model['seed'])
        probabilities.append(float((sample[:, 0] > sample[:, 1]).mean()))
        points = sample.sum(axis=1)
        projected.append(float(points.mean()))
        for idx, line in by_game.get(row['game_id'], ()):
            totals[idx] = (points < line).mean(), (points == line).mean(), (points > line).mean()
    return {'moneyline': np.asarray(probabilities), 'projected_total': np.asarray(projected),
            **({'total': totals} if priced else {})}


def _blend_weight(bayes, tree, y):
    # ponytail: a 0.01 grid is enough for one weight; use bounded optimization if finer resolution matters.
    # Only the realized class is needed to fit log loss.
    if bayes.ndim == 1:
        bayes, tree = np.where(y, bayes, 1 - bayes), np.where(y, tree, 1 - tree)
    else:
        indices = np.arange(len(y))
        bayes, tree = bayes[indices, y], tree[indices, y]
    weights = np.linspace(0, 1, 101)
    losses_by_weight = -np.log(np.clip(bayes + weights[:, None] * (tree - bayes), 1e-6, 1)).mean(axis=1)
    return float(weights[min(range(len(weights)), key=lambda i: (losses_by_weight[i], abs(weights[i] - 0.5)))])


def _fit_blend(rows, scores):
    priced = matched(rows)
    if not priced:
        raise ValueError('Blend calibration needs matched totals')
    bayes = scores['bayesian']
    return {'moneyline': _blend_weight(bayes['moneyline'], scores['xgb-moneyline']['moneyline'], xgb.win_target(rows)),
            'total': _blend_weight(bayes['total'], scores['xgb-totals']['total'], total_target(priced))}


def _blend(weights, scores):
    result = {}
    for market, model in (('moneyline', 'xgb-moneyline'), ('total', 'xgb-totals')):
        if market in scores[model]:
            w = weights[market]
            result[market] = (1 - w) * scores['bayesian'][market] + w * scores[model][market]
    return result


@dataclass(frozen=True)
class Model:
    file: str
    fit: Callable
    score: Callable
    requires: tuple[str, ...] = ()

    def save(self, out, model):
        path = out / self.file
        if path.suffix == '.ubj':
            model.save_model(path)
        else:
            path.write_bytes(encode(model))

    def load(self, out):
        path = out / self.file
        if path.suffix == '.ubj':
            return xgb.load(path)
        return json.loads(path.read_bytes())


MODELS = {
    'xgb-moneyline': Model('xgb-moneyline.ubj', partial(xgb.fit, 'xgb-moneyline'), xgb.moneyline),
    'xgb-totals': Model('xgb-totals.ubj', partial(xgb.fit, 'xgb-totals'), xgb.totals),
    'bayesian': Model('bayesian.json', _fit_bayesian, _bayesian),
    'pregame-ensemble': Model('pregame-ensemble.json', _fit_blend, _blend, ('bayesian', 'xgb-moneyline', 'xgb-totals')),
}


def _order(selected):
    return tuple(dict.fromkeys(mid for chosen in selected for mid in (*MODELS[chosen].requires, chosen)))


def _read_rows(path, expected):
    raw = (path or shadow.TRAINING).read_bytes()
    digest = sha256(raw)
    if (expected or (shadow.TRAINING_SHA if path is None else digest)) != digest:
        raise ValueError('Pregame feature artifact checksum mismatch')
    return json.loads(gzip.decompress(raw)), digest


def _splits(rows):
    # The warmup season only contributes historical rating state. Hold out whole seasons.
    rows = sorted(rows, key=lambda r: _time(r['cutoff']))
    seasons = SEASONS[1:]
    if (len({r['game_id'] for r in rows}) != len(rows)
            or any(r['season'] not in SEASONS or _time(r['tip_utc']).date() >= DEV_STOP
                   or not _time(r['cutoff']) < _time(r['tip_utc']) < _time(r['label_at'])
                   or (r['total_line'] is not None and (
                       type(r['total_line']) not in (int, float) or not 0 < r['total_line'] <= 500))
                   for r in rows)):
        raise ValueError('Expected unique completed development games with ordered decision and label clocks')
    train, calibration, test = ([r for r in rows if r['season'] in fold]
                                for fold in (seasons[:-2], seasons[-2:-1], seasons[-1:]))
    if not train or not calibration or not test:
        raise ValueError('Expected train, calibration and test seasons in the feature artifact')
    calibration_start, test_start = _time(calibration[0]['cutoff']), _time(test[0]['cutoff'])
    if _time(train[-1]['cutoff']) >= calibration_start or _time(calibration[-1]['cutoff']) >= test_start:
        raise ValueError('Pregame folds overlap in time')
    train = [r for r in train if _time(r['label_at']) < calibration_start]
    calibration = [r for r in calibration if _time(r['label_at']) < test_start]
    if not train or not calibration:
        raise ValueError('Missing labels available before the next fold')
    return train, calibration, test


def _summary(rows):
    return {'games': len(rows), 'matched_totals': len(matched(rows)), 'seasons': sorted({r['season'] for r in rows}),
            'first_cutoff': rows[0]['cutoff'], 'last_label': max((r['label_at'] for r in rows), key=_time)}


def _score(models, rows, names, priced=None):
    if priced is None:
        priced = matched(rows)
    scores = {}
    for mid, model in models.items():
        spec = MODELS[mid]
        scores[mid] = spec.score(model, scores) if spec.requires else spec.score(model, rows, priced, names)
    return scores


def _metrics(scores, rows):
    y = xgb.win_target(rows)
    totals = total_target(matched(rows))
    return {mid: {**({'moneyline': bench.win_metrics(p['moneyline'], y)} if 'moneyline' in p else {}),
                  **({'total': losses(p['total'], totals)} if 'total' in p else {})}
            for mid, p in scores.items()}


def train(out, selected, args):
    rows, digest = _read_rows(args.features, None)
    training, calibration, test = _splits(rows)
    names = sorted(training[0]['features'])
    expected = sorted(pregame_features(shadow.replay([], {}, _time(training[0]['cutoff'])),
                                       shadow.game_record(training[0], (0, 0)), training[0]['season']))
    if names != expected or any(sorted(r['features']) != names for r in rows):
        raise ValueError('Pregame features do not match the season-aware inference schema')
    splits = {fold: _summary(rs) for fold, rs in (('train', training), ('calibration', calibration), ('test', test))}
    models, metadata, tuning = {}, {}, {}
    order = _order(selected)
    folds = None
    if args.tune_xgb:
        if not any(mid in xgb.OBJECTIVES for mid in order):
            raise ValueError('--tune-xgb needs a moneyline, totals, or ensemble model')
        folds = xgb.search_folds(training)
    for mid in order:
        spec = MODELS[mid]
        dependencies = spec.requires
        if folds is not None and mid in xgb.OBJECTIVES:
            model, tuning[mid] = xgb.tune(mid, training, names, folds)
        elif dependencies:
            model = spec.fit(calibration, _score({m: models[m] for m in dependencies}, calibration, names))
        else:
            model = spec.fit(training, names)
        models[mid] = model
        spec.save(out, model)
        schema = ({m: metadata[m]['feature_schema'] for m in dependencies} if dependencies else
                  ['bayes_home', 'bayes_away'] if mid == 'bayesian' else
                  [*names, 'total_line'] if mid == 'xgb-totals' else names)
        metadata[mid] = {
            'feature_schema': schema, 'data_sha256': digest, 'training_cutoff': splits['calibration' if dependencies else 'train']['last_label'],
            'calibration': {'xgboost_weight': model} if dependencies else {'pooled_residuals': spec.file} if mid == 'bayesian' else None,
            'artifact': spec.file, 'requires': list(dependencies),
        }
    return {'models': metadata, 'requested': list(selected), 'features': names, 'data_sha256': digest,
            'source_sha256': shadow.source_pins(), 'splits': splits, 'metrics': _metrics(_score(models, test, names), test),
            **({'tuning': tuning} if tuning else {}),
            'evaluation': 'Historical held-out season for this fit. Archived totals lack quote timestamps and payout prices.'}


def _prediction_rows(history, fixtures, names):
    rows = {}
    for gid, game in fixtures.items():
        features = pregame_features(history, shadow.game_record(game, (0, 0)), game['season'])
        if sorted(features) != names:
            raise ValueError('Pregame inference feature schema mismatch')
        rows[gid] = {'game_id': gid, 'features': features, 'bucket': 'pregame', 'score': [0, 0]}
    return rows


def score_slate(version, manifest, schedule, fixtures, lines, at, *, selected=None, features=None):
    """Score each game once for moneyline and each distinct (game ID, line) for totals."""
    if not fixtures:
        return {}, {}
    if manifest['source_sha256'] != shadow.source_pins():
        raise ValueError('Pregame feature implementation differs from this artifact version')
    if selected is None:
        selected = tuple(mid for mid in MODELS if mid in manifest['models'])
    order = _order(selected)
    if any(mid not in manifest['models'] for mid in order):
        raise ValueError('Model version is missing an ensemble component')
    if any(_time(manifest['models'][mid]['training_cutoff']) >= at for mid in order):
        raise ValueError('Model was trained with labels unavailable at the prediction cutoff')
    archive, _ = _read_rows(features, manifest['data_sha256'])
    history = shadow.replay(archive, schedule, at)
    names = manifest['features']
    rows = _prediction_rows(history, fixtures, names)
    keys = tuple(dict.fromkeys(lines))
    priced = [{**rows[gid], 'total_line': line} for gid, line in keys]
    scores = _score({mid: MODELS[mid].load(version) for mid in order}, list(rows.values()), names, priced)
    forecasts = {gid: {} for gid in rows}
    totals = {key: {} for key in keys}
    for mid in selected:
        values = scores[mid]
        if 'moneyline' in values:
            for gid, value in zip(rows, values['moneyline'], strict=True):
                home = float(value)
                forecasts[gid][mid] = {'home_win': home, 'away_win': 1 - home}
        if 'projected_total' in values:
            for gid, value in zip(rows, values['projected_total'], strict=True):
                forecasts[gid][mid]['projected_total'] = float(value)
        if 'total' in values:
            for key, dist in zip(keys, values['total'], strict=True):
                totals[key][mid] = dict(zip(('under', 'push', 'over'), dist.tolist(), strict=True))
    return forecasts, totals


def _output(fixtures, lines, forecasts, totals, selected):
    results = {}
    for gid, game in fixtures.items():
        ref = lines.get(gid)
        priced = totals[gid, ref['line']] if ref else {}
        predictions = {}
        for mid in selected:
            out = dict(forecasts[gid].get(mid, {}))
            if mid != 'xgb-moneyline':
                out['total'] = priced.get(mid)
            predictions[mid] = out
        results[gid] = {'game_id': gid, 'tip_eastern': _time(game['tip_utc']).astimezone(slate.EASTERN).isoformat(),
                        'away': game['away_name'], 'home': game['home_name'], 'total_reference': ref, 'models': predictions}
    return results


def predict(version, manifest, selected, args):
    at = live.clock()
    store = CloudflareStore()
    schedule, digest = live.current_schedule(store, at)
    today = at.astimezone(slate.EASTERN).date()
    by_day = slate.select_slates(schedule, args.date or [today + timedelta(days=n) for n in (1, 2)], at)
    fixtures = {g['game_id']: g for games in by_day.values() for g in games}
    manual = slate.manual_totals(args.total, fixtures)
    states = [args.data_root / 'nba-pregame-forecasts', args.data_root / 'nba-slate-preview']
    quotes = slate.captured_quotes(states, by_day, fixtures, at)
    latest = {}
    for (gid, book, market), q in quotes.items():
        if market != 'total' or gid in manual or (args.book and args.book != book):
            continue
        key = (-_time(q['received_at']).timestamp(), book)
        if gid not in latest or key < latest[gid][0]:
            latest[gid] = key, {k: q[k] for k in ('line', 'source', 'bookmaker', 'received_at')}
    lines = {gid: q for gid, (_, q) in latest.items()} | manual
    forecasts, totals = score_slate(version, manifest, schedule, fixtures,
                                  ((gid, q['line']) for gid, q in lines.items()), at,
                                  selected=selected, features=args.features)
    results = _output(fixtures, lines, forecasts, totals, selected)
    return {'mode': 'preview_not_scored', 'as_of_utc': at.isoformat(), 'schedule_sha256': digest,
            'slates': {day: [results[g['game_id']] for g in games] for day, games in by_day.items()}}
