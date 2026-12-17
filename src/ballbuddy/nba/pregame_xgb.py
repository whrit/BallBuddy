"""Train and score the two pregame tree models; keep search inside development data."""

from importlib.metadata import version
from itertools import product
from statistics import mean

import numpy as np
from xgboost import XGBClassifier

from scripts import nba_season_benchmark as bench
from scripts.nba_archive_baselines import losses, matched, matrix, total_target
from scripts.nba_sbr_quotes import EASTERN
from scripts.nba_totals_shadow import required_time as _time

OBJECTIVES = {'xgb-moneyline': 'binary:logistic', 'xgb-totals': 'multi:softprob'}
VALIDATION_SEASON = '2023-24'
N_FOLDS = 3


def win_target(rows):
    return np.asarray([r['target'][0] > r['target'][1] for r in rows], dtype=int)


def _labels(rows, total, *, training):
    if not rows:
        raise ValueError('XGBoost training or validation cohort is empty')
    target = total_target(rows) if total else win_target(rows)
    if training and total and (len(rows) < bench.TOTAL_MIN_TRAIN
                              or min(np.bincount(target, minlength=3)) < bench.TOTAL_MIN_PER_CLASS):
        raise ValueError('Not enough matched training totals in all three outcomes')
    if training and not total and np.unique(target).size != 2:
        raise ValueError('Moneyline training needs both winners')
    return target


def _fit(mid, params, x, y):
    return XGBClassifier(**params, objective=OBJECTIVES[mid]).fit(x, y)


def fit(mid, rows, names):
    total = mid == 'xgb-totals'
    cohort = matched(rows) if total else rows
    target = _labels(cohort, total, training=True)
    return _fit(mid, bench.TREE_PARAMS, matrix(cohort, names, line=total), target)


def load(path):
    model = XGBClassifier(n_jobs=bench.TREE_PARAMS['n_jobs'])
    model.load_model(path)
    return model


def _total_probabilities(model, x, fractional):
    probabilities = model.predict_proba(x).astype(float, copy=False)
    probabilities[fractional, 1] = 0.0  # Integer scores cannot push a fractional line.
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _fractional(x):
    line = x[:, -1]
    return np.remainder(line, 1) != 0


def moneyline(model, rows, _priced, names):
    return {'moneyline': model.predict_proba(matrix(rows, names))[:, 1]}


def totals(model, _rows, priced, names):
    if not priced:
        return {}
    x = matrix(priced, names, line=True)
    return {'total': _total_probabilities(model, x, _fractional(x))}


def search_folds(training):
    stamped = [(r, _time(r['tip_utc']).astimezone(EASTERN).date(), _time(r['cutoff']), _time(r['label_at']))
               for r in training]
    dates = sorted({day for r, day, _, _ in stamped if r['season'] == VALIDATION_SEASON})
    if len(dates) < N_FOLDS:
        raise ValueError(f'XGBoost tuning needs at least {N_FOLDS} distinct slates in {VALIDATION_SEASON}')
    folds = []
    for i in range(N_FOLDS):
        days = dates[i * len(dates) // N_FOLDS:(i + 1) * len(dates) // N_FOLDS]
        first, last = days[0], days[-1]
        validation = [(r, cutoff) for r, day, cutoff, _ in stamped
                      if r['season'] == VALIDATION_SEASON and first <= day <= last]
        start = min(cutoff for _, cutoff in validation)
        train = [r for r, day, _, label in stamped if day < first and label < start]
        folds.append((train, [r for r, _ in validation], first.isoformat(), last.isoformat()))
    return folds


def tune(mid, training, names, folds):
    total = mid == 'xgb-totals'
    cached, summaries = [], []
    for train, validation, first, last in folds:
        train, validation = (matched(train), matched(validation)) if total else (train, validation)
        y_train = _labels(train, total, training=True)
        y_val = _labels(validation, total, training=False)
        x_train, x_val = matrix(train, names, line=total), matrix(validation, names, line=total)
        cached.append((x_train, y_train, x_val, y_val, _fractional(x_val) if total else None))
        summaries.append({'validation_first_slate_et': first, 'validation_last_slate_et': last,
                          'validation_first_cutoff': min(_time(r['cutoff']) for r in validation).isoformat(),
                          'training_last_label': max(_time(r['label_at']) for r in train).isoformat(),
                          'training_games': len(train), 'validation_games': len(validation)})
    fixed = {**bench.TREE_PARAMS, 'max_bin': 256, 'subsample': 1.0, 'colsample_bytree': 1.0,
             'gamma': 0.0, 'reg_alpha': 0.0, 'reg_lambda': 1.0}
    trials = []
    for depth, child, (rate, rounds) in product((2, 3, 4), (1, 5), ((0.05, 120), (0.03, 200))):
        params = {**fixed, 'max_depth': depth, 'min_child_weight': child, 'learning_rate': rate, 'n_estimators': rounds}
        scores = []
        for x_train, y_train, x_val, y_val, fractional in cached:
            model = _fit(mid, params, x_train, y_train)
            scores.append(losses(_total_probabilities(model, x_val, fractional), y_val) if total
                          else bench.win_metrics(model.predict_proba(x_val)[:, 1], y_val))
        metrics = {key: mean(score[key] for score in scores) for key in ('log_loss', 'brier')}
        trials.append({'params': params, 'fold_metrics': scores, 'mean_metrics': metrics})
    baseline = next(i for i, trial in enumerate(trials) if trial['params'] == {**fixed, 'min_child_weight': 1})
    winner = min(range(len(trials)), key=lambda i: (trials[i]['mean_metrics']['log_loss'],
                                                   trials[i]['mean_metrics']['brier'], i != baseline, i))
    cohort = matched(training) if total else training
    target = _labels(cohort, total, training=True)
    refit = _fit(mid, trials[winner]['params'], matrix(cohort, names, line=total), target)
    return refit, {'objective': OBJECTIVES[mid], 'xgboost_version': version('xgboost'),
                   'selection': 'mean fold log loss, then Brier, then baseline, then grid order',
                   'validation_season': VALIDATION_SEASON, 'folds': summaries, 'trials': trials,
                   'baseline_index': baseline, 'winner_index': winner}
