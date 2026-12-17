"""Train two local archival NBA baselines, or validate their inputs without fitting."""

import argparse
import json
import math
import os
import pickle
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import _atomic_write, encode
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import instant
from scripts.nba_pregame_forecast import ARCHIVE

BOUNDARY = datetime(2026, 10, 26, tzinfo=UTC)
DRAWS = 4096


def prepare(records, family):
    rows = []
    for row in records:
        if row['feature_family'] != family:
            continue
        tip = instant(row['tip_utc'])
        if tip is None or tip >= BOUNDARY:
            raise ValueError('Protected holdout dates cannot enter any baseline split')
        cutoff = instant(row['feature_cutoff_utc'])
        label = instant(row.get('label_at')) or tip + timedelta(days=1)
        if cutoff is None or not cutoff <= tip < label:
            raise ValueError('Invalid feature or result chronology')
        if label >= BOUNDARY:
            continue  # Do not use a label that crossed the protected boundary.
        features = json.loads(row['features_json'])
        if not features or any(k.startswith('market_') or k in {'home_points', 'away_points', 'target', 'score', 'odds', 'total_line'}
                               for k in features):
            raise ValueError('Unexpected outcome or market inputs in feature vector')
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in features.values()):
            raise ValueError('Feature values must be finite numbers or null')
        points = [row['home_points'], row['away_points']]
        if any(type(p) is not int or p < 0 for p in points) or points[0] == points[1]:
            raise ValueError('Expected a verified final score')
        rows.append({**row, 'features': features, 'date': tip.date().isoformat(), 'cutoff': cutoff.isoformat(),
                     'label_at': label.isoformat(), 'target': points, 'score': [0, 0], 'bucket': 'pregame'})
    if not rows or len({row['game_id'] for row in rows}) != len(rows):
        raise ValueError('Expected one feature row per game in the selected family')
    names = sorted(rows[0]['features'])
    if any(set(row['features']) != set(names) for row in rows):
        raise ValueError('Feature schema changed inside the selected family')
    return bb.date_split(rows), names


def matrix(rows, names, *, line=False):
    return np.asarray([[r['features'][k] for k in names] + ([r['total_line']] if line else []) for r in rows], dtype=float)


def matched(rows):
    return [r for r in rows if r['total_line'] is not None and 0 < r['total_line'] <= 500]


def total_target(rows):
    return np.sign([sum(r['target']) - r['total_line'] for r in rows]).astype(int) + 1


def losses(probabilities, target):
    actual = np.eye(probabilities.shape[1])[target]
    return {'log_loss': float(-np.log(np.clip(probabilities[np.arange(len(target)), target], 1e-6, 1)).mean()),
            'brier': float(np.square(probabilities - actual).sum(axis=1).mean())}


def summarize(split):
    return {key: {'games': len(rows), 'first_utc_date': rows[0]['date'], 'last_utc_date': rows[-1]['date'],
                  'with_archived_total': len(matched(rows))} for key, rows in zip(('train', 'calibration', 'test'), split, strict=True)}


def train_compare(split, names):
    tr, cal, te = split
    market_tr, market_te = matched(tr), matched(te)
    score = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LinearRegression())
    score.fit(matrix(tr, names), bb._remaining_points(tr))
    residuals = bb._remaining_points(cal) - score.predict(matrix(cal, names))
    calibration = bb._calibrate(cal, residuals)
    totals = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=1000))
    totals.fit(matrix(market_tr, names, line=True), total_target(market_tr))

    win, projected, book_tests = [], [], []
    for row, mean in zip(te, score.predict(matrix(te, names)), strict=True):
        sample = bb._draw(mean, calibration, row, DRAWS, 42)
        p = float((sample[:, 0] > sample[:, 1]).mean())
        win.append([1 - p, p])
        sums = sample.sum(axis=1)
        projected.append(float(sums.mean()))
        if row['total_line'] is not None and 0 < row['total_line'] <= 500:
            line = row['total_line']
            book_tests.append([(sums < line).mean(), (sums == line).mean(), (sums > line).mean()])
    predicted = totals.predict_proba(matrix(market_te, names, line=True))
    challenger = np.zeros((len(market_te), 3))
    challenger[:, totals.classes_.astype(int)] = predicted
    fractional = np.array([not float(r['total_line']).is_integer() for r in market_te])
    challenger[fractional, 1] = 0.0  # Integer scores cannot push a fractional line.
    challenger /= challenger.sum(axis=1, keepdims=True)
    target = total_target(market_te)
    wins = np.array([int(r['target'][0] > r['target'][1]) for r in te])
    win_p = np.array(win)
    win_metrics = losses(win_p, wins)
    win_metrics['brier'] /= 2  # Binary home-win Brier, not the sum over both classes.
    metrics = {'win': win_metrics, 'projected_total_mae': float(np.abs(np.array(projected) - [sum(r['target']) for r in te]).mean()),
               'matched_totals_games': len(market_te), 'odds_free_totals': losses(np.asarray(book_tests), target),
               'line_aware_totals': losses(challenger, target)}
    return metrics, {'features': names, 'score': score, 'score_calibration': calibration, 'line_aware_totals': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path, help='directory containing training.parquet')
    parser.add_argument('--feature-family', required=True, choices=('ballbuddy', 'lagged_team'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='validate folds and report counts without training')
    mode.add_argument('--output', type=Path, help='new local directory for the fitted models and metrics')
    args = parser.parse_args()
    dataset = args.state / 'training.parquet'
    split, names = prepare(pq.read_table(dataset).to_pylist(), args.feature_family)
    tr, cal, test = split
    if len(cal) < 5 or not matched(test) or len(set(total_target(matched(tr)))) < 2:
        raise ValueError('Need calibration support, two training total outcomes and a matched test set')
    result = {'feature_family': args.feature_family, 'dataset_sha256': file_sha(dataset), 'splits': summarize(split),
              'market_data': 'untimed archival lines; no historical betting-return claim'}
    if args.output:
        out = args.output.resolve()
        if out.exists() or out.is_relative_to(ARCHIVE):
            parser.error('output must be a new local directory outside the frozen holdout')
        metrics, bundle = train_compare(split, names)
        result['metrics'] = metrics
        os.umask(0o077)
        out.mkdir(parents=True)
        _atomic_write(out / 'models.pkl', pickle.dumps({**bundle, 'provenance': result}), create_only=True)
        _atomic_write(out / 'metrics.json', encode(result), create_only=True)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
