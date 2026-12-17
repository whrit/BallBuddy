"""Diagnose a trusted archival baseline and compare two odds-free NBA score models."""

import argparse
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import _atomic_write, encode
from scripts.nba_archive_baselines import DRAWS, losses, matched, matrix, prepare, summarize, total_target
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_pregame_forecast import ARCHIVE

RIDGE_ALPHA = 10.0


def evaluate(rows, means, calibration):
    predictions, win, totals = [], [], []
    for row, mean in zip(rows, means, strict=True):
        if not np.isfinite(mean).all():
            raise ValueError(f"Nonfinite projected score: {row['game_id']}")
        sample = bb._draw(mean, calibration, row, DRAWS, 42)
        p = float((sample[:, 0] > sample[:, 1]).mean())
        win.append([1 - p, p])
        sums = sample.sum(axis=1)
        projected = float(sums.mean())
        actual = sum(row['target'])
        true_home = row['target'][0] > row['target'][1]
        line = row['total_line']
        priced = None
        if line is not None and 0 < line <= 500:
            priced = [float((sums < line).mean()), float((sums == line).mean()), float((sums > line).mean())]
            totals.append(priced)
        predictions.append({'game_id': row['game_id'], 'tip_utc': row['tip_utc'],
            'home_id': row['home_id'], 'away_id': row['away_id'], 'final_score': row['target'],
            'score_mean': mean.tolist(), 'projected_total': projected, 'actual_total': actual,
            'total_error': projected - actual, 'home_win_probability': p,
            'winner_probability': p if true_home else 1 - p, 'archived_total': line,
            'under_push_over': priced})
    metrics = {'win': losses(np.asarray(win), np.asarray([int(r['target'][0] > r['target'][1]) for r in rows])),
               'projected_total_mae': float(np.abs([r['total_error'] for r in predictions]).mean()),
               'matched_totals_games': len(totals), 'odds_free_totals': losses(np.asarray(totals), total_target(matched(rows)))}
    metrics['win']['brier'] /= 2
    return metrics, predictions


def compare(split, names, prior):
    train, cal, test = split
    x_test = matrix(test, names)
    saved, original_rows = evaluate(test, prior['score'].predict(x_test), prior['score_calibration'])
    reported = prior['provenance']['metrics']
    for actual, expected in ((saved['projected_total_mae'], reported['projected_total_mae']),
                             (saved['win']['log_loss'], reported['win']['log_loss']),
                             (saved['odds_free_totals']['log_loss'], reported['odds_free_totals']['log_loss'])):
        if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError('Saved model does not reproduce the reported archival test metrics')
    worst = sorted(original_rows, key=lambda r: -abs(r['total_error']))[:10]
    wrong = sorted((r for r in original_rows if r['winner_probability'] < 0.5),
                   key=lambda r: r['winner_probability'])[:10]

    ridge = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    ridge.fit(matrix(train, names), bb._remaining_points(train))
    outcomes = bb._remaining_points(cal)
    ridge_cal = bb._calibrate(cal, outcomes - ridge.predict(matrix(cal, names)))
    bayes_cal = bb._calibrate(cal, outcomes - bb._reference(cal, 'bayesian'))
    ridge_metrics, ridge_rows = evaluate(test, ridge.predict(x_test), ridge_cal)
    bayes_metrics, bayes_rows = evaluate(test, bb._reference(test, 'bayesian'), bayes_cal)
    report = {'ridge_alpha': RIDGE_ALPHA, 'saved_linear': saved, 'bayesian': bayes_metrics, 'ridge': ridge_metrics,
              'saved_linear_diagnostics': {'worst_total_misses': worst, 'most_confident_wrong_winners': wrong}}
    model = {'feature_names': names, 'ridge': ridge, 'ridge_calibration': ridge_cal, 'bayesian_calibration': bayes_cal}
    predictions = {'saved_linear': original_rows, 'bayesian': bayes_rows, 'ridge': ridge_rows}
    return report, model, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True, help='directory containing training.parquet')
    parser.add_argument('--previous-run', type=Path, help='existing BallBuddy run; defaults to STATE/baselines/ballbuddy')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='check archive and split digests without loading a model or fitting')
    mode.add_argument('--output', type=Path, help='new local directory for comparison results and model')
    parser.add_argument('--trust-model', action='store_true', help='allow loading your own saved local pickle; required with --output')
    args = parser.parse_args()
    if args.output and not args.trust_model:
        parser.error('--output requires --trust-model for the saved local baseline')

    data = args.state / 'training.parquet'
    prior_path = args.previous_run or args.state / 'baselines/ballbuddy'
    provenance = json.loads((prior_path / 'metrics.json').read_bytes())
    split, names = prepare(pq.read_table(data).to_pylist(), 'ballbuddy')
    result = {'feature_family': 'ballbuddy', 'dataset_sha256': file_sha(data), 'splits': summarize(split)}
    if any(provenance.get(k) != v for k, v in result.items()):
        parser.error('dataset or chronological folds differ from the saved BallBuddy baseline')
    if not (prior_path / 'models.pkl').is_file() or not matched(split[2]) or len(split[1]) < 5:
        parser.error('need a saved baseline, calibration games, and a test subset with totals')
    if args.output:
        output = args.output.resolve()
        if output.exists() or output.is_relative_to(ARCHIVE):
            parser.error('output must be a new local directory outside the frozen holdout')
        bundle = pickle.loads((prior_path / 'models.pkl').read_bytes())
        if bundle['provenance'] != provenance or bundle['features'] != names:
            parser.error('saved baseline provenance does not match this archive')
        report, model, predictions = compare(split, names, bundle)
        result.update(report)
        result['evaluation'] = 'Retrospective comparison on an already-inspected archival test fold, not a fresh holdout or betting return.'
        os.umask(0o077)
        output.mkdir(parents=True)
        _atomic_write(output / 'comparison.json', encode(result), create_only=True)
        _atomic_write(output / 'predictions.json', encode(predictions), create_only=True)
        _atomic_write(output / 'models.pkl', pickle.dumps({**model, 'provenance': result}), create_only=True)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
