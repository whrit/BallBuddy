"""Run fixed season-boundary NBA benchmarks without touching live or holdout state."""

import argparse
import gzip
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import _atomic_write, encode, sha256
from scripts.nba_archive_baselines import DRAWS, losses, matched, matrix, total_target
from scripts.nba_pregame_forecast import ARCHIVE, STATE
from scripts.nba_season_features import SEASONS, WARMUP, build_rows, load_archives

TREE_PARAMS = dict(max_depth=3, n_estimators=120, learning_rate=0.05, tree_method='hist', n_jobs=2, random_state=42)
OPENING_MIN = 100
TOTAL_MIN_TRAIN = 500
TOTAL_MIN_TEST = 300
TOTAL_MIN_WEEKS = 10
TOTAL_MIN_PER_CLASS = 5
LEVELS = (0.50, 0.80, 0.95)
QUANTILES = [q for level in LEVELS for q in ((1 - level) / 2, (1 + level) / 2)]


def opening(row):
    return min(row['season_game_number'].values()) <= 10


def folds(rows):
    by_season = defaultdict(list)
    for row in rows:
        by_season[row['season']].append(row)
    prior = []
    for season in SEASONS[1:]:
        test = by_season[season]
        if prior:
            cutoff = test[0]['cutoff']
            train = [row for group in prior for row in group if row['label_at'] < cutoff]
            cal = [row for row in prior[-1] if row['label_at'] < cutoff]
            yield train, cal, test
        prior.append(test)


def residual_pools(cal):
    residuals = bb._remaining_points(cal) - bb._reference(cal, 'bayesian')
    early = residuals[[opening(row) for row in cal]]
    pooled = bb._calibrate(cal, residuals)
    return pooled, ({'pooled': early, 'buckets': {}} if len(early) >= OPENING_MIN else pooled), len(early)


def score_draws(row, mu, calibration):
    sample = bb._draw(mu, calibration, row, DRAWS, 42)
    totals = sample.sum(axis=1)
    bounds = np.quantile(totals, QUANTILES).reshape(-1, 2).tolist()
    line = row['total_line']
    return {'home_win': float((sample[:, 0] > sample[:, 1]).mean()), 'total_mean': float(totals.mean()),
            'total_intervals': bounds, 'under_push_over': ([float((totals < line).mean()),
            float((totals == line).mean()), float((totals > line).mean())] if line is not None else None)}


def win_metrics(home, target):
    p = np.asarray(home)
    result = losses(np.column_stack((1 - p, p)), np.asarray(target, dtype=int))
    result['brier'] /= 2
    return result


def score_metrics(predictions, actual):
    error = np.array([p['total_mean'] for p in predictions]) - actual
    bounds = np.asarray([p['total_intervals'] for p in predictions])
    low, high = bounds[:, :, 0], bounds[:, :, 1]
    coverage = ((actual[:, None] >= low) & (actual[:, None] <= high)).mean(axis=0)
    return {'mae': float(np.abs(error).mean()), 'bias': float(error.mean()),
            'intervals': {f'{level:.0%}': {'coverage': float(observed), 'mean_width': float(width)}
                          for level, observed, width in zip(LEVELS, coverage, (high - low).mean(axis=0), strict=True)}}


def summarize(rows):
    actual = np.asarray([sum(r['final_score']) for r in rows])
    wins = [r['final_score'][0] > r['final_score'][1] for r in rows]
    return {'games': len(rows), 'win': {arm: win_metrics([r[arm]['home_win'] for r in rows], wins)
             for arm in ('bayesian_pooled', 'bayesian_opening', 'xgb_moneyline')}, 'total_score': {
             arm: score_metrics([r[arm] for r in rows], actual) for arm in ('bayesian_pooled', 'bayesian_opening')}}


def fit_totals(training, names, target):
    return XGBClassifier(**TREE_PARAMS, objective='multi:softprob').fit(matrix(training, names, line=True), target)


def predict_totals(model, rows, names):
    probabilities = model.predict_proba(matrix(rows, names, line=True)).astype(float)
    probabilities[[not float(r['total_line']).is_integer() for r in rows], 1] = 0.0
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def totals_challenger(train, test, names):
    training, testing = matched(train), matched(test)
    target = total_target(training)
    support = np.bincount(target, minlength=3).tolist()
    weeks = len({date.fromisoformat(row['date']).isocalendar()[:2] for row in testing})
    info = {'training_games': len(training), 'test_games': len(testing), 'test_weeks': weeks,
            'training_under_push_over': support}
    if (len(training) < TOTAL_MIN_TRAIN or min(support) < TOTAL_MIN_PER_CLASS
            or len(testing) < TOTAL_MIN_TEST or weeks < TOTAL_MIN_WEEKS):
        return testing, None, {**info, 'status': 'insufficient_matched_line_support'}
    probabilities = predict_totals(fit_totals(training, names, target), testing, names)
    return testing, probabilities, {**info, 'status': 'scored_retrospective_untimed_lines'}


def benchmark(rows):
    names = sorted(rows[0]['features'])
    reports, output = {}, []
    for train, cal, test in folds(rows):
        pooled, early, opening_n = residual_pools(cal)
        y = np.array([r['target'][0] > r['target'][1] for r in train], dtype=int)
        model = XGBClassifier(**TREE_PARAMS, objective='binary:logistic').fit(matrix(train, names), y)
        win = model.predict_proba(matrix(test, names))[:, 1]
        selected, total_probs, line_report = totals_challenger(train, test, names)
        market = {r['game_id']: p.tolist() for r, p in zip(selected, total_probs, strict=True)} if total_probs is not None else {}
        predictions = []
        for row, mu, p in zip(test, bb._reference(test, 'bayesian'), win, strict=True):
            base = score_draws(row, mu, pooled)
            variant = score_draws(row, mu, early) if early is not pooled and opening(row) else base
            predictions.append(dict(game_id=row['game_id'], season=row['season'], tip_utc=row['tip_utc'],
                                    home_id=row['home_id'], away_id=row['away_id'], season_game_number=row['season_game_number'],
                                    opening_game=opening(row), final_score=row['target'], total_line=row['total_line'],
                                    bayesian_pooled=base, bayesian_opening=variant, xgb_moneyline={'home_win': float(p)},
                                    xgb_under_push_over=market.get(row['game_id'])))
        if total_probs is not None:
            target = total_target(selected)
            priced = [r for r in predictions if r['game_id'] in market]
            line_report['metrics'] = {'xgb_totals': losses(total_probs, target), **{
                arm: losses(np.asarray([r[arm]['under_push_over'] for r in priced]), target)
                for arm in ('bayesian_pooled', 'bayesian_opening')}}
            line_report['test_under_push_over'] = np.bincount(target, minlength=3).tolist()
        team_opening = defaultdict(list)
        for row in predictions:
            for side, number in row['season_game_number'].items():
                if number <= 10:
                    team_opening[row[f'{side}_id']].append(row)
        reports[test[0]['season']] = {
            'train_seasons': sorted({r['season'] for r in train}), 'train_games': len(train),
            'calibration_season': cal[0]['season'], 'calibration_games': len(cal), 'calibration_opening_games': opening_n,
            'opening_residuals_used': early is not pooled, 'all': summarize(predictions),
            'opening_either_team': summarize([r for r in predictions if r['opening_game']]),
            'later_both_teams': summarize([r for r in predictions if not r['opening_game']]),
            'first_10_by_team': {team: summarize(games) for team, games in sorted(team_opening.items())},
            'archived_totals': line_report,
        }
        output.extend(predictions)
    return reports, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-state', required=True, type=Path, help='existing NBA archival odds snapshot')
    parser.add_argument('--sources', required=True, type=Path, help='audited 2021–22 through 2023–24 official schedule documents')
    parser.add_argument('--output', required=True, type=Path, help='new research output directory')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(ARCHIVE) or output.is_relative_to(STATE):
        parser.error('choose a new output directory outside the live and frozen states')
    official, lines, provenance = load_archives(args.archive_state, args.sources)
    rows = build_rows(official, lines)
    if len({tuple(sorted(r['features'])) for r in rows}) != 1:
        raise ValueError('Feature schema changed across seasons')
    features = gzip.compress(encode(rows), mtime=0)
    reports, predictions = benchmark(rows)
    report = {'provenance': provenance, 'features_sha256': sha256(features), 'feature_rows': len(rows), 'warmup_season': WARMUP,
              'features': sorted(rows[0]['features']), 'tree_parameters': TREE_PARAMS, 'opening_calibration_minimum': OPENING_MIN,
              'opening': 'First ten regular-season games for either team; per-team reports use that team’s own first ten.',
              'timing': 'Historical scheduled tip minus 30m; finals become eligible no earlier than tip + 8h, the next UTC day, and any observed final clock. Not a record of historical local receipt.',
              'markets': 'Totals lines reconciled to official game identity and score. Quote times and payout prices are unknown; no pretip price or betting-return claim.',
              'line_gate': {'train_games': TOTAL_MIN_TRAIN, 'test_games': TOTAL_MIN_TEST, 'test_weeks': TOTAL_MIN_WEEKS,
                            'train_per_outcome': TOTAL_MIN_PER_CLASS}, 'test_seasons': reports}
    output.mkdir(parents=True)
    _atomic_write(output / 'report.json', encode(report), create_only=True)
    _atomic_write(output / 'features.json.gz', features, create_only=True)
    _atomic_write(output / 'predictions.json.gz', gzip.compress(encode(predictions), mtime=0), create_only=True)
    print(json.dumps({season: {k: v for k, v in result.items() if k != 'first_10_by_team'}
                      for season, result in reports.items()}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
