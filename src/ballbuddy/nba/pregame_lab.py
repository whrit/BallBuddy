"""Offline NBA moneyline experiments; no odds, live ingestion, or promotion."""

from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from ballbuddy.ingestion.storage import encode
from scripts import nba_season_benchmark as bench, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import matrix
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_totals_shadow import required_time as _time

from .artifacts import artifact_hashes, version_path
from .pregame_lab_features import HISTORY_FOLDS, PLAYER_FOLDS, ROTATION_KEYS, STATUS_KEYS, WARMUP, build
from .pregame_lab_games import load_games
from .pregame_lab_players import load_availability, load_players
from .pregame_xgb import _fit, win_target

WINDOWS = (2, 4, 6)
MODEL = 'xgb-moneyline'
METRICS = ('log_loss', 'brier')
COHORTS = ('with_linked_availability', 'without_linked_availability')


def _indices(rows, seasons, validation_season, years):
    position = seasons.index(validation_season)
    fit_seasons = seasons[max(0, position - years):position]
    if len(fit_seasons) != years:
        raise ValueError(f'{validation_season} needs {years} prior training seasons')
    test = [i for i, row in enumerate(rows) if row['season'] == validation_season]
    if not test:
        raise ValueError(f'No validation games in {validation_season}')
    first = min(_time(rows[i]['cutoff']) for i in test)
    train = [i for i, row in enumerate(rows) if row['season'] in fit_seasons and _time(row['label_at']) < first]
    observed_seasons = {rows[i]['season'] for i in train}
    if observed_seasons != set(fit_seasons):
        raise ValueError(f'Missing eligible training seasons for {validation_season}')
    return train, test, fit_seasons, first


def _train_test(x, target, rows, seasons, validation_season, years):
    train, test, used, first = _indices(rows, seasons, validation_season, years)
    model = _fit(MODEL, bench.TREE_PARAMS, x[train], target[train])
    scores = model.predict_proba(x[test])[:, 1]
    return scores, target[test], test, {'training_seasons': used, 'training_games': len(train),
                                       'last_training_label': max(_time(rows[i]['label_at']) for i in train).isoformat(),
                                       'validation_first_cutoff': first.isoformat(), 'validation_games': len(test)}


def _scores(probabilities, labels, linked):
    scores = {'games': len(labels), **bench.win_metrics(probabilities, labels)}
    if linked is not None:
        for cohort, mask in zip(COHORTS, (linked, ~linked), strict=True):
            n = int(mask.sum())
            scores[cohort] = ({'games': n, **bench.win_metrics(probabilities[mask], labels[mask])}
                              if n else {'games': 0})
    return scores


def _evaluate(rows, arms, validation):
    seasons = sorted({row['season'] for row in rows})
    y = win_target(rows)
    featured = 'availability_teams' in rows[0]
    eligible = np.asarray([row['linked_listings'] > 0 for row in rows]) if featured else None
    evaluation = {}
    for arm, (names, years) in arms.items():
        x = matrix(rows, names)
        forecasts, outcomes, covered, folds = [], [], [], {}
        for season in validation:
            p, labels, indices, slice_info = _train_test(x, y, rows, seasons, season, years)
            forecasts.extend(p)
            outcomes.extend(labels)
            linked = eligible[indices] if eligible is not None else None
            folds[season] = {**slice_info, **_scores(p, labels, linked)}
            if linked is not None:
                covered.extend(linked)
        cohort = np.asarray(covered, dtype=bool) if eligible is not None else None
        evaluation[arm] = {**_scores(np.asarray(forecasts), np.asarray(outcomes), cohort), 'folds': folds}
    return evaluation


def _deltas(scores, comparisons):
    def delta(challenger, baseline):
        metrics = {key: challenger[key] - baseline[key] for key in METRICS if challenger['games']}
        return {'games': challenger['games'], **metrics}

    def cohorts(challenger, baseline):
        return {**delta(challenger, baseline),
                **{key: delta(challenger[key], baseline[key]) for key in COHORTS if key in challenger}}

    return {f'{arm}_minus_{ref}': {**cohorts(scores[arm], scores[ref]), 'folds': {
        season: cohorts(fold, scores[ref]['folds'][season]) for season, fold in scores[arm]['folds'].items()}}
        for arm, ref in comparisons}


def _identity(games):
    # Reuse pinned modern finals as a check, not a substitute for archival odds or availability.
    reference = {r['game_id']: r for r in shadow.training_rows() if r['season'] in HISTORY_FOLDS}
    actual = {r['game_id']: r for r in games if r['season'] in HISTORY_FOLDS}
    if actual.keys() != reference.keys():
        raise ValueError('Recent archive differs from the pinned regular-season game cohort')
    for gid, old in reference.items():
        game = actual[gid]
        if ((game['home_id'], game['away_id']) != (old['home_id'], old['away_id'])
                or [game['home_points'], game['away_points']] != old['target']):
            raise ValueError(f'Recent archive identity or final disagrees for {gid}')
    return {'matching_games': len(reference), 'different_scheduled_tips': sum(
        _time(actual[gid]['tip_utc']) != _time(row['tip_utc']) for gid, row in reference.items())}


def _coverage(rows):
    ages = [(_time(row['cutoff']) - _time(row['report_published_at'])).total_seconds() / 60
            for row in rows if row['report_published_at'] is not None]
    submitted = sum(row['availability_teams'] for row in rows)
    unsubmitted = sum(row['unsubmitted_teams'] for row in rows)
    return {'games': len(rows), 'games_with_snapshot': len(ages),
            'at_least_one_team_reported': sum(row['availability_teams'] > 0 for row in rows),
            'both_teams_reported': sum(row['availability_teams'] == 2 for row in rows),
            'with_linked_availability': sum(row['linked_listings'] > 0 for row in rows),
            'explicit_unsubmitted_team_slots': unsubmitted,
            'missing_or_conflicting_team_slots': 2 * len(rows) - submitted - unsubmitted,
            'linked_listings': sum(row['linked_listings'] for row in rows),
            'unlinked_listings': sum(row['unlinked_listings'] for row in rows),
            'report_age_minutes': {'median': median(ages), 'max': max(ages)} if ages else None}


def run(args):
    root = args.data_root.resolve()
    dest = version_path(root, 'pregame-lab', args.version)
    if dest.exists():
        raise ValueError(f'Experiment version already exists: {dest}')
    source_dir = root / 'nba-pregame-lab' / 'sources'
    if source_dir.resolve() != source_dir or dest != root / 'nba-models' / 'pregame-lab' / args.version:
        raise ValueError('Lab data and outputs must not redirect outside the isolated research state')
    source_dir.mkdir(parents=True, exist_ok=True)
    games, game_sources = load_games(source_dir)
    identity = _identity(games)
    players, player_sources = load_players(source_dir, games)
    status, status_sources = load_availability(source_dir, games)
    history, by_cutoff = build(games, players, status)
    base = sorted(history[0]['features'])
    rotation = sorted([*base, *(f'{side}_{key}' for side in ('home', 'away') for key in ROTATION_KEYS)])
    full = sorted([*rotation, *(f'{side}_{key}' for side in ('home', 'away') for key in STATUS_KEYS)])
    history_metrics = _evaluate(history, {str(years): (base, years) for years in WINDOWS}, HISTORY_FOLDS)
    variants = {'team_only': (base, 2), 'rotation': (rotation, 2), 'rotation_and_availability': (full, 2)}
    cutoff_metrics = {}
    for horizon, rows in by_cutoff.items():
        scores = _evaluate(rows, variants, PLAYER_FOLDS)
        cutoff_metrics[horizon] = {
            'scores': scores,
            'paired_deltas': _deltas(scores, [('rotation', 'team_only'), ('rotation_and_availability', 'rotation')]),
            'coverage': {season: _coverage([row for row in rows if row['season'] == season]) for season in PLAYER_FOLDS},
        }
    sources = {'games': game_sources, 'players': player_sources, 'availability': status_sources}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        fitted = {}
        for horizon, rows in by_cutoff.items():
            train = [row for row in rows if row['season'] in PLAYER_FOLDS]
            target = win_target(train)
            for arm, (names, _) in variants.items():
                _fit(MODEL, bench.TREE_PARAMS, matrix(train, names), target).save_model(stage / f'{horizon}-{arm}.ubj')
                fitted[f'{horizon}-{arm}'] = {'features': names, 'training_games': len(train),
                                             'last_training_label': max(train, key=lambda row: _time(row['label_at']))['label_at']}
        report = {'version': args.version, 'regime': 'pregame-lab', 'mode': 'reconstructed_publication_time_research',
                  'xgboost_version': version('xgboost'), 'tree_parameters': bench.TREE_PARAMS, 'objective': 'binary:logistic',
                  'sources': sources, 'recent_identity_check': identity, 'history_warmup': WARMUP,
                  'history_t30': history_metrics,
                  'history_paired_deltas': _deltas(history_metrics, [('4', '2'), ('6', '2'), ('6', '4')]),
                  'rotation_ablation': cutoff_metrics, 'refit_training_seasons': PLAYER_FOLDS,
                  'refit_models': fitted, 'files': artifact_hashes(stage),
                  'source_sha256': {**shadow.source_pins(), **{p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob('pregame_lab*.py'))}},
                  'limitations': ['Finals and box scores are reconstructed with a result embargo; report clocks are source publication, not local receipt.',
                                  'Uses the latest archived game snapshot at or before each cutoff, at most 24 hours old.',
                                  'Archived reports are not confirmed lineups; unmatched, missing, and unsubmitted information is not treated as healthy.',
                                  'No totals, quotes, returns, or prospective claims. Model files are offline lab artifacts, not dashboard or paper versions.']}
        (stage / 'manifest.json').write_bytes(encode(report))
        stage.rename(dest)
    return {'manifest': str(dest / 'manifest.json'), **report}
