"""Paired, T−30-only historical moneyline research. Not a production model."""

import argparse
import gzip
import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from importlib.metadata import version as package_version
from itertools import chain
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from ballbuddy import intelligence as bb
from ballbuddy.data import Game
from ballbuddy.ingestion.storage import encode
from scripts import nba_season_benchmark as bench, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import matrix
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_season_features import pregame_features
from scripts.nba_totals_shadow import required_time as _time

from . import pregame_lab_features as features
from .artifacts import artifact_hashes, read_manifest, version_path
from .coverage import LEAD
from .pregame_lab import MODEL, _indices
from .pregame_lab_games import load_games
from .pregame_lab_players import load_availability, load_players
from .pregame_xgb import OBJECTIVES, XGBClassifier, _fit, load, win_target

REGIME = 'historical-challengers'
REFERENCE = 'history-rotation-v2'
REFERENCE_SHA = '9a1ab6b64aeffb6d20c5cf981965971ea392e8fa5f94f1fb6b831169c430eb0a'
HALF_LIFE_DAYS = 730.5
REFIT_CUTOFF = datetime(2025, 7, 1, tzinfo=UTC)
HISTORY_ARMS = ('uniform_six_season', 'recency_six_season')
OUT_CHANCE = {'available': 0.0, 'probable': 0.1, 'questionable': 0.5, 'doubtful': 0.9, 'out': 1.0}
EXACT_LIMIT = 6
QUADRATURE_POINTS = 100
SIDES = ('home', 'away')
ABSENCE_KEYS = tuple(f'{side}_scenario_absent_{key}' for side in SIDES for key in ('minutes', 'impact'))


def _cached_sources(root):
    reference = version_path(root, 'pregame-lab', REFERENCE) / 'manifest.json'
    if file_sha(reference) != REFERENCE_SHA:
        raise ValueError(f'Historical lab source manifest checksum mismatch: {reference}')
    sources = json.loads(reference.read_bytes())['sources']
    directory = root / 'nba-pregame-lab' / 'sources'
    if directory.resolve() != directory:
        raise ValueError('Lab sources must not redirect outside the research data root')
    archives = chain(sources['games']['seasons'].values(), sources['players']['archives'],
                     sources['availability']['archives'])
    for archive in archives:
        path = directory / archive['file']
        if path.is_symlink() or not path.is_file() or file_sha(path) != archive['sha256']:
            raise ValueError(f'Missing or changed archived lab input (no download): {path}')
    return directory


def _linked_report(listings, estimates):
    if not listings:
        return 'no_team_report', None
    if any(row['status'] == 'not_submitted' for row in listings):
        return 'not_submitted', None
    statuses = {}
    for row in listings:
        pid, status = row['player_id'], row['status']
        if pid is None or pid not in estimates or status not in OUT_CHANCE:
            return 'unlinked_or_unsupported', None
        if statuses.setdefault(pid, status) != status:
            return 'conflicting', None
    return 'linked', tuple((OUT_CHANCE[status], estimates[pid]['minutes'],
                            estimates[pid]['minutes'] * estimates[pid]['impact'] / 240)
                           for pid, status in sorted(statuses.items()))


def _build(games, players, statuses):
    events, tips = features._events(games)
    labels = {game.game_id: stamp for stamp, game, _, _ in events}
    history = bb._History(events, bb._group(players), {}, True)
    snapshots = features._published(statuses)
    team_rows, lineup_rows = [], []
    for row in sorted(games, key=lambda r: (tips[r['game_id']], r['game_id'])):
        season, gid = row['season'], row['game_id']
        if season == features.WARMUP:
            continue
        tip = tips[gid]
        cutoff = tip - LEAD
        history.advance(cutoff)
        game = Game('nba', gid, tip.isoformat(), row['home_id'], row['away_id'], 0, 0, row['neutral'])
        base = pregame_features(history, game, season)
        record = {'game_id': gid, 'season': season, 'tip_utc': game.start, 'cutoff': cutoff.isoformat(),
                  'label_at': labels[gid].isoformat(), 'target': [row['home_points'], row['away_points']],
                  'features': base}
        team_rows.append(record)
        if season not in features.PLAYER_SEASONS:
            continue
        published, teams = next(((stamp, by_team) for stamp, by_team in snapshots.get(gid, ())
                                 if cutoff - timedelta(hours=24) <= stamp <= cutoff), (None, {}))
        rotation_features, states, reports = base.copy(), [], []
        for side, team in zip(SIDES, (game.home, game.away), strict=True):
            stats, rotation = history.rotation(team, 'nba', tip, base[f'{side}_rest_days'], {})
            rotation_features.update((f'{side}_{key}', value if stats[2] or i == 2 else None)
                                     for i, (key, value) in enumerate(zip(features.ROTATION_KEYS, stats, strict=True)))
            state, report = _linked_report(teams.get(team), rotation['players'])
            states.append(state)
            reports.append(report)
        lineup_rows.append({**record, 'features': rotation_features, 'reports': tuple(reports),
                            'report_states': states, 'report_published_at': published.isoformat() if published else None})
    return team_rows, lineup_rows


def _scenarios(reports, game_id):
    fixed = [None] * len(ABSENCE_KEYS)
    uncertain = []
    for side, report in enumerate(reports):
        if report is None:
            continue
        start = 2 * side
        fixed[start:start + 2] = (0.0, 0.0)
        for chance, minutes, impact in report:
            if chance == 1:
                fixed[start] += minutes
                fixed[start + 1] += impact
            elif chance > 0:
                uncertain.append((start, chance, minutes, impact))
    if len(uncertain) <= EXACT_LIMIT:
        states = [(tuple(fixed), 1.0)]
        for start, chance, minutes, impact in uncertain:
            expanded = []
            for state, weight in states:
                absent = list(state)
                absent[start] += minutes
                absent[start + 1] += impact
                expanded.extend(((state, weight * (1 - chance)), (tuple(absent), weight * chance)))
            states = expanded
        return states
    # Fixed midpoint strata per player preserve the hypothesis marginals. Permute independently
    # by game and player to approximate the joint distribution without enumerating 2**n states.
    rng = Random(game_id)
    draws = [fixed.copy() for _ in range(QUADRATURE_POINTS)]
    for start, chance, minutes, impact in uncertain:
        order = list(range(QUADRATURE_POINTS))
        rng.shuffle(order)
        for index in order[:round(chance * QUADRATURE_POINTS)]:
            draws[index][start] += minutes
            draws[index][start + 1] += impact
    return [(tuple(state), 1 / QUADRATURE_POINTS) for state in draws]


def _expanded(x, rows, indices):
    states, weights, counts = [], [], []
    for i in indices:
        scenarios = _scenarios(rows[i]['reports'], rows[i]['game_id'])
        counts.append(len(scenarios))
        for state, weight in scenarios:
            states.append(state)
            weights.append(weight)
    expanded = np.empty((len(states), x.shape[1] + len(ABSENCE_KEYS)), dtype=np.float32)
    expanded[:, :x.shape[1]] = np.repeat(x[indices], counts, axis=0)
    expanded[:, x.shape[1]:] = states
    return expanded, np.asarray(weights), counts


def _average(probabilities, weights, counts):
    offsets = np.cumsum([0, *counts[:-1]])
    return np.add.reduceat(probabilities * weights, offsets) / np.add.reduceat(weights, offsets)


def _recency_weights(rows, train, first):
    weights = np.asarray([2 ** (-((first - _time(rows[i]['tip_utc'])) / timedelta(days=HALF_LIFE_DAYS)))
                          for i in train])
    return weights / weights.mean()


def _scores(p, y):
    if not len(y):
        return {'games': 0}
    groups = np.minimum((10 * p).astype(int), 9)
    bins = []
    for i in range(10):
        selected = groups == i
        n = int(selected.sum())
        bins.append({'lower': i / 10, 'upper': (i + 1) / 10, 'games': n,
                     'mean_probability': float(p[selected].mean()) if n else None,
                     'home_win_rate': float(y[selected].mean()) if n else None})
    return {'games': len(y), **bench.win_metrics(p, y), 'calibration': {
        'mean_probability': float(p.mean()), 'home_win_rate': float(y.mean()),
        'bias': float(p.mean() - y.mean()), 'bins': bins,
        'ece': sum(b['games'] * abs(b['mean_probability'] - b['home_win_rate'])
                   for b in bins if b['games']) / len(y)}}


def _fit_recency(x, y, weights):
    return XGBClassifier(**bench.TREE_PARAMS, objective=OBJECTIVES[MODEL]).fit(x, y, sample_weight=weights)


def _paired(base, challenger, y, names, linked=None):
    def compare(base, challenger, y):
        a, b = _scores(base, y), _scores(challenger, y)
        return {names[0]: a, names[1]: b, 'challenger_minus_baseline': {
            'paired_games': len(y), **{key: b[key] - a[key] for key in ('log_loss', 'brier') if len(y)}}}

    result = compare(base, challenger, y)
    if linked is not None:
        for name, mask in (('with_linked_availability', linked), ('without_linked_availability', ~linked)):
            result[name] = compare(base[mask], challenger[mask], y[mask])
    return result


def _coverage(rows):
    ages = [(_time(row['cutoff']) - _time(row['report_published_at'])).total_seconds() / 60
            for row in rows if row['report_published_at'] is not None]
    return {'games': len(rows), 'games_with_report': len(ages),
            'games_with_linked_availability': sum(any(row['reports']) for row in rows),
            'games_with_both_teams_linked': sum(all(row['reports']) for row in rows),
            'games_with_uncertain_players': sum(any(0 < player[0] < 1 for report in row['reports'] if report
                                                    for player in report) for row in rows),
            'team_states': dict(Counter(state for row in rows for state in row['report_states'])),
            'report_age_minutes': {'median': median(ages), 'max': max(ages)} if ages else None}


def _evaluate(stage, rows, validation, *, lineup):
    names = ('rotation', 'lineup_mixture') if lineup else HISTORY_ARMS
    years = 2 if lineup else 6
    columns = sorted(rows[0]['features'])
    x, y = matrix(rows, columns), win_target(rows)
    seasons = sorted({row['season'] for row in rows})
    by_fold, predictions, seen = {}, [], set()
    for season in validation:
        train, test, fit_seasons, first = _indices(rows, seasons, season, years)
        game_ids = [rows[i]['game_id'] for i in test]
        if len(set(game_ids)) != len(game_ids) or seen.intersection(game_ids):
            raise ValueError(f'Validation game counted more than once: {season}')
        seen.update(game_ids)
        base = _fit(MODEL, bench.TREE_PARAMS, x[train], y[train])
        p = base.predict_proba(x[test])[:, 1]
        fold = {'training_seasons': fit_seasons, 'training_games': len(train),
                'last_training_label': max(_time(rows[i]['label_at']) for i in train).isoformat(),
                'validation_first_cutoff': first.isoformat(), 'distinct_validation_games': len(test)}
        if lineup:
            train_x, weights, counts = _expanded(x, rows, train)
            challenger = XGBClassifier(**bench.TREE_PARAMS, objective=OBJECTIVES[MODEL])
            challenger.fit(train_x, np.repeat(y[train], counts), sample_weight=weights)
            del train_x, weights, counts
            test_x, weights, counts = _expanded(x, rows, test)
            q = _average(challenger.predict_proba(test_x)[:, 1], weights, counts)
            fold['coverage'] = {'training': _coverage([rows[i] for i in train]),
                                'validation': _coverage([rows[i] for i in test])}
        else:
            weights = _recency_weights(rows, train, first)
            challenger = _fit_recency(x[train], y[train], weights)
            q = challenger.predict_proba(x[test])[:, 1]
            fold['effective_training_games'] = float(weights.sum() ** 2 / (weights @ weights))
        models = {name: f'{season}-{name}.ubj' for name in names}
        for name, model in zip(names, (base, challenger), strict=True):
            model.save_model(stage / models[name])
        fold['models'] = models
        linked = np.asarray([any(rows[i]['reports']) for i in test]) if lineup else None
        by_fold[season] = {**fold, **_paired(p, q, y[test], names, linked)}
        for slot, i in enumerate(test):
            row = rows[i]
            prediction = {key: row[key] for key in ('game_id', 'season', 'cutoff')}
            if lineup:
                prediction.update(report_published_at=row['report_published_at'], report_states=row['report_states'],
                                  linked_availability=bool(linked[slot]))
            predictions.append({**prediction, 'home_win': int(y[i]), names[0]: float(p[slot]), names[1]: float(q[slot])})
    linked = np.asarray([row['linked_availability'] for row in predictions]) if lineup else None
    pooled = _paired(*(np.asarray([row[key] for row in predictions]) for key in (*names, 'home_win')), names, linked)
    report = {'distinct_validation_games': len(seen), 'features': {names[0]: columns,
              names[1]: [*columns, *ABSENCE_KEYS] if lineup else columns}, 'folds': by_fold, **pooled}
    if lineup:
        report['coverage'] = _coverage([row for row in rows if row['season'] in validation])
    return report, predictions


def _refit_history(stage, rows):
    # Fixed post-2024–25 refit, apart from historical OOF scores and with 2025–26 untouched.
    seasons = sorted({row['season'] for row in rows if _time(row['tip_utc']) < REFIT_CUTOFF})[-6:]
    train = [row for row in rows if row['season'] in seasons and _time(row['label_at']) < REFIT_CUTOFF]
    if len(seasons) != 6 or {row['season'] for row in train} != set(seasons):
        raise ValueError('Fresh-forecast refit needs six eligible seasons')
    names = sorted(train[0]['features'])
    x, y = matrix(train, names), win_target(train)
    weights = _recency_weights(train, range(len(train)), REFIT_CUTOFF)
    result = {}
    for arm, model in zip(HISTORY_ARMS, (_fit(MODEL, bench.TREE_PARAMS, x, y), _fit_recency(x, y, weights)),
                          strict=True):
        filename = f'refit-{arm}.ubj'
        model.save_model(stage / filename)
        result[arm] = {'artifact': filename, 'features': names, 'training_seasons': seasons,
                       'training_games': len(train), 'training_cutoff': REFIT_CUTOFF.isoformat(),
                       'last_training_label': max(_time(row['label_at']) for row in train).isoformat()}
    return result


def score_refit(artifact, prediction_rows, at):
    """Read paired research forecasts from the mapping returned by pregame._prediction_rows."""
    manifest = read_manifest(artifact, REGIME, artifact.name)
    if any(manifest['source_sha256'].get(path) != sha for path, sha in shadow.source_pins().items()):
        raise ValueError('Pregame feature implementation differs from the research artifact')
    rows = list(prediction_rows.values())
    if not rows:
        return {}
    scores = {gid: {} for gid in prediction_rows}
    cols = manifest['models'][HISTORY_ARMS[0]]['features']
    if any(sorted(row['features']) != cols for row in rows):
        raise ValueError('Pregame inference feature schema mismatch')
    x = matrix(rows, cols)
    for arm in HISTORY_ARMS:
        model = manifest['models'][arm]
        if _time(model['training_cutoff']) >= at or cols != model['features']:
            raise ValueError('Historical challenger model is not eligible at this cutoff')
        filename = model['artifact']
        if filename not in manifest['files']:
            raise ValueError('Historical challenger artifact is not pinned')
        for gid, probability in zip(scores, load(artifact / filename).predict_proba(x)[:, 1], strict=True):
            scores[gid][arm] = float(probability)
    return scores


def run(root, version):
    root = root.resolve()
    dest = version_path(root, REGIME, version)
    if dest != root / 'nba-models' / REGIME / version or dest.exists():
        raise ValueError(f'Research destination already exists or redirects: {dest}')
    directory = _cached_sources(root)
    games, game_sources = load_games(directory)
    identity = {season: source['official_snapshot_crosscheck']
                for season, source in game_sources['seasons'].items() if season in features.HISTORY_FOLDS}
    if any(audit.get('matched_games') is None for audit in identity.values()):
        raise ValueError('Missing pinned official schedule snapshot for a historical fold')
    players, player_sources = load_players(directory, games)
    statuses, status_sources = load_availability(directory, games)
    history, lineups = _build(games, players, statuses)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        recency, recency_predictions = _evaluate(stage, history, features.HISTORY_FOLDS, lineup=False)
        lineup, lineup_predictions = _evaluate(stage, lineups, features.PLAYER_FOLDS, lineup=True)
        refits = _refit_history(stage, history)
        (stage / 'paired-predictions.json.gz').write_bytes(gzip.compress(
            encode({'recency': recency_predictions, 'lineup': lineup_predictions}), mtime=0))
        report = {'format': 1, 'regime': REGIME, 'version': version, 'mode': 'historical_rolling_validation',
                  'prospective_proof': False, 'default_model_changed': False, 'cutoff_minutes_before_tip': 30,
                  'source_reference': {'version': REFERENCE, 'manifest_sha256': REFERENCE_SHA},
                  'sources': {'games': game_sources, 'players': player_sources, 'availability': status_sources},
                  'source_sha256': {**shadow.source_pins(), **{name: file_sha(Path(__file__).with_name(name)) for name in
                      (Path(__file__).name, 'pregame_lab.py', 'pregame_lab_features.py', 'pregame_lab_games.py',
                       'pregame_lab_players.py', 'pregame_xgb.py')}},
                  'recent_identity_check': identity, 'history_warmup': features.WARMUP,
                  'xgboost_version': package_version('xgboost'), 'tree_parameters': bench.TREE_PARAMS,
                  'objective': OBJECTIVES[MODEL], 'models': refits, 'recency': recency, 'lineup': lineup,
                  'protocol': {'recency_half_life_days': HALF_LIFE_DAYS,
                               'recency_weights': 'Exp decay by age since tip at fold or refit cutoff; mean one.',
                               'out_probability_hypotheses': OUT_CHANCE, 'exact_uncertain_player_limit': EXACT_LIMIT,
                               'stratified_quadrature_points': QUADRATURE_POINTS, 'max_report_age_hours': 24,
                               'lineup_training': 'Each game contributes one total weight across its scenarios.',
                               'lineup_scoring': 'Average scenario probabilities before scoring each game once.',
                               'unknowns': 'Missing, unsubmitted, unlinked, unsupported, or conflicting team reports stay missing. Unlisted players are not assigned health or availability.',
                               'labels': 'Strictly available before the first cutoff of a later validation season.',
                               'folds': 'Disjoint validation seasons; a previous fold can become eligible training history.',
                               'limits': 'Historical evidence only. Source publication is not local receipt. Player statuses are not confirmed lineups; absences are independent hypotheses with historical minutes and impact proxies.'},
                  'files': artifact_hashes(stage)}
        (stage / 'manifest.json').write_bytes(encode(report))
        stage.rename(dest)
    return dest / 'manifest.json'


def _forbid_network(event, _args):
    if event in {'urllib.Request', 'socket.connect', 'socket.getaddrinfo'}:
        raise RuntimeError('Historical challengers may only read cached inputs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    sys.addaudithook(_forbid_network)
    print(run(args.data_root, args.version))


if __name__ == '__main__':
    main()
