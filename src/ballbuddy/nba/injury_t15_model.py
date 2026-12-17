"""Cache-only T−15 winner study with a rotation control and lineup scenarios."""

import gzip
import json
import sys
from contextvars import ContextVar
from datetime import timedelta
from functools import cache
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.storage import encode, sha256
from scripts import nba_season_benchmark as bench, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import matrix
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import final_clock, score_tuple, seen_at
from scripts.nba_season_features import pregame_features, result_embargo
from scripts.nba_totals_shadow import required_time as _time

from . import historical_challengers as historical, pregame_lab_features as lab
from .artifacts import artifact_hashes, read_manifest, version_path
from .pregame_lab import MODEL, _indices
from .pregame_lab_games import load_games
from .pregame_lab_players import load_availability, load_players
from .pregame_xgb import OBJECTIVES, XGBClassifier, _fit, load, win_target

REGIME = 'injury-t15'
LEAD = timedelta(minutes=15)
AFTER_RECEIPT = timedelta(microseconds=1)
UNCORROBORATED_OUT = 0.75
ARMS = ('baseline', 'lineup')
MODEL_FILES = {arm: f'refit-{arm}.ubj' for arm in ARMS}
CACHED_FIT = ContextVar('injury_t15_cached_fit', default=False)


@cache
def _install_network_guard():
    # The shared loaders can fetch a missing file. Even a file disappearing after
    # the pin check must fail closed. Other threads and callers are unaffected.
    def guard(event, args):
        if CACHED_FIT.get():
            historical._forbid_network(event, args)

    sys.addaudithook(guard)


def _training_sources(root):
    _install_network_guard()
    token = CACHED_FIT.set(True)
    try:
        directory = historical._cached_sources(root)
        games, game_sources = load_games(directory)
        if any(not game_sources['seasons'][s]['official_snapshot_crosscheck'].get('matched_games')
               for s in lab.PLAYER_SEASONS):
            raise ValueError('Missing pinned official schedule crosscheck for the T−15 cohort')
        players, player_sources = load_players(directory, games)
        statuses, status_sources = load_availability(directory, games)
    finally:
        CACHED_FIT.reset(token)
    return games, players, statuses, {'games': game_sources, 'players': player_sources, 'availability': status_sources}


def _source_pins():
    return {**shadow.source_pins(), **{name: file_sha(Path(__file__).with_name(name)) for name in
            (Path(__file__).name, 'historical_challengers.py', 'pregame_lab.py', 'pregame_lab_features.py',
             'pregame_lab_games.py', 'pregame_lab_players.py', 'pregame_xgb.py')}}


def _rotation_inputs(history, row):
    game = shadow.game_record(row, (0, 0))
    tip = _time(row['tip_utc'])
    features = pregame_features(history, game, row['season'])
    estimates = {}
    for side, team in zip(historical.SIDES, (game.home, game.away), strict=True):
        stats, rotation = history.rotation(team, 'nba', tip, features[f'{side}_rest_days'], {})
        features.update((f'{side}_{key}', value if stats[2] or i == 2 else None)
                        for i, (key, value) in enumerate(zip(lab.ROTATION_KEYS, stats, strict=True)))
        # A DNP-only or no-impact roster slot can inform the existing control but
        # does not support estimating an injury's incremental effect.
        estimates[team] = {pid: estimate for pid, estimate in rotation['players'].items()
                           if any(stat['team_id'] == team and not stat.get('dnp')
                                  and (stat.get('minutes') or 0) >= 4 and stat.get('plus_minus') is not None
                                  for _, stat in reversed(history.players[pid].values()))}
    return features, estimates


def _report(listings, estimates, *, archive=False):
    """Return absence scenarios and the count of listed players we could not model."""
    if not listings:
        return None, 0
    chances = {}
    unmodeled = 0
    for row in listings:
        pid, status = row.get('player_id'), row.get('status')
        chance = historical.OUT_CHANCE.get(status)
        if not archive and row.get('corroborated') is not True:
            if status == 'out':
                chance = UNCORROBORATED_OUT
            elif status == 'available':
                chance = None
        if pid not in estimates:
            unmodeled += 1
            continue
        chances[pid] = chance if chances.get(pid, chance) == chance else None
    unmodeled += sum(chance is None for chance in chances.values())
    if archive and unmodeled:
        return None, unmodeled
    if not chances:
        return None, unmodeled
    # Observed lower-minute rotation players proxy the replacement pool. Weight by
    # expected minutes and cap by their remaining capacity; don't use a player at risk.
    ordered = sorted(estimates, key=lambda pid: (-estimates[pid]['minutes'], pid))
    bench_players = (estimates[pid] for pid in ordered[5:] if pid not in chances or chances[pid] == 0)
    weight = weighted = 0.0
    for player in bench_players:
        capacity = min(player['minutes'], 48 - player['minutes'])
        if capacity > 0:
            weight += capacity
            weighted += capacity * player['impact']
    report = []
    for pid, chance in sorted(chances.items()):
        if chance is None:
            continue
        if chance == 0:
            report.append((0.0, 0.0, 0.0))
        elif weight and (minutes := estimates[pid]['minutes']) > 0:
            report.append((chance, minutes, minutes * (estimates[pid]['impact'] - weighted / weight) / 240))
        else:
            unmodeled += 1
    return tuple(report) or None, unmodeled


def _game_inputs(history, row, teams, *, archive=False):
    features, estimates = _rotation_inputs(history, row)
    reports, missed = zip(*(_report(teams.get(row[f'{side}_id']), estimates[row[f'{side}_id']], archive=archive)
                            for side in historical.SIDES), strict=True)
    return {'game_id': row['game_id'], 'features': features, 'reports': reports,
            'actionable_players': sum(chance > 0 for report in reports if report for chance, *_ in report),
            'unmodeled_players': sum(missed),
            'rotation_players': {side: len(estimates[row[f'{side}_id']]) for side in historical.SIDES}}


def _training_rows(games, players, statuses):
    events, tips = lab._events(games)
    labels = {game.game_id: stamp for stamp, game, _, _ in events}
    history = bb._History(events, bb._group(players), {}, True)
    snapshots = lab._published(statuses)
    for row in sorted(games, key=lambda row: (tips[row['game_id']], row['game_id'])):
        if row['season'] not in lab.PLAYER_SEASONS:
            continue
        gid = row['game_id']
        tip = tips[gid]
        cutoff = tip - LEAD
        history.advance(cutoff)
        published, teams = next(((stamp, teams) for stamp, teams in snapshots.get(gid, ())
                                 if cutoff - timedelta(hours=24) <= stamp <= cutoff), (None, {}))
        yield {**_game_inputs(history, row, teams, archive=True), 'season': row['season'],
               'tip_utc': tip.isoformat(), 'cutoff': cutoff.isoformat(), 'label_at': labels[gid].isoformat(),
               'report_published_at': published.isoformat() if published else None,
               'target': [row['home_points'], row['away_points']]}


def _fit_pair(x, y, rows, indices):
    base = _fit(MODEL, bench.TREE_PARAMS, x[indices], y[indices])
    expanded, weights, counts = historical._expanded(x, rows, indices)
    lineup = XGBClassifier(**bench.TREE_PARAMS, objective=OBJECTIVES[MODEL])
    lineup.fit(expanded, np.repeat(y[indices], counts), sample_weight=weights)
    return base, lineup


def _predict_pair(base, lineup, x, rows, indices):
    p = base.predict_proba(x[indices])[:, 1]
    q = p.astype(float)
    active = [slot for slot, i in enumerate(indices) if rows[i]['actionable_players']]
    counts = [0] * len(indices)
    if active:
        expanded, weights, support = historical._expanded(x, rows, [indices[slot] for slot in active])
        q[active] = historical._average(lineup.predict_proba(expanded)[:, 1], weights, support)
        for slot, n in zip(active, support, strict=True):
            counts[slot] = n
    return p, q, counts


def _folds(stage, x, y, rows, seasons):
    summaries, predictions = {}, []
    for season in lab.PLAYER_FOLDS:
        earlier, test, fit_seasons, first = _indices(rows, seasons, season, 2)
        base, lineup = _fit_pair(x, y, rows, earlier)
        p, q, counts = _predict_pair(base, lineup, x, rows, test)
        models = {}
        for arm, model in zip(ARMS, (base, lineup), strict=True):
            models[arm] = f'{season}-{arm}.ubj'
            model.save_model(stage / models[arm])
        linked = np.asarray([bool(rows[i]['actionable_players']) for i in test])
        summaries[season] = {'training_seasons': fit_seasons, 'training_games': len(earlier), 'models': models,
                             'last_training_label': max(rows[i]['label_at'] for i in earlier),
                             'validation_first_cutoff': first.isoformat(),
                             **historical._paired(p, q, y[test], ARMS, linked)}
        for i, a, b, n in zip(test, p, q, counts, strict=True):
            row = rows[i]
            predictions.append({**{key: row[key] for key in ('game_id', 'season', 'cutoff', 'report_published_at',
                                                            'actionable_players', 'unmodeled_players')},
                                'home_win': int(y[i]), 'baseline': float(a), 'lineup': float(b), 'scenarios': n})
    return summaries, predictions


def train(root, version) -> Path:
    """Write a new immutable paired artifact beneath the supplied data root."""
    root = Path(root).resolve()
    dest = version_path(root, REGIME, version)
    if dest != root / 'nba-models' / REGIME / version or dest.exists():
        raise ValueError(f'T−15 model destination already exists or redirects: {dest}')
    games, players, statuses, sources = _training_sources(root)
    rows = list(_training_rows(games, players, statuses))
    seasons = sorted({row['season'] for row in rows})
    training_cutoff = historical.REFIT_CUTOFF
    fit_indices = [i for i, row in enumerate(rows) if _time(row['label_at']) < training_cutoff]
    fit_seasons = sorted({rows[i]['season'] for i in fit_indices})
    if tuple(seasons) != lab.PLAYER_SEASONS or fit_seasons != seasons:
        raise ValueError('Missing eligible pinned T−15 training seasons')
    columns = sorted(rows[0]['features'])
    x, y = matrix(rows, columns), win_target(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        folds, predictions = _folds(stage, x, y, rows, seasons)
        models = {}
        for arm, model in zip(ARMS, _fit_pair(x, y, rows, fit_indices), strict=True):
            filename = MODEL_FILES[arm]
            model.save_model(stage / filename)
            models[arm] = {'artifact': filename, 'features': columns if arm == 'baseline' else
                            [*columns, *historical.ABSENCE_KEYS]}
        (stage / 'paired-predictions.json.gz').write_bytes(gzip.compress(encode(predictions), mtime=0))
        p, q, outcomes = (np.asarray([row[key] for row in predictions]) for key in ('baseline', 'lineup', 'home_win'))
        linked = np.asarray([bool(row['actionable_players']) for row in predictions])
        manifest = {'format': 1, 'regime': REGIME, 'version': version, 'study_only': True, 'cutoff_minutes': 15,
                    'source_reference': {'version': historical.REFERENCE, 'sha256': historical.REFERENCE_SHA},
                    'sources': sources, 'source_sha256': _source_pins(), 'live_archive_sha256': shadow.TRAINING_SHA,
                    'objective': OBJECTIVES[MODEL], 'tree_parameters': bench.TREE_PARAMS,
                    'xgboost_version': package_version('xgboost'), 'models': models,
                    'training_cutoff': training_cutoff.isoformat(), 'training_games': len(fit_indices),
                    'training_seasons': fit_seasons, 'last_training_label': max(rows[i]['label_at'] for i in fit_indices),
                    'paired_cohort_sha256': sha256(encode([(rows[i]['game_id'], rows[i]['cutoff']) for i in fit_indices])),
                    'folds': folds, 'paired_validation': historical._paired(p, q, outcomes, ARMS, linked),
                    'training_games_with_actionable_status': sum(bool(rows[i]['actionable_players']) for i in fit_indices),
                    'scenarios': {'out_probability': historical.OUT_CHANCE,
                                  'exact_uncertain_limit': historical.EXACT_LIMIT,
                                  'quadrature_points': historical.QUADRATURE_POINTS,
                                  'replacement': 'Capacity-weighted impact of players outside the five highest expected minutes, excluding players at risk.',
                                  'uncorroborated_out_probability': UNCORROBORATED_OUT,
                                  'uncorroborated_available': 'Unknown; does not clear absence risk.'},
                    'files': artifact_hashes(stage)}
        (stage / 'manifest.json').write_bytes(encode(manifest))
        stage.rename(dest)
    return dest / 'manifest.json'


def _live_archive(root):
    path = root / shadow.TRAINING.relative_to(shadow.ROOT / 'data')
    raw = path.read_bytes()
    if sha256(raw) != shadow.TRAINING_SHA:
        raise ValueError('Pinned NBA pregame feature archive checksum mismatch')
    return json.loads(gzip.decompress(raw))


def _live_history(archive, schedule, players, at, seasons):
    events = []
    for row in archive:
        label = _time(row['label_at'])
        if label <= at:
            game = shadow.game_record({**row, 'neutral': row['features']['neutral']}, row['target'])
            events.append((label, game, row, True))
    finals = {}
    for gid, row in schedule.items():
        if row['status'] != 'final' or row['season'] not in seasons or seen_at(row) >= at:
            continue
        tip = _time(row['tip_utc'])
        if row.get('actual_tip'):
            tip = max(tip, _time(row['actual_tip']))
        available = max(seen_at(row) + AFTER_RECEIPT, final_clock(row), result_embargo(tip))
        if available <= at:
            final = _time(row['final_at']) if row.get('final_at') else tip
            finals[gid] = row, max(tip, final), available
            events.append((available, shadow.game_record(row, score_tuple(row)), row, False))
    eligible = []
    for row in players:
        final = finals.get(row.get('game_id'))
        if not final or not row.get('received_at') or not row.get('player_id') or row.get('reconstructed'):
            continue
        game, box_after, available = final
        received = _time(row['received_at'])
        seen = max(received, _time(row.get('known_at') or row['received_at']))
        if (received > box_after and seen < at
                and row['team_id'] in (game['home_id'], game['away_id'])
                and row.get('season', game['season']) == game['season']
                and row.get('provider', 'nba') == row.get('league', 'nba') == 'nba'):
            # In case the pinned archive also has this game, its reconstructed first-final
            # event cannot unlock a player receipt before the real accepted final.
            eligible.append((seen, {**row, 'known_at': max(seen + AFTER_RECEIPT, available).isoformat()}))
    events.sort(key=lambda event: (event[0], event[1].game_id))
    # Preserve true receipt order when several revisions share the same embargo.
    eligible.sort(key=lambda item: item[0])
    return bb._History(events, bb._group(row for _, row in eligible), {}, False)


def score(artifact, schedule, games, players, decisions, at) -> dict:
    """Score scheduled games at their T−15 cutoff, at or after that point but before tip."""
    artifact = Path(artifact).resolve()
    if artifact.name == 'manifest.json':
        artifact = artifact.parent
    manifest = read_manifest(artifact, REGIME, artifact.name)
    if (manifest['source_sha256'] != _source_pins() or manifest['cutoff_minutes'] != 15
            or manifest['live_archive_sha256'] != shadow.TRAINING_SHA):
        raise ValueError('T−15 model archive or scoring implementation differs from the fitted version')
    at = _time(at.isoformat())
    fixtures = []
    for row in games.values():
        gid = row['game_id']
        current = schedule.get(gid)
        tip = _time(row['tip_utc'])
        cutoff = tip - LEAD
        if (current is None or row['status'] != 'scheduled' or current['status'] != 'scheduled'
                or any(current[key] != row[key] for key in ('season', 'tip_utc', 'home_id', 'away_id', 'neutral'))
                or not cutoff <= at < tip or current.get('actual_tip') and at >= _time(current['actual_tip'])
                or seen_at(current) >= cutoff):
            continue
        if _time(manifest['training_cutoff']) >= cutoff:
            raise ValueError('T−15 refit is not eligible at this prediction cutoff')
        fixtures.append((cutoff, gid, current))
    if not fixtures:
        return {}
    fixtures.sort()
    archive = _live_archive(artifact.parents[2])
    history = _live_history(archive, schedule, players, fixtures[-1][0], {row['season'] for _, _, row in fixtures})
    rows = []
    for cutoff, gid, row in fixtures:
        history.advance(cutoff)
        teams = {row[f'{side}_id']: [] for side in historical.SIDES}
        for decision in decisions.get(gid, ()):
            if decision.get('team_id') in teams:
                teams[decision['team_id']].append(decision)
        rows.append({**_game_inputs(history, row, teams), 'cutoff': cutoff.isoformat()})
    columns = manifest['models']['baseline']['features']
    if (any(sorted(row['features']) != columns for row in rows)
            or manifest['models']['lineup']['features'] != [*columns, *historical.ABSENCE_KEYS]
            or any(manifest['models'][arm]['artifact'] != name or name not in manifest['files']
                   for arm, name in MODEL_FILES.items())):
        raise ValueError('T−15 model artifact or feature schema mismatch')
    base = load(artifact / MODEL_FILES['baseline'])
    lineup = load(artifact / MODEL_FILES['lineup']) if any(row['actionable_players'] for row in rows) else None
    p, q, scenarios = _predict_pair(base, lineup, matrix(rows, columns), rows, range(len(rows)))
    return {row['game_id']: {'baseline': float(a), 'lineup': float(b), 'scenarios': n,
                            **{key: row[key] for key in ('cutoff', 'actionable_players', 'unmodeled_players', 'rotation_players')}}
            for row, a, b, n in zip(rows, p, q, scenarios, strict=True)}
