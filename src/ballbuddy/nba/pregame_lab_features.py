"""Reconstruct pregame-only features from completed games and published statuses."""

from collections import defaultdict
from datetime import timedelta

from ballbuddy import intelligence as bb
from ballbuddy.data import Game
from scripts.nba_holdout_evaluate import DEV_STOP
from scripts.nba_season_features import pregame_features, result_embargo
from scripts.nba_totals_shadow import required_time as _time

from .coverage import CUTOFFS

HISTORY_FOLDS = ('2022-23', '2023-24', '2024-25')
PLAYER_FOLDS = HISTORY_FOLDS[1:]
PLAYER_SEASONS = ('2021-22', '2022-23', *PLAYER_FOLDS)
WARMUP = '2015-16'
ROTATION_KEYS = ('rotation_impact', 'rotation_variance', 'rotation_covered_minutes')
STATUS_KEYS = ('listed_out_minutes', 'listed_out_impact', 'listed_uncertain_minutes', 'listed_uncertain_impact')


def _events(games):
    events = []
    tips = {}
    for row in games:
        gid, tip = row['game_id'], _time(row['tip_utc'])
        final = _time(row['final_at']) if row.get('final_at') else None
        if (gid in tips or tip.date() >= DEV_STOP or (final is not None and final <= tip)
                or row['status'] != 'final'):
            raise ValueError(f'Invalid or protected historical final for {gid}')
        tips[gid] = tip
        available = max(result_embargo(tip), final or tip)
        game = Game('nba', gid, tip.isoformat(), row['home_id'], row['away_id'],
                    row['home_points'], row['away_points'], row['neutral'])
        events.append((available, game, row, True))
    events.sort(key=lambda event: (event[0], event[1].game_id))
    return events, tips


def _published(statuses):
    versions = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in statuses:
        versions[row['game_id']][_time(row['published_at'])][row['team_id']].append(row)
    return {gid: sorted(snapshots.items(), reverse=True) for gid, snapshots in versions.items()}


def _status_features(rows, rotations):
    if not rows or any(row['status'] == 'not_submitted' for row in rows):
        return (None,) * len(STATUS_KEYS), False, 0, 0
    estimates = rotations['players']
    by_player = {}
    missing = 0
    for row in rows:
        status = row['status']
        pid = row['player_id']
        if pid is None:
            missing += 1
        elif pid in by_player and by_player[pid] != status:
            return (None,) * len(STATUS_KEYS), False, 0, len(rows)
        else:
            by_player[pid] = status
    linked = sum(pid in estimates for pid in by_player)
    missing += len(by_player) - linked
    values = []
    for risks in ({'out'}, {'doubtful', 'questionable', 'probable'}):
        uncertain_row = any(r['player_id'] is None and r['status'] in risks for r in rows)
        selected = [estimates.get(pid) for pid, status in by_player.items() if status in risks]
        if uncertain_row or any(player is None for player in selected):
            values.extend((None, None))
        else:
            values.extend((sum(p['minutes'] for p in selected if p is not None),
                           sum(p['minutes'] * p['impact'] for p in selected if p is not None) / 240))
    return tuple(values), True, linked, missing


def build(games, players, statuses):
    """Return team-only T−30 rows and separate player-study rows for both cutoffs."""
    events, tips = _events(games)
    labels = {event[1].game_id: event[0] for event in events}
    history = bb._History(events, bb._group(players), {}, True)
    snapshots = _published(statuses)
    targets = []
    for row in games:
        if row['season'] == WARMUP:
            continue
        tip = tips[row['game_id']]
        targets.extend((tip - lead, row['game_id'], horizon, row) for horizon, lead in CUTOFFS.items()
                       if horizon == 't30' or row['season'] in PLAYER_SEASONS)
    history_rows, player_rows = [], {horizon: [] for horizon in CUTOFFS}
    for cutoff, gid, horizon, row in sorted(targets, key=lambda target: target[:3]):
        history.advance(cutoff)
        tip = tips[gid]
        game = Game('nba', gid, tip.isoformat(), row['home_id'], row['away_id'], 0, 0, row['neutral'])
        base = pregame_features(history, game, row['season'])
        record = {'game_id': gid, 'season': row['season'], 'tip_utc': tip.isoformat(),
                  'cutoff': cutoff.isoformat(), 'label_at': labels[gid].isoformat(),
                  'target': [row['home_points'], row['away_points']]}
        if horizon == 't30':
            history_rows.append({**record, 'features': base})
        if row['season'] not in PLAYER_SEASONS:
            continue
        snapshot_at, teams = next(((stamp, teams) for stamp, teams in snapshots.get(gid, ())
                                   if cutoff - timedelta(hours=24) <= stamp <= cutoff), (None, {}))
        features = base.copy()
        reported = unsubmitted = linked = unlinked = 0
        for side, team in (('home', game.home), ('away', game.away)):
            stats, rotation = history.rotation(team, 'nba', tip, base[f'{side}_rest_days'], {})
            features.update((f'{side}_{key}', value if stats[2] else (0.0 if key == ROTATION_KEYS[-1] else None))
                            for key, value in zip(ROTATION_KEYS, stats, strict=True))
            listings = teams.get(team, ())
            unsubmitted += any(row['status'] == 'not_submitted' for row in listings)
            impacts, submitted, matched, missing = _status_features(listings, rotation)
            features.update((f'{side}_{key}', value) for key, value in zip(STATUS_KEYS, impacts, strict=True))
            reported += submitted
            linked += matched
            unlinked += missing
        player_rows[horizon].append({**record, 'features': features, 'availability_teams': reported,
                                     'unsubmitted_teams': unsubmitted,
                                     'linked_listings': linked, 'unlinked_listings': unlinked,
                                     'report_published_at': snapshot_at.isoformat() if snapshot_at else None})
    return history_rows, player_rows
