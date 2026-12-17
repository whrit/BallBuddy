"""One-off injury previews; never writes to the prospective T−15 ledger."""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ballbuddy.ingestion.storage import CloudflareStore, VerifiedCache, encode, sha256

from . import injury_alerts as alerts, injury_t15 as study, injury_t15_model as model, pregame_market as market
from .artifacts import version_path

STATE = 'nba-injury-preview'


def preview_path(root, game):
    return root / STATE / market._day(game) / Path(study._prediction_path(game)).name


def _daily_logs(observations, seasons, at):
    latest = {}
    for task in observations:
        if task['dataset'] != 'players' or task['season'] not in seasons:
            continue
        params = task['request']['params']
        if params['SeasonType'] != 'Regular Season' or any(
                params.get(key) for key in ('DateFrom', 'DateTo', 'TeamID', 'PlayerID', 'LastNGames')):
            continue
        observed = study.time(task['observed_at'])
        if observed >= at:
            continue
        for day, ref in task['manifests'].items():
            key = task['season'], day
            if ref['dataset'] == 'players' and ref['rows'] and (key not in latest or observed > latest[key][0]):
                latest[key] = observed, ref
    return [latest[key] for key in sorted(latest)]


def _player_inputs(root, store, schedule, seasons, at):
    players, prepared_sha = study._inputs(root / study.STATE, at)
    logs = _daily_logs(study.official.observations(store, at), seasons, at)
    cache = VerifiedCache(study._path(root / study.STATE, 'player-partitions'), cap=128 * 1024**2)

    def read(part):
        observed, ref = part
        rows = []
        for row in study.read_rows(store, {**ref, 'object_key': ref['key']}, cache=cache):
            game = schedule.get(row['game_id'])
            if not game or not study._final(game, at):
                continue
            if (row['provider'], row['league'], row['season']) != ('nba', 'nba', game['season']) or (
                    row['team_id'] not in (game['home_id'], game['away_id']) or study.time(row['received_at']) != observed):
                raise ValueError(f'Official player log failed identity or clock checks: {row["game_id"]}')
            if max(observed, study.official.instant(row.get('known_at')) or observed) < at:
                rows.append(row)
        return rows

    # The prepared cache may already contain one of these same log rows.
    seen = {(row['game_id'], row['player_id'], row['team_id'], row['received_at']) for row in players}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for rows in workers.map(read, logs):
            for row in rows:
                key = row['game_id'], row['player_id'], row['team_id'], row['received_at']
                if key not in seen:
                    players.append(row)
                    seen.add(key)
    return players, sha256(encode([prepared_sha, [ref['sha'] for _, ref in logs]]))


def _reported_roster(players, schedule, at):
    # An official matchup report confirms current team. Season appearances identify
    # the player even after a long absence; a more recent conflicting team still blocks the link.
    latest = {}
    for row in players:
        game = schedule.get(row['game_id'])
        pid, team, name = row['player_id'], row['team_id'], row.get('name')
        if not pid or not name or not game or not study._final(game, at):
            continue
        tip = study.time(game['tip_utc'])
        if pid not in latest or tip > latest[pid][0]:
            latest[pid] = tip, set()
        if tip == latest[pid][0]:
            latest[pid][1].add((team, alerts._key(name)))
    roster = defaultdict(set)
    for pid, (_, identities) in latest.items():
        if len(identities) == 1:
            roster[next(iter(identities))].add(pid)
    return {key: next(iter(ids)) for key, ids in roster.items() if len(ids) == 1}


def _match_report(game, entries, roster):
    teams = {game[f'{side}_name']: game[f'{side}_id'] for side in ('away', 'home')}
    rows = {}
    for team, name, status, reason in entries:
        if (not all(isinstance(value, str) for value in (team, name, status, reason))
                or team not in teams or not name.strip() or status not in study.STATUSES):
            raise ValueError(f'Invalid official injury row for {game["game_id"]}')
        tid, label = teams[team], alerts._key(name)
        pid = roster.get((tid, label))
        key = tid, pid or label
        if key in rows:
            raise ValueError(f'Duplicate official injury row for {game["game_id"]}: {name}')
        rows[key] = {'team_id': tid, 'player_id': pid, 'team': team, 'player_name': name,
                     'status': status, 'reason': reason, 'corroborated': True}
    return list(rows.values())


def build(root, store, ids, report, *, now=study.live.clock):
    at = now()
    schedule, _ = study.live.current_schedule(store, at)
    games = {gid: schedule[gid] for gid in ids if gid in schedule and study.live.pretip(schedule[gid], at)}
    if len(games) != len(set(ids)) or not games:
        raise ValueError('Every selected game must still be pregame on the current official schedule')
    tips = {study.time(g['tip_utc']) for g in games.values()}
    if len(tips) != 1:
        raise ValueError('Run one preview per shared tip')
    tip = tips.pop()
    cutoff = tip - study.LEAD
    published = study.time(report['published_at'])
    if not at - alerts._FRESHNESS <= published <= at:
        raise ValueError('The official injury report must be recent and already published')
    as_of = min(at, cutoff - study.TICK)
    source, schedule_sha = study.live.current_schedule(store, as_of)
    if at < cutoff:
        # Use cutoff features with only finals whose receipt and result embargo are already past.
        source = {gid: row for gid, row in source.items() if row['status'] != 'final' or
                  (max(model.seen_at(row) + model.AFTER_RECEIPT, model.final_clock(row),
                       model.result_embargo(study.time(row.get('actual_tip') or row['tip_utc']))) <= as_of)}
    if any(gid not in source or market.identity(source[gid]) != market.identity(g) for gid, g in games.items()):
        raise ValueError('Official fixture identity changed after T−15')
    players, players_sha = _player_inputs(root, store, source, {game['season'] for game in games.values()}, as_of)
    artifact = version_path(root, model.REGIME, study.VERSION)
    roster = _reported_roster(players, source, as_of)
    listings = {gid: _match_report(game, report['games'][gid], roster) for gid, game in games.items()}
    if any(not rows for rows in listings.values()):
        raise ValueError('The report has no player statuses for a selected matchup')
    decisions = {gid: [row for row in rows if row['player_id'] is not None] for gid, rows in listings.items()}
    scores = model.score(artifact, source, games, players, decisions, cutoff)
    if scores.keys() != games.keys():
        raise ValueError('No eligible model baseline for every selected game')
    issued = now()
    if not all(study.live.pretip(g, issued) for g in games.values()):
        raise ValueError('Tip passed before the preview could be issued')
    output = []
    state = root / STATE
    for gid, game in games.items():
        row = {**market._fixture(game), 'mode': 'unscored_preview', 'model_version': study.VERSION,
               'away_name': game['away_name'], 'home_name': game['home_name'], 'features_as_of': as_of.isoformat(),
               'cutoff_at': cutoff.isoformat(), 'issued_at': issued.isoformat(),
               'report_published_at': published.isoformat(), 'report_received_at': at.isoformat(),
               'report_source': report['source'], 'schedule_sha256': schedule_sha,
               'player_inputs_sha256': players_sha, 'predictions': scores[gid],
               'decisions': listings[gid]}
        study.official.archive(study._path(state, preview_path(root, game).relative_to(state)), row, once=False)
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', nargs='+', required=True)
    args = parser.parse_args()
    try:
        report = json.load(sys.stdin)
        rows = build(Path('data').resolve(), CloudflareStore(), args.game, report)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
