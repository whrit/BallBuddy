"""Capture verified NBA finals, then refit a dashboard-only pregame version offline."""

import argparse
import gzip
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ballbuddy import intelligence as bb
from ballbuddy.ingestion.runner import Ingestion
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from ballbuddy.nba import pregame, pregame_xgb as xgb
from ballbuddy.nba.artifacts import artifact_hashes, read_manifest, version_path
from scripts import nba_holdout_evaluate as official, nba_pregame_forecast as live
from scripts import nba_slate_predict as slate, nba_totals_shadow as shadow
from scripts.nba_archive_baselines import matched, matrix
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_capture import SEASON, _latest_schedule
from scripts.nba_season_features import LEAD, SEASONS, WARMUP, pregame_features, result_embargo
from scripts.nba_totals_shadow import required_time as _time

ROOT = Path('data')
BASE = 'season-v2-tuned'


def _identity(game):
    return official.orientation(game), _time(game['tip_utc']), official.score_tuple(game), bool(game.get('neutral'))


def _captures(store, watermark):
    """Newest official schedule first, bounded by the pinned archival handoff."""
    schedule, digest = live.current_schedule(store, watermark)
    yield schedule, digest
    runner = Ingestion(store)
    latest = max(_time(g['received_at']) for g in schedule.values())
    while (ref := _latest_schedule(runner, latest - timedelta(microseconds=1))) is not None:
        latest = _time(ref['observed_at'])
        if latest.date() < official.START:
            break
        schedule, digest = live.current_schedule(store, latest)
        yield schedule, digest


def _totals(root, finals, watermark):
    days = {_time(game['tip_utc']).astimezone(slate.EASTERN).date().isoformat() for game in finals.values()}
    best = {}
    for (gid, book, market), stamp, quote in slate.captured_observations(
            [root / 'nba-pregame-forecasts'], sorted(days), finals, watermark):
        if market != 'total' or not LEAD <= _time(finals[gid]['tip_utc']) - stamp <= shadow.MAX_LEAD:
            continue
        rank = -stamp.timestamp(), book
        if gid not in best or rank < best[gid][0]:
            best[gid] = rank, {'line': quote['line'], 'book': book, 'received_at': stamp.isoformat()}
    return {gid: value for gid, (_, value) in best.items()}


def capture(root, store, at):
    snapshots = _captures(store, at)
    schedule, latest_sha = next(snapshots)
    finals = {gid: row for gid, row in schedule.items()
              if row['season'] == SEASON and row['season_type'] == 'regular' and row['status'] == 'final'
              and official.final_clock(row) < at}
    seed_name = 'verified-inputs.json.gz'
    seed = json.loads(gzip.decompress(official.verified_bytes(live.ARCHIVE, seed_name)))['inputs']['games']
    archived = {r['game_id']: r for r in seed if r['season'] == SEASON and r['season_type'] == 'regular'}
    if not archived or any(gid not in finals or _identity(row) != _identity(finals[gid]) for gid, row in archived.items()):
        raise ValueError('Pinned current-season history does not match the eligible official finals')
    clocks = {gid: official.final_clock(row) for gid, row in finals.items() if gid not in archived}
    digests = [latest_sha]
    pretip = set()
    for previous, digest in snapshots:
        digests.append(digest)
        for gid in clocks.keys() & previous.keys():
            game, row = finals[gid], previous[gid]
            tip = _time(game['tip_utc'])
            if row['status'] == 'final' and _identity(row) == _identity(game):
                clocks[gid] = min(clocks[gid], official.final_clock(row))
            elif (row['status'] == 'scheduled' and official.orientation(row) == official.orientation(game)
                  and _time(row['tip_utc']) == tip and bool(row.get('neutral')) == bool(game.get('neutral'))
                  and official.seen_at(row) <= tip - LEAD):
                pretip.add(gid)
    games = []
    for gid, row in finals.items():
        tip = _time(row['tip_utc'])
        seen = official.final_clock(archived[gid]) if gid in archived else clocks[gid]
        embargo = result_embargo(tip)
        # Sealed backfills were received late. Reconstruct only that historical replay clock.
        replay = embargo if gid in archived else max(embargo, seen)
        games.append({**{k: row[k] for k in ('game_id', 'season', 'home_id', 'away_id', 'tip_utc', 'neutral')},
                      'target': list(official.score_tuple(row)), 'label_at': seen.isoformat(),
                      'replay_at': replay.isoformat(), 'actual_tip': row.get('actual_tip'),
                      'archival_clock': gid in archived, 'pretip_schedule_receipt': gid in pretip})
    return {'as_of': at.isoformat(), 'schedule_sha256': digests, 'seed_sha256': official.SEEDS[seed_name],
            'games': sorted(games, key=lambda row: (_time(row['tip_utc']), row['game_id'])),
            'totals': _totals(root, finals, at)}


def _recent_rows(archive, snapshot):
    recent, lines, at = snapshot['games'], snapshot['totals'], _time(snapshot['as_of'])
    ids = {r['game_id'] for r in recent}
    if not recent or len(ids) != len(recent) or ids.intersection(r['game_id'] for r in archive) or lines.keys() - ids:
        raise ValueError('Missing or duplicate NBA refresh game')
    events = [(_time(r['label_at']), shadow.game_record({**r, 'neutral': r['features']['neutral']}, r['target']), r, True)
              for r in archive]
    for row in recent:
        tip, label, replay = (_time(row[key]) for key in ('tip_utc', 'label_at', 'replay_at'))
        embargo = result_embargo(tip)
        if (row['season'] != SEASON or not row['game_id'].startswith(f'002{SEASON[2:4]}')
                or not tip < label < at or replay != (embargo if row['archival_clock'] else max(embargo, label))
                or row['home_id'] == row['away_id'] or len(row['target']) != 2
                or any(type(points) is not int or points <= 0 for points in row['target'])
                or row['target'][0] == row['target'][1]):
            raise ValueError(f"Invalid refresh final: {row['game_id']}")
        events.append((replay, shadow.game_record(row, row['target']), row, row['archival_clock']))
    history = bb._History(sorted(events, key=lambda e: (e[0], e[1].game_id)), {}, {}, True)
    rows = []
    for row in sorted(recent, key=lambda r: (_time(r['tip_utc']), r['game_id'])):
        gid, tip = row['game_id'], _time(row['tip_utc'])
        cutoff = tip - LEAD
        actual = _time(row['actual_tip']) if row['actual_tip'] else tip
        total = lines.get(gid)
        if total and (not LEAD <= tip - _time(total['received_at']) <= shadow.MAX_LEAD or not 0 < total['line'] <= 500):
            raise ValueError(f'Invalid T−30 total: {gid}')
        if cutoff >= actual:
            continue
        history.advance(cutoff)
        game = shadow.game_record(row, (0, 0))
        rows.append({**row, 'cutoff': cutoff.isoformat(), 'features': pregame_features(history, game, row['season']),
                     'bucket': 'pregame', 'score': [0, 0], 'total_line': total['line'] if total else None})
    return rows


def _fit_components(rows, names, params):
    models = {'bayesian': pregame.MODELS['bayesian'].fit(rows, names)}
    for mid, settings in params.items():
        totals = mid == 'xgb-totals'
        cohort = matched(rows) if totals else rows
        target = xgb._labels(cohort, totals, training=True)
        models[mid] = xgb._fit(mid, settings, matrix(cohort, names, line=totals), target)
    return models


def train(root, dest, source):
    if dest.exists():
        raise ValueError(f'Model version already exists: {dest}')
    parent = version_path(root, 'pregame', BASE)
    base = read_manifest(parent, 'pregame', BASE)
    if base['source_sha256'] != shadow.source_pins():
        raise ValueError('Base feature implementation does not match')
    params = {mid: base['tuning'][mid]['trials'][base['tuning'][mid]['winner_index']]['params'] for mid in xgb.OBJECTIVES}
    archive, digest = pregame._read_rows(None, base['data_sha256'])
    raw = source.read_bytes()
    snapshot = json.loads(gzip.decompress(raw))
    if snapshot['seed_sha256'] != official.SEEDS['verified-inputs.json.gz']:
        raise ValueError('Recent snapshot has unexpected archive provenance')
    names = base['features']
    recent = _recent_rows(archive, snapshot)
    if not recent or any(sorted(row['features']) != names for row in recent):
        raise ValueError('Refresh must include usable games with the pinned feature schema')
    historical = [r for r in archive if r['season'] != WARMUP]
    calibration = [r for r in historical if r['season'] == SEASONS[-1]]
    first = min(_time(r['cutoff']) for r in calibration)
    prior = [r for r in historical if r['season'] != SEASONS[-1] and _time(r['label_at']) < first]
    calibration_scores = pregame._score(_fit_components(prior, names, params), calibration, names)
    blend = pregame._fit_blend(calibration, calibration_scores)
    all_rows = historical + recent
    models = {**_fit_components(all_rows, names, params), 'pregame-ensemble': blend}
    meta = {}
    for mid in models:
        rows = matched(all_rows) if mid == 'xgb-totals' else all_rows
        meta[mid] = {**base['models'][mid], 'training_cutoff': max(_time(r['label_at']) for r in rows).isoformat(),
                     'fit_games': len(rows), 'current_season_games': sum(r['season'] == SEASON for r in rows)}
    meta['pregame-ensemble'].update(calibration={'xgboost_weight': blend, 'out_of_sample': pregame._summary(calibration),
                                                  'fit_used_for_calibration': pregame._summary(prior)})
    meta['pregame-ensemble'].pop('fit_games')
    meta['pregame-ensemble'].pop('current_season_games')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for mid, model in models.items():
            pregame.MODELS[mid].save(stage, model)
        (stage / 'recent-inputs.json.gz').write_bytes(raw)
        manifest = {'format': 1, 'regime': 'pregame', 'version': dest.name, 'models': meta, 'features': names,
                    'data_sha256': digest, 'source_sha256': shadow.source_pins(), 'refresh_script_sha256': file_sha(Path(__file__)),
                    'files': artifact_hashes(stage), 'base_manifest_sha256': file_sha(parent / 'manifest.json'),
                    'snapshot_sha256': sha256(raw), 'as_of': snapshot['as_of'], 'schedule_sha256': snapshot['schedule_sha256'],
                    'fit': {**pregame._summary(all_rows), 'by_season': dict(Counter(r['season'] for r in all_rows)),
                            'current_official_finals': len(snapshot['games']),
                            'latest_slate': max(_time(r['tip_utc']).astimezone(slate.EASTERN).date() for r in recent).isoformat(),
                            'current_games': len(recent), 'current_matched_totals': len(matched(recent)),
                            'archival_replay_clocks': sum(r['archival_clock'] for r in recent),
                            'current_games_without_pretip_schedule_receipt': sum(not r['pretip_schedule_receipt'] and not r['archival_clock'] for r in recent)},
                    'parameters': params, 'evaluation': 'Dashboard refit only. No independent evaluation of these weights and refitted components.'}
        (stage / 'manifest.json').write_bytes(encode(manifest))
        stage.rename(dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('capture', 'train'))
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    dest = version_path(ROOT, 'pregame', args.version)
    if dest != ROOT.resolve() / 'nba-models' / 'pregame' / args.version:
        parser.error('Dashboard refresh cannot redirect outside the local model directory')
    source = ROOT / 'nba-pregame-refresh' / f'{args.version}.json.gz'
    if source.resolve() != ROOT.resolve() / 'nba-pregame-refresh' / source.name:
        parser.error('Refresh inputs cannot redirect outside the local snapshot directory')
    if args.command == 'capture':
        if dest.exists() or source.exists():
            parser.error('Refresh version or input already exists')
        snapshot = capture(ROOT, CloudflareStore(), live.clock())
        raw = gzip.compress(encode(snapshot), mtime=0)
        _atomic_write(source, raw, create_only=True)
        if file_sha(source) != sha256(raw):
            parser.error('Another capture already sealed this snapshot')
        print(json.dumps({'snapshot': str(source), 'sha256': sha256(raw), 'games': len(snapshot['games']),
                          'matched_totals': len(snapshot['totals'])}))
    else:
        print(json.dumps(train(ROOT, dest, source), indent=2))


if __name__ == '__main__':
    main()
