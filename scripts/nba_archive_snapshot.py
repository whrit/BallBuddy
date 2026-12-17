"""Seal local SQLite backups and official game references for NBA archival odds research."""

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ballbuddy.ingestion.storage import CloudflareStore, encode, sha256
from scripts.nba_holdout_evaluate import instant
from scripts.nba_pregame_forecast import ARCHIVE, current_schedule

DATABASES = ('OddsData.sqlite', 'TeamData.sqlite', 'dataset.sqlite')
SEASONS = {'2024-25', '2025-26', '2026-27'}
OLD_REF_SHA = '5996c35f4e1bf5bc677ac7254f3c2acc2d49f8430d67a6a3d70818a091269f64'
PINNED_SCHEDULE_SHA = '5c4bb98381d37e64379ac4cb69e92450271742b09159f27a0a56e26b73807fb0'


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stamp():
    return datetime.now(UTC).isoformat()


def backup(src, dest):
    started_at = stamp()
    with closing(sqlite3.connect(src.resolve().as_uri() + '?mode=ro', uri=True)) as source, \
            closing(sqlite3.connect(dest)) as snapshot:
        source.backup(snapshot)
        if snapshot.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise ValueError(f'SQLite backup integrity check failed: {src.name}')
    return {'source': str(src.resolve()), 'path': str(Path('snapshots') / dest.name),
            'sha256': file_sha(dest), 'bytes': dest.stat().st_size,
            'started_at': started_at, 'completed_at': stamp()}


def snapshot(source, old_reference, state, *, read_catalog):
    if state.exists():
        raise ValueError('Choose a new output directory; snapshots are never overwritten')
    old_raw = old_reference.read_bytes()
    pinned_raw = (ARCHIVE / 'pinned-schedule.json').read_bytes()
    if sha256(old_raw) != OLD_REF_SHA or sha256(pinned_raw) != PINNED_SCHEDULE_SHA:
        raise ValueError('Official reference checksum mismatch')
    old = json.loads(old_raw)
    games = {g['game_id']: {**g, 'league': 'nba', 'provider': 'nba', 'season': old['season']} for g in old['records']}
    for g in json.loads(pinned_raw):
        if g['season'] in SEASONS:
            games[g['game_id']] = g
    latest_doc = None
    if read_catalog:
        latest, raw_sha = current_schedule(CloudflareStore(), datetime.now(UTC))
        latest_doc = encode({'source': 'NBA Stats scheduleleaguev2', 'response_sha256': raw_sha,
                             'records': list(latest.values())})
        for gid, g in latest.items():
            prior = games.get(gid)
            if prior and (g['home_id'], g['away_id'], g['season']) != (prior['home_id'], prior['away_id'], prior['season']):
                raise ValueError(f'Conflicting official game identity: {gid}')
            observed = instant(g['received_at'])
            previous = instant(prior.get('received_at')) if prior else None
            if observed is not None and (previous is None or observed >= previous):
                games[gid] = g

    state.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=state.parent) as tmp:
        stage = Path(tmp) / 'archive'
        (stage / 'snapshots').mkdir(parents=True)
        files = {name: backup(source / name, stage / 'snapshots' / name) for name in DATABASES}
        for name, raw in [('official-2024-25.json', old_raw), ('official-pinned-schedule.json', pinned_raw),
                          ('official-current-nba-stats.json', latest_doc), ('official-games.json', encode(list(games.values())))]:
            if raw is not None:
                (stage / name).write_bytes(raw)
                files[name] = {'path': name, 'sha256': sha256(raw), 'bytes': len(raw)}
        manifest = {'imported_at': stamp(), 'files': files, 'scope': sorted(SEASONS),
                    'snapshot_method': 'SQLite backup from mode=ro; digests are of the stored snapshots'}
        (stage / 'snapshots.json').write_bytes(encode(manifest))
        stage.rename(state)
    return {'state': str(state), 'imported_at': manifest['imported_at'], 'files': len(files), 'games': len(games)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clone-data', required=True, type=Path)
    parser.add_argument('--official-2024', required=True, type=Path)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--latest-official', action='store_true', help='read the latest published NBA Stats schedule from the BallBuddy catalog')
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(snapshot(args.clone_data, args.official_2024, args.state.resolve(), read_catalog=args.latest_official)))


if __name__ == '__main__':
    main()
