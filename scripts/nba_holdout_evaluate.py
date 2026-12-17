"""Seal daily NBA source watermarks and evaluate the frozen odds-free holdout once."""

import argparse
import fcntl
import gzip
import json
import os
import platform
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from ballbuddy.ingestion import datasets as nba
from ballbuddy.ingestion.catalog import pinned, read_rows
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256

UTC = timezone.utc
DAY = timedelta(days=1)
US = timedelta(microseconds=1)
START = date(2026, 12, 10)
DEV_STOP = date(2026, 10, 26)
CAL_START = date(2026, 3, 8)
SEASONS = {'2025-26', '2026-27'}
FINAL = {'final', 'completed', 'complete', '3'}
DISPOSED = {'cancelled', 'postponed'}
PROTOCOL = 'ee71f18de690f825b54f618b54392f9e454c047ffe6020d91722828321c76a66'
MANIFEST = 'b87de64094c3ad170ff5284d92642d2d45506529adb78aa7687539707e483d9b'
SCHEMA = '985b5346b1f9123575fb5882901b17d3003cec05a6063109f4c0bb83057521bd'
SEEDS = {
    'protocol.md': PROTOCOL,
    'features.json.gz': 'f88c6e80aa25089963df21df541e9bac3a64dc8c6ad4c0f6df83a8dda066abf1',
    'verified-inputs.json.gz': '13b6d1b5bf7a4e8582aa82bdcc0257f3e2f110d24e66a52cc925d9f8dc72c0fb',
    'pinned-schedule.json': '5c4bb98381d37e64379ac4cb69e92450271742b09159f27a0a56e26b73807fb0',
    'archive-coverage.json': '33caa9994b5ca4e0d42c07cae882da6c30baca2680d5ea63a9b2254ac55624f4',
}


class Blocked(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Blocked(message)


def instant(value):
    if value is None:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except (AttributeError, ValueError) as exc:
        raise Blocked('Invalid source timestamp') from exc
    require(stamp.tzinfo is not None, 'Source timestamp has no UTC offset')
    return stamp.astimezone(UTC)


def midnight(day):
    return datetime.combine(day, datetime.min.time(), UTC)


def digest(value):
    return sha256(encode(value))


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def archive(path, value, *, once=True):
    data = encode(value)
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    _atomic_write(path, data, create_only=once)
    if once:
        require(path.read_bytes() == data, f'Sealed artifact differs: {path.name}')
    return sha256(data)


def verified_bytes(state, name):
    path = state / name
    require(path.is_file(), f'Missing state input: {name}')
    data = path.read_bytes()
    require(sha256(data) == SEEDS[name], f'State input digest mismatch: {name}')
    return data


def observations(store, watermark):
    """Only immutable official NBA request/ref metadata; no receipt headers or markets."""
    scope = """t.provider='nba' AND t.league='nba' AND t.season='2026-27' AND t.credits=0
        AND t.status='complete' AND julianday(t.observed_at)<=julianday(?) AND (
            (t.dataset='games' AND json_extract(t.request,'$.endpoint')=?) OR
            (t.dataset='teams' AND json_extract(t.request,'$.endpoint')=?) OR
            (t.dataset='advanced' AND json_extract(t.request,'$.endpoint')=?) OR
            (t.dataset='players' AND json_extract(t.request,'$.endpoint')=?))"""
    params = (watermark.isoformat(), nba.NBA_SCHEDULE, nba.NBA_BOX, nba.NBA_ADVANCED, nba.NBA_LOGS)
    cursor = ''
    while True:
        # A single statement gets the complete published task and its ordered manifest references.
        page = store.d1.query(
            f"""SELECT t.fingerprint,t.dataset,t.season,t.request,t.raw_sha,t.raw_key,t.raw_bytes,
                t.observed_at,t.manifests FROM ingestion_tasks t WHERE {scope}
                AND t.fingerprint>? ORDER BY t.fingerprint LIMIT 64""",
            (*params, cursor),
        )
        if not page:
            return
        for task in page:
            receipt = instant(task['observed_at'])
            if receipt > watermark:  # julianday rounds sub-millisecond timestamps.
                continue
            task['request'] = json.loads(task['request'])
            task['manifests'] = json.loads(task['manifests'])
            task['manifests'] = {key: ref for key, ref in task['manifests'].items()
                                 if ref.get('dataset', task['dataset']) in {'games', 'players', 'teams', 'boxscores', 'advanced'}}
            yield task
        cursor = page[-1]['fingerprint']


def schedule_payload(store, task, *, label_games=()):
    """Project official fixture evidence; access score values only after the metadata gate."""
    raw = store.get(task['raw_key'], task['raw_sha'])
    require(raw is not None and len(raw) == task['raw_bytes'], 'Official schedule source object missing')

    def metadata(obj):
        if not label_games:
            obj.pop('score', None)
            obj.pop('homeTeam_score', None)
            obj.pop('awayTeam_score', None)
        return obj

    payload = json.loads(gzip.decompress(raw), object_hook=metadata)
    if 'leagueSchedule' in payload:
        official = payload['leagueSchedule']
        require(official.get('seasonYear', task['season']) == task['season'], 'Schedule season mismatch')
        games = (g for day in nba._records(official['gameDates']) for g in nba._records(day['games']))
    else:
        games = iter(nba._result_set(payload, 'SeasonGames'))
    for game in games:
        gid = nba._nba_id(game.get('gameId'))
        if nba._nba_type(gid) != 'regular':
            continue
        sides = [game.get(f'{s}Team') or {k: game.get(f'{s}Team_{k}') for k in ('teamId', 'score')} for s in ('home', 'away')]
        home, away = (nba._id(side.get('teamId')) for side in sides)
        text = str(game.get('gameStatusText', '')).lower()
        status = ('cancelled' if 'cancel' in text else 'postponed' if 'postpon' in text else
                  {1: 'scheduled', 2: 'in_progress', 3: 'final'}.get(nba._int(game.get('gameStatus')), 'unknown'))
        stamp = game.get('gameDateTimeUTC') or game.get('gameTimeUTC')
        row = dict(game_id=gid, league='nba', season=task['season'], provider='nba', season_type='regular',
                   tip_utc=nba._timestamp(stamp), home_id=home, away_id=away, status=status,
                   neutral=nba._bool(game.get('isNeutral')), received_at=task['observed_at'],
                   known_at=game.get('knownAt') or game.get('known_at'),
                   final_at=game.get('finalAt') or game.get('final_at'),
                   decision_at=game.get('decisionAt') or game.get('decision_at'),
                   actual_tip=game.get('actualTipAt') or game.get('actualStartTimeUTC') or game.get('actual_tip'),
                   source=task['fingerprint'])
        if gid in label_games and status in FINAL:
            row['home_points'], row['away_points'] = (side.get('score') for side in sides)
        yield row


def seen_at(row):
    receipt = instant(row['received_at'])
    require(receipt is not None, f"Missing actual receipt: {row['game_id']}")
    return max(instant(row.get('known_at')) or receipt, receipt)


def final_clock(row):
    available = seen_at(row)
    final = instant(row.get('final_at'))
    tip = instant(row.get('tip_utc'))
    require(tip and available > tip and (final is None or final > tip), f"Invalid final chronology: {row['game_id']}")
    return max(available, final or tip)


def final_rank(row):
    receipt = instant(row['received_at'])
    return instant(row.get('known_at')) or receipt, receipt


def orientation(row):
    return (row['season'], row['home_id'], row['away_id'])


def schedule_for(rows, tip):
    gid = rows[-1]['game_id']
    matching = []
    decisions = {instant(r['decision_at']) for r in rows
                 if r.get('decision_at') and instant(r['tip_utc']) == tip}
    require(len(decisions) <= 1, f'Conflicting pregame decision clocks: {gid}')
    cutoff = min(tip - US, next(iter(decisions), tip))
    actual = {instant(row['actual_tip']) for row in rows if row.get('actual_tip')}
    require(len(actual) <= 1, f'Conflicting actual tip clocks: {gid}')
    for row in rows:
        if row['status'] != 'scheduled' or instant(row['tip_utc']) != tip:
            continue
        if seen_at(row) <= cutoff:
            matching.append((seen_at(row), cutoff, row))
    require(matching, f'Missing actual pretip schedule receipt: {gid}')
    available, cutoff, schedule = max(matching, key=lambda item: item[0])
    require(not actual or cutoff < next(iter(actual)), f'Cutoff is not before actual tip: {gid}')
    for row in rows:
        if row is schedule or seen_at(row) > cutoff:
            continue
        if seen_at(row) > available or (seen_at(row) == available and
            (row['tip_utc'], row['neutral'], row.get('decision_at'), row['status']) !=
            (schedule['tip_utc'], schedule['neutral'], schedule.get('decision_at'), schedule['status'])):
            raise Blocked(f'Conflicting or superseded pretip schedule: {gid}')
    return {**schedule, 'schedule_known_at': available.isoformat(), 'decision_at': cutoff.isoformat()}


def regular_cover(row):
    return row.get('league') == 'nba' and row.get('season') in SEASONS and row.get('season_type') == 'regular'


def refs_by_game(tasks):
    box = defaultdict(list)
    for task in tasks:
        if task['dataset'] == 'games':
            continue
        gid = nba._nba_id(task['request']['params'].get('GameID'))
        if gid is not None:
            box[gid].append(task)
    return box


def partition_coverage(tasks):
    return {ref.get('dataset', task['dataset']) for task in tasks for ref in task['manifests'].values() if ref['rows'] > 0}


def archive_coverage(inputs, official):
    coverage = defaultdict(set)
    for kind in ('players', 'teams'):
        for row in inputs[kind]:
            if row['game_id'] in official and row.get('received_at'):
                coverage[row['game_id']].add((kind, row['team_id']))
    return coverage


def ledger(snapshots, watermark):
    """Stable official IDs with receipt-ordered observations and latest inventory membership."""
    revisions = defaultdict(list)
    latest = set()
    for snapshot in snapshots:
        ids = set()
        for row in snapshot['games']:
            gid = row['game_id']
            require(gid not in ids, f'Duplicate ID in authoritative schedule: {gid}')
            ids.add(gid)
            if seen_at(row) <= watermark:
                revisions[gid].append(row)
        latest = ids
    return revisions, latest


def cohort(day, watermark, inventories, ready, minimum=300):
    """Always walk continuous closed UTC dates, including the full threshold slate."""
    selected, dates = [], []
    while midnight(day) < watermark:
        try:
            rows = ready(day, inventories.get(day, ()))
        except Blocked as exc:
            return selected, dates, str(exc), False
        selected.extend(rows)
        dates.append({'date': day.isoformat(), 'games': len(rows)})
        if len(selected) >= minimum:
            return selected, dates, None, True
        day += DAY
    return selected, dates, None, False


def qualify(revisions, latest, previous, box, archive_info, watermark):
    old_ids, old_finals, old_boxes = archive_info
    dates = defaultdict(list)
    for gid, rows in revisions.items():
        for day in {instant(r['tip_utc']).date() for r in rows if r.get('tip_utc')}:
            dates[day].append(gid)
    for day, gids in previous.items():
        for gid in gids:
            if gid not in dates[day]:
                dates[day].append(gid)
    coverage_gaps = []
    for gid, rows in revisions.items():
        clocks = [final_clock(r) for r in rows if r['status'] == 'final']
        if not clocks:
            continue
        if gid in old_finals:
            if any(orientation(r) != old_finals[gid] for r in rows):
                coverage_gaps.append((min(clocks), f'Archive overlap identity conflict: {gid}'))
        elif not {'teams', 'boxscores', 'advanced'} <= partition_coverage(box[gid]):
            coverage_gaps.append((min(clocks), f'Unverified prior team/player/advanced coverage: {gid}'))
    earliest_gap = min(coverage_gaps, default=None)
    archive_gap = next((gid for gid, (_, home, away) in old_finals.items()
                        if not {(k, side) for k in ('teams', 'players') for side in (home, away)} <= old_boxes[gid]), None)

    def ready(day, ids):
        selected = []
        for gid in sorted(ids):
            require(gid in latest and revisions.get(gid), f'Official fixture disappeared without disposition: {gid}')
            rows = revisions[gid]
            last = max(rows, key=final_rank)
            clock = final_rank(last)
            require(all((r['status'], r['tip_utc'], r.get('final_at'), orientation(r)) ==
                        (last['status'], last['tip_utc'], last.get('final_at'), orientation(last))
                        for r in rows if final_rank(r) == clock), f'Conflicting equal-clock official revisions: {gid}')
            if last['status'] in DISPOSED:
                continue
            tip = instant(last['tip_utc'])
            require(tip and last['home_id'] and last['away_id'] and last['home_id'] != last['away_id'], f'Unresolved fixture identity/tip: {gid}')
            require(len({orientation(row) for row in rows}) == 1, f'Conflicting official game identity: {gid}')
            if tip.date() != day:
                continue  # Latest official ledger moved the fixture to its new scheduled UTC slot.
            require(gid not in old_ids, f'New fixture overlaps pinned old artifact: {gid}')
            require(last['status'] == 'final', f'Awaiting official final: {gid}')
            eligible = [r for r in rows if r['status'] == 'final' and final_clock(r) <= watermark]
            require(eligible, f'Final not available at watermark: {gid}')
            label = max(eligible, key=final_rank)
            require(instant(label['tip_utc']) == tip, f'Eligible final is for a superseded schedule: {gid}')
            schedule = schedule_for(rows, tip)
            selected.append({'schedule': schedule, 'final_source': label['source']})
        if selected:
            require(archive_gap is None, f'Unverified archived team/player coverage: {archive_gap}')
            last_cut = max(instant(x['schedule']['decision_at']) for x in selected)
            if earliest_gap and earliest_gap[0] <= last_cut:
                raise Blocked(earliest_gap[1])
        return selected

    return cohort(START, watermark, dates, ready)


def seeds(state):
    doc = json.loads(gzip.decompress(verified_bytes(state, 'features.json.gz')))
    official_rows = [r for r in json.loads(verified_bytes(state, 'pinned-schedule.json')) if regular_cover(r)]
    official = {r['game_id']: r for r in official_rows}
    require(len(official) == len(official_rows), 'Ambiguous pinned official game ID')
    inputs = json.loads(gzip.decompress(verified_bytes(state, 'verified-inputs.json.gz')))['inputs']
    require(set(inputs) == {'games', 'teams', 'players'}, 'Unexpected pinned dataset inputs')
    pairs = json.loads(verified_bytes(state, 'archive-coverage.json'))['pairs']
    evidence = {(r['game_id'], r['dataset']) for r in pairs
                if r['status'] == 'needs_nba' and r['snapshot_usable'] is False and r['reason']}
    require(all((gid, 'teams' if kind == 'traditional' else kind) in evidence
                for gid, kinds in ARCHIVE_UNAVAILABLE.items() for kind in kinds),
            'Pinned coverage evidence does not support the archived exceptions')
    return doc, official, inputs


ARCHIVE_UNAVAILABLE = {
    '0022600124': ['traditional', 'advanced'],
    '0022600142': ['traditional'],
    '0022600144': ['traditional'],
}


def archive_inventory(doc, official, inputs):
    old_finals = {}
    for row in inputs['games']:
        gid = row['game_id']
        if not regular_cover(row) or row['status'] not in FINAL:
            continue
        tip = instant(row.get('tip_utc'))
        require(tip is not None, f'Archived final has no official tip: {gid}')
        if tip.date() >= START:
            continue
        require(gid in official and orientation(row) == orientation(official[gid]), f'Archived result not mapped to official fixture: {gid}')
        old_finals[gid] = orientation(row)
    required = {gid for gid, r in official.items() if r['status'] == 'final' and
                r['tip_utc'] and instant(r['tip_utc']).date() < START}
    old_boxes = archive_coverage(inputs, old_finals)
    for gid in ARCHIVE_UNAVAILABLE:
        if gid in old_finals:
            # Original pinned coverage report explicitly marks traditional unavailable.
            _, home, away = old_finals[gid]
            old_boxes[gid].update((k, t) for k in ('teams', 'players') for t in (home, away))
    return {r['game_id'] for r in doc['rows']}, old_finals, old_boxes, sorted(required - old_finals.keys())


def snapshot(state, store, watermark):
    # The runner records a response receipt before its canonical task publication.
    # Never seal a ledger that silently omits a known, still-publishing schedule.
    inflight = store.d1.query(
        """SELECT r.observed_at FROM request_receipts r JOIN ingestion_tasks t USING(fingerprint)
           WHERE t.provider='nba' AND t.league='nba' AND t.dataset='games' AND t.season='2026-27'
           AND t.status='running' AND r.state='response' AND julianday(r.observed_at)<=julianday(?)
           AND json_extract(t.request,'$.endpoint')=?""",
        (watermark.isoformat(), nba.NBA_SCHEDULE),
    )
    require(not any(instant(row['observed_at']) <= watermark for row in inflight),
            'An official schedule received before the watermark is still publishing')
    tasks = list(observations(store, watermark))
    schedules = []
    for task in tasks:
        params = task['request']['params']
        if task['dataset'] != 'games' or params.get('Season') != task['season'] or params.get('LeagueID') != '00':
            continue
        source = state / 'schedule-metadata' / f"{task['fingerprint']}.json.gz"
        if not source.exists():
            archive(source, {'raw_sha': task['raw_sha'], 'games': list(schedule_payload(store, task))})
        local = read_json(source)
        require(local['raw_sha'] == task['raw_sha'], 'Previously observed schedule source changed')
        require(local['games'], 'Official season inventory has no regular fixtures')
        schedules.append({'task': task['fingerprint'], 'received_at': task['observed_at'], 'games': local['games']})
    schedules.sort(key=lambda s: (instant(s['received_at']), s['task']))
    return {
        'watermark': watermark.isoformat(), 'sealed_at': datetime.now(UTC).isoformat(),
        'archive': SEEDS, 'parent_manifest': MANIFEST, 'tasks': tasks, 'schedules': schedules,
    }


def assess(source, doc, official, inputs):
    watermark = instant(source['watermark'])
    require(any(instant(s['received_at']).date() == watermark.date() - DAY for s in source['schedules']),
            'No complete official schedule observation on the UTC day ending at this watermark')
    revisions, latest = ledger(source['schedules'], watermark)
    old_ids, old_finals, old_boxes, missing = archive_inventory(doc, official, inputs)
    # An archived inventory row may identify a historical or canceled fixture, but it
    # cannot vouch for a prospective forecast clock or settle any new fixture.
    previous = defaultdict(list)
    for gid, row in official.items():
        if row['tip_utc']:
            day = instant(row['tip_utc']).date()
            if day >= START:
                previous[day].append(gid)
    for gid in missing:
        require(any(r['status'] == 'final' and final_clock(r) <= watermark for r in revisions.get(gid, ())),
                f'Unreconciled pinned historical final: {gid}')
    return qualify(revisions, latest, previous, refs_by_game(source['tasks']), (old_ids, old_finals, old_boxes), watermark)


def code_pins(state):
    from ballbuddy import intelligence as bb

    require(platform.python_implementation() == 'CPython' and platform.python_version() == '3.12.12',
            'CPython version mismatch')
    for name, expected in (('numpy', '2.5.5'), ('scipy', '1.18.1'), ('scikit-learn', '1.10.0')):
        require(version(name) == expected, f'Pinned {name} version mismatch')
    require(all(os.environ.get(k) == v for k, v in OFFLINE_ENV.items()), 'Offline runtime environment mismatch')
    expected_challengers = 'e86510c8d2001aa824bd37c7768de1ee5e8ed9c3a054f5182f6d8fccf729ec94'
    hashes = {}
    root = Path(__file__).resolve().parents[1]
    for line in verified_bytes(state, 'protocol.md').decode().splitlines():
        if not line.startswith('| `'):
            continue
        _, file, expected, _ = line.split('|')
        name, checksum = file.strip(' `'), expected.strip(' `')
        path = state / 'development-challengers.json' if name.startswith('local://') else root / name
        require(not name.startswith('local://') or checksum == expected_challengers, 'Unexpected development provenance pin')
        require(path.is_file() and sha256(path.read_bytes()) == checksum, f'Code/research digest mismatch: {name}')
        hashes[name] = checksum
    require(len(hashes) == 11 and digest(bb._schema('pregame')) == SCHEMA, 'Canonical feature/schema provenance mismatch')
    return hashes


def score_tuple(row):
    points = row['home_points'], row['away_points']
    require(all(type(p) is int and p >= 0 for p in points) and points[0] != points[1],
            f"Invalid official final score schema: {row['game_id']}")
    return points


def zero_odds(row):
    from ballbuddy import intelligence as bb

    fields = row['features']
    return row['closing_no_vig'] is None and type(fields['market_book_count']) is int and fields['market_book_count'] == 0 and all(
        fields[k] is None for k in bb._MARKET if k != 'market_book_count'
    )


def validate_row(row):
    from ballbuddy import intelligence as bb

    require(row['league'] == 'nba' and row['regime'] == row['bucket'] == 'pregame' and row['reconstructed'] is True and
            row['final'] is False and row['score'] == [0, 0] and row['schema_version'] == bb._VERSION and zero_odds(row) and
            set(row['features']) == set(bb._schema('pregame')['informed']),
            f"Invalid canonical odds-free pregame row: {row['game_id']}")


def design(rows, season_by_game, events):
    """Replace corrections in one receipt-ordered, strictly-before strength replay."""
    import numpy as np

    state = defaultdict(lambda: [0, 0])
    active = {}
    events = iter(sorted(events, key=lambda event: (event[0], event[1])))
    upcoming = next(events, None)
    vec = [None] * len(rows)
    for i in sorted(range(len(rows)), key=lambda i: (instant(rows[i]['cutoff']), rows[i]['game_id'])):
        row = rows[i]
        cutoff = instant(row['cutoff'])
        while upcoming and upcoming[0] < cutoff:
            _, gid, season, home, away, margin = upcoming
            previous = active.get(gid)
            count = int(previous is None)
            delta = margin - (previous or 0)
            for team, sign in ((home, 1), (away, -1)):
                record = state[season, team]
                record[0] += sign * delta
                record[1] += count
            active[gid] = margin
            upcoming = next(events, None)
        season = season_by_game[row['game_id']]
        sh, sa = (state[season, row[f'{s}_id']] for s in ('home', 'away'))
        f = row['features']

        def edge(key):
            h, a = f[f'home_{key}'], f[f'away_{key}']
            return h - a if h is not None and a is not None else 0.0

        vec[i] = [f['bayes_margin'], edge('rest_days'), edge('recent_off_efficiency') - edge('recent_def_efficiency'),
                  edge('rotation_impact'), sh[0] / (10 + sh[1]) - sa[0] / (10 + sa[1])]
    result = np.asarray(vec, dtype=float)
    require(np.isfinite(result).all(), 'Nonfinite frozen classifier design')
    return result


def development(doc, official):
    from ballbuddy import intelligence as bb

    provenance = doc['provenance']
    config = provenance['config']
    require(doc['league'] == 'nba' and doc['regime'] == 'pregame' and doc['reconstructed'] is True and
            config['manifest'] == MANIFEST and provenance['feature_schema_sha'] == SCHEMA and
            digest(doc['feature_schema']) == SCHEMA and doc['feature_schema'] == bb._schema('pregame'),
            'Pinned feature provenance mismatch')
    rows = []
    for row in doc['rows']:
        tip = instant(row['tip_utc'])
        if tip.date() >= DEV_STOP or not row.get('target') or row.get('final'):
            continue
        gid = row['game_id']
        require(gid in official and (row['home_id'], row['away_id']) == orientation(official[gid])[1:],
                f'Development ID not mapped to the official regular season: {gid}')
        validate_row(row)
        require(tip.date().isoformat() == row['date'] and instant(row['cutoff']) <= tip < instant(row['label_at']) and
                all(type(p) is int and p >= 0 for p in row['target']) and len(row['target']) == 2 and row['target'][0] != row['target'][1],
                f'Invalid development chronology/label: {gid}')
        rows.append(row)
    require(len(rows) == len({r['game_id'] for r in rows}) == 1272, 'Development stream count/uniqueness mismatch')
    train, cal = [], []
    for r in sorted(rows, key=lambda r: (r['date'], r['game_id'], r['cutoff'])):
        if date.fromisoformat(r['date']) < CAL_START:
            if instant(r['label_at']) < midnight(CAL_START) + timedelta(hours=1):
                train.append(r)
        elif instant(r['label_at']) < midnight(DEV_STOP):
            cal.append(r)
    for subset, count, days, first, last, expected in (
        (train, 942, 129, '2025-10-21', '2026-03-07', '38b73a65ee3ef82e2d7936396f14a3c80aef9e7dc208379b57dd6363dc51d7d0'),
        (cal, 316, 42, '2026-03-08', '2026-10-24', '53ab56daf46fdf9b1e6c3a6e55f320a7139fdae6e612b1b137cc278b8a526dbd'),
    ):
        dates = {r['date'] for r in subset}
        require(len(subset) == count and len(dates) == days and min(dates) == first and max(dates) == last and
                digest([tuple(r[k] for k in ('game_id', 'tip_utc', 'cutoff', 'label_at')) for r in subset]) == expected,
                'Preregistered development split mismatch')
    return rows, train, cal


def pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))


def fit_predictor(rows, train, cal, official):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from ballbuddy import intelligence as bb

    seasons = {gid: r['season'] for gid, r in official.items()}
    stream = [(instant(r['label_at']), r['game_id'], seasons[r['game_id']], r['home_id'], r['away_id'], r['target'][0] - r['target'][1]) for r in rows]
    order = lambda r: (instant(r['cutoff']), r['game_id'])
    fitted = sorted(train, key=order) + sorted(cal, key=order)
    model = pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(design(fitted, seasons, stream), np.asarray([r['target'][0] > r['target'][1] for r in fitted], dtype=bool))
    scale, logit = [step for _, step in model.steps]
    residual = bb._remaining_points(cal) - bb._reference(cal, 'bayesian')
    calibration = bb._calibrate(cal, residual)
    require(model.classes_.tolist() == [False, True] and all(np.isfinite(a).all() for a in
            (logit.coef_, logit.intercept_, scale.mean_, scale.var_, scale.scale_, residual)),
            'Frozen predictor class or finiteness check failed')
    return {
        'classifier': {**{k: getattr(logit, k).tolist() for k in ('classes_', 'coef_', 'intercept_', 'n_iter_')},
                       'n_features_in_': logit.n_features_in_},
        'scaler': {**{k: getattr(scale, k).tolist() for k in ('mean_', 'var_', 'scale_', 'n_samples_seen_')},
                   'n_features_in_': scale.n_features_in_},
        'calibration': {'pooled': calibration['pooled'].tolist(), 'support': calibration['support'],
                        'buckets': {k: a.tolist() for k, a in calibration['buckets'].items()}},
    }


def adapt_final(row):
    # Keep true clocks in the source ledger. Prevent canonical equal-clock archive reconstruction.
    adapted = {**row, 'reconstructed': False}
    if instant(adapted.get('known_at')) == instant(adapted['received_at']):
        adapted.pop('known_at', None)
    return adapted


def replay_revisions(snapshots, official, watermark):
    revisions, _ = ledger(snapshots, watermark)
    history, labels = [], {}
    for gid, rows in revisions.items():
        finals = [r for r in rows if r['status'] in FINAL and final_clock(r) <= watermark]
        if not finals:
            continue
        identities = {orientation(row) for row in rows}
        require(len(identities) == 1 and (gid not in official or orientation(official[gid]) in identities),
                f'Conflicting official result identities: {gid}')
        by_clock = {}
        for row in finals:
            rank = final_rank(row)
            signature = (score_tuple(row), row['tip_utc'], row.get('final_at'))
            require(by_clock.setdefault(rank, signature) == signature, f'Conflicting equal-clock final revisions: {gid}')
        labels[gid] = max(finals, key=final_rank)
        highest, prior_signature = None, None
        for row in sorted(finals, key=lambda r: (final_clock(r), final_rank(r))):
            rank = final_rank(row)
            if highest is None or rank > highest:
                signature = by_clock[rank]
                if signature != prior_signature:
                    history.append(adapt_final(row))
                    prior_signature = signature
                highest = rank
    return history, labels


def fresh_inputs(store, source, official, selected):
    watermark = instant(source['watermark'])
    tasks = {t['fingerprint']: t for t in source['tasks']}
    last_cutoff = max(instant(r['schedule']['decision_at']) for r in selected)
    label_games = {r['schedule']['game_id'] for r in selected}
    label_games.update(r['game_id'] for s in source['schedules'] for r in s['games']
                       if r['status'] in FINAL and final_clock(r) <= last_cutoff)
    snapshots = [{**s, 'games': list(schedule_payload(store, tasks[s['task']], label_games=label_games))} for s in source['schedules']]
    # A change in the R2-backed metadata interpretation must never alter the sealed cutoff inventory.
    for raw, saved in zip(snapshots, source['schedules'], strict=True):
        require([{k: v for k, v in row.items() if k not in {'home_points', 'away_points'}} for row in raw['games']] == saved['games'],
                'Official schedule metadata differs from sealed watermark')
    history, labels = replay_revisions(
        [{**s, 'games': [r for r in s['games'] if r['game_id'] in label_games]} for s in snapshots],
        official, watermark,
    )
    require(all(r['schedule']['game_id'] in labels and labels[r['schedule']['game_id']]['source'] == r['final_source']
                for r in selected), 'Prospective final revision differs from sealed metadata')
    refs = []
    final_ids = set(labels)
    archive_refs = [r for r in pinned(store, MANIFEST, 'nba')
                    if r['dataset'] in {'games', 'players', 'teams', 'boxscores', 'advanced'}]
    archived = {(r['dataset'], r['sha']) for r in archive_refs}
    for fingerprint, task in tasks.items():
        gid = nba._nba_id(task['request']['params'].get('GameID'))
        if instant(task['observed_at']) > last_cutoff:
            continue
        if gid in final_ids or task['dataset'] == 'players':
            for key, ref in task['manifests'].items():
                if ref['dataset'] in {'players', 'boxscores', 'teams', 'advanced'} and ref['rows'] and (ref['dataset'], ref['sha']) not in archived:
                    refs.append((fingerprint, key, ref, gid))
    people, teams = [], []
    seen = {}
    for fingerprint, key, ref, gid in sorted(refs, key=lambda item: item[:2]):
        identity = ref['dataset'], ref['sha']
        if identity in seen:
            continue
        seen[identity] = None
        sides = set()
        for row in read_rows(store, {**ref, 'object_key': ref['key']}):
            game_id = row['game_id']
            if gid is None and game_id not in final_ids:
                continue  # A player-log partition can span more than one fixture.
            prior = labels[game_id]
            require((gid is None or game_id == gid) and row['team_id'] in (prior['home_id'], prior['away_id']) and
                    row['provider'] == row['league'] == 'nba' and row['season'] == prior['season'] and
                    instant(row['received_at']) == instant(tasks[fingerprint]['observed_at']),
                    f'Invalid published source identity/receipt: {gid} {ref["dataset"]}')
            seen_at(row)
            if ref['dataset'] == 'advanced' and row['player_id'] is not None:
                continue
            sides.add(row['team_id'])
            (people if ref['dataset'] in {'players', 'boxscores'} else teams).append(row)
        if gid is not None:
            prior = labels[gid]
            require({prior['home_id'], prior['away_id']} <= sides,
                    f"Source partition lacks verified evidence for both sides: {gid} {ref['dataset']}")
    return {'games': history, 'players': people, 'teams': teams, 'labels': {r['schedule']['game_id']: labels[r['schedule']['game_id']] for r in selected},
            'official_revisions': snapshots, 'archived_partition_order': archive_refs, 'fresh_partition_order': list(seen)}


def forecasts_for(selected, inputs, official, fresh):
    from ballbuddy import intelligence as bb
    import numpy as np

    schedules = [r['schedule'] for r in selected]
    past = [r for r in inputs['games'] if regular_cover(r) and r['game_id'] in official and
            r.get('tip_utc') and instant(r['tip_utc']).date() < START and r['status'] in FINAL]
    finals = past + fresh['games']
    scope = {r['game_id'] for r in finals}
    canonical = list(bb._results(finals, True))
    result_time = {id(row): stamp for stamp, _, row, _ in canonical}
    first = {}
    for item in sorted(canonical, key=lambda x: x[0]):
        first.setdefault(item[1].game_id, item)
    # Equal raw clocks also trigger the old archive's first-box fallback.
    stats = {k: [r for r in inputs[k] if r['game_id'] in scope] + [adapt_final(r) for r in fresh[k]]
             for k in ('players', 'teams')}
    stat_time = {k: {id(r): ts for ts, _, _, _, r in bb._stat_timeline(bb._group(stats[k]), first, True, field)}
                 for k, field in (('players', 'player_id'), ('teams', 'team_id'))}
    # Treat result rows as truth only: a sentinel prevents canonical forecast formation
    # for history and leaves a single explicitly time-proven schedule per target.
    def replay(at=None):
        games = [{**r, 'schedule_known_at': '9999-01-01T00:00:00+00:00'} for r in finals
                 if at is None or (id(r) in result_time and result_time[id(r)] <= at)]
        games.extend({**r, 'reconstructed': False} for r in schedules if at is None or instant(r['decision_at']) == at)
        return bb.build_features({
            'games': games, **{k: [r for r in stats[k] if at is None or (id(r) in stat_time[k] and stat_time[k][id(r)] <= at)]
                               for k in ('players', 'teams')},
        }, 'nba', regime='pregame', reconstructed=True, as_of=at)['rows']

    def forecast_only(row):
        return {k: v for k, v in row.items() if k not in {'target', 'label_at', 'actual_minutes'}}

    rows = sorted(map(forecast_only, replay()), key=lambda r: (r['date'], instant(r['cutoff']), r['game_id']))
    by_id = {r['game_id']: r for r in rows}
    require(len(rows) == len(by_id) == len(schedules), 'Canonical forecast count/uniqueness mismatch')
    for s in schedules:
        gid = s['game_id']
        row = by_id[gid]
        validate_row(row)
        require((row['home_id'], row['away_id']) == orientation(s)[1:] and instant(row['tip_utc']) == instant(s['tip_utc']) and
                instant(row['cutoff']) == instant(s['decision_at']) < instant(s['tip_utc']),
                f'Canonical feature identity/cutoff mismatch: {gid}')
    for cutoff in sorted({instant(s['decision_at']) for s in schedules}):
        masked = {r['game_id']: forecast_only(r) for r in replay(cutoff)}
        expected = {r['game_id']: r for r in rows if instant(r['cutoff']) == cutoff}
        require(masked == expected, f'Feature/rotation post-cutoff or own-game invariance failed: {cutoff.isoformat()}')
    require(np.isfinite(bb._reference(rows, 'bayesian')).all(), 'Nonfinite Bayesian score mean')
    seasons = {r['game_id']: r['season'] for r in [*finals, *schedules]}
    stream = [(ts, game.game_id, seasons[game.game_id], game.home, game.away, game.home_points - game.away_points)
              for ts, game, _, _ in canonical]
    # Stable ordering at equal canonical clocks already follows the sealed input sequence.
    x = design(rows, seasons, stream)
    return [{**r, 'logistic_design': values.tolist()} for r, values in zip(rows, x, strict=True)]


def paired_metrics(rows, p_bayes, p_logit):
    import numpy as np

    target = np.asarray([int(r['target'][0] > r['target'][1]) for r in rows])
    prob = np.asarray([p_bayes, p_logit])
    require(np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all(), 'Invalid forecast probabilities')
    clipped = np.clip(prob, 1e-6, 1 - 1e-6)
    logloss = -(target * np.log(clipped) + (1 - target) * np.log(1 - clipped))
    brier = (prob - target) ** 2
    counts = np.asarray(list(Counter(r['date'] for r in rows).values()))
    splits = counts.cumsum()[:-1]
    draws = np.random.default_rng(42).integers(len(counts), size=(4000, len(counts)))
    sizes = counts[draws].sum(axis=1)
    out = {}
    for name, loss in (('log_loss', logloss), ('brier', brier)):
        difference = loss[1] - loss[0]
        date_sums = np.asarray([x.sum() for x in np.split(difference, splits)])
        interval = np.quantile(date_sums[draws].sum(axis=1) / sizes, [.025, .975], method='linear')
        means = loss.mean(axis=1)
        out[name] = {'bayesian': float(means[0]), 'logistic': float(means[1]),
                     'logistic_minus_bayesian': float(difference.mean()), 'paired_date_95_percentile': interval.tolist()}
    low, high = out['log_loss']['paired_date_95_percentile']
    out['primary_interpretation'] = 'favors logistic' if high < 0 else 'favors Bayesian' if low > 0 else 'inconclusive'
    return out


OFFLINE_ENV = {'PYTHON_DOTENV_DISABLED': '1', 'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}


def fit_phase(state):
    pins = code_pins(state)
    doc, official, _ = seeds(state)
    all_rows, train, cal = development(doc, official)
    archive(state / 'predictor.json', {'code_pins': pins, **fit_predictor(all_rows, train, cal, official)})


def residual_calibration(params):
    import numpy as np

    cal = params['calibration']
    return {'support': cal['support'], 'pooled': np.asarray(cal['pooled']),
            'buckets': {k: np.asarray(v) for k, v in cal['buckets'].items()}}


def freeze_probabilities(rows, params):
    import numpy as np
    from ballbuddy import intelligence as bb

    model = pipeline()
    for (_, step), fields in zip(model.steps, (params['scaler'], params['classifier']), strict=True):
        for k, v in fields.items():
            setattr(step, k, v if k == 'n_features_in_' else np.asarray(v))
    cal = residual_calibration(params)
    logistic = model.predict_proba(np.asarray([r['logistic_design'] for r in rows]))[:, 1]
    require(np.isfinite(logistic).all() and ((logistic >= 0) & (logistic <= 1)).all(),
            'Invalid frozen logistic forecast')
    for row, mean, p in zip(rows, bb._reference(rows, 'bayesian'), logistic, strict=True):
        samples = bb._draw(mean, cal, row, 512, 42)
        row['p_bayesian'] = float(np.mean(samples[:, 0] > samples[:, 1]))
        row['p_logistic'] = float(p)


def freeze_phase(state, key):
    code_pins(state)
    _, official, inputs = seeds(state)
    candidate_path = state / 'candidates' / key
    candidate = read_json(candidate_path / 'candidate.json')
    source_path = state / candidate['source_path']
    require(sha256(source_path.read_bytes()) == candidate['source_sha'], 'Watermark digest mismatch')
    source = read_json(source_path)
    fresh_path = candidate_path / 'fresh-inputs.json.gz'
    fresh = read_json(fresh_path)
    rows = forecasts_for(candidate['selected'], inputs, official, fresh)
    freeze_probabilities(rows, read_json(state / 'predictor.json'))
    labels = [fresh['labels'][r['game_id']] for r in rows]
    for r, label in zip(rows, labels, strict=True):
        require(instant(label['tip_utc']) == instant(r['tip_utc']) and
                (label['home_id'], label['away_id']) == (r['home_id'], r['away_id']),
                f"Forecast/final identity mismatch: {r['game_id']}")
        score_tuple(label)
    # Bundle is content-addressed through the one pin; replace no previously pinned bytes.
    forecasts_sha = archive(state / 'forecasts.json.gz', rows)
    labels_sha = archive(state / 'labels.json.gz', labels)
    archive(state / 'cohort.json', {
        **candidate, 'artifacts': {
            'forecasts.json.gz': forecasts_sha, 'labels.json.gz': labels_sha,
            str(fresh_path.relative_to(state)): sha256(fresh_path.read_bytes()),
            'predictor.json': sha256((state / 'predictor.json').read_bytes()),
        }, 'seeds': SEEDS, 'watermark': source['watermark'],
    })


def score_phase(state):
    from ballbuddy import intelligence as bb

    code_pins(state)
    pin = read_json(state / 'cohort.json')
    require(sha256((state / pin['source_path']).read_bytes()) == pin['source_sha'], 'Frozen watermark source digest mismatch')
    for path, checksum in pin['artifacts'].items():
        require(sha256((state / path).read_bytes()) == checksum, f'Frozen artifact digest mismatch: {path}')
    forecast = read_json(state / 'forecasts.json.gz')
    labels = read_json(state / 'labels.json.gz')
    cal = residual_calibration(read_json(state / 'predictor.json'))
    rows = [{**r, 'target': list(score_tuple(y))} for r, y in zip(forecast, labels, strict=True)]
    require(len(rows) >= 300, 'Frozen cohort below threshold')
    require([r['game_id'] for r in rows] == [r['game_id'] for r in labels],
            'Frozen label order differs from forecast order')
    require(not (state / 'score-started.json').exists(), 'Scoring already started; refuses rescore')
    archive(state / 'score-started.json', {'cohort_sha': sha256((state / 'cohort.json').read_bytes())})
    diagnostic, diagnostic_prob = bb._report(rows, bb._reference(rows, 'bayesian'), cal)
    b_prob, l_prob = ([r[k] for r in rows] for k in ('p_bayesian', 'p_logistic'))
    require(b_prob == diagnostic_prob, 'Frozen forecast differs from canonical Bayesian diagnostics')
    metrics = paired_metrics(rows, b_prob, l_prob)
    paired = [{'game_id': r['game_id'], 'bayesian': b, 'logistic': l, 'target': r['target']}
              for r, b, l in zip(rows, b_prob, l_prob, strict=True)]
    support = [dict(game_id=r['game_id'], **{
        side: dict(history=r['features'][f'{side}_rest_days'] is not None,
                   efficiency=r['features'][f'{side}_recent_off_efficiency'] is not None,
                   rotation_players=len(r['rotation'][side]['players']),
                   known_rotation_minutes=r['features'][f'{side}_known_rotation_minutes'],
                   unknown_rotation_minutes=r['rotation'][side]['unknown_minutes'])
        for side in ('home', 'away')
    }) for r in rows]
    archive(state / 'result.json', {
        'status': 'scored', 'protocol_sha': PROTOCOL, 'cohort_sha': sha256((state / 'cohort.json').read_bytes()),
        'watermark': pin['watermark'], 'dates': pin['dates'], 'games': len(rows), 'endpoint': pin['dates'][-1]['date'],
        'source_manifest_sha': pin['source_sha'], 'artifact_shas': pin['artifacts'],
        'paired_predictions_labels_sha': digest(paired), 'paired_predictions_labels': paired,
        'metrics': metrics, 'bayesian_score_diagnostics': {k: diagnostic[k] for k in
                                                          ('margin_mae', 'total_mae', 'margin_90_coverage', 'total_90_coverage')},
        'reliability': {'bayesian': {k: diagnostic[k] for k in ('curve', 'ece')},
                        'logistic': bb._reliability(l_prob, [int(r['target'][0] > r['target'][1]) for r in rows])},
        'zero_odds_rows_verified': len(rows), 'causal_history_support': support,
        'archive_unavailable': ARCHIVE_UNAVAILABLE,
        'limitations': 'Reconstructed pregame forecasts, not issued live. Only pinned history may use the archival embargo. '
                       'The whole-date paired interval conditions on the frozen fit/calibration and does not capture all cross-date dependence or training uncertainty. '
                       'No deployment, promotion or betting decision follows.',
    })


PHASES = {'fit': fit_phase, 'freeze': freeze_phase, 'score': score_phase}


def offline(state, phase, *args):
    cmd = [sys.executable, __file__, '--state', str(state), '--offline-phase', phase, *args]
    worker = subprocess.run(cmd, env=OFFLINE_ENV, capture_output=True, text=True, check=False)
    if worker.returncode != 0:
        if worker.returncode == 2 and worker.stdout.strip():
            raise Blocked(f'Offline {phase}: {worker.stdout.strip()}')
        raise RuntimeError(f'Offline {phase} worker failed')


def run(state, today):
    if (state / 'result.json').is_file():
        result = read_json(state / 'result.json')
        return {k: result[k] for k in ('status', 'watermark', 'endpoint', 'games')}
    if (state / 'cohort.json').is_file():
        offline(state, 'score')
        return run(state, today)
    if today <= START:
        return {'status': 'waiting', 'games': 0, 'reason': 'The first cohort UTC date is still open'}
    verified_bytes(state, 'protocol.md')
    daily = state / 'watermarks'
    day = START + DAY
    store = None
    inputs_pin = None
    # Select the earliest sealed watermark whose metadata and offline provenance qualify.
    while day <= today:
        archived = daily / f'{day}.json.gz'
        if not archived.exists():
            # Never synthesize a missed day-midnight snapshot from a later catalog.
            require(day == today, f'Missing immutable daily watermark: {day}')
            store = store or CloudflareStore()
            archive(archived, snapshot(state, store, midnight(day)))
        day += DAY
        outcome_path = archived.with_name(archived.name.removesuffix('.json.gz') + '.status.json')
        if outcome_path.exists():
            outcome = read_json(outcome_path)
            continue
        source = read_json(archived)
        inputs_pin = inputs_pin or seeds(state)
        doc, official, inputs = inputs_pin
        watermark = instant(source['watermark'])
        require(archived.name == f'{watermark.date()}.json.gz' and watermark == midnight(watermark.date()),
                'Sealed watermark key mismatch')
        outcome = {'status': 'waiting', 'watermark': source['watermark'], 'games': 0, 'dates': [],
                   'readiness': 'metadata-only'}
        try:
            selected, dates, blocker, ready = assess(source, doc, official, inputs)
            outcome.update(games=len(selected), dates=dates)
            if blocker:
                outcome.update(status='blocked', reason=blocker)
            if ready:
                if not (state / 'predictor.json').exists():
                    offline(state, 'fit')
                key = watermark.date().isoformat()
                candidate = state / 'candidates' / key
                fresh_path = candidate / 'fresh-inputs.json.gz'
                if not fresh_path.exists():
                    store = store or CloudflareStore()
                    archive(fresh_path, fresh_inputs(store, source, official, selected))
                archive(candidate / 'candidate.json', {
                    'dates': dates, 'selected': selected, 'source_path': str(archived.relative_to(state)),
                    'source_sha': sha256(archived.read_bytes()),
                })
                offline(state, 'freeze', '--candidate', key)
                offline(state, 'score')
                return run(state, today)
        except Blocked as exc:
            outcome.update(status='blocked', reason=str(exc))
            # A frozen cohort can never be replaced, even if scoring fails.
            if (state / 'cohort.json').exists():
                return outcome
        archive(outcome_path, outcome)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--offline-phase', choices=PHASES, help=argparse.SUPPRESS)
    parser.add_argument('--candidate', type=date.fromisoformat, help=argparse.SUPPRESS)
    args = parser.parse_args()
    state = args.state.resolve()
    os.umask(0o077)
    if args.offline_phase:
        try:
            if args.offline_phase == 'freeze':
                PHASES['freeze'](state, args.candidate.isoformat())
            else:
                PHASES[args.offline_phase](state)
        except Blocked as exc:
            print(exc)
            return 2
        return 0
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.evaluator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('{"status":"busy"}')
            return 0
        try:
            status = run(state, datetime.now(UTC).date())
        except Blocked as exc:
            status = {'status': 'blocked', 'reason': str(exc)}
        except Exception as exc:
            # Do not disclose network exceptions, headers, or response payloads in cron logs.
            status = {'status': 'error', 'reason': f'Evaluator failed ({type(exc).__name__})'}
        archive(state / 'status.json', status, once=False)
        print(encode(status).decode())
        return int(status['status'] == 'error')


if __name__ == '__main__':
    raise SystemExit(main())
