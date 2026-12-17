"""Score tuned pregame models on the frozen paper study's exact offer snapshots."""

import fcntl
import json
from datetime import UTC, datetime, timedelta

from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_pregame_forecast import clock, current_schedule, pretip
from scripts.nba_sbr_quotes import EASTERN
from scripts.nba_totals_shadow import required_time as _time

from . import paper, pregame
from .artifacts import read_manifest, version_path
from .coverage import CUTOFFS
from .paper_report import CHALLENGERS
from .pregame_shadow_report import evaluate

STATE = 'nba-pregame-shadow'
VERSION = 'season-v2-tuned'
BATCH_FORMAT = '%Y%m%dT%H%M%S%fZ'


def _protocol(root, state, at):
    base_raw = (root / paper.STATE / 'protocol.json').read_bytes()
    base = json.loads(base_raw)
    baseline = version_path(root, 'pregame', paper.VERSION)
    challenger = version_path(root, 'pregame', VERSION)
    if (base['model_version'] != paper.VERSION or base['manifest_sha256'] != file_sha(baseline / 'manifest.json')
            or base['cutoffs_minutes'] != {name: lead // timedelta(minutes=1) for name, lead in CUTOFFS.items()}):
        raise ValueError('Baseline paper study or cutoff differs from the paired protocol')
    fixed = {'baseline_version': paper.VERSION, 'baseline_started_at': base['started_at'],
             'baseline_protocol_sha256': sha256(base_raw),
             'baseline_manifest_sha256': base['manifest_sha256'], 'challenger_version': VERSION,
             'challenger_manifest_sha256': file_sha(challenger / 'manifest.json'),
             **{k: base[k] for k in ('books', 'quote_window_minutes', 'review_target_games')},
             'study': 'nba-pregame-shadow-v1'}
    path = state / 'protocol.json'
    if path.exists():
        protocol = json.loads(path.read_bytes())
        if any(protocol.get(k) != v for k, v in fixed.items()):
            raise ValueError('Paper comparison protocol or model version changed')
    else:
        original = read_manifest(baseline, 'pregame', paper.VERSION)
        tuned = read_manifest(challenger, 'pregame', VERSION)
        if any(tuned[k] != original[k] for k in ('data_sha256', 'features', 'source_sha256')):
            raise ValueError('Paired paper versions must use the same feature data and implementation')
        if not pregame.MODELS.keys() <= tuned['models'].keys():
            raise ValueError('Challenger is missing a pregame model artifact')
        protocol = {**fixed, 'started_at': at.isoformat()}
        _atomic_write(path, encode(protocol), create_only=True)
    return challenger, protocol


def _snapshot(path, tick_at, at, protocol):
    raw = path.read_bytes()
    began = _time(protocol['started_at'])
    records = [row for row in json.loads(raw) if row['quotes'] and row['model_version'] == protocol['baseline_version']
               and row['manifest_sha256'] == protocol['baseline_manifest_sha256']
               and began <= tick_at <= _time(row['feature_cutoff']) <= _time(row['issued_at']) <= at < _time(row['cutoff_at'])]
    return sha256(raw), records


def _score(records, path, manifest, schedule, feature_cutoff, now):
    fixtures = {row['game_id']: schedule[row['game_id']] for row in records}
    lines = ((row['game_id'], q['line']) for row in records for q in row['quotes'] if q['market'] == 'total')
    models = tuple(CHALLENGERS.values())
    forecasts, totals = pregame.score_slate(path, manifest, schedule, fixtures, lines, feature_cutoff, selected=models)
    output = []
    for row in records:
        gid = row['game_id']
        probabilities = []
        for q in row['quotes']:
            mid = CHALLENGERS[q['market']]
            if q['market'] == 'total':
                probabilities.append(totals[gid, q['line']][mid])
            else:
                prediction = forecasts[gid][mid]
                probabilities.append({side: prediction[side + '_win'] for side in ('home', 'away')})
        issued = now()
        if _time(row['issued_at']) <= issued <= _time(row['cutoff_at']):
            output.append({'game_id': gid, 'issued_at': issued.isoformat(), 'probabilities': probabilities})
    return output


def tick(root, state, store, *, now=clock):
    at = now()
    path, protocol = _protocol(root, state, at)
    start = max(_time(protocol['started_at']), at - timedelta(minutes=protocol['quote_window_minutes']))
    lower, upper = (value.strftime(BATCH_FORMAT) for value in (start, at))
    manifest = None
    recorded = mismatched_schedule_batches = 0
    for batch in sorted((root / paper.STATE / 'decisions').glob('*.json')):
        target = state / 'predictions' / batch.name
        if not lower <= batch.stem <= upper or target.exists():
            continue
        tick_at = datetime.strptime(batch.stem, BATCH_FORMAT).replace(tzinfo=UTC)
        digest, records = _snapshot(batch, tick_at, at, protocol)
        if not records:
            continue
        schedule, schedule_sha = current_schedule(store, tick_at)
        if any(row['schedule_sha256'] != schedule_sha for row in records):
            mismatched_schedule_batches += 1
            continue
        feature_cutoff = _time(records[0]['feature_cutoff'])
        remaining = []
        observed = now()
        for row in records:
            game = schedule.get(row['game_id'])
            if (game is not None and pretip(game, observed) and observed < _time(row['cutoff_at'])
                    and all(game[k] == row[k] for k in ('home_id', 'away_id', 'tip_utc'))
                    and _time(row['feature_cutoff']) == feature_cutoff):
                remaining.append(row)
        if not remaining:
            continue
        if manifest is None:
            manifest = read_manifest(path, 'pregame', VERSION)
            if file_sha(path / 'manifest.json') != protocol['challenger_manifest_sha256']:
                raise ValueError('Challenger manifest no longer matches the frozen comparison')
        scored = _score(remaining, path, manifest, schedule, feature_cutoff, now)
        if scored:
            _atomic_write(target, encode({'baseline_batch_sha256': digest, 'records': scored,
                                          'challenger_manifest_sha256': protocol['challenger_manifest_sha256']}),
                          create_only=True)
            recorded += len(scored)
    return {'mode': 'nba_pregame_shadow_tick', 'recorded': recorded,
            'mismatched_schedule_batches': mismatched_schedule_batches}


def _join(baseline, predictions, protocol):
    for path in sorted(predictions.glob('*.json')):
        base = baseline / path.name
        if not base.is_file():
            raise ValueError(f'Missing baseline batch for shadow predictions: {path.name}')
        raw = base.read_bytes()
        companion = json.loads(path.read_bytes())
        if (sha256(raw) != companion['baseline_batch_sha256']
                or companion['challenger_manifest_sha256'] != protocol['challenger_manifest_sha256']):
            raise ValueError(f'Shadow batch provenance mismatch: {path.name}')
        rows = {row['game_id']: row for row in json.loads(raw)}
        for row in companion['records']:
            yield rows[row['game_id']], row


def run(args):
    root = args.data_root.resolve()
    state = root / STATE
    if args.command == 'shadow-tick':
        if any(path.resolve() != path for path in (state, state / 'predictions')):
            raise ValueError('Pregame shadow directories must not redirect outside the comparison state')
        state.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (state / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return tick(root, state, CloudflareStore())
    protocol = json.loads((state / 'protocol.json').read_bytes())
    at = clock()
    schedule, digest = current_schedule(CloudflareStore(), at)
    days = args.date
    if not days:
        first = _time(protocol['started_at']).astimezone(EASTERN).date()
        last = at.astimezone(EASTERN).date() + timedelta(days=2)
        days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    pairs = _join(root / paper.STATE / 'decisions', state / 'predictions', protocol)
    return {'schedule_sha256': digest, **evaluate(schedule, pairs, days, at, protocol)}
