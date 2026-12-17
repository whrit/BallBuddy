"""Train once, then independently shadow-price captured NBA totals before tip."""

import argparse
import gzip
import json
import math
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from xgboost import XGBClassifier

from ballbuddy import intelligence as bb
from ballbuddy.data import Game
from ballbuddy.ingestion.datasets import _american
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256
from ballbuddy.markets.pricing import no_vig
from scripts import nba_season_benchmark as benchmark, nba_season_features as features
from scripts.nba_archive_baselines import losses, matched, total_target
from scripts.nba_archive_snapshot import file_sha
from scripts.nba_holdout_evaluate import final_clock, instant, score_tuple
from scripts.nba_moneyline_prospective import CALIBRATION_SHA
from scripts.nba_pregame_forecast import MODEL, ROOT, STATE as LIVE, clock, current_schedule, pretip

STATE = ROOT / 'data/nba-totals-shadow'
ARTIFACT = STATE / 'artifact'
TRAINING = ROOT / 'data/nba-season-research/run-v1/features.json.gz'
TRAINING_SHA = 'c440342f1fdbdcd227c49f355fe3349d6105a7374cb77a149d4853e7edb25ec0'
START = datetime(2026, 12, 12, tzinfo=UTC)
END = datetime(2027, 2, 12, tzinfo=UTC)
REVIEW = END + timedelta(days=2)
LEAD = features.LEAD
MAX_LEAD = timedelta(minutes=90)
MIN_PAIRED = 300
PROTOCOL = {'tips_from_inclusive': START.isoformat(), 'tips_to_exclusive': END.isoformat(), 'review_at': REVIEW.isoformat(),
            'cutoff_minutes': 30, 'max_quote_lead_minutes': 90, 'target_paired_games': MIN_PAIRED,
            'selection': 'Latest jointly logged SBR receipt; alphabetical bookmaker then latest Bayesian issuance break ties.',
            'bayesian_model': MODEL, 'bayesian_calibration_sha256': CALIBRATION_SHA,
            'primary': 'Paired under/push/over log loss and Brier on the same line.',
            'book_comparison': 'Multiplicative no-vig, reported only on fractional lines (no pushes possible).'}


def source_pins():
    paths = ('scripts/nba_season_features.py', 'scripts/nba_season_benchmark.py', 'scripts/nba_totals_shadow.py',
             'src/ballbuddy/intelligence.py', 'src/ballbuddy/bayes.py')
    return {path: file_sha(ROOT / path) for path in paths}


def training_rows():
    raw = TRAINING.read_bytes()
    if sha256(raw) != TRAINING_SHA:
        raise ValueError('Historical feature artifact checksum mismatch')
    return json.loads(gzip.decompress(raw))


def prepare():
    if ARTIFACT.exists():
        raise ValueError('Shadow model is already frozen')
    rows = matched([r for r in training_rows() if r['season'] in features.SEASONS[1:]])
    target = total_target(rows)
    support = np.bincount(target, minlength=3).tolist()
    names = sorted(rows[0]['features'])
    if len(rows) < benchmark.TOTAL_MIN_TRAIN or min(support) < benchmark.TOTAL_MIN_PER_CLASS:
        raise ValueError('Insufficient training line coverage')
    model = benchmark.fit_totals(rows, names, target)
    with TemporaryDirectory(dir=STATE) as tmp:
        out = Path(tmp) / 'artifact'
        out.mkdir()
        model.save_model(out / 'model.ubj')
        manifest = {'protocol': PROTOCOL, 'source_sha256': source_pins(), 'feature_artifact_sha256': TRAINING_SHA,
                    'model_sha256': file_sha(out / 'model.ubj'), 'features': names, 'training_games': len(rows),
                    'training_under_push_over': support, 'tree_parameters': benchmark.TREE_PARAMS,
                    'training_seasons': sorted({r['season'] for r in rows})}
        _atomic_write(out / 'manifest.json', encode(manifest))
        out.rename(ARTIFACT)
    return manifest


def frozen_manifest():
    manifest = json.loads((ARTIFACT / 'manifest.json').read_bytes())
    if (manifest['source_sha256'] != source_pins() or manifest['protocol'] != PROTOCOL
            or manifest['feature_artifact_sha256'] != TRAINING_SHA or file_sha(ARTIFACT / 'model.ubj') != manifest['model_sha256']):
        raise ValueError('Shadow protocol, implementation, or model differs from the frozen manifest')
    return manifest


def receipt_quotes(path):
    raw = path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get('source') != 'sportsbookreview':
        return (), None
    received = {instant(r['received_at']) for r in report['responses'] if r['market'] == 'total' and r['http_status'] == 200}
    quotes = []
    for row in report['quotes']:
        if row['market'] != 'total' or row['source'] != 'sportsbookreview' or not 0 < row['line'] <= 500:
            continue
        book = row['bookmaker']
        if not book or book.lower() == 'consensus':
            continue
        tip, stamp = instant(row['tip_utc']), instant(row['received_at'])
        if tip and stamp and stamp in received and START <= tip < END and tip - MAX_LEAD <= stamp <= tip - LEAD:
            if all(_american(row['prices_american'].get(s)) is not None for s in ('under', 'over')):
                quotes.append(row)
    return quotes, sha256(raw)


def required_time(value):
    stamp = instant(value)
    if stamp is None:
        raise ValueError('Missing required shadow timestamp')
    return stamp


def rank(quote, bayes_issued):
    return -required_time(quote['received_at']).timestamp(), quote['bookmaker'], -required_time(bayes_issued).timestamp()


def candidates(live, at):
    receipts = cache(lambda name: receipt_quotes(live / 'quotes' / name))
    best = {}
    for day in (at, at + timedelta(days=1)):
        for path in sorted((live / 'predictions').glob(f'*-{day:%Y%m%d}T*.json')):
            raw = path.read_bytes()
            row = json.loads(raw)
            tip, cutoff, issued = (required_time(row[k]) for k in ('tip_utc', 'feature_cutoff', 'issued_at'))
            if (row['model'] != MODEL or row['calibration_sha'] != CALIBRATION_SHA or not START <= tip < END
                    or not cutoff <= issued <= at < tip - LEAD):
                continue
            for quote in row['sportsbook_comparisons']:
                if (quote['market'] != 'total' or quote['game_id'] != row['game_id'] or instant(quote['tip_utc']) != tip
                        or required_time(quote['received_at']) > cutoff):
                    continue
                filename = quote['receipt_file']
                if filename != Path(filename).name or not (live / 'quotes' / filename).is_file():
                    continue
                quotes, receipt_sha = receipts(filename)
                source = next((q for q in quotes if all(quote.get(k) == v for k, v in q.items())), None)
                if source is None:
                    continue
                order = rank(quote, row['issued_at'])
                if row['game_id'] not in best or order < best[row['game_id']][0]:
                    best[row['game_id']] = order, path.name, sha256(raw), row, quote, receipt_sha
    return list(best.values())


def game_record(row, points):
    return Game('nba', row['game_id'], required_time(row['tip_utc']).isoformat(), row['home_id'], row['away_id'],
                points[0], points[1], bool(row.get('neutral')))


def replay(history_rows, schedule, at):
    events = [(required_time(r['label_at']), game_record({**r, 'neutral': r['features']['neutral']}, r['target']), r, True)
              for r in history_rows]
    for row in schedule.values():
        if row['status'] == 'final':
            available = max(final_clock(row), features.result_embargo(required_time(row['tip_utc'])))
            if available <= at:
                events.append((available, game_record(row, score_tuple(row)), row, False))
    history = bb._History(sorted(events, key=lambda ev: (ev[0], ev[1].game_id)), {}, {}, True)
    history.advance(at)
    return history


def tick(state, live, *, load_schedule, load_model, now):
    at = now()
    if not START - MAX_LEAD <= at < END:
        return 0
    output = state / 'predictions'
    pending = [(name, digest, row, quote, receipt_sha) for _, name, digest, row, quote, receipt_sha in candidates(live, at)
               if not (output / name).exists()]
    if not pending:
        return 0
    manifest, model, archived = load_model()

    @cache
    def snapshot(cutoff):
        schedule, digest = load_schedule(cutoff)
        return schedule, digest, replay(archived, schedule, cutoff)

    count = 0
    for name, forecast_sha, row, quote, receipt_sha in pending:
        cutoff = required_time(row['feature_cutoff'])
        schedule, digest, history = snapshot(cutoff)
        game = schedule.get(row['game_id'])
        if (game is None or not pretip(game, cutoff) or digest != row['inputs']['schedule_sha']
                or any(game[key] != row[key] for key in ('tip_utc', 'home_id', 'away_id'))):
            continue
        inputs = features.pregame_features(history, game_record(game, (0, 0)), game['season'])
        if sorted(inputs) != manifest['features']:
            raise ValueError('Shadow feature schema differs from training')
        line = quote['line']
        xgb = benchmark.predict_totals(model, [{'features': inputs, 'total_line': line}], manifest['features'])[0].tolist()
        bayes = [quote['comparison']['under']['model_probability'], quote['model_push'], quote['comparison']['over']['model_probability']]
        for dist in (xgb, bayes):
            if (not all(0 <= p <= 1 for p in dist) or not math.isclose(sum(dist), 1, abs_tol=1e-6)
                    or (not float(line).is_integer() and dist[1] != 0)):
                raise ValueError('Invalid totals probability distribution')
        published = now()
        if published > required_time(row['tip_utc']) - LEAD or not pretip(game, published):
            continue
        entry = {key: row[key] for key in ('game_id', 'tip_utc', 'home_id', 'away_id', 'feature_cutoff')}
        entry.update(issued_at=published.isoformat(), bayesian_issued_at=row['issued_at'], bayesian_file=name,
                     bayesian_sha256=forecast_sha, quote=quote, quote_receipt_sha256=receipt_sha, features_sha256=sha256(encode(inputs)),
                     schedule_sha256=digest, model_sha256=manifest['model_sha256'], bayesian=bayes, xgboost=xgb)
        _atomic_write(output / name, encode(entry), create_only=True)
        count += 1
    return count


def evaluate(state, live, schedule, manifest):
    fixtures = {}
    for gid, game in schedule.items():
        tip, actual = required_time(game['tip_utc']), instant(game.get('actual_tip'))
        if (START <= tip < END and game['status'] not in {'cancelled', 'postponed'}
                and (actual is None or actual > tip - LEAD)):
            fixtures[gid] = game
    quoted = {q['game_id'] for path in (live / 'quotes').glob('????-??-??-*.json') for q in receipt_quotes(path)[0]
              if q['game_id'] in fixtures and q['tip_utc'] == fixtures[q['game_id']]['tip_utc']}
    best = {}
    for path in sorted((state / 'predictions').glob('*.json')):
        row = json.loads(path.read_bytes())
        gid, tip = row['game_id'], required_time(row['tip_utc'])
        game = fixtures.get(gid)
        if game is None or any(game[k] != row[k] for k in ('tip_utc', 'home_id', 'away_id')):
            continue
        if (row['model_sha256'] != manifest['model_sha256'] or not tip - MAX_LEAD <= required_time(row['quote']['received_at'])
                <= required_time(row['feature_cutoff']) <= required_time(row['bayesian_issued_at']) <= required_time(row['issued_at']) <= tip - LEAD):
            raise ValueError(f'Unsealed shadow prediction: {path.name}')
        order = rank(row['quote'], row['bayesian_issued_at'])
        if gid not in best or order < best[gid][0]:
            best[gid] = order, row
    finals = {gid: score_tuple(g) for gid, g in fixtures.items() if g['status'] == 'final' and final_clock(g) <= REVIEW}
    paired: list[dict] = [dict(row, actual_total=sum(finals[gid])) for gid, (_, row) in sorted(best.items()) if gid in finals]

    def score(rows, arms):
        target = np.array([int(np.sign(r['actual_total'] - r['quote']['line'])) + 1 for r in rows])
        return {arm: losses(np.asarray([r[arm] for r in rows]), target) for arm in arms} if rows else None

    fractional = []
    for row in paired:
        quote = row['quote']
        if not float(quote['line']).is_integer():
            prices = [_american(quote['prices_american'][s]) for s in ('under', 'over')]
            under, over = no_vig(prices)
            fractional.append(dict(row, book_no_vig=[under, 0, over]))
    return {'eligible_games': len(fixtures), 'paired_games': len(paired), 'reached_target': len(paired) >= MIN_PAIRED,
            'missing_totals_quote': sorted(fixtures.keys() - quoted), 'missing_shadow_prediction': sorted(fixtures.keys() - best.keys()),
            'missing_final': sorted(fixtures.keys() - finals.keys()), 'all_lines': score(paired, ('bayesian', 'xgboost')),
            'fractional_lines': {'games': len(fractional), 'metrics': score(fractional, ('bayesian', 'xgboost', 'book_no_vig'))},
            'paired': paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--tick', action='store_true')
    mode.add_argument('--review', action='store_true')
    args = parser.parse_args()
    if args.review and clock() < REVIEW:
        parser.error(f'Review locked until {REVIEW.isoformat()}')
    if args.prepare:
        STATE.mkdir(parents=True, mode=0o700, exist_ok=True)
        print(json.dumps(prepare(), indent=2))
    elif args.tick:
        def load_model():
            manifest = frozen_manifest()
            model = XGBClassifier(n_jobs=benchmark.TREE_PARAMS['n_jobs'])
            model.load_model(ARTIFACT / 'model.ubj')
            return manifest, model, training_rows()

        def load_schedule(at):
            return current_schedule(CloudflareStore(), at)

        issued = tick(STATE, LIVE, load_schedule=load_schedule, load_model=load_model, now=clock)
        if issued:
            print(json.dumps({'issued': issued}))
    elif args.review:
        out = STATE / 'review.json'
        if not out.exists():
            manifest = frozen_manifest()
            schedule, digest = current_schedule(CloudflareStore(), REVIEW)
            result = evaluate(STATE, LIVE, schedule, manifest)
            _atomic_write(out, encode({'manifest': manifest, 'schedule_sha256': digest, **result}), create_only=True)
        result = json.loads(out.read_bytes())
        print(json.dumps({k: v for k, v in result.items() if k != 'paired'}, indent=2))
    else:
        print(json.dumps(frozen_manifest() if ARTIFACT.exists() else PROTOCOL, indent=2))


if __name__ == '__main__':
    main()
