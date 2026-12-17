"""Train, evaluate, and use immutable NBA research model versions."""

import argparse
import json
from datetime import date, datetime
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from ballbuddy.ingestion.storage import encode
from .artifacts import artifact_hashes, read_manifest, version_path

REGIMES = {'pregame': 'pregame', 'in-game': 'ingame'}
PROTECTED_STATES = (
    'nba-holdout-2026-12-10', 'nba-pregame-forecasts', 'nba-moneyline-prospective',
    'nba-totals-shadow', 'nba-slate-preview', 'nba-season-research', 'nba-pregame-paper',
    'nba-pregame-shadow',
    'nba-pregame-lab', 'pregame-lab',
)


def _cutoff(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise argparse.ArgumentTypeError('cutoff needs a UTC offset')
    return stamp


def _selection(args, available, fitted=None):
    ids = tuple(dict.fromkeys(args.model)) if args.model else tuple(available if fitted is None else fitted)
    for mid in ids:
        if mid not in available:
            raise ValueError(f'Unknown {args.regime} model {mid!r}. Choose from: {", ".join(available)}')
        if fitted is not None and mid not in fitted:
            raise ValueError(f'Model {mid!r} is not in version {args.version!r}')
    return ids


def _train(path, engine, args):
    if path.exists():
        raise ValueError(f'Model version already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)
        result = engine.train(staged, _selection(args, engine.MODELS), args)
        manifest = {**result, 'format': 1, 'version': args.version, 'regime': args.regime, 'files': artifact_hashes(staged)}
        (staged / 'manifest.json').write_bytes(encode(manifest))
        staged.rename(path)
    return {'manifest': str(path / 'manifest.json'), **manifest}


def _predict(path, engine, args):
    manifest = read_manifest(path, args.regime, args.version)
    selected = _selection(args, engine.MODELS, manifest['models'])
    return {'version': args.version, 'regime': args.regime, **engine.predict(path, manifest, selected, args)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'predict'):
        command = commands.add_parser(name)
        command.add_argument('--regime', required=True, choices=REGIMES)
        command.add_argument('--version', required=True)
        command.add_argument('--data-root', default=Path('data'), type=Path)
        command.add_argument('--features', type=Path, help='feature artifact; required for in-game')
        models = command.add_mutually_exclusive_group(required=True)
        models.add_argument('--model', action='append', help='model ID; repeat to select several')
        models.add_argument('--all', action='store_true', help='all registered models for training, all in the version for prediction')
    commands.choices['train'].add_argument('--tune-xgb', action='store_true',
                                           help='pregame only: 12 configurations per tree model on 3 chronological folds')
    predict = commands.choices['predict']
    predict.add_argument('--date', nargs='+', type=date.fromisoformat, help='pregame slate date(s), Eastern')
    predict.add_argument('--book', help='pregame sportsbook ID; default picks the latest complete local totals pair per game')
    predict.add_argument('--total', action='append', default=[], metavar='GAME_ID=LINE', help='manual reference (not a book quote); repeatable')
    predict.add_argument('--game', help='in-game official game ID')
    predict.add_argument('--at', type=_cutoff, help='in-game decision time, with UTC offset; otherwise latest observation')
    predict.add_argument('--trust-artifact', action='store_true', help='allow loading trusted local in-game pickle artifacts')
    for name, help_text in (
        ('coverage', 'report sportsbook coverage at T−24h and T−30'),
        ('paper-tick', 'collect due pregame paper decisions without sending orders'),
        ('paper-report', 'compare recorded paper forecasts and prices against official finals'),
        ('shadow-tick', 'score tuned forecasts on the paper study’s exact snapshots'),
        ('shadow-report', 'compare paper versions on identical offers'),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--data-root', default=Path('data'), type=Path)
        if not name.endswith('-tick'):
            command.add_argument('--date', nargs='+', type=date.fromisoformat, help='Eastern slate date(s)')
    lab = commands.add_parser('pregame-lab', help='run isolated historical moneyline and rotation experiments')
    lab.add_argument('--data-root', default=Path('data'), type=Path)
    lab.add_argument('--version', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'coverage':
            result = import_module('.coverage', __package__).run(args)
        elif args.command in ('paper-tick', 'paper-report'):
            if args.command == 'paper-tick' and any(part in PROTECTED_STATES for part in args.data_root.resolve().parts):
                raise ValueError('Paper research must be outside existing live and evaluation state')
            result = import_module('.paper', __package__).run(args)
        elif args.command in ('shadow-tick', 'shadow-report'):
            if args.command == 'shadow-tick' and any(part in PROTECTED_STATES for part in args.data_root.resolve().parts):
                raise ValueError('Shadow research must be outside existing live and evaluation state')
            result = import_module('.pregame_shadow', __package__).run(args)
        elif args.command == 'pregame-lab':
            if any(part in PROTECTED_STATES for part in args.data_root.resolve().parts):
                raise ValueError('Pregame lab must be outside existing live and evaluation state')
            result = import_module('.pregame_lab', __package__).run(args)
        else:
            if args.regime == 'in-game' and args.features is None:
                raise ValueError('In-game mode needs --features with observed play-by-play features')
            if args.command == 'train' and args.tune_xgb and args.regime != 'pregame':
                raise ValueError('--tune-xgb applies only to pregame training')
            if args.command == 'predict':
                if args.regime == 'in-game' and (args.date or args.book):
                    raise ValueError('--date and --book apply only to pregame prediction')
                if args.regime == 'pregame' and (args.game or args.at or args.trust_artifact):
                    raise ValueError('--game, --at, and --trust-artifact apply only to in-game prediction')
            path = version_path(args.data_root, args.regime, args.version)
            if args.command == 'train' and any(part in PROTECTED_STATES for part in path.parts):
                raise ValueError('Model versions must be outside existing live and evaluation state')
            engine = import_module(f'.{REGIMES[args.regime]}', __package__)
            result = (_train if args.command == 'train' else _predict)(path, engine, args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
