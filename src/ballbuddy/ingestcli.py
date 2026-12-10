"""NBA-first plan/apply/worker CLI; `plan` never constructs a network client."""
import argparse
import json
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .catalog import audit, export_schedule, pin, record_audit
from .ingest import Ingestion, fingerprint, migrate, seal_plan
from .ingest_storage import CloudflareStore, LocalStore, VerifiedCache

def show(data, *, file=None):
    print(json.dumps(data, indent=2, default=str), file=file, flush=True)


def _epoch(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("quota dates require explicit timezone offsets")
    return int(result.timestamp())


def _write_or_print(output, data):
    if output:
        with Path(output).open("x") as stream:
            show(data, file=stream)
    else:
        show(data)


def _fixture(root):
    def fetch(task):
        checksum = fingerprint(task)
        path = Path(root) / f"{checksum}.json"
        return 200, {}, path.read_bytes()
    return fetch


def _budget_flags(parser):
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--max-credits", type=int, required=True)
    parser.add_argument("--approve-budget", action="store_true", help="explicitly approve the provider credit cap")


def _schedule_flags(parser):
    parser.add_argument("--schedule", help="JSON or Parquet of exact-UTC game schedule rows")


def parser():
    p = argparse.ArgumentParser(prog="ballbuddy-ingest")
    p.add_argument("--league", choices=["nba", "ncaa"], default="nba")
    p.add_argument("--offline", action="store_true", help="use only the explicit local fixture store")
    p.add_argument("--state", default="data/ingest-v04", help="offline store directory")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    a = sub.add_parser("plan", help="build a sealed plan without network calls")
    a.add_argument("--dataset", default="games,players,plays,odds")
    a.add_argument("--from-season")
    a.add_argument("--to-season")
    a.add_argument("--odds-policy", choices=["pilot", "pregame", "dense"], default="pilot")
    a.add_argument("--pilot-days", type=int, default=7)
    a.add_argument("--dry-run", action="store_true", help="accepted for clarity; planning is always offline")
    a.add_argument("--max-credits", type=int, help="check a cap against the estimate")
    a.add_argument("--output")
    _schedule_flags(a)
    a = sub.add_parser("estimate", help="non-executable estimate when game schedules are unavailable")
    a.add_argument("--seasons", type=int, default=3)
    a.add_argument("--active-days", type=int, default=180)
    a.add_argument("--snapshots-per-day", type=int, default=2)
    a = sub.add_parser("apply")
    a.add_argument("--plan", required=True, help="sealed plan JSON file")
    _budget_flags(a)
    for name in ("status", "resume"):
        a = sub.add_parser(name)
        a.add_argument("--run", required=True)
    a = sub.add_parser("quota")
    a.add_argument("--provider", choices=["odds", "cbbd"])
    a.add_argument("--period-start")
    a.add_argument("--period-end")
    a.add_argument("--allowance", type=int)
    a = sub.add_parser("reconcile")
    a.add_argument("--task", required=True)
    a.add_argument("--charged", required=True, type=int)
    a.add_argument("--retry", action="store_true")
    a.add_argument("--confirmed", required=True, action="store_true", help="must reconcile billing evidence and stop old workers first")
    a = sub.add_parser("worker")
    a.add_argument("--role", choices=["ingestion"], default="ingestion")
    a.add_argument("--run")
    a.add_argument("--fixture", help="one response JSON per request fingerprint; offline only")
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--drain", action="store_true", help="exit when no request can run now")
    a = sub.add_parser("sync")
    a.add_argument("--once", action="store_true", help="enqueue one refresh at the current vintage")
    a.add_argument("--without-odds",action="store_true",help="refresh results and telemetry without sportsbook calls")
    _schedule_flags(a)
    _budget_flags(a)
    a = sub.add_parser("audit")
    a.add_argument("--season", required=True)
    _schedule_flags(a)
    a.add_argument("--record", action="store_true")
    a = sub.add_parser("catalog")
    a.add_argument("--season", required=True)
    for name in ("export-schedule", "manifest"):
        a = sub.add_parser(name)
        a.add_argument("--season", action="append", required=True)
        if name == "manifest":
            a.add_argument("--dataset", action="append", default=[])
        else:
            a.add_argument("--output", required=True)
    return p


def main(argv=None):
    from . import datasets
    from .catalog import manifests

    p = parser()
    args = p.parse_args(argv)
    command, league = args.command, args.league
    try:
        schedule = datasets.load_schedule(args.schedule) if getattr(args, "schedule", None) else []
        if command == "estimate":
            if league != "nba" or min(args.seasons, args.active_days, args.snapshots_per_day) < 1:
                raise ValueError("NBA estimate requires positive season, day and snapshot counts")
            calls = args.seasons * args.active_days * args.snapshots_per_day
            show({"kind":"assumptions_only","league":league,"seasons":args.seasons,"active_days_per_season":args.active_days,
                  "snapshots_per_day":args.snapshots_per_day,"calls":calls,"credits":calls*30,"observed_games":0,"applicable":False})
            return
        if command == "plan":
            now = datetime.now(timezone.utc)
            year = now.year if now.month >= 9 else now.year-1
            start = args.from_season or ("2015-16" if league == "nba" else "2024")
            end = args.to_season or (f"{year}-{(year+1)%100:02}" if league == "nba" else str(year+1))
            doc = seal_plan(datasets.plan(league, args.dataset.split(","), start, end, schedule=schedule,
                                          odds_policy=args.odds_policy, pilot_days=args.pilot_days), league, schedule)
            if args.max_credits is not None and doc["credits"] > args.max_credits:
                raise ValueError("plan exceeds --max-credits; no requests sent")
            _write_or_print(args.output, doc)
            return
        if command == "worker" and args.offline != bool(args.fixture):
            p.error("offline worker requires --fixture; cloud workers never use fixtures")
        store = LocalStore(args.state) if args.offline else CloudflareStore()
        runner = Ingestion(store)
        if command == "init":
            migrate(store.d1)
            show({"version":1,"offline":args.offline})
        elif command == "quota":
            flag_values = (args.provider,args.period_start,args.period_end,args.allowance)
            if any(value is not None for value in flag_values):
                if any(value is None for value in flag_values):
                    p.error("quota configuration requires provider, period start/end and allowance")
                runner.set_quota(args.provider, _epoch(args.period_start), _epoch(args.period_end), args.allowance)
            show(runner.quota())
        elif command in {"apply", "sync"}:
            if command == "apply":
                plan = json.loads(Path(args.plan).read_bytes())
                if plan.get("league") != league:
                    raise ValueError("plan league must match --league (default NBA)")
            else:
                candidate=datasets.sync_plan(league,datetime.now(timezone.utc),schedule)
                if args.without_odds:
                    candidate["tasks"]=[task for task in candidate["tasks"] if task["dataset"]!="odds"]
                plan=seal_plan(candidate,league,schedule)
            run = runner.apply(plan, max_calls=args.max_calls, max_credits=args.max_credits,
                               approved=args.approve_budget or args.offline)
            show(runner.status(run))
        elif command == "status":
            show(runner.status(args.run))
        elif command == "resume":
            show(runner.resume(args.run))
        elif command == "reconcile":
            runner.reconcile(args.task, charged=args.charged, retry=args.retry)
            show({"reconciled":args.task})
        elif command == "worker":
            _work(runner, args)
        elif command == "manifest":
            show(pin(store, league, args.season, args.dataset))
        elif command == "catalog":
            show(manifests(store, league, args.season))
        else:
            cap = int(os.getenv("BALLBUDDY_CACHE_BYTES", str(2*1024**3)))
            cache = VerifiedCache(Path(args.state)/"cache", cap=cap) if not args.offline else None
            if command == "export-schedule":
                _write_or_print(args.output, export_schedule(store, league, args.season, cache))
            else:
                report = audit(store, league, args.season, schedule=schedule, cache=cache)
                if args.record:
                    report["audit_sha"] = record_audit(store, report, time.time())
                show(report)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        # Only validation messages from this CLI/domain are intended for the operator.
        if type(exc) is ValueError:
            p.error(str(exc))
        p.exit(1, f"{p.prog}: {type(exc).__name__}; inspect run status before retrying\n")
    except Exception as exc:
        p.exit(1, f"{p.prog}: {type(exc).__name__}; no request details logged\n")


def _work(runner, args):
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    fetch = _fixture(args.fixture) if args.fixture else None
    show({"status":"worker_ready","league":args.league,"offline":args.offline})
    while not stop.is_set():
        result = runner.work(args.league, args.run, fetch=fetch)
        if result:
            show(result)
        if args.once or (args.drain and not result):
            return
        if not result:
            stop.wait(2)


if __name__ == "__main__":
    main()
