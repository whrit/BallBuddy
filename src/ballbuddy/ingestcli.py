"""NBA-first plan/apply/worker CLI; `plan` never constructs a network client."""

import argparse
from collections import Counter
import json
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from httpx import HTTPStatusError

from .ingestion import datasets
from .ingestion.catalog import audit, export_schedule, manifests, pin, record_audit
from .ingestion.progress import IngestProgress
from .ingestion.runner import Ingestion, fingerprint, migrate, seal_plan
from .ingestion.storage import CloudflareStore, LocalStore, VerifiedCache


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
    parser.add_argument(
        "--approve-budget",
        action="store_true",
        help="explicitly approve the provider credit cap",
    )


def _schedule_flags(parser):
    parser.add_argument(
        "--schedule", help="JSON or Parquet of exact-UTC game schedule rows"
    )


def parser():
    p = argparse.ArgumentParser(prog="ballbuddy-ingest")
    p.add_argument("--league", choices=["nba", "ncaa"], default="nba")
    p.add_argument(
        "--offline",
        action="store_true",
        help="use only the explicit local fixture store",
    )
    p.add_argument("--state", default="data/ingest-v04", help="offline store directory")
    p.add_argument(
        "--quiet",
        action="store_true",
        help="suppress stderr progress; JSON output is unchanged",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    a = sub.add_parser("plan", help="build a sealed plan without network calls")
    a.add_argument("--dataset", default="games,players,plays,odds")
    a.add_argument("--from-season")
    a.add_argument("--to-season")
    a.add_argument(
        "--odds-policy", choices=["pilot", "pregame", "dense"], default="pilot"
    )
    a.add_argument("--pilot-days", type=int, default=7)
    a.add_argument(
        "--dry-run",
        action="store_true",
        help="accepted for clarity; planning is always offline",
    )
    a.add_argument("--max-credits", type=int, help="check a cap against the estimate")
    a.add_argument("--output")
    _schedule_flags(a)
    a = sub.add_parser(
        "estimate", help="non-executable estimate when game schedules are unavailable"
    )
    a.add_argument("--seasons", type=int, default=3)
    a.add_argument("--active-days", type=int, default=180)
    a.add_argument("--snapshots-per-day", type=int, default=2)
    a = sub.add_parser("apply")
    a.add_argument("--plan", required=True, help="sealed plan JSON file")
    _budget_flags(a)
    for name in ("status", "resume"):
        a = sub.add_parser(name)
        a.add_argument("--run", required=True)
        if name == "resume":
            a.add_argument(
                "--replay-failed",
                action="store_true",
                help="after fixing normalization, requeue failed tasks with saved raw responses",
            )
    a = sub.add_parser(
        "extend-calls", help="raise the call cap of an existing zero-credit NBA run"
    )
    a.add_argument("--run", required=True)
    a.add_argument(
        "--max-calls",
        type=int,
        required=True,
        help="new total attempt cap, including prior attempts",
    )
    a = sub.add_parser("quota")
    a.add_argument("--provider", choices=["odds", "cbbd"])
    a.add_argument("--period-start")
    a.add_argument("--period-end")
    a.add_argument("--allowance", type=int)
    a = sub.add_parser("reconcile")
    a.add_argument("--task", required=True)
    a.add_argument("--charged", required=True, type=int)
    a.add_argument("--retry", action="store_true")
    a.add_argument(
        "--confirmed",
        required=True,
        action="store_true",
        help="must reconcile billing evidence and stop old workers first",
    )
    a = sub.add_parser("worker")
    a.add_argument("--role", choices=["ingestion"], default="ingestion")
    a.add_argument(
        "--run", help="watch one run and exit when it finishes; omit to serve all runs"
    )
    a.add_argument(
        "--fixture", help="one response JSON per request fingerprint; offline only"
    )
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument(
        "--drain", action="store_true", help="exit when no request can run now"
    )
    a = sub.add_parser("sync")
    a.add_argument(
        "--once", action="store_true", help="enqueue one refresh at the current vintage"
    )
    a.add_argument(
        "--without-odds",
        action="store_true",
        help="refresh results and telemetry without sportsbook calls",
    )
    _schedule_flags(a)
    _budget_flags(a)
    a = sub.add_parser("audit")
    a.add_argument("--season", required=True)
    _schedule_flags(a)
    a.add_argument("--record", action="store_true")
    a = sub.add_parser("catalog")
    a.add_argument("--season", required=True)
    a = sub.add_parser(
        "import-kaggle",
        help="compare NBA telemetry to Kaggle v571; write only with --apply",
    )
    a.add_argument("--plan", required=True, help="sealed NBA telemetry plan")
    a.add_argument(
        "--source-dir", required=True, help="directory of extracted Kaggle v571 files"
    )
    a.add_argument(
        "--apply", action="store_true", help="publish validated missing telemetry"
    )
    a.add_argument("--output")
    for name in ("export-schedule", "manifest"):
        a = sub.add_parser(name)
        a.add_argument("--season", action="append", required=True)
        if name == "manifest":
            a.add_argument("--dataset", action="append", default=[])
        else:
            a.add_argument("--output", required=True)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command == "worker" and args.offline != bool(args.fixture):
        p.error("offline worker requires --fixture; cloud workers never use fixtures")
    mode = (
        "no network"
        if args.command in {"plan", "estimate"}
        else "offline fixture"
        if args.offline
        else "R2/D1"
    )
    progress = IngestProgress(
        f"{args.command} · {args.league.upper()} · {mode}", quiet=args.quiet
    )
    try:
        with progress:
            _run_command(args, progress)
    except HTTPStatusError as exc:
        p.exit(
            1,
            f"{p.prog}: {progress.message}: D1 returned HTTP {exc.response.status_code}; "
            "check Cloudflare access and run status before retrying\n",
        )
    except FileExistsError:
        p.exit(
            1,
            f"{p.prog}: {progress.message}: output already exists; choose a new path\n",
        )
    except Exception as exc:
        if type(exc) is ValueError:
            p.error(str(exc))
        response = getattr(exc, "response", None)
        status = (
            response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if isinstance(response, dict)
            else None
        )
        error = (
            f"R2 returned HTTP {status}" if type(status) is int else type(exc).__name__
        )
        p.exit(1, f"{p.prog}: {progress.message}: {error}; no request details logged\n")


def _dataset_counts(counts):
    return (
        ", ".join(f"{name}: {count:,}" for name, count in sorted(counts.items()))
        or "none"
    )


def _run_command(args, progress):
    command, league = args.command, args.league
    schedule = []
    if getattr(args, "schedule", None):
        progress.stage("Reading schedule file")
        schedule = datasets.load_schedule(args.schedule)
        progress.log(f"Loaded {len(schedule):,} schedule rows")
    if command == "estimate":
        if (
            league != "nba"
            or min(args.seasons, args.active_days, args.snapshots_per_day) < 1
        ):
            raise ValueError(
                "NBA estimate requires positive season, day and snapshot counts"
            )
        calls = args.seasons * args.active_days * args.snapshots_per_day
        progress.log(
            f"Assumptions only: {calls:,} requests / {calls * 30:,} credits; not an executable plan",
            "yellow",
        )
        show(
            {
                "kind": "assumptions_only",
                "league": league,
                "seasons": args.seasons,
                "active_days_per_season": args.active_days,
                "snapshots_per_day": args.snapshots_per_day,
                "calls": calls,
                "credits": calls * 30,
                "observed_games": 0,
                "applicable": False,
            }
        )
        return
    if command == "plan":
        now = datetime.now(timezone.utc)
        year = now.year if now.month >= 9 else now.year - 1
        start = args.from_season or ("2015-16" if league == "nba" else "2024")
        end = args.to_season or (
            f"{year}-{(year + 1) % 100:02}" if league == "nba" else str(year + 1)
        )
        progress.stage(f"Building {start} to {end} request plan")
        doc = seal_plan(
            datasets.plan(
                league,
                args.dataset.split(","),
                start,
                end,
                schedule=schedule,
                odds_policy=args.odds_policy,
                pilot_days=args.pilot_days,
            ),
            league,
            schedule,
        )
        progress.log(
            f"Plan {doc['id'][:12]}: {doc['calls']:,} requests / {doc['credits']:,} maximum credits; no requests sent",
            "bold cyan",
        )
        progress.log(
            f"Requests by dataset: {_dataset_counts(Counter(t['dataset'] for t in doc['tasks']))}"
        )
        for season, coverage in doc["coverage"]["seasons"].items():
            progress.log(
                f"{season}: {coverage['schedule_rows']:,} schedule rows, {coverage['exact_past_tips']:,} exact past tips"
            )
        if gaps := doc["coverage"]["missing"]:
            reasons = Counter(f"{g['dataset']}: {g['reason']}" for g in gaps)
            for reason, count in reasons.items():
                progress.log(
                    f"Coverage gap ({count} season selections): {reason}", "yellow"
                )
        if args.max_credits is not None and doc["credits"] > args.max_credits:
            raise ValueError(
                f"plan exceeds --max-credits ({args.max_credits:,}); no requests sent"
            )
        progress.stage("Writing sealed plan")
        _write_or_print(args.output, doc)
        if args.output:
            progress.log(f"Saved sealed plan → {args.output}", "green")
        return

    if command == "import-kaggle":
        from .ingestion import kaggle

        if league != "nba":
            raise ValueError("Kaggle v571 is an NBA source")
        if args.output and Path(args.output).exists():
            raise FileExistsError(args.output)
        if args.offline or args.apply:
            store = LocalStore(args.state) if args.offline else CloudflareStore()
            db = store.d1
        else:
            from .cloud import D1

            store, db = None, D1()
        _write_or_print(
            args.output,
            kaggle.import_snapshot(
                db,
                json.loads(Path(args.plan).read_bytes()),
                Path(args.source_dir),
                store=store if args.apply else None,
                progress=progress.stage,
            ),
        )
        return
    progress.stage(f"Opening {'local store' if args.offline else 'R2/D1 clients'}")
    store = LocalStore(args.state) if args.offline else CloudflareStore()
    runner = Ingestion(store)
    if command == "init":
        progress.stage("Applying ingestion metadata migrations")
        migrate(store.d1)
        show({"version": 1, "offline": args.offline})
        progress.log("Ingestion schema ready", "green")
    elif command == "quota":
        flag_values = (
            args.provider,
            args.period_start,
            args.period_end,
            args.allowance,
        )
        if any(value is not None for value in flag_values):
            if any(value is None for value in flag_values):
                raise ValueError(
                    "quota configuration requires provider, period start/end and allowance"
                )
            progress.stage(f"Recording {args.provider} quota period")
            runner.set_quota(
                args.provider,
                _epoch(args.period_start),
                _epoch(args.period_end),
                args.allowance,
            )
        progress.stage("Reading quota ledger")
        rows = runner.quota()
        show(rows)
        if not rows:
            progress.log("No provider quota periods configured", "yellow")
        for row in rows:
            start, end = (
                datetime.fromtimestamp(row[key], timezone.utc).isoformat()
                for key in ("starts", "ends")
            )
            progress.log(
                f"{row['provider']} · {start} → {end} · {row['remaining']:,}/{row['allowance']:,} credits left "
                f"({row['used']:,} used, {row['reserved']:,} reserved)"
            )
    elif command in {"apply", "sync"}:
        if command == "apply":
            progress.stage("Reading sealed plan")
            plan = json.loads(Path(args.plan).read_bytes())
            if plan.get("league") != league:
                raise ValueError("plan league must match --league (default NBA)")
        else:
            progress.stage("Planning current refresh")
            candidate = datasets.sync_plan(league, datetime.now(timezone.utc), schedule)
            if args.without_odds:
                candidate["tasks"] = [
                    task for task in candidate["tasks"] if task["dataset"] != "odds"
                ]
            plan = seal_plan(candidate, league, schedule)
        progress.log(
            f"Registering {plan['calls']:,} planned requests ({plan['credits']:,} credits maximum); "
            f"run caps: {args.max_calls:,} attempts / {args.max_credits:,} credits"
        )
        run = runner.apply(
            plan,
            max_calls=args.max_calls,
            max_credits=args.max_credits,
            approved=args.approve_budget or args.offline,
            progress=progress.stage,
        )
        progress.stage("Reading registered run")
        snapshot = runner.status(run)
        progress.log(
            f"Run registered: {run} · apply itself sends no provider requests", "green"
        )
        progress.log(progress.run(snapshot))
        show(snapshot)
    elif command in {"status", "resume"}:
        if command == "status":
            progress.stage("Reading run state")
            snapshot = runner.status(args.run)
        else:
            progress.stage(
                "Requeuing saved responses"
                if args.replay_failed
                else "Rechecking resumable tasks"
            )
            snapshot = runner.resume(args.run, replay_failed=args.replay_failed)
        progress.log(progress.run(snapshot))
        show(snapshot)
    elif command == "extend-calls":
        if league != "nba":
            raise ValueError(
                "call cap extension is only supported for zero-credit NBA runs"
            )
        progress.stage("Raising the zero-credit run call cap")
        snapshot = runner.extend_calls(args.run, args.max_calls)
        progress.log(
            f"New call cap: {snapshot['max_calls']:,} total attempts; prior attempts retained",
            "green",
        )
        progress.log(progress.run(snapshot))
        show(snapshot)
    elif command == "reconcile":
        progress.stage("Recording confirmed provider charge")
        runner.reconcile(args.task, charged=args.charged, retry=args.retry)
        show({"reconciled": args.task})
        progress.log("Reconciliation recorded", "green")
    elif command == "worker":
        _work(runner, args, progress)
    elif command == "manifest":
        manifest = pin(
            store, league, args.season, args.dataset, progress=progress.stage
        )
        progress.log(
            f"Pinned {manifest['partitions']:,} partitions · {manifest['manifest']}",
            "green",
        )
        progress.log(_dataset_counts(manifest["by_dataset"]))
        show(manifest)
    elif command == "catalog":
        progress.stage(f"Reading {args.season} dataset catalog")
        rows = manifests(store, league, args.season)
        progress.log(f"Catalog returned {len(rows):,} references (limit 100)")
        show(rows)
    else:
        cap = int(os.getenv("BALLBUDDY_CACHE_BYTES", str(2 * 1024**3)))
        cache = (
            VerifiedCache(Path(args.state) / "cache", cap=cap)
            if not args.offline
            else None
        )
        if command == "export-schedule":
            rows = export_schedule(
                store, league, args.season, cache, progress=progress.stage
            )
            progress.stage("Writing schedule export")
            _write_or_print(args.output, rows)
            tips = sum(bool(row.get("tip_utc")) for row in rows)
            finals = sum(row.get("status") == "final" for row in rows)
            progress.log(
                f"Exported {len(rows):,} games ({tips:,} with exact tips, {finals:,} final)"
                + (f" → {args.output}" if args.output else ""),
                "green" if rows else "yellow",
            )
        else:
            progress.stage(f"Auditing {args.season} catalog")
            report = audit(
                store,
                league,
                args.season,
                schedule=schedule,
                cache=cache,
                progress=progress.stage,
            )
            progress.log(
                f"{args.season}: {report['games']:,} indexed games ({report['final_games']:,} final); "
                f"{report['complete_requests']:,} archived requests"
            )
            progress.log(f"Rows by dataset: {_dataset_counts(report['rows'])}")
            progress.log(
                f"Gaps: {_dataset_counts({key: len(ids) for key, ids in report['gaps'].items()})}; "
                f"{len(report['retry_tasks']):,} pending or failed task records shown",
                "yellow"
                if any(report["gaps"].values()) or report["retry_tasks"]
                else None,
            )
            findings = {
                key: value
                for key, value in report["checks"].items()
                if value and key not in {"canonical_bytes", "raw_bytes", "odds_pregame"}
            }
            if findings:
                progress.log(f"Audit checks: {_dataset_counts(findings)}")
            if args.record:
                progress.stage("Storing audit and indexing it in metadata")
                report["audit_sha"] = record_audit(store, report, time.time())
                progress.log(f"Recorded audit · {report['audit_sha']}", "green")
            show(report)


def _work(runner, args, progress):
    stop = threading.Event()
    signals = {
        sig: signal.signal(sig, lambda *_: stop.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    fetch = _fixture(args.fixture) if args.fixture else None
    next_refresh, worked = 0, False
    show({"status": "worker_ready", "league": args.league, "offline": args.offline})
    progress.log(
        f"Watching {'run ' + args.run if args.run else 'all eligible runs'}", "cyan"
    )
    try:
        while not stop.is_set():
            if args.run and time.monotonic() >= next_refresh:
                progress.stage("Reading run progress and budget")
                snapshot = runner.status(args.run)
                if snapshot["league"] != args.league:
                    raise ValueError("run league must match --league")
                summary = progress.run(snapshot)
                next_refresh = time.monotonic() + 15
                worked = False
                if not (args.once or args.drain) and snapshot["status"] != "active":
                    state = snapshot["status"]
                    if state == "complete":
                        progress.log(f"Run complete · {summary}", "green")
                        return
                    hint = {
                        "preparing": "Reapply the same sealed plan and caps.",
                        "needs_reconciliation": "Verify provider charges, then reconcile unresolved tasks.",
                        "failed": "Inspect task errors with status and audit.",
                    }[state]
                    progress.log(f"{summary}. {hint}", "yellow")
                    raise SystemExit(1)
                if not progress.live:
                    progress.log(summary)
            progress.stage("Checking for eligible work")
            started = time.monotonic()
            result = runner.work(
                args.league, args.run, fetch=fetch, progress=progress.stage
            )
            if result:
                state = result["status"]
                worked |= state != "paused"
                details = progress.message
                if state == "complete":
                    details += f" · primary rows: {result['rows']:,} · partitions: {result['partitions']:,}"
                elif state in {"failed", "uncertain"}:
                    details += f" · task {result['fingerprint']}"
                progress.log(
                    f"{state.upper()} · {details} ({time.monotonic() - started:.1f}s)",
                    {
                        "complete": "green",
                        "failed": "red",
                        "uncertain": "yellow",
                        "paused": "yellow",
                    }.get(state),
                )
                show(result)
            if args.once or (args.drain and not result):
                progress.log(
                    "Worker stopped after one claim check"
                    if args.once
                    else "Drain stopped: no task can run now"
                )
                return
            if not result:
                if args.run and worked:
                    next_refresh = (
                        0  # Refresh once when the worker goes idle after processing.
                    )
                    continue
                progress.stage(
                    "Waiting: no task ready (retry delay, active lease, budget, or empty queue)"
                )
                stop.wait(2)
        progress.log(
            "Stop requested; worker exited after its current operation", "yellow"
        )
    finally:
        for sig, handler in signals.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
