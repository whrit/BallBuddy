"""Capability-aware cloud training dispatch with atomic queued-job cancellation."""

import argparse, json, os, pickle, time, socket, uuid, threading
from pathlib import Path
from .cloud import Store, work_once
from .data import Game, Event, read_jsonl
from .research import train, fit_live
from .walkforward import walkforward
from .models import cuda_available


def run_task(games, events, device, backend, regime):
    if regime == "pregame":
        return train(games, device, backend)
    if regime == "walkforward":
        return {
            "metrics": walkforward(games, device, backend),
            "league": games[0].league,
        }
    return fit_live(games, events, device, backend, regime)


def local(args):
    games = list(read_jsonl(args.dataset, Game))
    if not games or any(g.league != args.league for g in games):
        raise ValueError("dataset league mismatch")
    events = (
        {
            k: [Event(**e) for e in v]
            for k, v in json.loads(Path(args.events).read_text()).items()
        }
        if args.events
        else {}
    )
    return pickle.dumps(run_task(games, events, args.device, args.backend, args.regime))


def dispatch(args):
    if args.compute == "local":
        return local(args)
    try:
        store = Store()
        store.d1.init()
        dataset = store.put(Path(args.dataset).read_bytes(), "dataset", args.league)
        events = (
            store.put(Path(args.events).read_bytes(), "events", args.league)
            if args.events
            else None
        )
    except Exception:
        if args.compute == "remote":
            raise
        return local(args)
    # Once enqueue is attempted, never silently duplicate the job.
    job = store.d1.enqueue(
        args.league, args.backend, args.device, args.regime, dataset, events
    )
    return wait_for_job(store, job, args.compute, args.wait, lambda: local(args))


def wait_for_job(store, job, compute, wait, fallback, *, manifest=False):
    print("Cloud job:", job, flush=True)
    deadline = time.monotonic() + wait
    while True:
        row = store.d1.query("SELECT * FROM jobs WHERE id=?", (job,))[0]
        if row["status"] == "complete":
            data = store.get(row["model_sha"])
            return (data, json.loads(row["metrics"])) if manifest else data
        if row["status"] in ("failed", "cancelled"):
            if compute == "auto":
                return fallback()
            raise RuntimeError(row.get("error") or row["status"])
        if compute == "auto" and time.monotonic() > deadline:
            if store.d1.cancel_queued(job):
                return fallback()
            # Active remote lease: wait, never run duplicate local training.
        time.sleep(5)


def worker(store, once=False, poll=10):
    device = "cuda" if cuda_available() else "cpu"
    name = socket.gethostname() + "-" + uuid.uuid4().hex[:8]
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            try:
                store.d1.heartbeat(name, device)
            except Exception as e:
                print("heartbeat:", type(e).__name__, flush=True)
            stop.wait(15)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        while True:
            store.d1.heartbeat(name, device)
            try:
                print(
                    json.dumps(work_once(store, device=device), default=str), flush=True
                )
            except Exception as e:
                print("job error:", type(e).__name__, flush=True)
            if once:
                return
            time.sleep(max(5, poll))
    finally:
        stop.set()
        t.join(timeout=2)


def main():
    from .manifest_compute import TASKS, dispatch_manifest, predict_file

    p = argparse.ArgumentParser(prog="ballbuddy-compute")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", help="legacy games JSONL")
    inputs.add_argument("--manifest", help="SHA of a pinned v0.4 catalog manifest")
    inputs.add_argument("--predict", help="trusted v0.4 model file")
    p.add_argument("--events")
    p.add_argument("--league", choices=["nba", "ncaa"], default="nba")
    p.add_argument(
        "--backend",
        choices=["xgb", "catboost", "ensemble", "baseline"],
        default="ensemble",
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument(
        "--regime",
        choices=["pregame", "none", "hmm", "continuous", "walkforward"],
        default="pregame",
    )
    p.add_argument("--compute", choices=["auto", "remote", "local"], default="auto")
    p.add_argument("--wait", type=int, default=120)
    p.add_argument("--task", choices=TASKS, default="train")
    p.add_argument(
        "--state", help="explicit offline fixture store; requires --compute local"
    )
    p.add_argument(
        "--reconstructed",
        action="store_true",
        help="allow labeled reconstructed historical knowledge",
    )
    p.add_argument(
        "--as-of",
        help="upper bound on source knowledge time for feature build (ISO 8601 with offset)",
    )
    p.add_argument(
        "--output", help="optional local copy for manifest jobs; required for legacy"
    )
    p.add_argument("--features")
    p.add_argument("--game")
    p.add_argument("--cutoff")
    p.add_argument(
        "--variant",
        default="independent",
        choices=["independent", "informed", "bayesian", "score_clock", "no_hmm"],
    )
    p.add_argument("--spread", type=float, default=0)
    p.add_argument("--total", type=float)
    p.add_argument("--home-total", type=float)
    p.add_argument("--away-total", type=float)
    p.add_argument("--trust-model", action="store_true")
    a = p.parse_args()
    try:
        if a.predict:
            if not all((a.trust_model, a.features, a.game)):
                p.error("predict requires --trust-model, --game and --features")
            obj = predict_file(
                a.predict,
                a.features,
                a.game,
                cutoff=a.cutoff,
                variant=a.variant,
                spread=a.spread,
                total=a.total
                if a.total is not None
                else (220 if a.league == "nba" else 145),
                home_total=a.home_total,
                away_total=a.away_total,
            )
            print(json.dumps(obj, indent=2))
            return
        if a.manifest:
            if a.state and a.compute != "local":
                p.error("--state requires --compute local")
            if a.regime == "walkforward":
                a.regime, a.task = "pregame", "walkforward"
            if a.task == "live-train" and a.regime == "pregame":
                a.regime = "none"
            data, report = dispatch_manifest(a)
            print(json.dumps(report, indent=2))
        else:
            if not a.output or (
                a.regime not in ("pregame", "walkforward") and not a.events
            ):
                p.error(
                    "legacy training requires --output and live training also needs --events"
                )
            data = dispatch(a)
        if a.output:
            from .ingestion.storage import _atomic_write

            _atomic_write(Path(a.output), data)
    except ValueError as exc:
        p.error(str(exc))
    except Exception as exc:
        p.exit(1, f"{p.prog}: {type(exc).__name__}; consult the job catalog\n")


if __name__ == "__main__":
    main()
