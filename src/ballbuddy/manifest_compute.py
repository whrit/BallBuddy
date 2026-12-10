"""Feature, model and evaluation artifacts from a frozen v0.4 dataset manifest."""

import gzip
import json
import os
import pickle
import platform
import subprocess
import time
import tempfile
from collections import defaultdict
from itertools import chain
from pathlib import Path

from .ingestion.catalog import pinned, read_rows
from .ingestion.storage import CloudflareStore, LocalStore, encode, sha256
from .providers import utcnow

TASKS = (
    "feature-build",
    "train",
    "walkforward",
    "live-train",
    "calibration",
    "validation",
)
REGISTRY = """CREATE TABLE IF NOT EXISTS research_experiments (
    artifact_sha TEXT PRIMARY KEY, job_id TEXT, league TEXT NOT NULL, kind TEXT NOT NULL,
    manifest_sha TEXT NOT NULL, schema_sha TEXT NOT NULL, state TEXT NOT NULL,
    provenance TEXT NOT NULL, metrics TEXT NOT NULL, created_at TEXT NOT NULL)"""


def migrate_registry(db):
    from .cloud import SCHEMA

    for statement in SCHEMA:
        db.query(statement)
    db.query(REGISTRY)
    db.query(
        "CREATE INDEX IF NOT EXISTS research_league_created ON research_experiments(league,created_at)"
    )


def _identity():
    root = Path(__file__).resolve().parents[2]
    lock = Path(os.getenv("BALLBUDDY_LOCKFILE", str(root / "uv.lock")))
    commit = os.getenv("BALLBUDDY_CODE_COMMIT")
    if not commit and (root / "pyproject.toml").is_file():
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "commit": commit,
        "lock_sha": sha256(lock.read_bytes()) if lock.is_file() else None,
        "python": platform.python_version(),
    }


def build(store, spec):
    from .intelligence import build_features

    refs = pinned(store, spec["manifest"], spec["league"])
    by_dataset = defaultdict(list)
    for ref in refs:
        by_dataset[ref["dataset"]].append(ref)

    # Some revisions share exactly the same content. Preserve distinct observations, not repeated references.
    def rows(group):
        seen = set()
        for ref in group:
            if ref["sha"] not in seen:
                seen.add(ref["sha"])
                yield from read_rows(store, ref)

    sources = {k: rows(v) for k, v in by_dataset.items()}
    sources["players"] = chain(sources.get("players", ()), sources.pop("boxscores", ()))
    advanced_teams = (
        row for row in sources.pop("advanced", ()) if row["player_id"] is None
    )
    sources["teams"] = chain(sources.get("teams", ()), advanced_teams)
    return build_features(
        sources,
        spec["league"],
        regime=spec["regime"],
        reconstructed=spec["reconstructed"],
        as_of=spec.get("as_of"),
    )


def _walkforward(features, league, device, backend, regime):
    from .intelligence import train_features

    dates = sorted(
        {row["date"] for row in features["rows"] if row.get("target") is not None}
    )
    if len(dates) < 30:
        raise ValueError("walk-forward evaluation requires at least 30 game dates")
    reports = []
    for end in (len(dates) * 2 // 3, len(dates) * 5 // 6, len(dates)):
        rows = [row for row in features["rows"] if row["date"] <= dates[end - 1]]
        result = train_features(
            {**features, "rows": rows}, league, device, backend, regime
        )
        reports.append({"through": dates[end - 1], "metrics": result["metrics"]})
    return {"folds": reports}


def _publish_native(store, bundle):
    """Store portable individual trees beside the trusted distribution bundle."""
    refs = []
    for variant, entry in bundle["models"].items():
        model = entry["model"]
        if model is None:
            continue
        for member, score in enumerate(getattr(model, "members", (model,))):
            for target, tree in enumerate(score.models):
                if tree.__class__.__module__.startswith("xgboost"):
                    tree.set_params(device="cpu")
                    blob, fmt = (
                        bytes(tree.get_booster().save_raw(raw_format="ubj")),
                        "ubj",
                    )
                elif tree.__class__.__module__.startswith("catboost"):
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "tree.cbm"
                        tree.save_model(str(path), format="cbm")
                        blob, fmt = path.read_bytes(), "cbm"
                else:
                    continue
                checksum = sha256(blob)
                key = f"research/native/{checksum}.{fmt}"
                store.put(key, blob)
                refs.append(
                    dict(
                        variant=variant,
                        member=member,
                        target=target,
                        sha=checksum,
                        format=fmt,
                        key=key,
                    )
                )
    return refs


def run(store, spec, device, *, job_id=None):
    from .intelligence import train_features

    if spec["task"] not in TASKS or spec["league"] not in {"nba", "ncaa"}:
        raise ValueError("invalid manifest task")
    started = time.monotonic()
    features = build(store, spec)
    schema = sha256(encode(features["feature_schema"]))
    task = spec["task"]
    bundle = None
    if task == "feature-build":
        kind, metrics = "features", {"rows": len(features["rows"])}
    elif task == "walkforward":
        kind, metrics = (
            "validation",
            _walkforward(
                features, spec["league"], device, spec["backend"], spec["regime"]
            ),
        )
    else:
        bundle = train_features(
            features, spec["league"], device, spec["backend"], spec["regime"]
        )
        metrics = bundle["metrics"]
        kind = "model" if task in {"train", "live-train"} else task
    provenance = {
        **_identity(),
        "config": spec,
        "feature_schema_sha": schema,
        "version": "0.4",
        "seeds": [12, 42],
        "duration_seconds": round(time.monotonic() - started, 3),
        "worker_device": device,
        "first_cutoff": min((row["cutoff"] for row in features["rows"]), default=None),
        "last_cutoff": max((row["cutoff"] for row in features["rows"]), default=None),
        "job_id": job_id,
    }
    if bundle is not None and kind == "model":
        provenance["native_trees"] = _publish_native(store, bundle)
        bundle["provenance"] = provenance
        data = pickle.dumps(bundle)
        suffix = "pkl"
    elif kind == "features":
        features["provenance"] = provenance
        data = gzip.compress(encode(features), mtime=0)
        suffix = "json.gz"
    else:
        data = encode({"metrics": metrics, "provenance": provenance})
        suffix = "json"
    checksum = sha256(data)
    store.put(f"research/{kind}/{checksum}.{suffix}", data)
    store.d1.query(
        """INSERT OR IGNORE INTO research_experiments VALUES (?,?,?,?,?,?,'candidate',?,?,?)""",
        (
            checksum,
            job_id,
            spec["league"],
            kind,
            spec["manifest"],
            schema,
            encode(provenance).decode(),
            encode(metrics).decode(),
            utcnow(),
        ),
    )
    return data, {
        "artifact": checksum,
        "kind": kind,
        "metrics": metrics,
        "provenance": provenance,
    }


def approve(store, league, checksum):
    result = store.d1.query(
        """UPDATE research_experiments SET state='approved' WHERE artifact_sha=? AND league=?
        AND kind='model' AND (job_id IS NULL OR EXISTS (SELECT 1 FROM jobs j WHERE j.id=job_id AND j.status='complete'))
        RETURNING artifact_sha,state""",
        (checksum, league),
    )
    if not result:
        raise ValueError("completed model candidate not found for this league")
    return result[0]


def predict_file(
    model_path, feature_path, game, *, cutoff=None, variant="independent", **lines
):
    from .intelligence import predict

    bundle = pickle.loads(Path(model_path).read_bytes())
    data = Path(feature_path).read_bytes()
    features = json.loads(
        gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
    )
    if cutoff:
        from datetime import datetime

        target = datetime.fromisoformat(cutoff)
        if target.tzinfo is None:
            raise ValueError("prediction cutoff must be timezone-aware")
        features["rows"] = [
            row
            for row in features["rows"]
            if datetime.fromisoformat(row["cutoff"]) <= target
        ]
    return predict(bundle, features, game_id=game, variant=variant, **lines)


def dispatch_manifest(args):
    from .cloud import Store
    from .compute import wait_for_job

    spec = {
        "league": args.league,
        "manifest": args.manifest,
        "task": args.task,
        "backend": args.backend,
        "regime": args.regime,
        "reconstructed": args.reconstructed,
        "as_of": args.as_of,
    }
    if args.state:
        store = LocalStore(args.state)
        migrate_registry(store.d1)
        return run(store, spec, args.device)
    legacy = Store()
    if args.compute == "local":
        store = CloudflareStore(r2=legacy.r2, d1=legacy.d1)
        migrate_registry(store.d1)
        return run(store, spec, args.device)
    legacy.d1.init()
    migrate_registry(legacy.d1)
    pinned(CloudflareStore(r2=legacy.r2, d1=legacy.d1), args.manifest, args.league)
    sha = legacy.put(encode(spec), "manifest-task-v04", args.league)
    task_device = "cpu" if args.task == "feature-build" else args.device
    job = legacy.d1.enqueue(args.league, args.backend, task_device, args.regime, sha)

    def fallback():
        return run(CloudflareStore(r2=legacy.r2, d1=legacy.d1), spec, "cpu")

    return wait_for_job(legacy, job, args.compute, args.wait, fallback, manifest=True)


def run_remote(legacy, job, device):
    spec = json.loads(legacy.get(job["dataset_sha"]))
    if (
        spec["league"] != job["league"]
        or spec["backend"] != job["backend"]
        or spec["regime"] != job["regime"]
    ):
        raise ValueError("job and manifest request differ")
    store = CloudflareStore(r2=legacy.r2, d1=legacy.d1)
    data, report = run(store, spec, device, job_id=job["id"])
    checksum, kind = report["artifact"], report["kind"]
    suffix = "pkl" if kind == "model" else "json.gz" if kind == "features" else "json"
    legacy.d1.register(
        checksum,
        f"{legacy.r2.prefix}/research/{kind}/{checksum}.{suffix}",
        "v04-" + kind,
        job["league"],
        len(data),
    )
    return checksum, report


def research_artifact(store, checksum):
    rows = store.d1.query(
        """SELECT kind FROM research_experiments e WHERE artifact_sha=?
        AND (job_id IS NULL OR EXISTS (SELECT 1 FROM jobs j WHERE j.id=e.job_id AND j.status='complete'))""",
        (checksum,),
    )
    if not rows:
        raise ValueError("published research artifact not found")
    kind = rows[0]["kind"]
    suffix = "pkl" if kind == "model" else "json.gz" if kind == "features" else "json"
    data = store.get(f"research/{kind}/{checksum}.{suffix}", checksum)
    if data is None:
        raise IOError("published research artifact is missing")
    return data
