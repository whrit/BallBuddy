"""R2 immutable content-addressed storage and D1 job catalog.
Cloud compute runs Python on a remote worker, using R2 as the source of truth.
"""

import os, hashlib, json, time, uuid, pickle, tempfile, threading
from pathlib import Path
from datetime import datetime, timezone
import httpx
from .providers import required, utcnow
from .data import Game, Event, read_jsonl
from .research import train, fit_live

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, device TEXT NOT NULL, seen INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS artifacts (sha TEXT PRIMARY KEY, object_key TEXT NOT NULL, kind TEXT NOT NULL, league TEXT, size INTEGER, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, league TEXT NOT NULL, backend TEXT NOT NULL, device TEXT NOT NULL, regime TEXT NOT NULL, dataset_sha TEXT NOT NULL, events_sha TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL, lease_until INTEGER, lease_token TEXT, model_sha TEXT, metrics TEXT, error TEXT)""",
    """CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status,created_at)""",
    """CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, league TEXT, game_id TEXT, created_at TEXT, model_sha TEXT, payload TEXT)""",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class D1:
    def __init__(self):
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{required('CF_ACCOUNT_ID')}/d1/database/{required('CF_D1_DATABASE_ID')}/query"
        self.client = httpx.Client(
            headers={"Authorization": "Bearer " + required("CF_D1_TOKEN")}, timeout=30
        )

    def query(self, sql, params=()):
        r = self.client.post(self.url, json={"sql": sql, "params": list(params)})
        r.raise_for_status()
        d = r.json()
        if not d.get("success") or not d["result"][0].get("success"):
            raise RuntimeError("D1 query failed")
        return d["result"][0].get("results", [])

    def init(self):
        for s in SCHEMA:
            self.query(s)

    def register(self, sha, key, kind, league, size):
        self.query(
            "INSERT OR IGNORE INTO artifacts VALUES (?,?,?,?,?,?)",
            (sha, key, kind, league, size, utcnow()),
        )

    def artifact(self, sha):
        rows = self.query("SELECT * FROM artifacts WHERE sha=?", (sha,))
        if not rows:
            raise KeyError(sha)
        return rows[0]

    def enqueue(self, league, backend, device, regime, dataset, events=None):
        if (
            league not in ("nba", "ncaa")
            or backend not in ("xgb", "catboost", "ensemble", "baseline")
            or device not in ("auto", "cpu", "cuda")
            or regime not in ("pregame", "none", "hmm", "continuous", "walkforward")
        ):
            raise ValueError("invalid job")
        job = uuid.uuid4().hex
        self.query(
            "INSERT INTO jobs(id,league,backend,device,regime,dataset_sha,events_sha,status,created_at) VALUES (?,?,?,?,?,?,?,'queued',?)",
            (job, league, backend, device, regime, dataset, events, utcnow()),
        )
        return job

    def heartbeat(self, id, device):
        self.query(
            "INSERT INTO workers VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET device=excluded.device,seen=excluded.seen",
            (id, device, int(time.time())),
        )

    def cancel_queued(self, id):
        return bool(
            self.query(
                "UPDATE jobs SET status='cancelled' WHERE id=? AND (status='queued' OR (status='running' AND lease_until<?)) RETURNING id",
                (id, int(time.time())),
            )
        )

    def claim(self, lease=120, device="cpu"):
        now = int(time.time())
        token = uuid.uuid4().hex
        # CPU workers defer auto/cuda work while a CUDA worker is healthy.
        rows = self.query(
            "UPDATE jobs SET status='running',lease_until=?,lease_token=? WHERE id=(SELECT id FROM jobs WHERE (status='queued' OR (status='running' AND lease_until<?)) AND (?='cuda' OR device='cpu' OR NOT EXISTS (SELECT 1 FROM workers WHERE device='cuda' AND seen>?)) ORDER BY created_at LIMIT 1) RETURNING *",
            (now + lease, token, now, device, now - 60),
        )
        return rows[0] if rows else None

    def renew(self, job, lease=120):
        return bool(
            self.query(
                "UPDATE jobs SET lease_until=? WHERE id=? AND lease_token=? AND status='running' AND lease_until>=? RETURNING id",
                (
                    int(time.time()) + lease,
                    job["id"],
                    job["lease_token"],
                    int(time.time()),
                ),
            )
        )

    def finish(self, job, sha=None, metrics=None, error=None):
        status = "failed" if error else "complete"
        rows = self.query(
            "UPDATE jobs SET status=?,model_sha=?,metrics=?,error=?,lease_until=NULL WHERE id=? AND lease_token=? AND status='running' AND lease_until>=? RETURNING id",
            (
                status,
                sha,
                json.dumps(metrics) if metrics is not None else None,
                error,
                job["id"],
                job["lease_token"],
                int(time.time()),
            ),
        )
        if not rows:
            raise RuntimeError("job lease lost; artifact retained but not promoted")


class R2:
    def __init__(self):
        import boto3

        self.bucket = required("R2_BUCKET")
        self.prefix = os.getenv("R2_PREFIX", "ballbuddy").strip("/")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{required('CF_ACCOUNT_ID')}.r2.cloudflarestorage.com",
            aws_access_key_id=required("R2_ACCESS_KEY_ID"),
            aws_secret_access_key=required("R2_SECRET_ACCESS_KEY"),
            region_name="auto",
        )

    def put(self, data, kind, league=None):
        sha = digest(data)
        key = f"{self.prefix}/{kind}/{sha[:2]}/{sha}"
        from botocore.exceptions import ClientError

        try:
            self.s3.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                Metadata={"sha256": sha},
                IfNoneMatch="*",
            )
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise
        self.get(key, sha)
        return sha, key

    def get(self, key, sha):
        with self.s3.get_object(Bucket=self.bucket, Key=key)["Body"] as body:
            data = body.read()
        if digest(data) != sha:
            raise RuntimeError("R2 checksum mismatch")
        return data


class Store:
    def __init__(self, r2=None, d1=None):
        self.r2 = r2 or R2()
        self.d1 = d1 or D1()

    def put(self, data, kind, league=None):
        sha, key = self.r2.put(data, kind, league)
        self.d1.register(sha, key, kind, league, len(data))
        return sha

    def get(self, sha):
        a = self.d1.artifact(sha)
        return self.r2.get(a["object_key"], sha)

    def archive(self, root):
        # Closed immutable files or explicit operator snapshots; never remove originals.
        results = []
        for p in sorted(Path(root).rglob("*.jsonl")):
            data = p.read_bytes()
            if not data:
                continue
            sha = self.put(data, "raw-jsonl")
            results.append({"path": str(p), "sha": sha})
        return results


def work_once(store, device="cpu"):
    job = store.d1.claim(device=device)
    if not job:
        return None
    stop = threading.Event()

    def renew():
        while not stop.wait(30):
            try:
                if not store.d1.renew(job):
                    return
            except Exception:
                return

    t = threading.Thread(target=renew, daemon=True)
    t.start()
    try:
        actual = "cpu" if job["device"] == "cpu" or device == "cpu" else "cuda"
        if store.d1.artifact(job["dataset_sha"])["kind"] == "manifest-task-v04":
            from .manifest_compute import run_remote

            sha, report = run_remote(store, job, actual)
            store.d1.finish(job, sha, report)
            return {"job": job["id"], **report}
        games = [
            Game(**json.loads(line))
            for line in store.get(job["dataset_sha"]).splitlines()
        ]
        if not games or any(g.league != job["league"] for g in games):
            raise ValueError("dataset league mismatch")
        from .compute import run_task

        ev = json.loads(store.get(job["events_sha"])) if job["events_sha"] else {}
        bundle = run_task(
            games,
            {k: [Event(**x) for x in v] for k, v in ev.items()},
            actual,
            job["backend"],
            job["regime"],
        )
        bundle["provenance"] = {
            "job": job["id"],
            "dataset_sha": job["dataset_sha"],
            "events_sha": job["events_sha"],
            "created_at": utcnow(),
        }
        sha = store.put(pickle.dumps(bundle), "model", job["league"])
        if not store.d1.renew(job):
            raise RuntimeError("lease lost")
        store.d1.finish(job, sha, bundle["metrics"])
        return {"job": job["id"], "model_sha": sha, "metrics": bundle["metrics"]}
    except Exception as e:
        store.d1.finish(job, error=type(e).__name__)
        raise
    finally:
        stop.set()
        t.join(timeout=2)


def parquet_bytes(rows):
    import pyarrow as pa, pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()
