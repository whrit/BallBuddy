"""Resumable ingestion: leases fence D1 writes; R2 receives the response before normalization."""

import gzip
import json
import random
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache

from .storage import encode, sha256

SCHEMA_VERSION = 1
MAX_ATTEMPTS = 4
MAX_BATCH = 64

MIGRATION = (
    "CREATE TABLE IF NOT EXISTS ingestion_schema (version INTEGER PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS ingestion_runs (
        id TEXT PRIMARY KEY, league TEXT NOT NULL, status TEXT NOT NULL, max_calls INTEGER NOT NULL,
        max_credits INTEGER NOT NULL, schedule_sha TEXT NOT NULL, created_at INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS ingestion_tasks (
        fingerprint TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES ingestion_runs(id),
        provider TEXT NOT NULL, league TEXT NOT NULL, dataset TEXT NOT NULL, season TEXT NOT NULL,
        request TEXT NOT NULL, credits INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
        lease_token TEXT, lease_until INTEGER, ready_at INTEGER NOT NULL DEFAULT 0,
        raw_sha TEXT, raw_key TEXT, raw_bytes INTEGER, observed_at TEXT, manifests TEXT, error_code TEXT)""",
    "CREATE INDEX IF NOT EXISTS ingestion_ready ON ingestion_tasks(status,ready_at,league,run_id)",
    "CREATE INDEX IF NOT EXISTS ingestion_partitions ON ingestion_tasks(league,dataset,season,status)",
    """CREATE TABLE IF NOT EXISTS ingestion_members (
        run_id TEXT REFERENCES ingestion_runs(id), fingerprint TEXT REFERENCES ingestion_tasks(fingerprint),
        PRIMARY KEY (run_id,fingerprint))""",
    """CREATE TABLE IF NOT EXISTS ingestion_quota (
        provider TEXT, starts INTEGER, ends INTEGER NOT NULL, allowance INTEGER NOT NULL,
        PRIMARY KEY(provider,starts))""",
    """CREATE TABLE IF NOT EXISTS request_receipts (
        id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL REFERENCES ingestion_tasks(fingerprint),
        run_id TEXT NOT NULL REFERENCES ingestion_runs(id), provider TEXT NOT NULL,
        period INTEGER, sent_at INTEGER NOT NULL, worst INTEGER NOT NULL, cost INTEGER,
        state TEXT NOT NULL DEFAULT 'reserved', http_status INTEGER, headers TEXT, observed_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS receipts_task ON request_receipts(fingerprint,sent_at)",
    "CREATE INDEX IF NOT EXISTS receipts_run ON request_receipts(run_id)",
    "CREATE INDEX IF NOT EXISTS receipts_period ON request_receipts(provider,period,sent_at)",
    """CREATE VIEW IF NOT EXISTS quota_ledger AS
       SELECT q.provider,q.starts,q.ends,q.allowance,
              COALESCE(SUM(CASE WHEN r.cost IS NULL THEN r.worst ELSE 0 END),0) AS reserved,
              COALESCE(SUM(r.cost),0) AS used
       FROM ingestion_quota q LEFT JOIN request_receipts r ON r.provider=q.provider AND r.period=q.starts
       GROUP BY q.provider,q.starts""",
    """CREATE VIEW IF NOT EXISTS dataset_manifests AS
       SELECT t.fingerprint || ':' || m.key AS id,t.fingerprint,t.league,
              COALESCE(json_extract(m.value,'$.dataset'),t.dataset) AS dataset,t.season,t.provider,
              1 AS schema_version,t.observed_at AS revision,t.raw_sha,t.raw_key,t.raw_bytes,
              COALESCE(json_extract(m.value,'$.partition'),m.key) AS partition,json_extract(m.value,'$.key') AS object_key,
              json_extract(m.value,'$.sha') AS sha,json_extract(m.value,'$.rows') AS rows,
              json_extract(m.value,'$.bytes') AS bytes,json_extract(m.value,'$.min_event') AS min_event,
              json_extract(m.value,'$.max_event') AS max_event,
              json_extract(m.value,'$.min_known') AS min_known,json_extract(m.value,'$.max_known') AS max_known
       FROM ingestion_tasks t, json_each(t.manifests) m WHERE t.status='complete'""",
    """CREATE VIEW IF NOT EXISTS dataset_watermarks AS SELECT dataset,league,season,provider,
       COUNT(*) AS partitions,SUM(rows) AS rows,MAX(revision) AS latest_receipt,
       MIN(min_event) AS first_event,MAX(max_event) AS last_event,MAX(max_known) AS last_known
       FROM dataset_manifests GROUP BY dataset,league,season,provider""",
    """CREATE VIEW IF NOT EXISTS ingestion_run_progress AS
       SELECT r.id,r.league,r.max_calls,r.max_credits,r.schedule_sha,r.created_at,
              CASE WHEN r.status='preparing' THEN r.status
                   WHEN SUM(t.status IN ('running','queued'))>0 THEN 'active'
                   WHEN SUM(t.status='uncertain')>0 THEN 'needs_reconciliation'
                   WHEN SUM(t.status='failed')>0 THEN 'failed'
                   ELSE 'complete' END AS status
       FROM ingestion_runs r LEFT JOIN ingestion_members m ON m.run_id=r.id
       LEFT JOIN ingestion_tasks t USING(fingerprint) GROUP BY r.id""",
    """CREATE TABLE IF NOT EXISTS ingestion_audits (
        id TEXT PRIMARY KEY, league TEXT NOT NULL, season TEXT NOT NULL, created_at TEXT NOT NULL, report_sha TEXT NOT NULL)""",
    "INSERT OR IGNORE INTO ingestion_schema VALUES (1)",
)


def migrate_market(db):
    db.query("""CREATE TABLE IF NOT EXISTS market_captures (
        sha TEXT PRIMARY KEY,object_key TEXT NOT NULL,first_at TEXT NOT NULL,last_at TEXT NOT NULL,
        records INTEGER NOT NULL, bytes INTEGER NOT NULL)""")


def migrate(db):
    for sql in MIGRATION:
        db.query(sql)
    migrate_market(db)


def instant(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(
        timespec="microseconds"
    )


def _partition_date(value, fallback="season"):
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"season|\d{4}-\d\d-\d\d", value)
        else fallback
    )


def fingerprint(task):
    # Cost and where a caller plans to partition a response are not request parameters.
    fields = ("provider", "league", "dataset", "endpoint", "params")
    material = {key: task[key] for key in fields}
    if task.get("vintage") is not None:
        material["vintage"] = task["vintage"]
    return sha256(encode({"schema": SCHEMA_VERSION, **material}))


def validate_task(task, league):
    provider, dataset, endpoint, params, credits = (
        task[k] for k in ("provider", "dataset", "endpoint", "params", "credits")
    )
    if dataset == "injuries" or endpoint == "official-injury-report":
        raise ValueError("injury report ingestion is disabled")
    if (
        task["league"] != league
        or provider not in {"nba", "cbbd", "odds", "kalshi"}
        or (provider == "cbbd" and league != "ncaa")
        or (provider == "nba" and league != "nba")
    ):
        raise ValueError("invalid task provider or league")
    if (
        not re.fullmatch(r"[a-z_][a-z0-9_]*", dataset)
        or not re.fullmatch(r"\d{4}(?:-\d\d)?", task["season"])
        or not re.fullmatch(r"/?[A-Za-z0-9_/-]+(?:\.json)?", endpoint)
        or "//" in endpoint
    ):
        raise ValueError("invalid dataset, season or endpoint")
    if not isinstance(params, dict) or any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key)
        or any(
            secret in key.casefold().replace("_", "")
            for secret in (
                "apikey",
                "token",
                "secret",
                "authorization",
                "password",
                "credential",
            )
        )
        or not isinstance(value, (str, int, float, bool, type(None)))
        for key, value in params.items()
    ):
        raise ValueError("invalid request filters")
    if provider == "odds":
        if (
            params.get("regions") != "us"
            or "bookmakers" in params
            or params.get("markets") != "h2h,spreads,totals"
        ):
            raise ValueError("only the budgeted US featured-odds request is supported")
        minimum = 30 if "historical/" in endpoint else 3
    else:
        minimum = 1 if provider == "cbbd" else 0
    if type(credits) is not int or credits < minimum:
        raise ValueError("task credit estimate understates documented cost")


def seal_plan(plan, league, schedule=()):
    if league not in {"nba", "ncaa"}:
        raise ValueError("invalid league")
    tasks = {}
    for task in plan["tasks"]:
        validate_task(task, league)
        key = fingerprint(task)
        tasks.setdefault(key, {**task, "fingerprint": key})
    doc = {
        **plan,
        "version": SCHEMA_VERSION,
        "league": league,
        "schedule": list(schedule),
        "tasks": [tasks[key] for key in sorted(tasks)],
        "calls": len(tasks),
        "credits": sum(task["credits"] for task in tasks.values()),
    }
    doc.pop("id", None)
    return {**doc, "id": sha256(encode(doc))}


class Ingestion:
    def __init__(self, store, *, now=time.time):
        self.store, self.query, self.now = store, store.d1.query, now

    def set_quota(self, provider, starts, ends, allowance):
        if provider not in {"odds", "cbbd"} or starts >= ends or allowance < 0:
            raise ValueError("invalid quota period")
        self.query(
            """INSERT OR IGNORE INTO ingestion_quota
            SELECT ?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM ingestion_quota
            WHERE provider=? AND starts<? AND ends>?)""",
            (provider, starts, ends, allowance, provider, ends, starts),
        )
        rows = self.query(
            "SELECT ends,allowance FROM ingestion_quota WHERE provider=? AND starts=?",
            (provider, starts),
        )
        if rows != [{"ends": ends, "allowance": allowance}]:
            raise ValueError(
                "quota period overlaps another policy; existing allowances are immutable"
            )

    def quota(self):
        return self.query("""SELECT *,allowance-used-reserved AS remaining FROM quota_ledger
                             ORDER BY starts DESC, provider LIMIT 100""")

    def _register(self, run, tasks, progress=None):
        for start in range(0, len(tasks), MAX_BATCH):
            if progress:
                progress(
                    f"D1: registering tasks {start + 1:,}–{min(start + MAX_BATCH, len(tasks)):,} of {len(tasks):,}"
                )
            batch = [
                dict(task, fingerprint=fingerprint(task))
                for task in tasks[start : start + MAX_BATCH]
            ]
            self.query(
                """INSERT OR IGNORE INTO ingestion_tasks
               (fingerprint,run_id,provider,league,dataset,season,request,credits)
               SELECT json_extract(value,'$.fingerprint'),?,json_extract(value,'$.provider'),
                      json_extract(value,'$.league'), json_extract(value,'$.dataset'),json_extract(value,'$.season'),
                      value,json_extract(value,'$.credits') FROM json_each(?)""",
                (run, encode(batch).decode()),
            )
            self.query(
                """INSERT OR IGNORE INTO ingestion_members SELECT ?,value FROM json_each(?)""",
                (run, encode([t["fingerprint"] for t in batch]).decode()),
            )

    def apply(self, plan, *, max_calls, max_credits, approved=False, progress=None):
        if progress:
            progress("Validating sealed plan and approved caps")
        copy = seal_plan(plan, plan["league"], plan["schedule"])
        if copy != plan or not plan["tasks"]:
            raise ValueError("plan changed or contains no requests; regenerate it")
        if max_calls < plan["calls"] or max_credits < plan["credits"]:
            raise ValueError("plan exceeds the approved run cap")
        if plan["credits"] and not approved:
            raise ValueError("metered plan requires explicit budget approval")
        schedule = encode(plan["schedule"])
        schedule_sha = sha256(schedule)
        if progress:
            progress("Storing and verifying the pinned schedule")
        self.store.put(f"schedules/{schedule_sha}.json", schedule)
        run, now = plan["id"], int(self.now())
        if progress:
            progress("D1: opening run and checking registered caps")
        self.query(
            "INSERT OR IGNORE INTO ingestion_runs VALUES (?,?,'preparing',?,?,?,?)",
            (run, plan["league"], max_calls, max_credits, schedule_sha, now),
        )
        stored = self.query(
            "SELECT max_calls,max_credits FROM ingestion_runs WHERE id=?", (run,)
        )[0]
        if stored != {"max_calls": max_calls, "max_credits": max_credits}:
            raise ValueError("run is already registered with different caps")
        self._register(run, plan["tasks"], progress)
        if progress:
            progress("D1: activating run")
        self.query(
            "UPDATE ingestion_runs SET status='active' WHERE id=? AND status='preparing'",
            (run,),
        )
        return run

    def extend_calls(self, run, max_calls):
        """Raise the call cap of a zero-credit NBA run without changing its ledger."""
        rows = self.query(
            """UPDATE ingestion_runs SET max_calls=?
            WHERE id=? AND league='nba' AND status='active' AND max_credits=0 AND max_calls<?
            AND EXISTS (SELECT 1 FROM ingestion_tasks WHERE run_id=ingestion_runs.id
                        AND status IN ('queued','running')) RETURNING id""",
            (max_calls, run, max_calls),
        )
        if not rows:
            raise ValueError(
                "need an active zero-credit NBA run with pending owned tasks and a higher call cap"
            )
        return self.status(run)

    def status(self, run):
        rows = self.query("SELECT * FROM ingestion_run_progress WHERE id=?", (run,))
        if not rows:
            raise ValueError("ingestion run not found")
        return {
            **rows[0],
            "tasks": self.query(
                """SELECT t.provider,t.dataset,t.status,t.error_code,count(*) AS tasks
            FROM ingestion_members m JOIN ingestion_tasks t USING(fingerprint) WHERE m.run_id=?
            GROUP BY t.provider,t.dataset,t.status,t.error_code""",
                (run,),
            ),
            "spend": self.query(
                """SELECT count(*) AS calls,COALESCE(SUM(cost),0) AS used,
            COALESCE(SUM(CASE WHEN cost IS NULL THEN worst ELSE 0 END),0) AS reserved
            FROM request_receipts WHERE run_id=?""",
                (run,),
            )[0],
        }

    def claim(self, league, run=None, lease=120):
        now = int(self.now())
        rows = self.query(
            """UPDATE ingestion_tasks SET status='running',lease_token=?,lease_until=?
            WHERE fingerprint=(SELECT t.fingerprint FROM ingestion_tasks t JOIN ingestion_runs r ON r.id=t.run_id
            WHERE t.league=? AND r.status='active' AND (t.status='queued' AND t.ready_at<=?
                OR t.status='running' AND t.lease_until<=?)
              AND (? IS NULL OR EXISTS (SELECT 1 FROM ingestion_members m WHERE m.run_id=? AND m.fingerprint=t.fingerprint))
             ORDER BY t.ready_at,t.fingerprint LIMIT 1) RETURNING *""",
            (uuid.uuid4().hex, now + lease, league, now, now, run, run),
        )
        return rows[0] if rows else None

    def renew(self, job, lease=120):
        now = int(self.now())
        return bool(
            self.query(
                """UPDATE ingestion_tasks SET lease_until=?
            WHERE fingerprint=? AND lease_token=? AND status='running' AND lease_until>? RETURNING fingerprint""",
                (now + lease, job["fingerprint"], job["lease_token"], now),
            )
        )

    def _transition(
        self, job, status, *, error=None, delay=0, raw=None, manifests=None
    ):
        now = int(self.now())
        raw_sha, raw_key, raw_bytes, observed = raw or (None, None, None, None)
        rows = self.query(
            """UPDATE ingestion_tasks SET status=?,error_code=?,ready_at=?,lease_token=NULL,lease_until=NULL,
            raw_sha=COALESCE(?,raw_sha),raw_key=COALESCE(?,raw_key),raw_bytes=COALESCE(?,raw_bytes),
            observed_at=COALESCE(?,observed_at),manifests=?
            WHERE fingerprint=? AND lease_token=? AND status='running' AND lease_until>? RETURNING fingerprint""",
            (
                status,
                error,
                now + delay,
                raw_sha,
                raw_key,
                raw_bytes,
                observed,
                encode(manifests).decode() if manifests is not None else None,
                job["fingerprint"],
                job["lease_token"],
                now,
            ),
        )
        if not rows:
            raise RuntimeError("ingestion lease lost")

    def _reserve(self, job):
        now = int(self.now())
        # Binding the reservation, budget accounting and provider serialization in one statement prevents overspend races.
        rows = self.query(
            """INSERT INTO request_receipts(id,fingerprint,run_id,provider,period,sent_at,worst)
             SELECT ?,t.fingerprint,t.run_id,t.provider,q.starts,?,t.credits
             FROM ingestion_tasks t JOIN ingestion_runs r ON r.id=t.run_id
             LEFT JOIN quota_ledger q ON q.provider=t.provider AND q.starts<=? AND q.ends>?
             WHERE t.fingerprint=? AND t.lease_token=? AND t.lease_until>? AND t.status='running'
               AND (SELECT COUNT(*) FROM request_receipts a WHERE a.run_id=r.id)<r.max_calls
               AND t.credits+(SELECT COALESCE(SUM(COALESCE(cost,worst)),0) FROM request_receipts a
                              WHERE a.run_id=r.id)<=r.max_credits
               AND (t.credits=0 OR (q.allowance-q.used-q.reserved>=t.credits AND t.credits<=COALESCE((
                   SELECT CAST(COALESCE(json_extract(a.headers,'$.x-requests-remaining'),
                                        json_extract(a.headers,'$.x-calllimit-remaining')) AS INTEGER) -
                          (SELECT COALESCE(SUM(COALESCE(b.cost,b.worst)),0) FROM request_receipts b
                           WHERE b.provider=a.provider AND b.period=a.period AND b.sent_at>a.sent_at)
                   FROM request_receipts a WHERE a.provider=t.provider AND a.period=q.starts
                   AND COALESCE(json_extract(a.headers,'$.x-requests-remaining'),
                                json_extract(a.headers,'$.x-calllimit-remaining')) IS NOT NULL
                   ORDER BY a.sent_at DESC LIMIT 1),t.credits)))
               AND NOT EXISTS (SELECT 1 FROM request_receipts a WHERE a.provider=t.provider
                   AND (a.sent_at>=? OR a.state='reserved') AND a.fingerprint<>t.fingerprint)
               AND (SELECT COUNT(*) FROM request_receipts a WHERE a.fingerprint=t.fingerprint)<?
             RETURNING *""",
            (
                uuid.uuid4().hex,
                now,
                now,
                now,
                job["fingerprint"],
                job["lease_token"],
                now,
                now,
                MAX_ATTEMPTS,
            ),
        )
        return rows[0] if rows else None

    def _settle(
        self,
        job,
        receipt,
        state,
        *,
        cost=None,
        status=None,
        observed=None,
        headers=None,
    ):
        rows = self.query(
            """UPDATE request_receipts SET state=?,cost=?,http_status=?,observed_at=?,headers=?
            WHERE id=? AND EXISTS (SELECT 1 FROM ingestion_tasks WHERE fingerprint=? AND lease_token=? AND lease_until>?)
            RETURNING id""",
            (
                state,
                cost,
                status,
                observed,
                encode(headers).decode() if headers is not None else None,
                receipt["id"],
                job["fingerprint"],
                job["lease_token"],
                int(self.now()),
            ),
        )
        if not rows:
            raise RuntimeError("ingestion lease lost")

    def reconcile(self, task, *, charged, retry=False):
        jobs = self.query(
            "SELECT * FROM ingestion_tasks WHERE fingerprint=? AND status='uncertain'",
            (task,),
        )
        if not jobs or charged < 0:
            raise ValueError(
                "reconciliation requires an uncertain task and non-negative confirmed charge"
            )
        job = jobs[0]
        (receipt,) = self.query(
            "SELECT * FROM request_receipts WHERE fingerprint=? ORDER BY sent_at DESC,id DESC LIMIT 1",
            (task,),
        )
        if (
            retry
            and receipt["http_status"] is not None
            and 200 <= receipt["http_status"] < 300
        ):
            raise ValueError(
                "a successful response must be recovered, not billed again"
            )
        # Guard status and cost in one SQLite statement with the receipt as the source of truth.
        state = (
            "reconciled_recover"
            if receipt["http_status"] is not None
            and 200 <= receipt["http_status"] < 300
            else "reconciled_retry"
            if retry
            else "reconciled"
        )
        self.query(
            """UPDATE request_receipts SET cost=?,state=? WHERE id=? AND state='uncertain'""",
            (charged, state, receipt["id"]),
        )
        self.resume(job["run_id"])

    def resume(self, run, *, replay_failed=False):
        self.query(
            """UPDATE ingestion_tasks SET
            status=CASE (SELECT state FROM request_receipts a WHERE a.fingerprint=ingestion_tasks.fingerprint
                         ORDER BY sent_at DESC,id DESC LIMIT 1) WHEN 'reconciled_retry' THEN 'queued'
                         WHEN 'reconciled_recover' THEN 'queued' ELSE 'failed' END,
            ready_at=0,error_code='reconciled' WHERE run_id=? AND status='uncertain'
            AND EXISTS (SELECT 1 FROM request_receipts a WHERE a.fingerprint=ingestion_tasks.fingerprint
                AND a.state IN ('reconciled','reconciled_retry','reconciled_recover') AND a.sent_at=(SELECT MAX(b.sent_at)
                FROM request_receipts b WHERE b.fingerprint=a.fingerprint))""",
            (run,),
        )
        self.query(
            """UPDATE ingestion_tasks SET ready_at=0 WHERE run_id=? AND status='queued'
                      AND error_code='waiting_for_budget_or_provider'""",
            (run,),
        )
        if replay_failed:
            self.query(
                """UPDATE ingestion_tasks SET status='queued',ready_at=0
                WHERE run_id=? AND status='failed' AND error_code GLOB 'schema_*'
                AND raw_key IS NOT NULL AND raw_sha IS NOT NULL AND observed_at IS NOT NULL""",
                (run,),
            )
        return self.status(run)

    def _schedule(self, run):
        (sha,) = (
            x["schedule_sha"]
            for x in self.query(
                "SELECT schedule_sha FROM ingestion_runs WHERE id=?", (run,)
            )
        )
        return self._load_schedule(sha)

    @lru_cache(maxsize=2)
    def _load_schedule(self, sha):
        data = self.store.get(f"schedules/{sha}.json", sha)
        if data is None:
            raise IOError("pinned schedule is missing")
        return json.loads(data)

    def work(self, league, run=None, *, fetch=None, progress=None):
        from . import datasets

        job = self.claim(league, run)
        if job is None:
            return None
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(25):
                try:
                    if not self.renew(job):
                        return
                except Exception:
                    return  # All state changes below are fenced independently.

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            task = json.loads(job["request"])
            label = f"{task['provider']}/{task['dataset']} {task['season']}"
            if progress:
                game_id = str(task["params"].get("GameID", ""))
                date = task.get("date", "")
                if re.fullmatch(r"\d{1,12}", game_id):
                    label += f" · game {game_id}"
                elif isinstance(date, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", date):
                    label += f" · {date}"
                label += f" · {job['fingerprint'][:10]}"

            def stage(message):
                if progress:
                    progress(f"{label} · {message}")

            if (
                task["dataset"] == "injuries"
                or task["endpoint"] == "official-injury-report"
            ):
                self._transition(job, "failed", error="dataset_retired")
                stage("retired dataset; no request sent")
                return {
                    "status": "failed",
                    "fingerprint": job["fingerprint"],
                    "error": "dataset_retired",
                }
            if (job["error_code"] or "").startswith("schema_"):
                stage("replaying verified raw archive; not requesting provider")
                archived = self.store.get(job["raw_key"], job["raw_sha"])
                if archived is None:
                    self._transition(job, "failed", error="schema_archive_missing")
                    stage("raw archive missing; no request sent")
                    return {
                        "status": "failed",
                        "fingerprint": job["fingerprint"],
                        "error": "archive_missing",
                    }
                raw_ref = (
                    job["raw_sha"],
                    job["raw_key"],
                    job["raw_bytes"],
                    job["observed_at"],
                )
                return self._publish(
                    job, task, raw_ref, gzip.decompress(archived), datasets, stage
                )
            stage("checking receipts")
            is_traditional_box = task["endpoint"] == datasets.NBA_BOX
            receipts = self.query(
                "SELECT * FROM request_receipts WHERE fingerprint=? ORDER BY sent_at DESC,id DESC",
                (job["fingerprint"],),
            )
            if receipts and receipts[0]["state"] == "uncertain":
                self._transition(job, "uncertain", error="unreconciled_receipt")
                stage("previous charge unresolved; no request sent")
                return {"status": "uncertain", "fingerprint": job["fingerprint"]}
            receipt = (
                receipts[0]
                if receipts
                and receipts[0]["state"]
                in {"reserved", "response", "reconciled_recover"}
                else None
            )
            if receipt is None:
                if len(receipts) >= MAX_ATTEMPTS:
                    self._transition(job, "failed", error="retry_limit")
                    stage("retry limit reached; no request sent")
                    return {"status": "failed", "fingerprint": job["fingerprint"]}
                stage("reserving request against run and provider limits")
                receipt = self._reserve(job)
                if receipt is None:
                    self._transition(
                        job, "queued", delay=5, error="waiting_for_budget_or_provider"
                    )
                    stage(
                        "no reservation (pacing, another reservation, or a budget cap); eligible to recheck in 5s"
                    )
                    return {"status": "paused", "fingerprint": job["fingerprint"]}
                stage(
                    f"requesting provider (attempt {len(receipts) + 1}, up to {receipt['worst']} credits)"
                )
                try:
                    status, headers, body = (fetch or datasets.fetch)(task)
                except Exception:
                    # A metered attempt can be charged despite a lost or unreadable response.
                    stage(
                        "provider response unavailable; charge unknown"
                        if receipt["worst"]
                        else "provider response unavailable; applying retry policy"
                    )
                    return self._lost(job, receipt, len(receipts) + 1, "transport")
                if is_traditional_box:
                    body = _box_without_comments(body)
                headers = {
                    k: str(v)
                    for k, v in headers.items()
                    if (
                        k == "retry-after"
                        and re.fullmatch(r"[A-Za-z0-9,: +\-]{1,80}", str(v))
                    )
                    or (
                        k
                        in {
                            "x-requests-last",
                            "x-requests-used",
                            "x-requests-remaining",
                            "x-calllimit-remaining",
                        }
                        and re.fullmatch(r"[0-9]{1,12}", str(v))
                    )
                }
                metadata = {
                    "status": status,
                    "headers": headers,
                    "received_at": instant(self.now()),
                }
                packed = gzip.compress(encode(metadata) + b"\n" + body, mtime=0)
                journal = f"receipts/{receipt['id']}.json.gz"
                stage(f"HTTP {status}; saving recovery journal")
                self.store.put(journal, packed)
            else:
                stage("recovering journal; not requesting provider")
                packed = self.store.get(f"receipts/{receipt['id']}.json.gz")
                if packed is None:
                    stage(
                        "recovery journal missing; applying reconciliation or retry policy"
                    )
                    return self._lost(job, receipt, len(receipts), "missing_receipt")
                head, body = gzip.decompress(packed).split(b"\n", 1)
                metadata = json.loads(head)
                if is_traditional_box:
                    body = _box_without_comments(body)
            return self._commit(job, task, receipt, metadata, body, datasets, stage)
        finally:
            stop.set()
            thread.join(timeout=0.1)

    def _lost(self, job, receipt, attempts, error):
        if receipt["worst"]:
            self._settle(job, receipt, "uncertain")
            state, delay = "uncertain", 0
        else:
            self._settle(job, receipt, "lost", cost=0)
            state = "queued" if attempts < MAX_ATTEMPTS else "failed"
            delay = 2**attempts + random.randint(0, 2)
        self._transition(job, state, error=error, delay=delay)
        return {"status": state, "fingerprint": job["fingerprint"]}

    def _commit(self, job, task, receipt, meta, body, datasets, stage):
        status, headers, observed = meta["status"], meta["headers"], meta["received_at"]
        status_ok = 200 <= status < 300
        worst = receipt["worst"]
        last = headers.get("x-requests-last", "")
        cost = (
            int(last)
            if last.isascii() and last.isdigit() and task["provider"] == "odds"
            else worst
        )
        uncertain = cost > worst or (
            worst > 0
            and task["provider"] == "odds"
            and not last.isdigit()
            and (status == 429 or status >= 500)
        )
        if receipt["state"] == "reconciled_recover":
            cost, uncertain = receipt["cost"], False
        raw = gzip.compress(body, mtime=0)
        raw_sha = sha256(raw)
        date = _partition_date(task.get("date"))
        raw_key = f"raw/{task['provider']}/{task['league']}/{task['dataset']}/season={task['season']}/date={date}/{raw_sha}.json.gz"
        stage(f"HTTP {status}; archiving response and recording provider usage")
        self.store.put(raw_key, raw)
        self._settle(
            job,
            receipt,
            "uncertain" if uncertain else "response",
            cost=None if uncertain else cost,
            status=status,
            observed=observed,
            headers=headers,
        )
        raw_ref = (raw_sha, raw_key, len(raw), observed)
        if not status_ok or uncertain:
            result = {"fingerprint": job["fingerprint"]}
            throttle = status == 429 and (
                not worst
                or (
                    cost == 0
                    and int(headers.get("x-requests-remaining", "0").strip() or 0) > 0
                )
            )
            attempts = self.query(
                "SELECT count(*) AS n FROM request_receipts WHERE fingerprint=?",
                (job["fingerprint"],),
            )[0]["n"]
            retry = (
                not uncertain
                and (throttle or status >= 500)
                and attempts < MAX_ATTEMPTS
            )
            result["status"] = (
                "uncertain" if uncertain else "queued" if retry else "failed"
            )
            if retry:
                self._settle(
                    job,
                    receipt,
                    "retry",
                    cost=cost,
                    status=status,
                    observed=observed,
                    headers=headers,
                )
            delay = _retry_delay(headers, attempts) if retry else 0
            self._transition(
                job, result["status"], error=f"http_{status}", delay=delay, raw=raw_ref
            )
            action = (
                "charge unresolved; reconcile before retrying"
                if uncertain
                else f"retry eligible in {delay}s"
                if retry
                else "request failed"
            )
            stage(f"HTTP {status}; {action}")
            return result
        return self._publish(job, task, raw_ref, body, datasets, stage)

    def _publish(self, job, task, raw_ref, body, datasets, stage):
        observed = raw_ref[3]
        date = _partition_date(task.get("date"))
        result = {"status": "complete", "fingerprint": job["fingerprint"]}
        stage("normalizing archived response")
        try:
            payload = json.loads(body)
            children = datasets.split_task(task, payload)
            if children:
                stage(
                    f"splitting saturated response into {len(children)} child requests"
                )
                for child in children:
                    validate_task(child, job["league"])
                self._register(job["run_id"], children)
                self._transition(job, "split", raw=raw_ref)
                return {**result, "status": "split", "partitions": len(children)}
            schedule = (
                self._schedule(job["run_id"]) if task["dataset"] != "games" else ()
            )
            primary = task["dataset"]
            rows = datasets.normalize(task, payload, observed, schedule)
            outputs = {primary: rows}
            if primary == "teams" and task["endpoint"] == datasets.NBA_BOX:
                outputs["boxscores"] = datasets.normalize(
                    dict(task, dataset="boxscores"), payload, observed, schedule
                )
            stage("writing and verifying Parquet partitions")
            manifests = self._write_partitions(task, outputs, date)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self._transition(
                job, "failed", error=f"schema_{type(exc).__name__}", raw=raw_ref
            )
            stage(f"normalization failed ({type(exc).__name__}); raw response retained")
            return {**result, "status": "failed", "error": "schema_validation"}
        self._transition(job, "complete", raw=raw_ref, manifests=manifests)
        stage("published verified partitions")
        return {**result, "rows": len(rows), "partitions": len(manifests)}

    def _write_partitions(self, task, outputs, date):
        from .datasets import parquet

        people = outputs.get("boxscores", outputs.get("players", ()))
        memberships = [
            dict(
                {
                    k: row.get(k)
                    for k in (
                        "game_id",
                        "player_id",
                        "team_id",
                        "name",
                        "tip_utc",
                        "known_at",
                        "received_at",
                        "reconstructed",
                        "league",
                        "season",
                        "provider",
                    )
                },
                valid_from=row["tip_utc"],
                provenance="appearance",
            )
            for row in people
            if row.get("tip_utc") and (row.get("minutes") or 0) > 0
        ]
        if memberships:
            outputs = {**outputs, "roster_memberships": memberships}
        manifests = {}
        for dataset, values in outputs.items():
            partitions = {}
            for row in values:
                event = (
                    row.get("snapshot_at")
                    or row.get("event_at")
                    or row.get("tip_utc")
                    or row.get("game_date")
                )
                partition = _partition_date(event[:10], date) if event else date
                partitions.setdefault(partition, []).append(row)
            for partition, records in (partitions or {date: []}).items():
                data = parquet(dataset, records)
                checksum = sha256(data)
                key = f"normalized/{task['league']}/{dataset}/schema=v1/season={task['season']}/date={partition}/{checksum}.parquet"
                self.store.put(key, data)
                events = [
                    v
                    for row in records
                    if (
                        v := row.get("snapshot_at")
                        or row.get("event_at")
                        or row.get("tip_utc")
                    )
                ]
                known = [row["known_at"] for row in records if row.get("known_at")]
                label = (
                    partition
                    if dataset == task["dataset"]
                    else f"{dataset}:{partition}"
                )
                manifests[label] = dict(
                    key=key,
                    sha=checksum,
                    rows=len(records),
                    bytes=len(data),
                    dataset=dataset,
                    partition=partition,
                    min_event=min(events, default=None),
                    max_event=max(events, default=None),
                    min_known=min(known, default=None),
                    max_known=max(known, default=None),
                )
        return manifests


def _box_without_comments(body):
    """Keep participation flags but never archive traditional box-score absence reasons."""

    def scrub(obj):
        if "comment" in obj:
            obj["comment"] = bool(obj["comment"])
        for i, name in enumerate(obj.get("headers", ())):
            if isinstance(name, str) and name.lower() == "comment":
                for row in obj["rowSet"]:
                    row[i] = bool(row[i])
        return obj

    try:
        return encode(json.loads(body, object_hook=scrub))
    except (ValueError, TypeError, KeyError, IndexError):
        return b""  # Preserve HTTP status, not an unparseable body that cannot be scrubbed.


def _retry_delay(headers, attempt):
    value = headers.get("retry-after", "")
    if value.isascii() and value.isdigit():
        return max(1, int(value))
    if value:
        try:
            return max(
                1, int(parsedate_to_datetime(value).timestamp() - time.time() + 1)
            )
        except (ValueError, OverflowError):
            pass
    return 2**attempt + random.randint(0, 2)
