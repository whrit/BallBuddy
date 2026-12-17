"""Bounded catalog queries, pinned manifests and dataset coverage checks."""

import json
from collections import Counter, defaultdict

from .runner import SCHEMA_VERSION, instant
from .storage import encode, sha256

# A completed traditional request must have published both team and player rows.
_NBA_COMPLETE = """nba.provider='nba' AND nba.status='complete'
    AND EXISTS (SELECT 1 FROM json_each(nba.manifests) part
        WHERE COALESCE(json_extract(part.value,'$.dataset'),nba.dataset)=nba.dataset
        AND json_extract(part.value,'$.rows')>0)
    AND (nba.dataset<>'teams' OR EXISTS (SELECT 1 FROM json_each(nba.manifests) part
        WHERE json_extract(part.value,'$.dataset')='boxscores'
        AND json_extract(part.value,'$.rows')>0))"""
# Request params are stored as sorted JSON. Vintages of the same full-game
# Stats request also count; an in-progress CDN play snapshot does not.
_NBA_REQUEST = """nba.league='nba' AND nba.season=i.season AND nba.dataset=i.dataset
    AND json_extract(nba.request,'$.endpoint')=json_extract(i.request,'$.endpoint')
    AND json_extract(nba.request,'$.params')=json_extract(i.request,'$.params')"""
_VISIBLE = f"""(m.provider<>'kaggle' OR NOT EXISTS (
    SELECT 1 FROM ingestion_tasks i JOIN ingestion_tasks nba ON {_NBA_REQUEST}
    WHERE i.fingerprint=m.fingerprint AND {_NBA_COMPLETE}))"""


def manifests(store, league, season=None, dataset=None, *, limit=100):
    return store.d1.query(
        f"""SELECT m.* FROM dataset_manifests m WHERE league=? AND dataset<>'injuries'
        AND (? IS NULL OR season=?) AND (? IS NULL OR dataset=?) AND {_VISIBLE}
        ORDER BY revision DESC,id LIMIT ?""",
        (league, season, season, dataset, dataset, limit),
    )


def scan_manifests(store, league, seasons, datasets=(), *, progress=None):
    filters = set(datasets)
    for season in sorted(set(seasons)):
        cursor = ("", "")
        scanned = 0
        while True:
            if progress:
                progress(f"Reading {season} catalog ({scanned:,} references scanned)")
            rows = store.d1.query(
                f"""SELECT m.* FROM dataset_manifests m WHERE league=? AND season=? AND dataset<>'injuries'
                AND (fingerprint,id)>(?,?) AND {_VISIBLE} ORDER BY fingerprint,id LIMIT 128""",
                (league, season, *cursor),
            )
            if not rows:
                break
            scanned += len(rows)
            cursor = (rows[-1]["fingerprint"], rows[-1]["id"])
            yield from (row for row in rows if not filters or row["dataset"] in filters)


def pin(store, league, seasons, datasets=(), *, progress=None):
    refs = list(scan_manifests(store, league, seasons, datasets, progress=progress))
    if not refs or any(row["schema_version"] != SCHEMA_VERSION for row in refs):
        raise ValueError("no supported canonical manifests for this selection")
    doc = {"version": SCHEMA_VERSION, "league": league, "partitions": refs}
    data = encode(doc)
    checksum = sha256(data)
    if progress:
        progress(f"Writing and verifying manifest for {len(refs):,} partitions")
    store.put(f"manifests/{checksum}.json", data)
    return {
        "manifest": checksum,
        "partitions": len(refs),
        "by_dataset": dict(Counter(r["dataset"] for r in refs)),
    }


def pinned(store, checksum, league):
    if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("invalid manifest checksum")
    data = store.get(f"manifests/{checksum}.json", checksum)
    if data is None:
        raise ValueError("pinned dataset manifest not found")
    doc = json.loads(data)
    doc["partitions"] = [
        ref for ref in doc["partitions"] if ref["dataset"] != "injuries"
    ]
    if (
        doc["league"] != league
        or doc["version"] != SCHEMA_VERSION
        or not doc["partitions"]
        or any(
            r["league"] != league or r["schema_version"] != SCHEMA_VERSION
            for r in doc["partitions"]
        )
    ):
        raise ValueError("manifest league or schema mismatch")
    return doc["partitions"]


def read_rows(store, ref, *, cache=None, columns=None):
    if ref["dataset"] == "injuries":
        raise ValueError("injury dataset is retired")
    import pyarrow as pa
    import pyarrow.parquet as pq

    read = store.get if cache is None else lambda key, sha: cache.get(store, key, sha)
    data = read(ref["object_key"], ref["sha"])
    if data is None:
        raise IOError("manifest points to a missing object")
    file = pq.ParquetFile(pa.BufferReader(data))
    if file.metadata.num_rows != ref["rows"]:
        raise IOError("Parquet row count mismatch")
    if ref["dataset"] in {"players", "boxscores"}:
        # Older partitions included the provider's absence comment as `status`.
        columns = [
            name
            for name in (file.schema_arrow.names if columns is None else columns)
            if name != "status"
        ]
    for batch in file.iter_batches(batch_size=2048, columns=columns):
        yield from batch.to_pylist()


def export_schedule(store, league, seasons, cache=None, *, progress=None):
    games = {}
    refs = scan_manifests(
        store, league, seasons, {"games", "schedule"}, progress=progress
    )
    for part, ref in enumerate(refs, 1):
        if progress:
            progress(
                f"Reading {ref['season']} schedule partition {part:,} ({len(games):,} unique games so far)"
            )
        for row in read_rows(store, ref, cache=cache):
            gid = row.get("game_id")
            if not gid:
                continue
            old = games.get(gid)
            if old is None or (row.get("known_at") or "") >= (
                old.get("known_at") or ""
            ):
                games[gid] = row
    return sorted(
        games.values(), key=lambda row: (row.get("tip_utc") or "", row["game_id"])
    )


def audit(store, league, season, *, schedule=(), cache=None, progress=None):
    totals, checks, books = Counter(), Counter(), Counter()
    player_games = set()
    games, event_last, event_order = {}, {}, {}
    expected = {
        row["game_id"]
        for row in schedule
        if row.get("season") == season
        and row.get("game_id")
        and row.get("status") not in {"cancelled", "postponed"}
    }
    failures = store.d1.query(
        """SELECT fingerprint,provider,dataset,status,error_code FROM ingestion_tasks
        WHERE league=? AND season=? AND dataset<>'injuries' AND status<>'complete' AND status<>'split' LIMIT 200""",
        (league, season),
    )
    provider_totals = defaultdict(Counter)
    raw_seen, seen = set(), set()
    freshness = {}
    for part, ref in enumerate(
        scan_manifests(store, league, [season], progress=progress), 1
    ):
        if progress:
            progress(
                f"Auditing {season} partition {part:,}: {ref['dataset']} ({ref['rows']:,} indexed rows)"
            )
        dataset = ref["dataset"]
        totals[dataset] += ref["rows"]
        provider_totals[ref["provider"]][dataset] += ref["rows"]
        freshness[dataset] = max(ref["revision"], freshness.get(dataset, ""))
        checks["canonical_bytes"] += ref["bytes"]
        if ref["fingerprint"] not in raw_seen:
            checks["raw_bytes"] += ref["raw_bytes"]
            raw_seen.add(ref["fingerprint"])
        for row in read_rows(store, ref, cache=cache):
            gid = row.get("game_id")
            if dataset in {"games", "schedule"}:
                old = games.get(gid)
                if old is None or (row.get("known_at") or "") > (
                    old.get("known_at") or ""
                ):
                    games[gid] = row
            elif dataset in {"players", "boxscores"} and row.get("player_id"):
                checks["missing_minutes"] += row.get("minutes") is None
                key = (dataset, gid, row["player_id"], row.get("received_at"))
                checks["duplicate_player_keys"] += key in seen
                seen.add(key)
                player_games.add(gid)
            elif dataset == "plays":
                seq, period, clock = (
                    row.get("sequence"),
                    row.get("period"),
                    row.get("clock"),
                )
                key = (gid, ref["fingerprint"])
                previous = event_order.get(key)
                if previous:
                    prev_seq, prev_period, prev_clock = previous
                    checks["nonmonotonic_events"] += (
                        seq <= prev_seq
                        or period < prev_period
                        or (period == prev_period and clock > prev_clock)
                    )
                if seq is not None and period is not None and clock is not None:
                    event_order[key] = seq, period, clock
                regulation = 4 if league == "nba" else 2
                checks["overtime_events"] += period is not None and period > regulation
                if (
                    seq is not None
                    and row.get("home_score") is not None
                    and row.get("away_score") is not None
                ):
                    candidate = (
                        ref["revision"],
                        seq,
                        row["home_score"],
                        row["away_score"],
                    )
                    if gid not in event_last or candidate > event_last[gid]:
                        event_last[gid] = candidate
            elif dataset == "odds":
                books[row.get("bookmaker") or "unknown"] += 1
                checks["unmatched_odds"] += gid is None
                quote, tip = row.get("snapshot_at"), row.get("tip_utc")
                if quote and tip:
                    checks["odds_pregame" if quote <= tip else "odds_after_tip"] += 1
    final = {
        gid for gid, row in games.items() if row.get("status") in {"final", "completed"}
    }
    checks["missing_final_scores"] = sum(
        games[gid].get("home_points") is None or games[gid].get("away_points") is None
        for gid in final
    )
    checks["missing_exact_tips"] = sum(not row.get("tip_utc") for row in games.values())
    checks["pbp_final_mismatch"] = sum(
        event_last[gid][2:]
        != (games[gid].get("home_points"), games[gid].get("away_points"))
        for gid in final & event_last.keys()
    )
    return {
        "league": league,
        "season": season,
        "rows": dict(totals),
        "by_provider": provider_totals,
        "expected_games": len(expected) if schedule else None,
        "games": len(games),
        "final_games": len(final),
        "complete_requests": len(raw_seen),
        "checks": dict(checks),
        "books": dict(books),
        "freshness": freshness,
        "gaps": {
            "game_ids": sorted(expected - games.keys()),
            "plays": sorted(final - event_last.keys()),
            "players": sorted(final - player_games),
        },
        "retry_tasks": failures,
    }


def record_audit(store, report, epoch):
    data = encode(report)
    sha = sha256(data)
    store.put(f"audits/{sha}.json", data)
    store.d1.query(
        "INSERT OR IGNORE INTO ingestion_audits VALUES (?,?,?,?,?)",
        (sha, report["league"], report["season"], instant(epoch), sha),
    )
    return sha
