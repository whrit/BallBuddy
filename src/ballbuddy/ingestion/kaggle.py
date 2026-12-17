"""Import the audited Eoin Moore NBA snapshot without creating provider requests."""

import csv
import hashlib
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Any

from . import datasets as ds
from .catalog import _NBA_COMPLETE, _NBA_REQUEST
from .runner import MAX_BATCH, Ingestion, instant, seal_plan
from .storage import encode, sha256

_SOURCE = "eoinamoore/historical-nba-data-and-player-box-scores"
_VERSION = 571
_FILES = {
    "Games.csv": "3931c528ea692634a63b43d2a63cd1f805ace814e0477d312883c980fd474c70",
    "TeamStatisticsExtended.csv": "402c68947abef412118008f44736a30d8250cb9611f7441d2cf839448629e35a",
    "PlayerStatisticsExtended.csv": "2184b83159791bccf8fdfa72078280170139c9ec95d37eebd082cb6585ee50d5",
    "PlayerStatistics.csv": "3e8a7592448609cff71a5453de01b52a456887efae8868e46e650045c62fd271",
    "PlayByPlay.parquet": "86f13d3695d34c87cf924b76fc2892661d94de78029187b89f09ed0e29bc523f",
}
_ENDPOINTS = {"teams": ds.NBA_BOX, "advanced": ds.NBA_ADVANCED, "plays": ds.NBA_PLAYS}


def _targets(plan):
    if not plan.get("tasks") or seal_plan(plan, "nba", plan["schedule"]) != plan:
        raise ValueError(
            "Kaggle import requires an unchanged sealed NBA telemetry plan"
        )
    schedule = ds._schedule_rows("nba", plan["schedule"])
    targets = {}
    for task in plan["tasks"]:
        kind = task["dataset"]
        gid = task["params"].get("GameID")
        game = schedule.get(gid, {})
        if (
            kind not in _ENDPOINTS
            or task["endpoint"] != _ENDPOINTS[kind]
            or task["provider"] != "nba"
            or task["credits"]
            or gid != ds._nba_id(gid)
            or game.get("status") != "final"
            or game.get("season") != task["season"]
            or not ds._dt(game.get("tip_utc"))
            or not all(ds._id(game.get(k)) for k in ("home_id", "away_id"))
            or game["home_id"] == game["away_id"]
            or not all(
                type(game.get(k)) is int and game[k] >= 0
                for k in ("home_points", "away_points")
            )
            or (gid, kind) in targets
        ):
            raise ValueError(
                "plan must contain one full-game NBA telemetry request per final and dataset"
            )
        if any(
            task["params"].get(k, 0) not in (0, "0")
            for k in ("StartPeriod", "EndPeriod", "StartRange", "EndRange", "RangeType")
        ):
            raise ValueError("partial-game telemetry requests are not supported")
        targets[gid, kind] = task
    return targets, schedule


def _csv(root, filename, wanted, fields):
    columns = ("gameId", *dict.fromkeys(fields))
    with (root / filename).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        names = next(reader)
        ix, *others = (names.index(name) for name in columns)
        for row in reader:
            gid = row[ix].zfill(10)
            if gid in wanted:
                yield gid, dict(zip(columns[1:], (row[i] for i in others), strict=True))


def _scores(game):
    return game["home_points"], game["away_points"]


def _teams(game):
    return str(game["home_id"]), str(game["away_id"])


def _side(row, prefix):
    return " ".join(f"{row[prefix + 'City']} {row[prefix + 'Name']}".casefold().split())


def _index(rows, key):
    # Identical duplicates are harmless; conflicting values cannot be merged.
    result = {}
    for row in rows:
        ident = key(row)
        if ident in result and result[ident] != row:
            raise ValueError("conflicting duplicate source rows")
        result[ident] = row
    return result


def _box_stats(row):
    return {
        k: ds._number(row.get(v))
        if k == "plus_minus"
        else ds._int(ds._number(row.get(v)))
        for k, v in ds._BOX_STATS.items()
    }


def _player_rows(source, expected, sides):
    for row in source:
        tid = ds._id(row["playerteamId"]) or sides.get(
            (ds._bool(row["home"]), _side(row, "playerteam"))
        )
        pid = ds._id(row["personId"])
        mins = ds._minutes(row["numMinutes"])
        if (
            tid not in expected
            or not pid
            or not pid.isascii()
            or not pid.isdecimal()
            or (mins is not None and mins < 0)
        ):
            raise ValueError("invalid player identity, team or minutes")
        position = ds._text(row["startingPosition"])
        yield dict(row, team_id=tid, player_id=pid, minutes=mins, position=position)


def _traditional(teams, players, expected):
    active, points = Counter(), Counter()
    boxes = []
    empty_stats = dict.fromkeys(ds._BOX_STATS)
    for row in players.values():
        tid, minutes = row["team_id"], row["minutes"]
        stats = _box_stats(row)
        dnp = (
            True
            if row["comment"] and not minutes
            else None
            if minutes is None
            else False
        )
        if (dnp or minutes is None) and any(stats.values()):
            raise ValueError("player has box-score activity but no verified minutes")
        if minutes:
            active[tid] += 1
            if stats["points"] is None:
                raise ValueError("active player points missing")
        points[tid] += int(stats["points"] or 0)
        boxes.append(
            dict(
                team_id=tid,
                player_id=row["player_id"],
                name=f"{row['firstName']} {row['lastName']}".strip() or None,
                minutes=None if dnp else minutes,
                position=row["position"],
                starter=bool(row["position"]) if minutes else None,
                dnp=dnp,
                **(empty_stats if dnp or minutes is None else stats),
            )
        )
    if any(active[tid] < 5 for tid in expected):
        raise ValueError("fewer than five players per side with positive minutes")
    if dict(points) != expected:
        raise ValueError("player points do not sum to the NBA final score")
    return {
        "teams": [
            dict(
                team_id=tid,
                minutes=ds._minutes(row["numMinutes"]),
                **_box_stats(dict(row, points=row["teamScore"])),
            )
            for tid, row in teams.items()
        ],
        "boxscores": boxes,
    }


def _advanced(teams, players):
    active = Counter()
    rows = []
    team_rows = (((tid, None), row) for tid, row in teams.items())
    for (tid, pid), row in chain(team_rows, players.items()):
        metrics = {k: ds._number(row.get(v)) for k, v in ds._ADVANCED_STATS.items()}
        core = (
            "offense_rating",
            "defense_rating",
            "net_rating",
            "pace",
            "usage" if pid else "possessions",
        )
        if pid and not row["minutes"]:
            continue
        if any(metrics[k] is None for k in core):
            raise ValueError(
                "core advanced metrics missing for a team or active player"
            )
        if pid:
            active[tid] += 1
        rows.append(dict(team_id=tid, player_id=pid, **metrics))
    if any(active[tid] < 5 for tid in teams):
        raise ValueError(
            "fewer than five active players per side with advanced metrics"
        )
    return {"advanced": rows}


def _boxes(root, targets, verified, schedule):
    wanted = {gid for gid, kind in targets if kind != "plays" and gid in verified}
    if not wanted:
        return
    # Only the DNP flag leaves the reader; never retain the provider's absence text.
    common = (
        "playerteamId",
        "personId",
        "home",
        "playerteamCity",
        "playerteamName",
        "numMinutes",
        "startingPosition",
        "comment",
        "firstName",
        "lastName",
        *ds._BOX_STATS.values(),
    )
    grouped = []
    for name, fields in (
        (
            "TeamStatisticsExtended.csv",
            (
                "teamId",
                "teamScore",
                "numMinutes",
                *(v for v in ds._BOX_STATS.values() if v != "points"),
                *(v for v in ds._ADVANCED_STATS.values() if v != "usagePercentage"),
            ),
        ),
        ("PlayerStatisticsExtended.csv", (*common, *ds._ADVANCED_STATS.values())),
        ("PlayerStatistics.csv", common),
    ):
        rows = defaultdict(list)
        for gid, row in _csv(root, name, wanted, fields):
            if "comment" in row:
                row = dict(row, comment=bool(row["comment"].strip()))
            rows[gid].append(row)
        grouped.append(rows)
    teams, extended, traditional = grouped
    for gid in sorted(wanted):
        expected = dict(zip(_teams(schedule[gid]), _scores(schedule[gid]), strict=True))
        for kind in ("teams", "advanced"):
            if (gid, kind) not in targets:
                continue
            try:
                team_rows = _index(teams[gid], lambda r: r["teamId"])
                if {
                    k: ds._int(ds._number(r["teamScore"])) for k, r in team_rows.items()
                } != expected:
                    raise ValueError("team box scores do not match both NBA finals")
                source = (
                    (traditional[gid] or extended[gid])
                    if kind == "teams"
                    else extended[gid]
                )
                players = _index(
                    _player_rows(source, expected, verified[gid]),
                    lambda r: (r["team_id"], r["player_id"]),
                )
                if kind == "advanced":
                    for row in _player_rows(
                        (
                            r
                            for r in traditional[gid]
                            if (ds._minutes(r["numMinutes"]) or 0) > 0
                        ),
                        expected,
                        verified[gid],
                    ):
                        if not players.get((row["team_id"], row["player_id"]), {}).get(
                            "minutes"
                        ):
                            raise ValueError(
                                "active traditional player missing from the advanced box"
                            )
                outputs = (
                    _traditional(team_rows, players, expected)
                    if kind == "teams"
                    else _advanced(team_rows, players)
                )
            except ValueError as exc:
                yield (gid, kind), None, str(exc)
            else:
                yield (gid, kind), outputs, None


def _plays(source, game):
    if not source:
        raise ValueError("no play rows")
    if any(row["orderNumber"] is None or row["actionNumber"] is None for row in source):
        raise ValueError("play rows missing source order")
    source.sort(key=lambda r: (r["orderNumber"], r["actionNumber"]))
    end = source[-1]
    final = _scores(game)
    last_score = next(
        (
            (r["scoreHome"], r["scoreAway"])
            for r in reversed(source)
            if r["scoreHome"] is not None and r["scoreAway"] is not None
        ),
        None,
    )
    if last_score != final:
        raise ValueError(
            "play-by-play final score disagrees with NBA schedule or is missing"
        )
    if (
        end["period"] == 0
        and (end["actionType"], end["subType"]) == ("game", "end")
        and len(source) > 1
    ):
        previous = source[-2]
        if (
            previous["period"]
            and ds._clock(previous["clock"]) == ds._clock(end["clock"]) == 0
        ):
            end["period"] = previous["period"]
    for row in source:
        clock = ds._clock(row["clock"])
        if not row["period"] or row["period"] < 1 or clock is None or clock < 0:
            raise ValueError("play row has invalid period or clock")
        row["clock"] = clock
    if (end["actionType"], end["subType"]) != ("game", "end") and (
        end["period"] < 4 or end["clock"] != 0
    ):
        raise ValueError("no game-end marker or regulation/overtime zero clock")
    source.sort(
        key=lambda r: (r["period"], -r["clock"], r["orderNumber"], r["actionNumber"])
    )
    if (
        next(
            (
                (r["scoreHome"], r["scoreAway"])
                for r in reversed(source)
                if r["scoreHome"] is not None and r["scoreAway"] is not None
            ),
            None,
        )
        != final
    ):
        raise ValueError(
            "clock-ordered play-by-play does not end at the NBA final score"
        )
    rows = []
    for seq, r in enumerate(source, 1):
        player, kind, sub = ds._id(r["personId"]), r["actionType"], r["subType"]
        incoming = outgoing = None
        if kind == "substitution":
            incoming = player if sub == "in" else ds._id(r["subsInPersonId"])
            outgoing = (
                player
                if sub == "out" or (incoming and sub != "in" and player != incoming)
                else None
            )
        rows.append(
            dict(
                sequence=seq,
                event_id=ds._id(r["actionId"]),
                period=r["period"],
                clock=r["clock"],
                event_at=ds._timestamp(r["timeActual"]),
                player_id=player,
                team_id=ds._id(r["teamId"]),
                kind=kind,
                subtype=sub,
                description=r["description"],
                home_score=r["scoreHome"],
                away_score=r["scoreAway"],
                incoming_player_id=incoming,
                outgoing_player_id=outgoing,
                participants=list(
                    dict.fromkeys(
                        filter(
                            None,
                            map(
                                ds._id,
                                (
                                    player,
                                    *(r["personIdsFilter"] or ()),
                                    incoming,
                                    outgoing,
                                ),
                            ),
                        )
                    )
                ),
            )
        )
    return {"plays": rows}


def _play_batches(root, wanted):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    file = pq.ParquetFile(root / "PlayByPlay.parquet")
    aliases = {
        str(int(gid)).zfill(width): gid
        for gid in wanted
        for width in range(len(str(int(gid))), 11)
    }
    accepted = pa.array(list(aliases), type=file.schema_arrow.field("gameId").type)
    columns = "gameId period clock orderNumber actionNumber actionId scoreHome scoreAway timeActual personId teamId actionType subType description subsInPersonId personIdsFilter".split()
    chunks = defaultdict(list)
    for batch in file.iter_batches(columns=columns):
        batch = batch.filter(pc.is_in(batch.column("gameId"), value_set=accepted))  # type: ignore[attr-defined]
        groups = defaultdict(list)
        for index, gid in enumerate(batch.column("gameId").to_pylist()):
            groups[aliases[gid]].append(index)
        for gid, indices in groups.items():
            chunks[gid].append(batch.take(indices))
    for gid in sorted(wanted):
        yield gid, [row for chunk in chunks.pop(gid, ()) for row in chunk.to_pylist()]


def _candidates(root, targets, schedule, progress):
    for name, wanted in _FILES.items():
        progress(f"Verifying Kaggle v{_VERSION} {name}")
        path = root / name
        if not path.is_file():
            raise ValueError(f"missing Kaggle v{_VERSION} source file: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != wanted:
                raise ValueError(f"Kaggle v{_VERSION} checksum mismatch: {name}")
    progress("Matching Kaggle results to the sealed NBA schedule")
    gids = {gid for gid, _ in targets}
    verified = {}
    fields = "hometeamId awayteamId homeScore awayScore hometeamCity hometeamName awayteamCity awayteamName".split()
    for gid, row in _csv(root, "Games.csv", gids, fields):
        if gid in verified or (
            (row["hometeamId"], row["awayteamId"]),
            (ds._int(row["homeScore"]), ds._int(row["awayScore"])),
        ) != (_teams(schedule[gid]), _scores(schedule[gid])):
            raise ValueError(
                f"Kaggle result disagrees with the sealed NBA schedule or repeats: {gid}"
            )
        verified[gid] = {
            (True, _side(row, "hometeam")): row["hometeamId"],
            (False, _side(row, "awayteam")): row["awayteamId"],
        }
    for pair in sorted(targets):
        if pair[0] not in verified:
            yield pair, None, "no verified Kaggle game result"
    progress("Validating traditional and advanced box scores")
    yield from _boxes(root, targets, verified, schedule)
    wanted = {gid for gid, kind in targets if kind == "plays" and gid in verified}
    if wanted:
        progress("Validating and ordering archived play-by-play")
        for gid, source in _play_batches(root, wanted):
            try:
                outputs = _plays(source, schedule[gid])
            except ValueError as exc:
                yield (gid, "plays"), None, str(exc)
            else:
                yield (gid, "plays"), outputs, None


def _existing(db, targets, keys):
    rows = {}
    pending = list(keys.items())
    for start in range(0, len(pending), MAX_BATCH):
        for row in db.query(
            f"""SELECT json_extract(k.value,'$[0]') AS fingerprint, nba.status AS nba_status,
                nba.raw_key IS NOT NULL AS has_nba_raw, CASE WHEN {_NBA_COMPLETE} THEN 1 ELSE 0 END AS has_nba,
                imported.status='complete' AS has_import
                FROM json_each(?) k
                LEFT JOIN ingestion_tasks nba ON nba.fingerprint=json_extract(k.value,'$[0]')
                LEFT JOIN ingestion_tasks imported ON imported.fingerprint=json_extract(k.value,'$[1]')""",
            (encode(pending[start : start + MAX_BATCH]).decode(),),
        ):
            rows[row.pop("fingerprint")] = row
    by_request = {
        (t["season"], t["dataset"], t["endpoint"], encode(t["params"]).decode()): t[
            "fingerprint"
        ]
        for t in targets.values()
    }
    for season in sorted({t["season"] for t in targets.values()}):
        cursor = ""
        while True:
            batch = db.query(
                f"""SELECT fingerprint,dataset,status,raw_key IS NOT NULL AS has_nba_raw,
                    json_extract(request,'$.endpoint') AS endpoint, json_extract(request,'$.params') AS params
                    FROM ingestion_tasks nba WHERE league='nba' AND season=? AND fingerprint>?
                    AND json_extract(request,'$.vintage') IS NOT NULL AND {_NBA_COMPLETE}
                    ORDER BY fingerprint LIMIT 128""",
                (season, cursor),
            )
            if not batch:
                break
            for row in batch:
                key = by_request.get(
                    (season, row["dataset"], row["endpoint"], row["params"])
                )
                if key and not rows[key]["has_nba"]:
                    rows[key].update(
                        has_nba=1,
                        nba_status=row["status"],
                        has_nba_raw=row["has_nba_raw"],
                    )
            cursor = batch[-1]["fingerprint"]
    return rows


def _publish(db, run, entries):
    return {
        row["fingerprint"]
        for row in db.query(
            f"""WITH incoming AS (
            SELECT value, json_extract(value,'$.fingerprint') AS fingerprint,
                json_extract(value,'$.season') AS season, json_extract(value,'$.dataset') AS dataset,
                json_extract(value,'$.request') AS request FROM json_each(?)
        )
        INSERT OR IGNORE INTO ingestion_tasks
        (fingerprint,run_id,provider,league,dataset,season,request,credits,status,raw_sha,raw_key,raw_bytes,observed_at,manifests)
        SELECT i.fingerprint,?,'kaggle','nba',i.dataset,i.season,i.request,0,'complete',
            json_extract(i.value,'$.raw_sha'),json_extract(i.value,'$.raw_key'),json_extract(i.value,'$.raw_bytes'),
            json_extract(i.value,'$.observed'),json_extract(i.value,'$.manifests') FROM incoming i
        WHERE NOT EXISTS (SELECT 1 FROM ingestion_tasks nba WHERE {_NBA_REQUEST} AND {_NBA_COMPLETE})
        RETURNING fingerprint""",
            (encode(entries).decode(), run),
        )
    }


def import_snapshot(
    db, plan, root, *, store=None, progress=lambda _: None
) -> dict[str, Any]:
    """Compare canonical references, or apply only validated missing pairs."""
    targets, schedule = _targets(plan)
    source = dict(source=_SOURCE, version=_VERSION, files_sha256=_FILES)
    source_sha = sha256(encode(source))
    keys = {
        t["fingerprint"]: sha256(encode([source_sha, t["fingerprint"]]))
        for t in targets.values()
    }
    progress("Comparing sealed request IDs against published D1 metadata")
    existing = _existing(db, targets, keys)
    runner = Ingestion(store) if store else None
    now = int(runner.now()) if runner else 0
    observed = instant(now) if runner else None
    run = sha256(encode(["kaggle", source_sha]))
    provenance = encode(source)
    raw_key = f"imports/kaggle/v{_VERSION}/{source_sha}.json"
    counts, pairs, entries, published = defaultdict(Counter), [], [], set()
    started = False
    for (gid, kind), outputs, reason in _candidates(
        Path(root), targets, schedule, progress
    ):
        task = targets[gid, kind]
        season, nba_id = task["season"], task["fingerprint"]
        current = existing[nba_id]
        state = (
            "already_nba"
            if current["has_nba"]
            else "already_imported"
            if current["has_import"]
            else "importable"
            if outputs
            else "needs_nba"
        )
        counts[season, kind][state] += 1
        pairs.append(
            dict(
                game_id=gid,
                season=season,
                dataset=kind,
                fingerprint=nba_id,
                status=state,
                snapshot_usable=outputs is not None,
                reason=reason,
                nba_status=current["nba_status"],
                has_nba_raw=bool(current["has_nba_raw"]),
            )
        )
        if store is None or runner is None or outputs is None or state != "importable":
            continue
        if not started:
            store.put(raw_key, provenance)
            db.query(
                "INSERT OR IGNORE INTO ingestion_runs VALUES (?,'nba','complete',0,0,?,?)",
                (run, source_sha, now),
            )
            started = True
        game = schedule[gid]
        tip = ds._timestamp(game["tip_utc"])
        assert tip is not None  # Checked by _targets.
        for dataset, rows in outputs.items():
            for row in rows:
                row.update(
                    game_id=gid,
                    league="nba",
                    season=season,
                    provider="kaggle",
                    known_at=observed,
                    received_at=observed,
                    reconstructed=True,
                )
                if dataset != "plays":
                    row["tip_utc"] = tip
        refs = runner._write_partitions(task, outputs, tip[:10])
        entries.append(
            dict(
                fingerprint=keys[nba_id],
                dataset=kind,
                season=season,
                request=dict(
                    game_id=gid,
                    endpoint=task["endpoint"],
                    params=task["params"],
                    nba_fingerprint=nba_id,
                    **source,
                ),
                raw_sha=source_sha,
                raw_key=raw_key,
                raw_bytes=len(provenance),
                observed=observed,
                manifests=refs,
            )
        )
        if len(entries) == MAX_BATCH:
            published.update(_publish(db, run, entries))
            entries.clear()
    if entries:
        published.update(_publish(db, run, entries))
    return dict(
        **source,
        plan_id=plan["id"],
        mode="apply" if runner else "compare",
        summary=[
            dict(season=y, dataset=d, **c) for (y, d), c in sorted(counts.items())
        ],
        published=len(published),
        already_present_or_completed_during_apply=(
            sum(p["status"] == "importable" for p in pairs) - len(published)
            if runner
            else 0
        ),
        pairs=sorted(pairs, key=lambda p: (p["season"], p["game_id"], p["dataset"])),
    )
