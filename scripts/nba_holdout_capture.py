"""Publish fresh official NBA holdout inputs; never score games."""

import argparse
import fcntl
import gzip
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from ballbuddy.ingestion import datasets
from ballbuddy.ingestion.runner import MAX_ATTEMPTS, Ingestion, fingerprint, instant, seal_plan
from ballbuddy.ingestion.storage import CloudflareStore, _atomic_write, encode, sha256

LEAGUE, SEASON = "nba", "2026-27"
START = datetime(2026, 12, 10, tzinfo=UTC)
REFRESH_HOUR = 10
BOX_CAP = 24
PREFIX = "nba-holdout-v1:"
SCHEDULE_PARAMS = {"LeagueID": "00", "Season": SEASON}
BOX_ENDPOINTS = {"teams": datasets.NBA_BOX, "advanced": datasets.NBA_ADVANCED}
FULL_GAME = dict(StartPeriod=0, EndPeriod=0, StartRange=0, EndRange=0, RangeType=0)
ORIGINAL = Path(__file__).resolve().parents[1] / "nba-telemetry.json"


class ScopeError(ValueError):
    """An immutable plan or its registered run failed the capture fence."""


def _window(now, force):
    daily = now.replace(hour=REFRESH_HOUR, minute=0, second=0, microsecond=0)
    if now >= daily:
        return daily, now.date().isoformat()
    if force:
        return now.replace(hour=0, minute=0, second=0, microsecond=0), f"{now.date()}:force"
    return None, None


def _eligible(row, now):
    tip, receipt, end = (datasets._dt(row.get(k)) for k in ("tip_utc", "received_at", "final_at"))
    return (
        (row.get("provider"), row.get("league"), row.get("season")) == (LEAGUE, LEAGUE, SEASON)
        and row.get("season_type") == "regular"
        and row.get("status") == "final"
        and re.fullmatch(r"00226\d{5}", row.get("game_id") or "") is not None
        and row.get("home_id") and row.get("away_id") and row["home_id"] != row["away_id"]
        and tip is not None and receipt is not None and START <= tip < receipt <= now
        and (row.get("final_at") is None or (end is not None and tip < end <= receipt))
    )


def _validate(doc, forbidden):
    tasks = doc["tasks"]
    phase = doc["capture"]
    if (phase not in {"schedule", "boxes"} or not tasks or doc != seal_plan(doc, LEAGUE, doc["schedule"])
            or doc["from_season"] != SEASON or doc["to_season"] != SEASON
            or set(doc["datasets"]) != ({"games"} if phase == "schedule" else set(BOX_ENDPOINTS))):
        raise ScopeError("unexpected plan")
    as_of = datasets._dt(doc["vintage"])
    games = {row["game_id"]: row for row in doc["schedule"]}
    if (len(games) != len(doc["schedule"]) or any(not _eligible(row, as_of) for row in games.values())
            or (phase == "schedule" and (games or len(tasks) != 1))
            or (phase == "boxes" and (len(tasks) > BOX_CAP or len(games) > len(tasks)))):
        raise ScopeError("unexpected schedule pin")
    used = set()
    for task in tasks:
        name, params, date = (task[k] for k in ("dataset", "params", "date"))
        if ((task["provider"], task["league"], task["season"], task["credits"]) != (LEAGUE, LEAGUE, SEASON, 0)
                or task["fingerprint"] in forbidden):
            raise ScopeError("request outside fresh zero-credit scope")
        if phase == "schedule":
            if ((name, task["endpoint"], params, date) != ("games", datasets.NBA_SCHEDULE, SCHEDULE_PARAMS, "season")
                    or not re.fullmatch(re.escape(PREFIX) + r"\d{4}-\d{2}-\d{2}(?::force)?", task["vintage"])):
                raise ScopeError("expected full Stats schedule")
        else:
            gid = params.get("GameID")
            if (gid not in games or name not in BOX_ENDPOINTS or task["endpoint"] != BOX_ENDPOINTS[name]
                    or task["vintage"] != PREFIX + "boxes" or encode(params) != encode(dict(FULL_GAME, GameID=gid))
                    or date != datasets._dt(games[gid]["tip_utc"]).date().isoformat()):
                raise ScopeError("expected only full games for fresh official finals")
            used.add(gid)
    if phase == "boxes" and used != games.keys():
        raise ScopeError("unexpected box normalization scope")


def _register(runner, doc, forbidden):
    _validate(doc, forbidden)
    run = doc["id"]
    expected = {task["fingerprint"]: task for task in doc["tasks"]}
    caps = dict(league=LEAGUE, max_calls=len(expected) * MAX_ATTEMPTS, max_credits=0,
                schedule_sha=sha256(encode(doc["schedule"])))
    stored = runner.query("SELECT league,max_calls,max_credits,schedule_sha,status FROM ingestion_runs WHERE id=?", (run,))
    if stored and any(stored[0][key] != value for key, value in caps.items()):
        raise ScopeError("registered run has unexpected caps or pin")
    if not stored or stored[0]["status"] == "preparing":
        owners = runner.query("""SELECT run_id FROM ingestion_tasks WHERE run_id<>?
            AND fingerprint IN (SELECT value FROM json_each(?)) LIMIT 1""", (run, encode(list(expected)).decode()))
        if owners:
            raise ScopeError("plan overlaps an unrelated registered run")
        runner.apply(doc, max_calls=caps["max_calls"], max_credits=0)
    actual = runner.query("""SELECT t.fingerprint,t.run_id,t.provider,t.league,t.season,t.dataset,t.credits,t.request
        FROM ingestion_members m JOIN ingestion_tasks t USING(fingerprint) WHERE m.run_id=?""", (run,))
    if (len(actual) != len(expected) or any(row["fingerprint"] not in expected
            or row["run_id"] != run or json.loads(row["request"]) != expected[row["fingerprint"]]
            or any(row[key] != expected[row["fingerprint"]][key] for key in ("provider", "league", "season", "dataset", "credits"))
            for row in actual)):
        raise ScopeError("registered membership does not match the plan")
    return expected


def _work(runner, path, archive, forbidden, fetch):
    doc = json.loads(path.read_bytes())
    expected = _register(runner, doc, forbidden)

    def fenced(task):
        if task != expected.get(task.get("fingerprint")):
            raise ScopeError("unexpected claimed request")
        return fetch(task)

    for _ in expected:
        result = runner.work(LEAGUE, doc["id"], fetch=fenced)
        if result is None or result["status"] in {"paused", "queued"}:
            break  # Let the next scheduled tick respect the runner's retry/lease clock.
    status = runner.status(doc["id"])
    if status["status"] != "active":
        path.rename(archive / path.name)
    return {"status": status["status"], "run": doc["id"], "tasks": status["tasks"], "calls": status["spend"]["calls"]}


def _latest_schedule(runner, observed_through):
    rows = runner.query("""SELECT t.request,t.observed_at,t.raw_key,t.raw_sha FROM ingestion_tasks t
        WHERE t.league='nba' AND t.provider='nba' AND t.season=? AND t.dataset='games'
        AND t.status='complete' AND t.raw_sha IS NOT NULL
        AND json_extract(t.request,'$.endpoint')=? AND json_extract(t.request,'$.params')=?
        AND t.observed_at <= ?
        AND EXISTS (SELECT 1 FROM json_each(t.manifests) part WHERE json_extract(part.value,'$.rows')>0)
        ORDER BY t.observed_at DESC,t.fingerprint DESC LIMIT 1""",
        (SEASON, datasets.NBA_SCHEDULE, encode(SCHEDULE_PARAMS).decode(), instant(observed_through.timestamp())))
    return rows[0] if rows else None


def _schedule_rows(store, ref):
    raw = store.get(ref["raw_key"], ref["raw_sha"])
    if raw is None:
        raise OSError("published schedule archive missing")
    payload = json.loads(gzip.decompress(raw))
    task = json.loads(ref["request"])
    rows = datasets.normalize(task, payload, ref["observed_at"])
    # The stock game normalizer has no NBA end-clock mapping. Do not infer a final clock from receipt.
    if "leagueSchedule" in payload:
        source = (game for day in payload["leagueSchedule"]["gameDates"] for game in day["games"])
    else:
        source = datasets._result_set(payload, "SeasonGames")
    ends = {
        datasets._nba_id(game.get("gameId")): game.get("finalAt") or game.get("final_at")
        for game in source
    }
    for row in rows:
        row["final_at"] = ends.get(row["game_id"])
    return rows


def _finals(rows, now):
    fields = ("game_id", "tip_utc", "home_id", "away_id", "season_type", "status",
              "provider", "league", "season", "known_at", "received_at", "final_at")
    return [{key: row[key] for key in fields} for row in rows if _eligible(row, now)]


def _box_plan(runner, finals, now, forbidden):
    doc = datasets.plan(LEAGUE, BOX_ENDPOINTS, SEASON, SEASON, schedule=finals, vintage=now)
    requests = {(task["dataset"], encode(task["params"]).decode()): task for task in doc["tasks"]}
    covered, blocked = set(), set()
    for task in doc["tasks"]:
        if fingerprint(task) in forbidden:
            blocked.add((task["dataset"], encode(task["params"]).decode()))
    rows = runner.query("""SELECT t.dataset,json_extract(t.request,'$.params') AS params,t.status,t.observed_at,
          (SELECT COALESCE(SUM(json_extract(p.value,'$.rows')),0) FROM json_each(t.manifests) p
           WHERE json_extract(p.value,'$.dataset')=t.dataset) AS primary_rows,
          EXISTS (SELECT 1 FROM json_each(t.manifests) p WHERE json_extract(p.value,'$.dataset')='boxscores'
           AND json_extract(p.value,'$.rows')>0) AS players
        FROM ingestion_tasks t WHERE t.provider='nba' AND t.league='nba' AND t.season=?
        AND (t.dataset='teams' AND json_extract(t.request,'$.endpoint')=?
          OR t.dataset='advanced' AND json_extract(t.request,'$.endpoint')=?)
        AND json_extract(t.request,'$.params.GameID') IN (SELECT value FROM json_each(?))""",
        (SEASON, datasets.NBA_BOX, datasets.NBA_ADVANCED, encode([g["game_id"] for g in finals]).decode())) if requests else []
    clocks = {
        row["game_id"]: (datasets._dt(row["tip_utc"]), datasets._dt(row["final_at"]))
        for row in finals
    }
    for row in rows:
        key = row["dataset"], row["params"]
        if key not in requests:
            continue
        observed = datasets._dt(row["observed_at"])
        tip, end = clocks[requests[key]["params"]["GameID"]]
        if (row["status"] == "complete" and row["primary_rows"] >= 2
                and (row["dataset"] == "advanced" or row["players"])
                and observed is not None and tip < observed <= now and (end is None or end <= observed)):
            covered.add(key)
        else:
            blocked.add(key)  # Pending own plans are resumed separately; other runs are never claimed.
    missing = requests.keys() - covered - blocked
    ordered = sorted((requests[key] for key in missing), key=lambda t: (t["date"], t["params"]["GameID"], t["dataset"]))
    tasks = [dict(task, vintage=PREFIX + "boxes") for task in ordered[:BOX_CAP]]
    status = dict(eligible_finals=len(finals), published=len(covered), blocked=len(blocked - covered), new=len(tasks), remaining=len(missing) - len(tasks))
    games = {task["params"]["GameID"] for task in tasks}
    return seal_plan(dict(doc, capture="boxes", tasks=tasks), LEAGUE, [g for g in finals if g["game_id"] in games]), status


def _capture(state, runner, force, forbidden, fetch):
    pending, archive = state / "pending", state / "plans"
    pending.mkdir(exist_ok=True)
    archive.mkdir(exist_ok=True)
    now = datetime.fromtimestamp(runner.now(), UTC)
    if now < START:
        return {"status": "before_start"}
    lo, slot = _window(now, force)
    schedule_work = sorted(pending.glob("schedule-*.json"))
    ref = _latest_schedule(runner, now)
    rows = None
    due = bool(slot and (ref is None or datasets._dt(ref["observed_at"]) < lo))
    if not schedule_work and not due and slot and slot.endswith(":force"):
        if json.loads(ref["request"]).get("vintage") != PREFIX + slot:
            rows = _schedule_rows(runner.store, ref)
            due = any(
                row["status"] == "in_progress" and row["season_type"] == "regular"
                and (tip := datasets._dt(row["tip_utc"])) is not None and START <= tip < now
                for row in rows
            )
    schedule_status = {"status": "waiting_for_window" if slot is None else "reused"}
    if not schedule_work and due:
        name = f"schedule-{slot.replace(':', '-')}.json"
        if (archive / name).exists():
            previous = json.loads((archive / name).read_bytes())
            _validate(previous, forbidden)
            schedule_status = {"status": "unavailable_this_window", "run": previous["id"]}
        else:
            plan = datasets.plan(LEAGUE, ("games",), SEASON, SEASON, vintage=now)
            plan["tasks"][0]["vintage"] = PREFIX + slot
            doc = seal_plan(dict(plan, capture="schedule"), LEAGUE)
            path = pending / name
            _atomic_write(path, encode(doc), create_only=True)
            schedule_work = [path]
    if schedule_work:
        schedule_status = _work(runner, schedule_work[0], archive, forbidden, fetch)
        now = datetime.fromtimestamp(runner.now(), UTC)
        ref = _latest_schedule(runner, now)
        rows = None
        if schedule_status["status"] == "complete" and (ref is None or (lo is not None and datasets._dt(ref["observed_at"]) < lo)):
            schedule_status["status"] = "no_current_schedule_rows"
    if ref:
        schedule_status["latest_receipt"] = ref["observed_at"]
    box_work = sorted(pending.glob("boxes-*.json"))
    box_status = {"status": "schedule_unavailable" if ref is None else "nothing_new"}
    if not box_work and ref:
        if rows is None:
            rows = _schedule_rows(runner.store, ref)
        doc, summary = _box_plan(runner, _finals(rows, now), now, forbidden)
        box_status.update(summary)
        if doc["tasks"]:
            path = pending / f"boxes-{doc['id']}.json"
            _atomic_write(path, encode(doc), create_only=True)
            box_work = [path]
        elif summary["blocked"]:
            box_status["status"] = "blocked"
    if box_work:
        box_status.update(_work(runner, box_work[0], archive, forbidden, fetch))
    return {"status": "checked", "schedule": schedule_status, "boxes": box_status}


def main(state, force=False, *, runner=None, fetch=datasets.fetch):
    root = Path(state)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    state = root / "capture"
    state.mkdir(mode=0o700, exist_ok=True)
    with (state / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "busy"}
        try:
            forbidden = {fingerprint(task) for task in json.loads(ORIGINAL.read_bytes())["tasks"]}
            result = _capture(state, runner or Ingestion(CloudflareStore()), force, forbidden, fetch)
        except Exception as exc:
            # No raw provider content, credentials, headers, or scores in operator output.
            result = {"status": "blocked" if isinstance(exc, ScopeError) else "error", "error": type(exc).__name__}
        _atomic_write(root / "capture-status.json", encode(result))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--force", action="store_true", help="attempt a pre-10:00 UTC refresh if one is not already published today")
    args = parser.parse_args()
    result = main(args.state, args.force)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(int(result["status"] in {"error", "blocked"}))
