"""Pure ingestion planning and canonical normalization; fetch is the only HTTP boundary."""

import asyncio
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import gzip
import io
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo
import zlib

import httpx

from ..providers import SPORTS, required

UTC = timezone.utc
EASTERN = ZoneInfo("America/New_York")
ODDS_START = datetime(2020, 6, 6, tzinfo=UTC)
ODDS_FIVE_MIN = datetime(2022, 9, 1, tzinfo=UTC)
ODDS_PARAMS = dict(
    regions="us", markets="h2h,spreads,totals", oddsFormat="decimal", dateFormat="iso"
)
NBA_SCHEDULE = "/stats/scheduleleaguev2"
NBA_SCOREBOARD = "/static/json/liveData/scoreboard/todaysScoreboard_00.json"
NBA_PLAYS = "/stats/playbyplayv3"
NBA_BOX = "/stats/boxscoretraditionalv3"
NBA_ADVANCED = "/stats/boxscoreadvancedv3"
NBA_LOGS = "/stats/playergamelogs"
SGO_EVENTS = "/v2/events/"
CBBD_LIMITS = {
    "/games": 3000,
    "/games/players": 1000,
    "/games/teams": 3000,
    "/lines": 3000,
}
DATASETS = {"games", "players", "plays", "odds", "teams", "advanced"}
MAX_BODY_BYTES = 64 * 1024 * 1024


def _dt(value):
    if not isinstance(value, (str, datetime)):
        return None
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError:
        return None
    return (
        parsed.astimezone(UTC)
        if parsed.tzinfo is not None and parsed.year > 1900
        else None
    )


def _iso(value):
    return value.isoformat() if value is not None else None


def _timestamp(value):
    return _iso(_dt(value))


def _int(value):
    if isinstance(value, bool):
        return None
    try:
        converted = int(value)
        return converted if not isinstance(value, float) or converted == value else None
    except (ValueError, TypeError, OverflowError):
        return None


def _number(value):
    try:
        converted = float(value)
        return (
            converted
            if not isinstance(value, bool) and math.isfinite(converted)
            else None
        )
    except (ValueError, TypeError, OverflowError):
        return None


def _id(value):
    return (
        str(value).strip()
        if isinstance(value, (str, int))
        and not isinstance(value, bool)
        and str(value).strip() not in {"", "0"}
        else None
    )


def _bool(value):
    if isinstance(value, bool):
        return value
    return {
        "0": False,
        "1": True,
        "true": True,
        "false": False,
        "no": False,
        "yes": True,
    }.get(str(value).lower())


def _text(value):
    return value.strip() or None if isinstance(value, str) else None


def _season(league, year):
    return f"{year}-{(year + 1) % 100:02d}" if league == "nba" else str(year + 1)


def _season_year(league, value):
    value = str(value)
    if re.fullmatch(r"\d{4}", value):
        return int(value) - (league == "ncaa")
    if re.fullmatch(r"\d{4}-\d{2}", value):
        year = int(value[:4])
        if value == _season("nba", year):
            return year
    raise ValueError("Use a season such as 2023-24 or an NCAA ending year such as 2024")


def _active_season(league, when):
    return _season(league, when.year - (when.month < 7))


def _task(
    provider, league, dataset, season, day, endpoint, params=None, credits=0, **extra
):
    return dict(
        provider=provider,
        league=league,
        dataset=dataset,
        season=season,
        date=day,
        endpoint=endpoint,
        params=params or {},
        credits=credits,
        **extra,
    )


def _result(tasks, coverage, **config):
    return dict(
        tasks=tasks,
        coverage=coverage,
        calls=len(tasks),
        credits=sum(row["credits"] for row in tasks),
        **config,
    )


def _nba_id(value):
    value = _id(value)
    return value.zfill(10) if value and re.fullmatch(r"[0-9]{1,10}", value) else None


def _schedule_rows(league, schedule):
    rows = {}
    for row in schedule:
        if row.get("league", league) != league:
            continue
        game_id = (
            _nba_id(row.get("game_id")) if league == "nba" else _id(row.get("game_id"))
        )
        if not game_id:
            continue
        previous = rows.get(game_id)
        if previous is None or (
            _dt(row.get("known_at")) or datetime.min.replace(tzinfo=UTC)
        ) >= (_dt(previous.get("known_at")) or datetime.min.replace(tzinfo=UTC)):
            rows[game_id] = dict(row, game_id=game_id)
    return rows


def _windows(first, stop, days):
    while first < stop:
        end = min(first + timedelta(days=days), stop)
        yield first, end
        first = end


def _cbb_task(dataset, season, start, end, **extra):
    endpoint = {
        "games": "/games",
        "players": "/games/players",
        "odds": "/lines",
        "teams": "/games/teams",
    }[dataset]
    # CBBD SQL uses inclusive bounds; its API dates have millisecond precision.
    lo = datetime.combine(start, time(), UTC)
    hi = datetime.combine(end, time(), UTC) - timedelta(milliseconds=1)
    return _task(
        "cbbd",
        "ncaa",
        dataset,
        season,
        start.isoformat(),
        endpoint,
        dict(
            season=int(season),
            startDateRange=lo.isoformat(),
            endDateRange=hi.isoformat(),
        ),
        1,
        **extra,
    )


def _snapshots(games, policy, pilot_days, cutoff):
    days = defaultdict(list)
    for game, tip in games:
        game_type = game.get("season_type") or _nba_type(game["game_id"])
        if policy != "pilot" or game_type in {None, "regular", "Regular Season"}:
            days[tip.astimezone(EASTERN).date()].append(tip)
    dates = sorted(days)
    if policy == "pilot" and len(dates) > pilot_days:
        dates = [
            dates[i * (len(dates) - 1) // max(1, pilot_days - 1)]
            for i in range(pilot_days)
        ]
    snapshots = set()

    def add(value):
        if ODDS_START <= value <= cutoff:
            interval = 5 if value >= ODDS_FIVE_MIN else 10
            snapshots.add(
                value.replace(
                    minute=value.minute // interval * interval, second=0, microsecond=0
                )
            )

    for day in dates:
        tips = sorted(days[day])
        if policy == "pilot":
            for tip in (
                (tips[0], tips[-1])
                if tips[-1] - tips[0] >= timedelta(hours=2)
                else (tips[0],)
            ):
                for minutes in (360, 15):
                    add(tip - timedelta(minutes=minutes))
        elif policy == "pregame":
            for tip in tips:
                for minutes in (1440, 360, 60, 15, 5):
                    add(tip - timedelta(minutes=minutes))
        else:  # Dense windows, never full days or the offseason.
            for tip in tips:
                for minutes in range(0, 181, 5):
                    add(tip + timedelta(minutes=minutes))
    return sorted(snapshots), len(dates)


def plan(
    league,
    datasets,
    from_season,
    to_season,
    schedule=(),
    odds_policy="pilot",
    pilot_days=7,
    vintage=None,
):
    """Build an offline plan. Missing games/tips are reported, never guessed."""
    if league not in SPORTS:
        raise ValueError("league must be nba or ncaa")
    names = {
        name.strip()
        for name in (datasets.split(",") if isinstance(datasets, str) else datasets)
    }
    if not names or names - DATASETS:
        raise ValueError(f"datasets must be chosen from {', '.join(sorted(DATASETS))}")
    if (
        odds_policy not in {"pilot", "pregame", "dense"}
        or not isinstance(pilot_days, int)
        or not 1 <= pilot_days <= 30
    ):
        raise ValueError(
            "odds policy must be pilot, pregame or dense; pilot days must be 1–30"
        )
    first, last = (_season_year(league, value) for value in (from_season, to_season))
    cutoff = (
        _dt(vintage)
        if vintage is not None
        else datetime.combine(datetime.now(UTC).date(), time(), UTC)
    )
    if (
        cutoff is None
        and isinstance(vintage, str)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", vintage)
    ):
        cutoff = datetime.combine(date.fromisoformat(vintage), time.max, UTC)
    if cutoff is None:
        raise ValueError("vintage must be an ISO day or an offset-aware timestamp")
    if (
        not 1946
        <= first
        <= last
        <= _season_year(league, _active_season(league, cutoff))
    ):
        raise ValueError("invalid or future season range")
    rows = _schedule_rows(league, schedule)
    current = _active_season(league, cutoff)
    tasks, missing, by_season = [], [], {}
    pilot_season = None
    seen_snapshots = set()
    for year in range(first, last + 1):
        season = _season(league, year)
        exact = []
        season_rows = []
        for game in rows.values():
            known = _dt(game.get("known_at"))
            if known and known > cutoff and game.get("status") != "final":
                continue
            tip = _dt(game.get("tip_utc"))
            game_season = str(
                game.get("season") or (_active_season(league, tip) if tip else "")
            )
            if game_season != season or game.get("status") in {
                "cancelled",
                "canceled",
                "postponed",
            }:
                continue
            season_rows.append((game, tip))
            if tip and tip < cutoff and tip.date() < cutoff.date():
                exact.append((game, tip))
        by_season[season] = dict(
            schedule_rows=len(season_rows), exact_past_tips=len(exact)
        )
        start, stop = date(year, 7, 1), min(date(year + 1, 7, 1), cutoff.date())
        mutable = {"vintage": cutoff.date().isoformat()} if season == current else {}
        if league == "ncaa":
            ncaa_min = {
                "games": 1949,
                "players": 2003,
                "teams": 2003,
                "odds": 2013,
                "plays": 2006,
            }
            if "advanced" in names:
                missing.append(
                    dict(
                        season=season,
                        dataset="advanced",
                        reason="NBA advanced box-score format only",
                    )
                )
            for dataset in sorted(names - {"advanced"}):
                if year + 1 < ncaa_min[dataset] and not (
                    dataset == "plays" and year + 1 == 2003
                ):
                    missing.append(
                        dict(
                            season=season,
                            dataset=dataset,
                            reason="outside documented CBBD coverage",
                        )
                    )
                    continue
                if dataset == "plays":
                    # UTC-day endpoint avoids one request per game when exact schedule dates are available.
                    days = sorted({tip.date().isoformat() for _, tip in exact})
                    tasks.extend(
                        _task(
                            "cbbd",
                            league,
                            dataset,
                            season,
                            day,
                            "/plays/date",
                            {"date": day},
                            1,
                        )
                        for day in days
                    )
                    undated = sorted(
                        game["game_id"]
                        for game, tip in season_rows
                        if tip is None
                        and game.get("status") == "final"
                        and game["game_id"].isdigit()
                    )
                    tasks.extend(
                        _task(
                            "cbbd",
                            league,
                            dataset,
                            season,
                            "season",
                            f"/plays/game/{game_id}",
                            credits=1,
                        )
                        for game_id in undated
                    )
                    if not days and not undated:
                        missing.append(
                            dict(
                                season=season,
                                dataset=dataset,
                                reason="requires schedule dates or final game IDs",
                            )
                        )
                else:
                    tasks.extend(
                        _cbb_task(dataset, season, lo, hi, **mutable)
                        for lo, hi in _windows(start, stop, 7)
                    )
            continue
        if "games" in names:
            tasks.append(
                _task(
                    "nba",
                    league,
                    "games",
                    season,
                    "season",
                    NBA_SCHEDULE,
                    dict(LeagueID="00", Season=season),
                    **mutable,
                )
            )
        if "players" in names:
            for season_type in (
                ("Regular Season", "PlayIn", "Playoffs")
                if year >= 2020
                else ("Regular Season", "Playoffs")
            ):
                params = dict(
                    DateFrom="",
                    DateTo="",
                    GameSegment="",
                    LastNGames=0,
                    LeagueID="00",
                    Location="",
                    MeasureType="",
                    Month=0,
                    OpponentTeamID="",
                    Outcome="",
                    PORound="",
                    PerMode="Totals",
                    Period=0,
                    PlayerID="",
                    Season=season,
                    SeasonSegment="",
                    SeasonType=season_type,
                    ShotClockRange="",
                    TeamID="",
                    VsConference="",
                    VsDivision="",
                )
                tasks.append(
                    _task(
                        "nba",
                        league,
                        "players",
                        season,
                        "season",
                        NBA_LOGS,
                        params,
                        **mutable,
                    )
                )
        for dataset in ("plays", "teams", "advanced"):
            if dataset not in names:
                continue
            candidates = [
                (game, tip)
                for game, tip in season_rows
                if game.get("status") == "final" and (tip is None or tip < cutoff)
            ]
            if not candidates:
                missing.append(
                    dict(
                        season=season,
                        dataset=dataset,
                        reason="requires final schedule game IDs",
                    )
                )
            for game, tip in sorted(candidates, key=lambda pair: pair[0]["game_id"]):
                params = dict(GameID=game["game_id"], StartPeriod=0, EndPeriod=0)
                if dataset != "plays":
                    params.update(StartRange=0, EndRange=0, RangeType=0)
                tasks.append(
                    _task(
                        "nba",
                        league,
                        dataset,
                        season,
                        tip.date().isoformat() if tip else "season",
                        {
                            "plays": NBA_PLAYS,
                            "teams": NBA_BOX,
                            "advanced": NBA_ADVANCED,
                        }[dataset],
                        params,
                    )
                )
        if "odds" not in names:
            continue
        if odds_policy == "pilot" and pilot_season is not None:
            missing.append(
                dict(
                    season=season, dataset="odds", reason="pilot limited to one season"
                )
            )
            continue
        snapshots, selected_days = _snapshots(exact, odds_policy, pilot_days, cutoff)
        if snapshots and odds_policy == "pilot":
            pilot_season = season
        if not snapshots:
            missing.append(
                dict(
                    season=season,
                    dataset="odds",
                    reason="no eligible exact tips in provider coverage",
                )
            )
        by_season[season]["odds_days"] = selected_days
        for snap in snapshots:
            if snap not in seen_snapshots:
                seen_snapshots.add(snap)
                request = snap.strftime("%Y-%m-%dT%H:%M:%SZ")
                tasks.append(
                    _task(
                        "odds",
                        league,
                        "odds",
                        season,
                        snap.date().isoformat(),
                        f"/v4/historical/sports/{SPORTS[league]}/odds",
                        dict(ODDS_PARAMS, date=request),
                        30,
                    )
                )
    return _result(
        tasks,
        dict(seasons=by_season, missing=missing, schedule_backed=bool(rows)),
        league=league,
        from_season=_season(league, first),
        to_season=_season(league, last),
        datasets=sorted(names),
        odds_policy=odds_policy,
        pilot_days=pilot_days,
        vintage=_iso(cutoff),
    )


def sync_plan(league, now, schedule=()):
    """Schedule bounded refreshes with a daily or five-minute request vintage."""
    current = _dt(now)
    if league not in SPORTS or current is None:
        raise ValueError("sync requires a supported league and offset-aware timestamp")
    season, today = _active_season(league, current), current.date()
    bucket = current.replace(minute=current.minute // 5 * 5, second=0, microsecond=0)
    vintage = _iso(bucket)
    day = today.isoformat()
    rows = _schedule_rows(league, schedule)
    tasks = []
    if league == "nba":
        tasks.extend(
            [
                _task(
                    "nba",
                    league,
                    "games",
                    season,
                    "season",
                    NBA_SCHEDULE,
                    dict(LeagueID="00", Season=season),
                    vintage=day,
                ),
                _task(
                    "nba", league, "games", season, day, NBA_SCOREBOARD, vintage=vintage
                ),
                _task(
                    "odds",
                    league,
                    "odds",
                    season,
                    day,
                    f"/v4/sports/{SPORTS[league]}/odds",
                    dict(ODDS_PARAMS),
                    3,
                    vintage=vintage,
                ),
            ]
        )
        for game in sorted(rows.values(), key=lambda row: row["game_id"]):
            tip = _dt(game.get("tip_utc"))
            if tip is None or not timedelta() <= current - tip <= timedelta(hours=24):
                continue
            game_id = game["game_id"]
            tasks.append(
                _task(
                    "nba",
                    league,
                    "plays",
                    season,
                    tip.date().isoformat(),
                    f"/static/json/liveData/playbyplay/playbyplay_{game_id}.json",
                    vintage=vintage,
                )
            )
            if game.get("status") == "final":
                tasks.append(
                    _task(
                        "nba",
                        league,
                        "teams",
                        season,
                        tip.date().isoformat(),
                        NBA_BOX,
                        dict(
                            GameID=game_id,
                            StartPeriod=0,
                            EndPeriod=0,
                            StartRange=0,
                            EndRange=0,
                            RangeType=0,
                        ),
                        vintage=day,
                    )
                )
    else:
        for dataset in ("games", "players", "odds"):
            tasks.append(
                _cbb_task(
                    dataset,
                    season,
                    today - timedelta(days=2),
                    today + timedelta(days=1),
                    vintage=vintage if dataset == "odds" else day,
                )
            )
        for offset in (1, 0):
            recent = (today - timedelta(days=offset)).isoformat()
            tasks.append(
                _task(
                    "cbbd",
                    league,
                    "plays",
                    season,
                    recent,
                    "/plays/date",
                    {"date": recent},
                    1,
                    vintage=vintage,
                )
            )
    return _result(
        tasks,
        dict(schedule_backed=bool(rows), missing=[]),
        league=league,
        vintage=vintage,
    )


def split_task(task, payload):
    """Replace a saturated CBBD date range with two nonoverlapping child requests."""
    cap = CBBD_LIMITS.get(task["endpoint"]) if task["provider"] == "cbbd" else None
    if cap is None or not isinstance(payload, list) or len(payload) < cap:
        return []
    params = task["params"]
    year = _season_year("ncaa", task["season"])
    lo = _dt(params.get("startDateRange")) or datetime(year, 7, 1, tzinfo=UTC)
    hi = _dt(params.get("endDateRange")) or datetime(
        year + 1, 7, 1, tzinfo=UTC
    ) - timedelta(milliseconds=1)
    step = timedelta(milliseconds=1)
    # Split at midnight while possible, then on smaller disjoint UTC windows.
    elapsed = (hi - lo) // step
    if elapsed <= 0:
        raise ValueError(
            "CBBD cap reached at minimum time range; partition by team or conference"
        )
    mid = lo + ((elapsed + 1) // 2) * step
    midnight = datetime.combine(mid.date(), time(), UTC)
    if lo < midnight <= hi:
        mid = midnight
    return [
        dict(
            task,
            date=start.date().isoformat(),
            params=dict(params, startDateRange=_iso(start), endDateRange=_iso(end)),
        )
        for start, end in ((lo, mid - step), (mid, hi))
    ]


async def _fetch(url, params, headers, *, nba_stats=False):
    async with asyncio.timeout(45):
        async with httpx.AsyncClient(
            timeout=30, follow_redirects=False, trust_env=nba_stats
        ) as client:
            async with client.stream(
                "GET", url, params=params, headers=headers
            ) as response:
                encoding = response.headers.get("content-encoding", "identity").lower()
                if encoding != "identity" and not (nba_stats and encoding == "gzip"):
                    raise RuntimeError(
                        "provider returned an unsupported content encoding"
                    )
                body = io.BytesIO()
                chunks = (
                    response.aiter_raw if encoding == "gzip" else response.aiter_bytes
                )
                async for chunk in chunks(chunk_size=65536):
                    if body.tell() + len(chunk) > MAX_BODY_BYTES:
                        raise RuntimeError("provider response exceeds safety limit")
                    body.write(chunk)
                if encoding == "gzip":
                    # Bound both the transfer and the expanded JSON before journaling it.
                    body.seek(0)
                    with gzip.GzipFile(fileobj=body) as compressed:
                        data = compressed.read(MAX_BODY_BYTES + 1)
                    if len(data) > MAX_BODY_BYTES:
                        raise RuntimeError("provider response exceeds safety limit")
                else:
                    data = body.getvalue()
                quota = {
                    key.lower(): value
                    for key, value in response.headers.items()
                    if key.lower() == "retry-after"
                    or key.lower().startswith(
                        ("x-requests-", "x-calllimit-", "x-ratelimit-", "ratelimit-")
                    )
                }
                return response.status_code, quota, data


def fetch(task):
    """Exactly one request to a fixed provider origin; never expose credentials in URLs/errors."""
    provider, endpoint, params = task["provider"], task["endpoint"], task["params"]
    if any(
        re.sub(r"[^a-z]", "", key.lower())
        in {"key", "apikey", "token", "authorization"}
        for key in params
    ):
        raise ValueError("credentials are not request parameters")
    headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
    nba_stats = provider == "nba" and endpoint in {
        NBA_SCHEDULE,
        NBA_PLAYS,
        NBA_LOGS,
        NBA_BOX,
        NBA_ADVANCED,
    }
    if nba_stats:
        from nba_api.stats.library.http import NBAStatsHTTP

        origin = "https://stats.nba.com"
        headers = {**NBAStatsHTTP.headers, "Accept-Encoding": "gzip"}
        params = sorted(params.items())
    elif provider == "nba" and (
        endpoint == NBA_SCOREBOARD
        or re.fullmatch(
            r"/static/json/liveData/playbyplay/playbyplay_[0-9]{10}\.json", endpoint
        )
    ):
        origin = "https://cdn.nba.com"
    elif provider == "cbbd" and (
        endpoint in {*CBBD_LIMITS, "/plays/date", "/info"}
        or re.fullmatch(r"/plays/game/[0-9]+", endpoint)
    ):
        origin = "https://api.collegebasketballdata.com"
        headers["Authorization"] = "Bearer " + required("CBBD_API_KEY")
    elif provider == "odds" and endpoint in {
        f"/v4/{mode}sports/{sport}/odds"
        for sport in SPORTS.values()
        for mode in ("", "historical/")
    }:
        origin = "https://api.the-odds-api.com"
        headers["x-api-key"] = required("ODDS_API_KEY")
    elif provider == "sportsgameodds" and endpoint == SGO_EVENTS:
        origin = "https://api.sportsgameodds.com"
        headers["x-api-key"] = required("SPORTS_ODDS_API_KEY_HEADER")
    else:
        raise ValueError("unsupported provider endpoint")
    try:
        return asyncio.run(
            _fetch(origin + endpoint, params, headers, nba_stats=nba_stats)
        )
    except (
        httpx.HTTPError,
        TimeoutError,
        ValueError,
        gzip.BadGzipFile,
        EOFError,
        zlib.error,
    ) as error:
        raise RuntimeError(
            f"{provider} response unavailable ({type(error).__name__})"
        ) from None


def _records(value):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError("expected provider array of records")
    return value


def _result_set(payload, name):
    if isinstance(payload, list):
        return _records(payload)
    if not isinstance(payload, dict):
        raise ValueError("expected NBA payload object")
    sets = payload.get("resultSets", payload.get("resultSet", []))
    for result in [sets] if isinstance(sets, dict) else sets:
        if result["name"] == name:
            return [
                dict(zip(result["headers"], values, strict=True))
                for values in result["rowSet"]
            ]
    raise ValueError(f"missing NBA {name} result set")


def _temporal(received, known=None):
    actual = _dt(known)
    if actual is not None and actual > received:
        raise ValueError("provider timestamp is after receipt")
    return dict(
        known_at=_iso(actual or received),
        received_at=_iso(received),
        reconstructed=bool(actual and actual < received),
    )


def _team_name(team):
    return (
        " ".join(
            part
            for part in (_text(team.get("teamCity")), _text(team.get("teamName")))
            if part
        )
        or None
    )


def _nba_type(game_id):
    return (
        {
            "001": "preseason",
            "002": "regular",
            "003": "all_star",
            "004": "postseason",
            "005": "play_in",
            "006": "cup_final",
        }.get(game_id[:3])
        if game_id
        else None
    )


def _nba_games(task, payload, received):
    if "leagueSchedule" in payload:
        league = payload["leagueSchedule"]
        if league.get("seasonYear") and league["seasonYear"] != task["season"]:
            raise ValueError("NBA schedule returned a different season")
        games = (
            game
            for day in _records(league["gameDates"])
            for game in _records(day["games"])
        )
    elif "scoreboard" in payload:
        games = _records(payload["scoreboard"]["games"])
    else:
        games = _result_set(payload, "SeasonGames")
    for game in games:
        game_id = _nba_id(game.get("gameId"))
        home, away = (
            game.get(f"{side}Team")
            or {
                key: game.get(f"{side}Team_{key}")
                for key in ("teamId", "teamName", "teamCity", "score")
            }
            for side in ("home", "away")
        )
        home_id, away_id = _id(home.get("teamId")), _id(away.get("teamId"))
        if not game_id or not home_id or not away_id or home_id == away_id:
            continue  # NBA placeholders, e.g. undetermined playoff matchups.
        label = str(game.get("gameStatusText", "")).lower()
        status = (
            "postponed"
            if "postpon" in label
            else "cancelled"
            if "cancel" in label
            else {1: "scheduled", 2: "in_progress", 3: "final"}.get(
                _int(game.get("gameStatus")), "unknown"
            )
        )
        tip = _timestamp(game.get("gameDateTimeUTC") or game.get("gameTimeUTC"))
        if status in {"postponed", "cancelled"} or "tbd" in label or "tba" in label:
            tip = None
        yield dict(
            game_id=game_id,
            tip_utc=tip,
            final_at=None,
            home_id=home_id,
            away_id=away_id,
            home_name=_team_name(home),
            away_name=_team_name(away),
            season_type=_nba_type(game_id),
            home_points=_int(home.get("score"))
            if status in {"final", "in_progress"}
            else None,
            away_points=_int(away.get("score"))
            if status in {"final", "in_progress"}
            else None,
            status=status,
            neutral=_bool(game.get("isNeutral")),
            **_temporal(received),
        )


def _ncaa_games(payload, received):
    for game in _records(payload):
        if not _id(game.get("id")):
            raise ValueError("CBBD game has no ID")
        yield dict(
            game_id=_id(game["id"]),
            source_id=_id(game.get("sourceId")),
            tip_utc=None
            if game.get("startTimeTbd")
            else _timestamp(game.get("startDate")),
            final_at=None,
            home_id=_id(game.get("homeTeamId")),
            away_id=_id(game.get("awayTeamId")),
            home_name=_text(game.get("homeTeam")),
            away_name=_text(game.get("awayTeam")),
            home_points=_int(game.get("homePoints")),
            away_points=_int(game.get("awayPoints")),
            status=str(game.get("status") or "unknown").lower(),
            neutral=_bool(game.get("neutralSite")),
            home_conference=_text(game.get("homeConference")),
            away_conference=_text(game.get("awayConference")),
            season_type=_text(game.get("seasonType")),
            **_temporal(received),
        )


def _clock(value):
    if isinstance(value, str):
        duration = re.fullmatch(r"PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", value)
        formatted = re.fullmatch(r"(\d+):([0-5]\d(?:\.\d+)?)", value)
        if match := duration or formatted:
            return int(match[1] or 0) * 60 + float(match[2] or 0)
    return _number(value)


_LOG_STATS = dict(
    points="PTS",
    assists="AST",
    rebounds="REB",
    turnovers="TOV",
    plus_minus="PLUS_MINUS",
    fgm="FGM",
    fga="FGA",
    fg3m="FG3M",
    fg3a="FG3A",
    ftm="FTM",
    fta="FTA",
    steals="STL",
    blocks="BLK",
    fouls="PF",
    offensive_rebounds="OREB",
    defensive_rebounds="DREB",
)
_BOX_STATS = dict(
    points="points",
    assists="assists",
    rebounds="reboundsTotal",
    turnovers="turnovers",
    plus_minus="plusMinusPoints",
    fgm="fieldGoalsMade",
    fga="fieldGoalsAttempted",
    fg3m="threePointersMade",
    fg3a="threePointersAttempted",
    ftm="freeThrowsMade",
    fta="freeThrowsAttempted",
    steals="steals",
    blocks="blocks",
    fouls="foulsPersonal",
    offensive_rebounds="reboundsOffensive",
    defensive_rebounds="reboundsDefensive",
)


def _counts(values, mapping):
    return {
        field: _number(values.get(key))
        if field == "plus_minus"
        else _int(values.get(key))
        for field, key in mapping.items()
    }


def _nested_stats(values, *, team=False):
    simple = {
        field: field
        for field in ("points", "assists", "turnovers", "steals", "blocks", "fouls")
    }
    stats = _counts(values, simple)
    if team:
        stats.update(
            {
                key: _int((values.get(key) or {}).get("total"))
                for key in ("points", "turnovers", "fouls")
            }
        )
    stats.update(
        {
            f"{prefix}{suffix}": _int((values.get(key) or {}).get(label))
            for prefix, key in (
                ("fg", "fieldGoals"),
                ("fg3", "threePointFieldGoals"),
                ("ft", "freeThrows"),
            )
            for suffix, label in (("m", "made"), ("a", "attempted"))
        }
    )
    stats.update(
        {
            field: _int((values.get("rebounds") or {}).get(key))
            for field, key in (
                ("rebounds", "total"),
                ("offensive_rebounds", "offensive"),
                ("defensive_rebounds", "defensive"),
            )
        }
    )
    return stats


def _minutes(value):
    if isinstance(value, str) and (":" in value or value.startswith("PT")):
        seconds = _clock(value)
        return seconds / 60 if seconds is not None else None
    return _number(value)


def _box_players(payload):
    if "boxScoreTraditional" in payload:
        box = payload["boxScoreTraditional"]
        for side in ("homeTeam", "awayTeam"):
            team = box[side]
            for player in _records(team["players"]):
                yield dict(
                    player,
                    gameId=box["gameId"],
                    teamId=team["teamId"],
                    **player["statistics"],
                )
    else:
        yield from _result_set(payload, "PlayerStats")


def _players(task, payload, received, schedule):
    if task["provider"] == "cbbd":
        provider_rows = (
            dict(
                game_id=_id(team.get("gameId")),
                player_id=_id(player.get("athleteId")),
                team_id=_id(team.get("teamId")),
                name=_text(player.get("name")),
                minutes=_minutes(player.get("minutes")),
                starter=_bool(player.get("starter")),
                position=_text(player.get("position")),
                plus_minus=None,
                **_nested_stats(player),
            )
            for team in _records(payload)
            for player in _records(team["players"])
        )
    elif task["endpoint"] == NBA_LOGS:
        provider_rows = (
            dict(
                game_id=_nba_id(player.get("GAME_ID")),
                player_id=_id(player.get("PLAYER_ID")),
                team_id=_id(player.get("TEAM_ID")),
                name=_text(player.get("PLAYER_NAME")),
                minutes=_minutes(player.get("MIN")),
                starter=None,
                game_date=_text(player.get("GAME_DATE")),
                **_counts(player, _LOG_STATS),
            )
            for player in _result_set(payload, "PlayerGameLogs")
        )
    else:

        def box_rows():
            for player in _box_players(payload):
                minutes = _minutes(player.get("minutes"))
                position = _text(player.get("position"))
                dnp = bool(player.get("comment") and not minutes)
                yield dict(
                    game_id=_nba_id(player.get("gameId")),
                    player_id=_id(player.get("personId")),
                    team_id=_id(player.get("teamId")),
                    name=" ".join(
                        str(player.get(key) or "")
                        for key in ("firstName", "familyName")
                    ).strip()
                    or None,
                    minutes=None if dnp else minutes,
                    starter=bool(position)
                    if "position" in player and minutes and not dnp
                    else None,
                    position=position,
                    dnp=dnp,
                    **_counts({} if dnp else player, _BOX_STATS),
                )

        provider_rows = box_rows()
    for player in provider_rows:
        if not all(player[key] for key in ("game_id", "player_id", "team_id")):
            raise ValueError("player record is missing canonical IDs")
        game = schedule.get(player["game_id"], {})
        yield dict(
            player,
            tip_utc=game.get("tip_utc"),
            **_temporal(
                received,
                game.get("final_at") if game.get("status") == "final" else None,
            ),
        )


def _teams(task, payload, received, schedule):
    if task["provider"] == "cbbd":
        rows = (
            (
                row.get("gameId"),
                row.get("teamId"),
                dict(
                    _nested_stats(row["teamStats"], team=True),
                    pace=_number(row.get("pace")),
                    possessions=_number(row["teamStats"].get("possessions")),
                ),
                row.get("gameMinutes"),
            )
            for row in _records(payload)
        )
    elif "boxScoreTraditional" in payload:
        box = payload["boxScoreTraditional"]
        rows = (
            (
                box["gameId"],
                team["teamId"],
                _counts(team["statistics"], _BOX_STATS),
                team["statistics"].get("minutes"),
            )
            for team in (box["homeTeam"], box["awayTeam"])
        )
    else:
        rows = (
            (
                row.get("gameId"),
                row.get("teamId"),
                _counts(row, _BOX_STATS),
                row.get("minutes"),
            )
            for row in _result_set(payload, "TeamStats")
        )
    for game_id, team_id, stats, minutes in rows:
        game_id = _nba_id(game_id) if task["league"] == "nba" else _id(game_id)
        team_id = _id(team_id)
        if not game_id or not team_id:
            raise ValueError("team box score is missing canonical IDs")
        game = schedule.get(game_id, {})
        yield dict(
            game_id=game_id,
            team_id=team_id,
            minutes=_minutes(minutes),
            **stats,
            **_temporal(
                received,
                game.get("final_at") if game.get("status") == "final" else None,
            ),
        )


_ADVANCED_STATS = dict(
    offense_rating="offensiveRating",
    defense_rating="defensiveRating",
    net_rating="netRating",
    pace="pace",
    possessions="possessions",
    usage="usagePercentage",
    true_shooting="trueShootingPercentage",
)


def _advanced(payload, received, schedule):
    if "boxScoreAdvanced" in payload:
        box = payload["boxScoreAdvanced"]

        def nested():
            for side in ("homeTeam", "awayTeam"):
                team = box[side]
                common = dict(gameId=box["gameId"], teamId=team["teamId"])
                yield dict(common, **team["statistics"])
                for player in _records(team["players"]):
                    yield dict(
                        common, personId=player["personId"], **player["statistics"]
                    )

        rows = nested()
    else:
        rows = (
            *_result_set(payload, "TeamStats"),
            *_result_set(payload, "PlayerStats"),
        )
    for row in rows:
        game_id, team_id = _nba_id(row.get("gameId")), _id(row.get("teamId"))
        if not game_id or not team_id:
            raise ValueError("advanced box score is missing canonical IDs")
        game = schedule.get(game_id, {})
        yield dict(
            game_id=game_id,
            team_id=team_id,
            player_id=_id(row.get("personId")),
            tip_utc=game.get("tip_utc"),
            **{key: _number(row.get(value)) for key, value in _ADVANCED_STATS.items()},
            **_temporal(
                received,
                game.get("final_at") if game.get("status") == "final" else None,
            ),
        )


def _plays(task, payload, received):
    ncaa = task["provider"] == "cbbd"
    if ncaa:
        acts = ((action.get("gameId"), action) for action in _records(payload))
    elif isinstance(payload, dict) and "game" in payload:
        game = payload["game"]
        acts = ((game["gameId"], action) for action in _records(game["actions"]))
    else:
        acts = (
            (action.get("gameId"), action)
            for action in _result_set(payload, "PlayByPlay")
        )
    sequences = defaultdict(int)
    for raw_id, action in acts:
        game_id = _id(raw_id) if ncaa else _nba_id(raw_id)
        period = _int(action.get("period"))
        if not game_id or period is None or period < 1:
            raise ValueError("play is missing game ID or valid period")
        if ncaa:
            sequences[game_id] += (
                1  # CBBD delivers period/clock ordered plays; `id` is not a play sequence.
            )
            participants = [
                _id(person.get("id"))
                for person in _records(action.get("participants") or [])
            ]
            shooter = _id(
                ((action.get("shotInfo") or {}).get("shooter") or {}).get("id")
            )
            player = shooter or (participants[0] if len(participants) == 1 else None)
            act = dict(
                sequence=sequences[game_id],
                event_id=_id(action.get("id")),
                period=period,
                clock=_clock(action.get("secondsRemaining", action.get("clock"))),
                event_at=_timestamp(action.get("wallclock")),
                team_id=_id(action.get("teamId")),
                player_id=player,
                home_score=_int(action.get("homeScore")),
                away_score=_int(action.get("awayScore")),
                kind=_text(action.get("playType")),
                description=_text(action.get("playText")),
            )
        else:
            participants = [
                _id(person) for person in action.get("personIdsFilter") or []
            ]
            player = _id(action.get("personId"))
            kind = _text(action.get("actionType"))
            subtype = _text(action.get("subType"))
            act = dict(
                sequence=_int(action.get("actionNumber")),
                event_id=_id(action.get("actionId")),
                period=period,
                clock=_clock(action.get("clock")),
                event_at=_timestamp(action.get("timeActual")),
                team_id=_id(action.get("teamId")),
                player_id=player,
                home_score=_int(action.get("scoreHome")),
                away_score=_int(action.get("scoreAway")),
                kind=kind,
                subtype=subtype,
                description=_text(action.get("description")),
            )
            if kind == "substitution" and subtype in {"in", "out"}:
                act[
                    "incoming_player_id" if subtype == "in" else "outgoing_player_id"
                ] = player
        if act["sequence"] is None or act["clock"] is None or act["clock"] < 0:
            raise ValueError("play is missing sequence or valid clock")
        # Live edits can refer to an earlier action; don't backdate the revised record.
        knowledge = max(
            filter(None, (act["event_at"], _timestamp(action.get("edited")))),
            default=None,
        )
        yield dict(
            act,
            game_id=game_id,
            participants=list(dict.fromkeys(p for p in [player, *participants] if p)),
            **_temporal(received, knowledge),
        )


def _alias(value):
    return re.sub(r"[^a-z0-9]", "", (_text(value) or "").lower())


@lru_cache(maxsize=1)
def _nba_aliases():
    from nba_api.stats.static.teams import get_teams

    aliases = {
        "losangelesclippers": "1610612746",
        "laclippers": "1610612746",
        "njn": "1610612751",
        "newjerseynets": "1610612751",
        "nohornets": "1610612740",
        "neworleanshornets": "1610612740",
        "charlottebobcats": "1610612766",
        "cha": "1610612766",
        "phx": "1610612756",
        "bkn": "1610612751",
    }
    for team in get_teams():
        for key in ("abbreviation", "full_name", "nickname"):
            aliases.setdefault(_alias(team[key]), str(team["id"]))
    return aliases


def _odds_matches(league, schedule):
    aliases = _nba_aliases() if league == "nba" else {}
    matches = defaultdict(set)
    for game in schedule.values():
        tip = _dt(game.get("tip_utc"))
        if tip is None or game.get("status") in {"cancelled", "canceled", "postponed"}:
            continue
        home, away = (
            aliases.get(
                _alias(game.get(f"{side}_name")), _alias(game.get(f"{side}_name"))
            )
            for side in ("home", "away")
        )
        if league == "nba":
            home, away = (
                _id(game.get("home_id")) or home,
                _id(game.get("away_id")) or away,
            )
        if home and away and home != away:
            matches[home, away, tip].add((game["game_id"], False))
            if game.get("neutral"):
                matches[away, home, tip].add((game["game_id"], True))
    return aliases, matches


def _odds(task, payload, received, schedule):
    requested = _dt(task["params"].get("date")) or _dt(task.get("vintage")) or received
    historical = task["endpoint"].startswith("/v4/historical/")
    if historical:
        snapshot = _dt(payload["timestamp"])
        if snapshot is None or snapshot > requested or snapshot > received:
            raise ValueError(
                "historical odds snapshot must precede the request and receipt"
            )
        events = _records(payload["data"])
    else:
        snapshot, events = received, _records(payload)
    aliases, matches = _odds_matches(task["league"], schedule)
    for event in events:
        event_id = _id(event.get("id"))
        tip = _dt(event.get("commence_time"))
        if event_id is None or tip is None:
            raise ValueError("odds event is missing ID or exact tip")
        home_name, away_name = (
            _text(event.get(f"{side}_team")) for side in ("home", "away")
        )
        home, away = (
            aliases.get(_alias(name), _alias(name)) for name in (home_name, away_name)
        )
        candidates = matches.get((home, away, tip), ())
        game_id, reverse = (
            next(iter(candidates)) if len(candidates) == 1 else (None, False)
        )
        for book in _records(event["bookmakers"]):
            bookmaker = _id(book.get("key"))
            if not bookmaker:
                raise ValueError("odds bookmaker has no provider key")
            book_update = _dt(book.get("last_update"))
            for market in _records(book["markets"]):
                key = market["key"]
                if key not in {"h2h", "spreads", "totals"}:
                    continue
                market_update = _dt(market.get("last_update"))
                update = market_update or book_update
                known = max(snapshot, update) if historical and update else snapshot
                for quote in _records(market["outcomes"]):
                    label = _alias(quote.get("name"))
                    token = aliases.get(label, label)
                    side = (
                        label
                        if key == "totals" and label in {"over", "under"}
                        else None
                    )
                    if key != "totals" and token:
                        if token == home:
                            side = "away" if reverse else "home"
                        elif token == away:
                            side = "home" if reverse else "away"
                    price, line = (
                        _number(quote.get("price")),
                        _number(quote.get("point")),
                    )
                    if (
                        not side
                        or price is None
                        or price <= 1
                        or (key != "h2h" and line is None)
                    ):
                        continue  # Invalid outcome stays in immutable raw; don't fabricate a canonical quote.
                    yield dict(
                        game_id=game_id,
                        event_id=event_id,
                        tip_utc=_iso(tip),
                        home_name=home_name,
                        away_name=away_name,
                        bookmaker=bookmaker,
                        market=key,
                        side=side,
                        odds=price,
                        line=line,
                        line_type="observed",
                        odds_format="decimal",
                        provider_updated_at=_iso(update),
                        snapshot_at=_iso(snapshot),
                        bookmaker_updated_at=_iso(book_update),
                        market_updated_at=_iso(market_update),
                        match_status="matched"
                        if game_id
                        else "ambiguous"
                        if candidates
                        else "unmatched",
                        requested_at=_iso(requested),
                        **_temporal(received, _iso(known)),
                    )


def _american(value):
    value = _number(value)
    return (
        (1 + value / 100 if value > 0 else 1 - 100 / value)
        if value is not None and abs(value) >= 100
        else None
    )


def _cbb_lines(payload, received, schedule):
    for event in _records(payload):
        game_id = _id(event.get("gameId"))
        if not game_id:
            raise ValueError("CBBD line has no game ID")
        # Lines do not have a time-TBD flag; use only confirmed schedule time.
        tip = _timestamp(schedule.get(game_id, {}).get("tip_utc"))
        for book in _records(event["lines"]):
            bookmaker = _text(book.get("provider"))
            if not bookmaker:
                raise ValueError("CBBD line has no provider")
            common = dict(
                game_id=game_id,
                event_id=game_id,
                tip_utc=tip,
                home_name=_text(event.get("homeTeam")),
                away_name=_text(event.get("awayTeam")),
                bookmaker=bookmaker,
                snapshot_at=None,
                requested_at=None,
                provider_updated_at=None,
                odds_format="decimal",
                **_temporal(received),
            )
            for side in ("home", "away"):
                odds = _american(book.get(side + "Moneyline"))
                if odds is not None:
                    yield dict(
                        common,
                        market="h2h",
                        side=side,
                        odds=odds,
                        line=None,
                        line_type="reported",
                    )
            for suffix, line_type in (("", "reported"), ("Open", "opening")):
                spread, total = (
                    _number(book.get("spread" + suffix)),
                    _number(book.get("overUnder" + suffix)),
                )
                if spread is not None:
                    for side, points in (("home", spread), ("away", -spread)):
                        yield dict(
                            common,
                            market="spreads",
                            side=side,
                            odds=None,
                            line=points,
                            line_type=line_type,
                        )
                if total is not None:
                    for side in ("over", "under"):
                        yield dict(
                            common,
                            market="totals",
                            side=side,
                            odds=None,
                            line=total,
                            line_type=line_type,
                        )


def normalize(task, payload, received_at, schedule=()):
    """Normalize parsed JSON to typed primitives, preserving source and knowledge times."""
    received = _dt(received_at)
    if received is None:
        raise ValueError("received_at must be an offset-aware timestamp")
    dataset, provider, league = task["dataset"], task["provider"], task["league"]
    if dataset == "games":
        rows = (
            _nba_games(task, payload, received)
            if provider == "nba"
            else _ncaa_games(payload, received)
        )
    elif dataset == "plays":
        rows = _plays(task, payload, received)
    elif dataset in {"odds", "players", "boxscores", "teams", "advanced"}:
        index = _schedule_rows(league, schedule)
        if dataset == "odds":
            rows = (
                _odds(task, payload, received, index)
                if provider == "odds"
                else _cbb_lines(payload, received, index)
            )
        elif dataset in {"players", "boxscores"}:
            rows = _players(task, payload, received, index)
        elif dataset == "advanced":
            rows = _advanced(payload, received, index)
        else:
            rows = _teams(task, payload, received, index)
    else:
        raise ValueError("unsupported provider dataset")
    keys = {
        "games": ("game_id",),
        "players": ("game_id", "player_id", "team_id"),
        "teams": ("game_id", "team_id"),
        "boxscores": ("game_id", "player_id", "team_id"),
        "advanced": ("game_id", "team_id", "player_id"),
        "plays": ("game_id", "sequence"),
        "odds": (
            "event_id",
            "bookmaker",
            "market",
            "side",
            "line_type",
            "line",
            "odds",
            "snapshot_at",
            "provider_updated_at",
        ),
    }[dataset]
    stats_plays = (
        provider == "nba" and dataset == "plays" and task["endpoint"] == NBA_PLAYS
    )
    if stats_plays:
        keys += ("event_id",)
    canonical = {}
    expected_id = _id(task["params"].get("GameID"))
    if dataset == "plays" and "playbyplay_" in task["endpoint"]:
        expected_id = task["endpoint"].rsplit("_", 1)[-1].removesuffix(".json")
    if dataset == "plays" and task["endpoint"].startswith("/plays/game/"):
        expected_id = task["endpoint"].rsplit("/", 1)[-1]
    if league == "nba":
        expected_id = _nba_id(expected_id)
    for row in rows:
        if expected_id and row["game_id"] != expected_id:
            raise ValueError("provider returned a different game ID")
        key = tuple(row[field] for field in keys)
        if key in canonical and any(
            canonical[key].get(field) != value for field, value in row.items()
        ):
            raise ValueError(f"conflicting duplicate {dataset} record")
        row.update(provider=provider, league=league, season=task["season"])
        canonical[key] = row
    if stats_plays:
        # Stats can use one action number for several distinct actions. Keep
        # response order within each tie and only renumber where needed.
        plays = sorted(
            canonical.values(), key=lambda row: (row["game_id"], row["sequence"])
        )
        previous_game = previous_number = previous_id = sequence = None
        for row in plays:
            game, number, event_id = row["game_id"], row["sequence"], row["event_id"]
            if game != previous_game:
                sequence = number
            else:
                if number == previous_number and (
                    event_id is None or previous_id is None
                ):
                    raise ValueError("tied NBA Stats plays are missing action IDs")
                sequence = max(number, sequence + 1)
            row["sequence"] = sequence
            previous_game, previous_number, previous_id = game, number, event_id
        return plays
    return list(canonical.values())


def arrow_schema(dataset):
    """Explicit versioned Parquet schema; UTC strings round-trip to JSON consumers unchanged."""
    import pyarrow as pa

    stats = "points assists rebounds turnovers fgm fga fg3m fg3a ftm fta steals blocks fouls offensive_rebounds defensive_rebounds"
    fields = {
        "games": (
            "game_id source_id tip_utc final_at home_id away_id home_name away_name home_conference away_conference status season_type",
            "home_points away_points",
            "",
            "neutral",
            "",
        ),
        "players": (
            "game_id player_id team_id name position tip_utc game_date",
            stats,
            "minutes plus_minus",
            "starter dnp",
            "",
        ),
        "advanced": (
            "game_id team_id player_id tip_utc",
            "",
            " ".join(_ADVANCED_STATS),
            "",
            "",
        ),
        "roster_memberships": (
            "game_id player_id team_id name valid_from valid_to provenance tip_utc",
            "",
            "",
            "",
            "",
        ),
        "teams": (
            "game_id team_id",
            stats,
            "minutes plus_minus pace possessions",
            "",
            "",
        ),
        "plays": (
            "game_id event_id event_at team_id player_id kind subtype description incoming_player_id outgoing_player_id",
            "sequence period home_score away_score",
            "clock",
            "",
            "participants",
        ),
        "odds": (
            "game_id event_id tip_utc home_name away_name bookmaker market side snapshot_at requested_at provider_updated_at bookmaker_updated_at market_updated_at line_type odds_format match_status",
            "",
            "odds line",
            "",
            "",
        ),
    }
    fields["boxscores"] = fields["players"]
    if dataset not in fields:
        raise ValueError("unknown canonical dataset")
    common = [
        (field, pa.string())
        for field in ("league", "season", "provider", "known_at", "received_at")
    ]
    common.append(("reconstructed", pa.bool_()))
    return pa.schema(
        common
        + [
            (field, kind)
            for names, kind in zip(
                fields[dataset],
                (
                    pa.string(),
                    pa.int64(),
                    pa.float64(),
                    pa.bool_(),
                    pa.list_(pa.string()),
                ),
                strict=True,
            )
            for field in names.split()
        ],
        metadata={b"ballbuddy_schema": b"1", b"dataset": dataset.encode()},
    )


def parquet(dataset, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(
        rows if isinstance(rows, list) else list(rows), schema=arrow_schema(dataset)
    )
    with pa.BufferOutputStream() as output:
        pq.write_table(table, output, compression="zstd")
        return output.getvalue().to_pybytes()


def load_schedule(path):
    """Read a canonical games Parquet or JSON array. A missing tip stays missing."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("schedule file must be .json or .parquet")
    for row in _records(rows):
        if not _id(row.get("game_id")) or (
            row.get("tip_utc") is not None and _dt(row["tip_utc"]) is None
        ):
            raise ValueError(
                "schedule requires a game_id and an offset-aware tip_utc when known"
            )
        row["tip_utc"] = _timestamp(row.get("tip_utc"))
    return rows


def export_schedule(path, games):
    """Write canonical games as a reusable schedule without synthesizing tips."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        path.write_bytes(parquet("games", games))
    elif path.suffix.lower() == ".json":
        path.write_text(
            json.dumps(list(games), separators=(",", ":")), encoding="utf-8"
        )
    else:
        raise ValueError("schedule file must be .json or .parquet")
