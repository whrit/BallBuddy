"""Canonical game and event snapshots. No provider win probability is a feature."""

import json, re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Game:
    league: str
    game_id: str
    start: str
    home: str
    away: str
    home_points: int
    away_points: int
    neutral: bool = False
    home_conference: str = ""
    away_conference: str = ""


@dataclass(frozen=True)
class Event:
    game_id: str
    sequence: int
    remaining: float
    home_score: int
    away_score: int
    team: int  # home=1 away=-1 unknown=0
    kind: str
    observed_at: str = ""


def clock_seconds(s):
    s = str(s)
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", s)
    if m:
        return int(m[1]) * 60 + float(m[2])
    if ":" in s:
        a, b = s.split(":")
        return int(a) * 60 + float(b)
    return float(s)


def remaining(league, period, clock):
    periods, length = (4, 720) if league == "nba" else (2, 1200)
    return max(0, (periods - period) * length) + clock if period <= periods else clock


def nba_events(payload, home_id):
    game = payload["game"]
    out = []
    h = a = 0
    for x in sorted(game["actions"], key=lambda x: x["actionNumber"]):

        def score(value, prev):
            try:
                return int(value)
            except (TypeError, ValueError, OverflowError):
                return prev

        h = score(x.get("scoreHome"), h)
        a = score(x.get("scoreAway"), a)
        team = x.get("teamId")
        out.append(
            Event(
                str(game["gameId"]),
                int(x["actionNumber"]),
                remaining("nba", int(x["period"]), clock_seconds(x["clock"])),
                h,
                a,
                0 if not team else (1 if str(team) == str(home_id) else -1),
                str(x["actionType"]),
                x.get("timeActual", ""),
            )
        )
    return out


def ncaa_events(payload):
    out = []
    # Provider order is used; verify chronological ordering with real fixtures before production.
    for i, x in enumerate(payload):
        out.append(
            Event(
                str(x["gameId"]),
                i,
                remaining("ncaa", int(x["period"]), clock_seconds(x["clock"])),
                int(x["homeScore"]),
                int(x["awayScore"]),
                1
                if x.get("isHomeTeam") is True
                else -1
                if x.get("isHomeTeam") is False
                else 0,
                str(x["playType"]),
                x.get("wallclock") or "",
            )
        )
    return out


def nba_games(rows):
    groups = {}
    for r in rows:
        groups.setdefault(str(r["GAME_ID"]), []).append(r)
    out = []
    for gid, g in groups.items():
        h = [x for x in g if " vs. " in x["MATCHUP"]]
        a = [x for x in g if " @ " in x["MATCHUP"]]
        if len(h) != 1 or len(a) != 1:
            continue
        h, a = h[0], a[0]
        out.append(
            Game(
                "nba",
                gid,
                str(h["GAME_DATE"]) + "T00:00:00+00:00",
                str(h["TEAM_ID"]),
                str(a["TEAM_ID"]),
                int(h["PTS"]),
                int(a["PTS"]),
            )
        )
    return out


def ncaa_games(rows):
    out = []
    for x in rows:
        if x.get("homePoints") is None or x.get("awayPoints") is None:
            continue
        if x.get("status") and str(x["status"]).lower() not in ("final", "completed"):
            continue
        out.append(
            Game(
                "ncaa",
                str(x["id"]),
                x["startDate"],
                str(x["homeTeamId"]),
                str(x["awayTeamId"]),
                int(x["homePoints"]),
                int(x["awayPoints"]),
                bool(x.get("neutralSite", False)),
                str(x.get("homeConference") or ""),
                str(x.get("awayConference") or ""),
            )
        )
    return out


def save_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for row in rows:
            f.write(
                json.dumps(asdict(row) if hasattr(row, "__dataclass_fields__") else row)
                + "\n"
            )


def read_jsonl(path, cls=None):
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            yield cls(**row) if cls else row


class Ratings:
    """Regularized online Elo and shrunk scoring averages, separate by league."""

    def __init__(self):
        self.teams = {}

    def get(self, league, team):
        return self.teams.get((league, team), (1500.0, 0, 0.0, 0.0))

    def features(self, g):
        hr, hn, hs, ha = self.get(g.league, g.home)
        ar, an, as_, aa = self.get(g.league, g.away)
        base = 112 if g.league == "nba" else 72
        return np.array(
            [
                hr - ar,
                hn,
                an,
                (hs + 5 * base) / (hn + 5),
                (ha + 5 * base) / (hn + 5),
                (as_ + 5 * base) / (an + 5),
                (aa + 5 * base) / (an + 5),
                float(g.neutral),
            ],
            float,
        )

    def update(self, g):
        hr, hn, hs, ha = self.get(g.league, g.home)
        ar, an, as_, aa = self.get(g.league, g.away)
        p = 1 / (1 + 10 ** (-(hr - ar + (0 if g.neutral else 55)) / 400))
        change = 20 * ((g.home_points > g.away_points) - p)
        self.teams[g.league, g.home] = (
            hr + change,
            hn + 1,
            hs + g.home_points,
            ha + g.away_points,
        )
        self.teams[g.league, g.away] = (
            ar - change,
            an + 1,
            as_ + g.away_points,
            aa + g.home_points,
        )


def pregame_rows(games):
    from .bayes import BayesianRatings

    ratings = BayesianRatings()
    out = []
    # Batch same UTC date so unknown final times cannot leak same-day results.
    bydate = {}
    for g in games:
        bydate.setdefault(g.start[:10], []).append(g)
    for date, group in sorted(bydate.items()):
        for g in group:
            out.append((g, ratings.features(g)))
        for g in group:
            ratings.update(g)
    return out, ratings


def live_rows(events, league, prior):
    """Event-based proxy, not true possessions. Trailing-only, no future labels."""
    duration = 2880 if league == "nba" else 2400
    out = []
    history = []
    for e in events:
        if history and e.sequence <= history[-1].sequence:
            raise ValueError("events must be unique and ordered")
        history.append(e)
        first = history[max(0, len(history) - 12)]
        elapsed = max(1, first.remaining - e.remaining)
        dh = e.home_score - first.home_score
        da = e.away_score - first.away_score
        obs = np.array(
            [dh - da, dh + da, min(120, elapsed) / max(1, len(history) - 1)], float
        )
        features = np.r_[
            prior,
            e.remaining / duration,
            e.home_score - e.away_score,
            e.home_score + e.away_score,
            obs,
        ]
        out.append((e, features, obs))
    return out
