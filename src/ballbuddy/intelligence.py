"""Versioned, point-in-time basketball features and held-out joint score pricing."""

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from itertools import groupby
from math import exp, isfinite, sqrt
from statistics import mean, median, pstdev

import numpy as np

from .bayes import BayesianRatings
from .data import Game, remaining
from .ensemble import ScoreEnsemble
from .models import Continuous, Regime, ScoreModel, fit_tree, price

_VERSION = 2
_BAYES = (
    "bayes_margin",
    "home_games",
    "away_games",
    "bayes_home",
    "bayes_home_allowed",
    "bayes_away",
    "bayes_away_allowed",
    "neutral",
    "home_offense",
    "home_defense",
    "away_offense",
    "away_defense",
    "home_offense_variance",
    "home_defense_variance",
    "away_offense_variance",
    "away_defense_variance",
    "home_advantage",
    "home_advantage_variance",
)
_TEAM = (
    "rest_days",
    "recent_scoring",
    "recent_allowed",
    "recent_possessions",
    "recent_off_efficiency",
    "recent_def_efficiency",
    "rotation_impact",
    "rotation_variance",
    "known_rotation_minutes",
)
_MARKET = (
    "market_home_no_vig",
    "market_book_count",
    "market_home_dispersion",
    "market_open_home_no_vig",
    "market_home_change",
    "market_home_spread",
    "market_total",
    "market_age_seconds",
)
_LIVE = (
    "period",
    "clock",
    "remaining",
    "overtime",
    "home_score",
    "away_score",
    "score_margin",
    "elapsed",
    "recent_margin_change",
    "recent_points",
    "recent_event_time",
    "observed_event_age",
    "possession_estimate",
    "possessions_per_minute",
    "possession_side",
    "home_fouls",
    "away_fouls",
    "home_period_fouls",
    "away_period_fouls",
    "home_substitutions",
    "away_substitutions",
    "home_lineup_known",
    "away_lineup_known",
    "home_lineup_foul_trouble",
    "away_lineup_foul_trouble",
    "home_lineup_minutes",
    "away_lineup_minutes",
    "home_lineup_points",
    "away_lineup_points",
    "home_lineup_impact",
    "away_lineup_impact",
)
_FINAL = {"final", "completed", "complete", "3"}
_REGIMES = {"pregame", "walkforward", "none", "live", "hmm", "continuous"}
_EPOCH = datetime.min.replace(tzinfo=timezone.utc)


def _time(value):
    if not value:
        return None
    stamp = (
        value
        if isinstance(value, datetime)
        else datetime.fromisoformat(value.replace("Z", "+00:00"))
    )
    if stamp.tzinfo is None:
        raise ValueError("feature timestamps require a UTC offset")
    return stamp.astimezone(timezone.utc)


def _number(value):
    return float(value) if value is not None and isfinite(value) else None


def _available(row, reconstructed):
    known, received = _time(row.get("known_at")), _time(row.get("received_at"))
    if row.get("reconstructed"):
        # Research knowledge time is not evidence of local receipt. Strict mode
        # still uses the actual payload once it arrives, including in-progress observations.
        return (known or received) if reconstructed else received
    return max(known or _EPOCH, received or _EPOCH) if known or received else None


def _results(rows, reconstructed):
    """Final-score observations, ordered by availability; revisions are never backdated."""
    for _, revisions in groupby(
        sorted(rows, key=lambda r: (r["game_id"], _available(r, True) or _EPOCH)),
        key=lambda r: r["game_id"],
    ):
        first = True
        for row in revisions:
            tip = _time(row.get("tip_utc"))
            if not tip or str(row.get("status", "")).lower() not in _FINAL:
                continue
            h, a = row.get("home_points"), row.get("away_points")
            if h is None or a is None or h == a:
                continue
            known = _available(row, reconstructed)
            if known is None:
                first = False
                continue
            final = _time(row.get("final_at"))
            # An archived final without a publication clock gets an embargo, never a fabricated final_at.
            archival = (
                first
                and reconstructed
                and known - tip >= timedelta(days=1)
                and row.get("known_at") == row.get("received_at")
            )
            if archival:
                embargo = max(
                    tip + timedelta(hours=8),
                    tip.replace(hour=0, minute=0, second=0, microsecond=0)
                    + timedelta(days=1),
                )
                known = min(known, max(final or tip, embargo))
            first = False
            if known > tip and (final is None or final > tip):
                game = Game(
                    row["league"],
                    row["game_id"],
                    row["tip_utc"],
                    row["home_id"],
                    row["away_id"],
                    h,
                    a,
                    bool(row.get("neutral")),
                    row.get("home_conference") or "",
                    row.get("away_conference") or "",
                )
                yield max(known, final or tip), game, row, archival


def _group(rows):
    output = defaultdict(list)
    for row in rows:
        if row.get("game_id") is not None:
            output[row["game_id"]].append(row)
    return output


def _latest(rows, cutoff, reconstructed, key):
    latest = {}
    for row in rows:
        stamp = _available(row, reconstructed)
        if stamp is not None and stamp <= cutoff:
            identity = key(row)
            if identity not in latest or latest[identity][0] <= stamp:
                latest[identity] = stamp, row
    return {identity: row for identity, (_, row) in latest.items()}


def _market(rows, cutoff, reconstructed):
    # Pair both sides of the same book/snapshot/market; never manufacture a pair from stale sides.
    books = defaultdict(dict)
    for row in rows:
        avail = _available(row, reconstructed)
        snapshot = _time(row.get("snapshot_at"))
        updated = _time(row.get("provider_updated_at"))
        if (
            avail is None
            or snapshot is None
            or max(avail, snapshot, updated or snapshot) > cutoff
        ):
            continue
        odds = _number(row.get("odds"))
        market = row["market"]
        if market not in ("h2h", "spreads", "totals") or (
            market == "h2h" and (odds is None or odds <= 1)
        ):
            continue
        key = (
            row["bookmaker"],
            market,
            snapshot,
            updated or snapshot,
            row.get("line_type") or "",
        )
        side = row["side"]
        old = books[key].get(side)
        if old is None or old[2] <= avail:
            books[key][side] = (
                1 / odds if odds and odds > 1 else None,
                _number(row.get("line")),
                avail,
            )
    moneyline, spreads, totals = defaultdict(list), {}, {}
    for (book, market, snapshot, _, line_type), sides in sorted(books.items()):
        if line_type in ("opener", "opening", "reported_opening"):
            continue  # Recorded openers without their own timestamps are not current quotes.
        if market == "h2h" and {"home", "away"} <= sides.keys():
            h, a = sides["home"][0], sides["away"][0]
            moneyline[book].append((snapshot, h / (h + a)))
        if market == "spreads" and {"home", "away"} <= sides.keys():
            h, a = sides["home"][1], sides["away"][1]
            if h is not None and a is not None and h == -a:
                spreads[book] = h
        if market == "totals" and {"over", "under"} <= sides.keys():
            over, under = sides["over"][1], sides["under"][1]
            if over is not None and over == under:
                totals[book] = over
    current = [history[-1][1] for history in moneyline.values()]
    opened = [history[0][1] for history in moneyline.values()]
    return dict(
        zip(
            _MARKET,
            (
                median(current) if current else None,
                len(current),
                pstdev(current) if current else None,
                median(opened) if opened else None,
                median(now - first for now, first in zip(current, opened))
                if current
                else None,
                median(spreads.values()) if spreads else None,
                median(totals.values()) if totals else None,
                (
                    cutoff - max(history[-1][0] for history in moneyline.values())
                ).total_seconds()
                if current
                else None,
            ),
        )
    )


def _stat_timeline(groups, first_result, reconstructed, id_field):
    for key, rows in groups.items():
        if key not in first_result:
            continue
        final, g, _, archival = first_result[key]
        seen = set()
        for row in sorted(rows, key=lambda r: _available(r, True) or _EPOCH):
            stamp = _available(row, reconstructed)
            identity = row.get(id_field)
            if (
                stamp is None
                or identity is None
                or row["team_id"] not in (g.home, g.away)
            ):
                continue
            if (
                archival
                and identity not in seen
                and row.get("known_at") == row.get("received_at")
            ):
                stamp = final
            seen.add(identity)
            yield max(final, stamp), g.start, key, identity, row


def _possessions(stat):
    if (observed := _number(stat.get("possessions"))) is not None:
        return observed
    counts = [
        _number(stat.get(key))
        for key in ("fga", "fta", "offensive_rebounds", "turnovers")
    ]
    if any(value is None for value in counts):
        return None
    fga, fta, oreb, tov = counts
    return fga + 0.44 * fta - oreb + tov


class _History:
    def __init__(self, results, player_rows, team_rows, reconstructed):
        first_result = {}
        for stamp, g, row, archival in results:
            first_result.setdefault(g.game_id, (stamp, g, row, archival))
        people = _stat_timeline(player_rows, first_result, reconstructed, "player_id")
        teams = _stat_timeline(team_rows, first_result, reconstructed, "team_id")
        self.results = iter(results)
        self.people = iter(sorted(people, key=lambda p: p[:4]))
        self.team_timeline = iter(sorted(teams, key=lambda item: item[:4]))
        self.next_result = next(self.results, None)
        self.next_player = next(self.people, None)
        self.next_team = next(self.team_timeline, None)
        self.ratings = BayesianRatings()
        self.completed = {}
        self.teams = defaultdict(dict)
        self.team_stats = {}
        self.players = defaultdict(dict)
        self.appearances = defaultdict(set)

    def advance(self, cutoff):
        rebuild = False
        while self.next_result and self.next_result[0] <= cutoff:
            _, g, record, _ = self.next_result
            self.next_result = next(self.results, None)
            previous = self.completed.get(g.game_id)
            self.completed[g.game_id] = g
            if previous is not None and previous != g:
                # Corrections replace instead of double counting; rewind only when needed.
                rebuild = True
                for team in (previous.home, previous.away):
                    self.teams[team].pop(g.game_id, None)
            elif previous is None and not rebuild:
                rating_day = _time(g.start).date().toordinal()
                rebuild = rating_day < self.ratings.last_date.get(g.league, 0)
                if not rebuild:
                    self.ratings.update(g)
            for team in (g.home, g.away):
                self.teams[team][g.game_id] = g.start, g, record
        if rebuild:
            self.ratings = BayesianRatings()
            for result in sorted(
                self.completed.values(), key=lambda g: (g.start, g.game_id)
            ):
                self.ratings.update(result)
        while self.next_player and self.next_player[0] <= cutoff:
            _, tip, game, player, row = self.next_player
            self.next_player = next(self.people, None)
            previous = self.players[player].get(game)
            if (
                previous
                and previous[1]["team_id"] == row["team_id"]
                and not row.get("dnp")
            ):
                row = {**previous[1], **{k: v for k, v in row.items() if v is not None}}
            self.players[player][game] = tip, row
            self.appearances[row["team_id"]].add(player)
        while self.next_team and self.next_team[0] <= cutoff:
            _, _, game, team, row = self.next_team
            self.next_team = next(self.team_timeline, None)
            self.team_stats[game, team] = {
                **self.team_stats.get((game, team), {}),
                **{key: value for key, value in row.items() if value is not None},
            }

    def team_features(self, team, tip):
        # Sort by actual game date, not arrival date (late results can enter out of order).
        recent = sorted(self.teams[team].values(), key=lambda v: v[0], reverse=True)[
            :10
        ]
        scored, allowed, pace, off, defense = [], [], [], [], []
        for _, g, record in recent:
            home = team == g.home
            pf, pa = (
                (g.home_points, g.away_points)
                if home
                else (g.away_points, g.home_points)
            )
            scored.append(pf)
            allowed.append(pa)
            home_poss = _number(record.get("home_possessions"))
            away_poss = _number(record.get("away_possessions"))
            if home_poss is None:
                home_poss = _possessions(self.team_stats.get((g.game_id, g.home), {}))
            if away_poss is None:
                away_poss = _possessions(self.team_stats.get((g.game_id, g.away), {}))
            if home_poss and away_poss and min(home_poss, away_poss) > 0:
                pf_poss, pa_poss = (
                    (home_poss, away_poss) if home else (away_poss, home_poss)
                )
                pace.append((home_poss + away_poss) / 2)
                off.append(100 * pf / pf_poss)
                defense.append(100 * pa / pa_poss)
        rest = (tip - _time(recent[0][0])).total_seconds() / 86400 if recent else None
        return [
            rest,
            *(
                mean(values) if values else None
                for values in (scored, allowed, pace, off, defense)
            ),
        ]

    def rotation(self, team, league, tip, rest, memberships):
        reg = 48 if league == "nba" else 40
        roster = self.appearances[team] | {
            p for p, r in memberships.items() if r.get("team_id") == team
        }
        estimates = {}
        for player in sorted(roster):
            appearances = self.players.get(player, {})
            recent = sorted(
                appearances.items(), key=lambda item: item[1][0], reverse=True
            )[:30]
            membership = memberships.get(player)
            if membership and membership.get("team_id") != team:
                continue
            if not membership:
                if (
                    not recent
                    or recent[0][1][1]["team_id"] != team
                    or (tip - _time(recent[0][1][0])).days > 210
                ):
                    continue
            prior_minutes = []
            starts = []
            precision, effect = 0.0, 0.0
            for gid, (start, stat) in recent:
                minutes = 0.0 if stat.get("dnp") else _number(stat.get("minutes"))
                if minutes is None or minutes < 0:
                    continue
                actual_team = stat["team_id"]
                if actual_team == team and len(prior_minutes) < 8:
                    prior_minutes.append(minutes)
                    if stat.get("starter") is not None:
                        starts.append(stat["starter"])
                pm = _number(stat.get("plus_minus"))
                g = self.completed.get(gid)
                if pm is None or not g or minutes < 4:
                    continue
                # Center the observed on-court margin against the player's actual team's game margin.
                # This is a box-score proxy, not adjusted plus/minus or an offensive/defensive split.
                margin = (g.home_points - g.away_points) * (
                    1 if actual_team == g.home else -1
                )
                duration = max(reg, minutes)
                age = max(0.0, (tip - _time(start)).total_seconds() / 86400)
                weight = exp(-age / 90) * min(1.0, minutes / duration) / 144
                precision += weight
                effect += weight * (reg * (pm / minutes - margin / duration))
            baseline = prior_minutes[0] if prior_minutes else None
            role = mean(starts) if starts else 0.35
            # Weak zero-centered role priors; minutes evidence tightens the
            # posterior, while a player without recent history stays uncertain.
            precision += 1 / (36.0 if not starts else 36.0 - 8.0 * role)
            prior = 8 + 23 * role
            weights = [0.78**i for i in range(len(prior_minutes))]
            expected = (prior + sum(m * w for m, w in zip(prior_minutes, weights))) / (
                1 + sum(weights)
            )
            # Transferred players retain impact; previous team's role is weaker minutes evidence.
            if not prior_minutes and recent:
                old_minutes = [
                    _number(stat.get("minutes")) for _, (_, stat) in recent[:4]
                ]
                old_minutes = [m for m in old_minutes if m is not None and m >= 0]
                if old_minutes:
                    expected = (prior + mean(old_minutes)) / 2
            if rest is not None and rest < 1.1 and expected > 28:
                expected *= 0.97
            # Estimate from prior play without asserting current participation or health.
            variance = pstdev(prior_minutes) ** 2 if len(prior_minutes) >= 3 else 64.0
            estimates[player] = {
                "minutes": expected,
                "minutes_variance": variance + 36,
                "prior_minutes": baseline,
                "impact": effect / precision,
                "impact_variance": 1 / precision,
            }
        budget = 5 * reg
        # Renormalize eligible rotation weights without assigning anyone > a full game; leave
        # unobserved roster slots in the explicitly unknown minutes pool.
        active = {p for p, r in estimates.items() if r["minutes"] > 0}
        left = budget
        while active:
            scale = left / sum(estimates[p]["minutes"] for p in sorted(active))
            capped = {p for p in active if estimates[p]["minutes"] * scale >= reg}
            if not capped:
                for p in active:
                    estimates[p]["minutes"] *= scale
                    estimates[p]["minutes_variance"] *= scale**2
                left = 0
                break
            for p in capped:
                estimates[p]["minutes"] = reg
                estimates[p]["minutes_variance"] = min(
                    reg**2 / 4, estimates[p]["minutes_variance"] * scale**2
                )
            active -= capped
            left = max(0.0, left - sum(estimates[p]["minutes"] for p in sorted(capped)))
        impact = variance = 0.0
        for r in estimates.values():
            fraction = r["minutes"] / budget
            impact += fraction * r["impact"]
            variance += (
                fraction**2 * r["impact_variance"]
                + r["minutes_variance"] * (r["impact"] / budget) ** 2
            )
        # Shared uncertainty in unknown/replacement slots is not zero.
        variance += (left / budget) ** 2 * 36
        return [impact, variance, budget - left], {
            "players": estimates,
            "unknown_minutes": left,
            "model": "decayed-box-proxy-v1",
        }


def _periods(league):
    return (4, 720) if league == "nba" else (2, 1200)


class Lineups:
    """Observe explicit fives; never infer starters from a final box score or guess substitution direction."""

    def __init__(self, teams):
        self.fives = dict.fromkeys(teams)
        self.since = {}
        self.stints = []
        self.pending = {}
        self.minutes = defaultdict(float)
        self.fouls = defaultdict(int)
        self.points = defaultdict(int)
        self.substitutions = defaultdict(int)
        self.elapsed = 0.0

    def advance(self, elapsed):
        if elapsed < self.elapsed:
            raise ValueError("lineup clock moved backwards")
        if elapsed > self.elapsed:
            self.pending.clear()
        for five in self.fives.values():
            if five is not None:
                for player in five:
                    self.minutes[player] += (elapsed - self.elapsed) / 60
        self.elapsed = elapsed

    def _change(self, team, five, score):
        before = self.fives[team]
        if before == five:
            return
        if before is not None:
            start, start_score = self.since[team]
            if start < self.elapsed:
                self.stints.append(
                    {
                        "team_id": team,
                        "players": sorted(before),
                        "start": start,
                        "end": self.elapsed,
                        "score_change": [x - y for x, y in zip(score, start_score)],
                    }
                )
        self.fives[team] = five
        if five is not None:
            self.since[team] = self.elapsed, score

    def update(self, row, score):
        team = row.get("team_id")
        if team not in self.fives:
            return
        kind = str(row.get("kind") or "").lower().replace("_", " ")
        player = row.get("player_id")
        if "lineup" in kind or kind == "starters":
            self.pending.pop(team, None)
            candidates = row.get("players") or row.get("participants") or []
            five = frozenset(p for p in candidates if p is not None)
            others = set().union(*(f for t, f in self.fives.items() if t != team and f))
            self._change(
                team,
                five
                if len(candidates) == len(five) == 5 and not five & others
                else None,
                score,
            )
        elif "substitution" in kind:
            outgoing = row.get("outgoing_player_id")
            incoming = row.get("incoming_player_id")
            before, exits, joins = self.pending.get(
                team, (self.fives[team], set(), set())
            )
            if before is None or (not outgoing and not incoming):
                self.pending.pop(team, None)
                self._change(team, None, score)
                return
            if outgoing and outgoing not in exits:
                exits.add(outgoing)
                self.substitutions[team] += 1
            if incoming:
                joins.add(incoming)
            self.pending[team] = before, exits, joins
            others = set().union(*(f for t, f in self.fives.items() if t != team and f))
            five = (before - exits) | joins
            # The CDN publishes separate in/out actions. Remain unknown until a valid
            # five can be reconstructed at the same game clock, even across receipts.
            valid = (
                len(exits) == len(joins)
                and exits <= before
                and len(five) == 5
                and not five & others
            )
            self._change(team, five if valid else None, score)
        elif "eject" in kind:
            five = self.fives[team]
            if not player or not five or player in five:
                self.pending.pop(team, None)
                self._change(team, None, score)
        if (
            player is not None
            and "foul" in kind
            and "foul drawn" not in kind
            and "foul shot" not in kind
        ):
            self.fouls[player] += 1


class _Live:
    def __init__(self, game):
        self.league = game.league
        self.teams = game.home, game.away
        self.periods, self.length = _periods(self.league)
        self.elapsed = 0.0
        self.score = (0, 0)
        self.period = 0
        self.clock = self.length
        self.stamp = None
        self.lineups = Lineups(self.teams)
        self.trailing = deque(maxlen=12)
        self.possessions = 0
        self.side = 0
        self.fouls = defaultdict(int)
        self.period_fouls = defaultdict(int)

    def step(self, row):
        period, clock = row.get("period"), _number(row.get("clock"))
        if (
            not period
            or period < 1
            or clock is None
            or not 0 <= clock <= (self.length if period <= self.periods else 300)
        ):
            return False
        elapsed = (
            period * self.length
            if period <= self.periods
            else self.periods * self.length + (period - self.periods) * 300
        ) - clock
        if period < self.period or elapsed < self.elapsed:
            return False
        if period != self.period:
            self.period_fouls.clear()
            self.lineups.pending.clear()
        self.lineups.advance(elapsed)
        self.elapsed, self.period, self.clock = elapsed, period, clock
        self.stamp = max(self.stamp or _EPOCH, _time(row["event_at"]))
        score = tuple(
            old if row.get(key) is None else row[key]
            for old, key in zip(self.score, ("home_score", "away_score"))
        )
        team = row.get("team_id")
        kind = str(row.get("kind") or "").lower().replace("_", " ")
        if team in self.teams:
            index = self.teams.index(team)
            gained = score[index] - self.score[index]
            if "foul" in kind and "foul drawn" not in kind and "foul shot" not in kind:
                self.fouls[team] += 1
                self.period_fouls[team] += 1
            self.lineups.update(row, self.score)
            player = row.get("player_id")
            if gained > 0 and player is not None:
                self.lineups.points[player] += gained
            if "turnover" in kind or (
                gained > 0
                and "free" not in kind
                and any(
                    word in kind
                    for word in ("shot", "2pt", "3pt", "layup", "jumper", "dunk")
                )
            ):
                self.possessions += 1
                self.side = -1 if index == 0 else 1
        self.score = score
        self.trailing.append((elapsed, *score))
        return True

    def snapshot(self, cutoff, players):
        h, a = self.score
        elapsed, old_h, old_a = self.trailing[0]
        obs = [
            h - a - (old_h - old_a),
            h + a - (old_h + old_a),
            min(120.0, self.elapsed - elapsed) / max(1, len(self.trailing) - 1),
        ]
        fives = [self.lineups.fives[t] for t in self.teams]
        features = dict(
            zip(
                _LIVE,
                (
                    self.period,
                    self.clock,
                    remaining(self.league, self.period, self.clock),
                    int(self.period > self.periods),
                    h,
                    a,
                    h - a,
                    self.elapsed,
                    *obs,
                    (cutoff - self.stamp).total_seconds(),
                    self.possessions,
                    60 * self.possessions / max(self.elapsed, 1),
                    self.side,
                    *(self.fouls[t] for t in self.teams),
                    *(self.period_fouls[t] for t in self.teams),
                    *(self.lineups.substitutions[t] for t in self.teams),
                    *(int(five is not None) for five in fives),
                    *(
                        sum(
                            self.lineups.fouls[p] >= (5 if self.league == "nba" else 4)
                            for p in five
                        )
                        if five
                        else None
                        for five in fives
                    ),
                    *(
                        mean(self.lineups.minutes[p] for p in five) if five else None
                        for five in fives
                    ),
                    *(
                        sum(self.lineups.points[p] for p in five) if five else None
                        for five in fives
                    ),
                    *(
                        mean(rotation[p]["impact"] for p in five)
                        if five and all(p in rotation for p in five)
                        else None
                        for five, rotation in zip(fives, players)
                    ),
                ),
            )
        )
        metadata = {
            t: sorted(five) if five else None for t, five in zip(self.teams, fives)
        }
        return features, obs, metadata


def _live_rows(game, plays, starters, reconstructed, limit):
    arrivals = []
    tip = _time(game.start)
    for row in plays:
        if row.get("provider") == "kaggle":
            continue  # A published snapshot is not a stream of observed revisions.
        known = _available(row, reconstructed)
        clock_time = _time(row.get("event_at"))
        if known is not None and clock_time is not None and clock_time >= tip:
            arrivals.append((max(known, clock_time), row))
    for team, row in _latest(
        starters, tip, reconstructed, lambda r: r.get("team_id")
    ).items():
        if team in (game.home, game.away):
            arrivals.append(
                (
                    tip,
                    {
                        **row,
                        "event_at": game.start,
                        "period": 1,
                        "clock": _periods(game.league)[1],
                        "kind": "lineup",
                        "sequence": -2 if team == game.home else -1,
                    },
                )
            )
    state = _Live(game)
    visible = {}
    highest = -3
    state_fields = (
        "period",
        "clock",
        "event_at",
        "team_id",
        "kind",
        "player_id",
        "home_score",
        "away_score",
        "incoming_player_id",
        "outgoing_player_id",
        "players",
        "participants",
    )
    for cutoff, batch in groupby(
        sorted(arrivals, key=lambda item: item[0]), key=lambda item: item[0]
    ):
        if limit is not None and cutoff > limit:
            break
        revisions = []
        for _, row in batch:
            seq = row["sequence"]
            old = visible.get(seq)
            if old is None or any(old.get(key) != row.get(key) for key in state_fields):
                revisions.append(seq)
                visible[seq] = row
        if not revisions:
            continue
        if min(revisions) <= highest:
            state = _Live(game)
            revisions = visible
        changed = False
        for sequence in sorted(set(revisions)):
            changed = state.step(visible[sequence]) or changed
            highest = max(highest, sequence)
        if changed:
            yield cutoff, state


def _actual_minutes(rows, reconstructed, limit, league):
    stamp = limit or datetime.max.replace(tzinfo=timezone.utc)
    played = _latest(
        rows, stamp, reconstructed, lambda r: (r["team_id"], r["player_id"])
    )
    teams = defaultdict(dict)
    for (team, player), row in played.items():
        teams[team][player] = 0.0 if row.get("dnp") else _number(row.get("minutes"))
    budget = 240 if league == "nba" else 200
    # Overtime and partial boxes are not equivalent to regulation minutes.
    return {
        team: p
        for team, p in teams.items()
        if all(m is not None for m in p.values()) and abs(sum(p.values()) - budget) <= 2
    }


def build_features(
    datasets, league, *, regime="pregame", reconstructed=False, as_of=None
):
    """Return JSON-native features. Targets are metadata, never inputs. `as_of` caps observations."""
    if league not in ("nba", "ncaa") or regime not in _REGIMES:
        raise ValueError("unsupported league or regime")
    live = regime not in ("pregame", "walkforward")
    limit = _time(as_of)
    games = [
        r
        for r in datasets.get("games", ())
        if r["league"] == league
        and all(r.get(key) for key in ("tip_utc", "home_id", "away_id"))
    ]
    by_game = _group(games)
    buckets = {
        name: _group(datasets.get(name, ()))
        for name in ("players", "teams", "plays", "odds", "lineups")
    }
    # Appearance evidence already enters the time-decayed player history; it is not a current roster declaration.
    memberships = [
        r
        for r in datasets.get("roster_memberships", ())
        if r.get("provenance") != "appearance"
    ]
    results = sorted(
        _results(games, reconstructed), key=lambda item: (item[0], item[1].game_id)
    )
    history = _History(results, buckets["players"], buckets["teams"], reconstructed)
    targets = {}
    for stamp, g, record, archival in results:
        if limit is None or stamp <= limit:
            targets[g.game_id] = (stamp, g, record, archival)
    forecasts = []
    for gid, records in by_game.items():
        # Prefer a schedule version explicitly visible at decision time; archival identities can act
        # as query keys but never supply box score/final values to the feature vector.
        schedule = min(
            records, key=lambda r: _time(r.get("schedule_known_at")) or _EPOCH
        )
        tip = _time(schedule["tip_utc"])
        cutoff = min(tip, _time(schedule.get("decision_at")) or tip, limit or tip)
        visible = [
            r
            for r in records
            if r.get("schedule_known_at") and _time(r["schedule_known_at"]) <= cutoff
        ]
        if visible:
            schedule = max(visible, key=lambda r: _time(r["schedule_known_at"]))
            tip = _time(schedule["tip_utc"])
            cutoff = min(tip, _time(schedule.get("decision_at")) or tip, limit or tip)
        elif schedule.get("schedule_known_at"):
            continue
        if live and limit is not None and tip > limit:
            continue
        forecasts.append((cutoff, tip, gid, schedule))
    rows = []
    for cutoff, tip, gid, schedule in sorted(forecasts, key=lambda item: item[:3]):
        history.advance(cutoff)
        game = Game(
            league,
            gid,
            tip.isoformat(),
            schedule["home_id"],
            schedule["away_id"],
            0,
            0,
            bool(schedule.get("neutral")),
            schedule.get("home_conference") or "",
            schedule.get("away_conference") or "",
        )
        base = dict(zip(_BAYES, history.ratings.features(game).tolist()))
        memberships_as_of = _latest(
            (
                r
                for r in memberships
                if r.get("league", league) == league
                and (_time(r.get("valid_from")) or _EPOCH) <= cutoff
            ),
            cutoff,
            reconstructed,
            lambda r: (r["player_id"], r.get("team_id"), r.get("valid_from")),
        )
        roster = {pid: {"team_id": None} for pid, _, _ in memberships_as_of}
        roster.update(
            _latest(
                (
                    r
                    for r in memberships_as_of.values()
                    if not r.get("valid_to") or cutoff < _time(r["valid_to"])
                ),
                cutoff,
                reconstructed,
                lambda r: r["player_id"],
            )
        )
        rotations = {}
        for prefix, team in (("home", game.home), ("away", game.away)):
            team_features = history.team_features(team, tip)
            player_features, rotations[prefix] = history.rotation(
                team, league, tip, team_features[0], roster
            )
            base.update(
                (f"{prefix}_{key}", value)
                for key, value in zip(_TEAM, team_features + player_features)
            )
        target = targets.get(gid)
        meta = {
            "schema_version": _VERSION,
            "game_id": gid,
            "league": league,
            "regime": regime,
            "reconstructed": reconstructed,
            "date": tip.date().isoformat(),
            "tip_utc": tip.isoformat(),
            "home_id": game.home,
            "away_id": game.away,
            "target": [target[1].home_points, target[1].away_points]
            if target
            else None,
            "label_at": target[0].isoformat() if target else None,
        }
        odds = buckets["odds"][gid]
        if not live:
            market = _market(odds, cutoff, reconstructed)
            close = (
                market
                if cutoff == tip
                else _market(odds, tip, reconstructed)
                if target
                else {}
            )
            rows.append(
                {
                    **meta,
                    "cutoff": cutoff.isoformat(),
                    "bucket": "pregame",
                    "score": [0, 0],
                    "final": False,
                    "rotation": rotations,
                    "closing_no_vig": close.get("market_home_no_vig"),
                    "actual_minutes": _actual_minutes(
                        buckets["players"][gid], reconstructed, limit, league
                    )
                    if target
                    else {},
                    "features": {**base, **market},
                }
            )
            continue

        player_profiles = [rotations[t]["players"] for t in ("home", "away")]
        periods, _ = _periods(league)

        def snapshot(state, stamp, step):
            live_features, obs, five = state.snapshot(stamp, player_profiles)
            bucket = (
                "overtime"
                if state.period > periods
                else "first_half"
                if state.period <= periods // 2
                else "third_quarter"
                if league == "nba" and state.period == 3
                else "last_five"
                if live_features["remaining"] <= 300
                else "late_regulation"
            )
            return {
                **meta,
                "cutoff": stamp.isoformat(),
                "pregame_cutoff": cutoff.isoformat(),
                "bucket": bucket,
                "score": list(state.score),
                "final": False,
                "lineups": five,
                "observation": obs,
                "state_steps": step,
                "event_at": state.stamp.isoformat(),
                "features": {
                    **base,
                    **live_features,
                    **_market(odds, stamp, reconstructed),
                },
            }

        # Sample the first observed state each minute and the latest state. Re-evaluate
        # quote availability at a requested decision time without inventing a play.
        event_limit = limit
        if target:
            before_final = target[0] - timedelta(microseconds=1)
            event_limit = (
                min(before_final, limit) if limit is not None else before_final
            )
        last_sample = last_cutoff = last_state = None
        sampled = 0
        for live_cutoff, state in _live_rows(
            game,
            buckets["plays"][gid],
            buckets["lineups"][gid],
            reconstructed,
            event_limit,
        ):
            last_cutoff, last_state = live_cutoff, state
            sample = state.period, int(state.elapsed // 60)
            if sample != last_sample:
                sampled += 1
                rows.append(snapshot(state, live_cutoff, sampled))
                last_sample = sample
        if last_cutoff is not None:
            query_cutoff = (
                limit
                if limit is not None and (target is None or limit < target[0])
                else last_cutoff
            )
            if rows[-1]["cutoff"] != last_cutoff.isoformat():
                rows.append(snapshot(last_state, query_cutoff, sampled + 1))
            elif query_cutoff != last_cutoff:
                rows[-1] = snapshot(last_state, query_cutoff, sampled)
        if (
            target
            and not target[3]
            and (not reconstructed or not target[2].get("reconstructed"))
        ):
            # Zero on the clock (including tied regulation) does not settle a game.
            terminal_features = (
                rows[-1]["features"] if last_cutoff is not None else base
            )
            rows.append(
                {
                    **meta,
                    "cutoff": target[0].isoformat(),
                    "pregame_cutoff": cutoff.isoformat(),
                    "bucket": "final",
                    "score": meta["target"],
                    "final": True,
                    "features": terminal_features,
                }
            )
    return {
        "league": league,
        "regime": regime,
        "reconstructed": reconstructed,
        "feature_schema": _schema(regime),
        "rows": rows,
    }


def _schema(regime):
    names = (*_BAYES, *(f"{side}_{key}" for side in ("home", "away") for key in _TEAM))
    if regime not in ("pregame", "walkforward"):
        names += _LIVE
    if regime in ("hmm", "continuous"):
        names += ("regime_0", "regime_1", "regime_2")
    return {
        "version": _VERSION,
        "independent": list(names),
        "informed": list((*names, *_MARKET)),
    }


def date_split(rows):
    """Hold out entire UTC tip dates and purge labels not yet known at the next fold."""
    usable = [
        r
        for r in rows
        if r.get("target") is not None
        and not r.get("final")
        and all(final >= current for final, current in zip(r["target"], r["score"]))
    ]
    dates = sorted({r["date"] for r in usable})
    if len(dates) < 3:
        raise ValueError(
            "need labeled features from at least three distinct game dates"
        )
    # Always leave a date for each fold, even on tiny fixture/pilot datasets.
    a = min(len(dates) - 2, int(len(dates) * 0.6))
    b = max(a + 1, int(len(dates) * 0.8))
    first, second = dates[a], dates[b]
    tr, ca, te = [], [], []
    for row in sorted(usable, key=lambda r: (r["date"], r["game_id"], r["cutoff"])):
        (tr if row["date"] < first else ca if row["date"] < second else te).append(row)
    calibration_start = min(_time(r["cutoff"]) for r in ca)
    test_start = min(_time(r["cutoff"]) for r in te)
    tr = [r for r in tr if _time(r["label_at"]) < calibration_start]
    ca = [r for r in ca if _time(r["label_at"]) < test_start]
    if not tr or not ca:
        raise ValueError(
            "training or calibration has no results known before the next fold"
        )
    return tr, ca, te


def _state_features(histories, state):
    return {
        gid: {
            r["cutoff"]: p
            for r, p in zip(game, state.filter([r["observation"] for r in game]))
        }
        for gid, game in histories.items()
    }


def _vector(row, names, states):
    feature_map = row["features"]
    return [
        states[int(key[7:])] if key.startswith("regime_") else feature_map[key]
        for key in names
    ]


def _matrix(rows, names, states):
    return np.asarray(
        [
            _vector(r, names, states.get(r["game_id"], {}).get(r["cutoff"]))
            for r in rows
        ],
        dtype=float,
    )


def _remaining_points(rows):
    return np.asarray([r["target"] for r in rows]) - np.asarray(
        [r["score"] for r in rows]
    )


def _fit_model(x, y, cx, cy, device, backend):
    def member(name):
        model = ScoreModel(device, name)
        model.models, model.devices = map(
            list, zip(*(fit_tree(x, y[:, i], device, backend=name) for i in range(2)))
        )
        return model

    if backend != "ensemble":
        return member(backend)
    # Reuse the joint-score ensemble, keeping all weight/residual estimation outside training
    # and avoiding the legacy ensemble's row-level split of repeated live games.
    ensemble = ScoreEnsemble(device)
    ensemble.members = [member(name) for name in ("xgb", "catboost")]
    losses = np.asarray([np.mean((m.predict(cx) - cy) ** 2) for m in ensemble.members])
    weights = 1 / np.maximum(losses, 1e-6)
    ensemble.weights = weights / weights.sum()
    ensemble.devices = [m.devices for m in ensemble.members]
    return ensemble


def _reference(rows, variant):
    if variant == "bayesian":
        return np.asarray(
            [[r["features"]["bayes_home"], r["features"]["bayes_away"]] for r in rows]
        )
    # Independent score/clock benchmark; no player, odds, or provider probabilities.
    base = 112 if rows[0]["league"] == "nba" else 72
    return np.asarray([[base * _remaining_fraction(r)] * 2 for r in rows])


def _remaining_fraction(row):
    if row["bucket"] == "pregame":
        return 1.0
    periods, length = _periods(row["league"])
    remaining_time = row["features"]["remaining"]
    # A tied zero clock is still unsettled until the next period or an observed final status.
    if remaining_time == 0 and row["score"][0] == row["score"][1]:
        remaining_time = 300
    return remaining_time / (periods * length)


def _scale(row):
    return sqrt(max(0.015, _remaining_fraction(row)))


def _calibrate(rows, residuals):
    observations = residuals / np.asarray([_scale(r) for r in rows])[:, None]
    indices, games = defaultdict(list), defaultdict(set)
    for i, row in enumerate(rows):
        indices[row["bucket"]].append(i)
        games[row["bucket"]].add(row["game_id"])
    # Pool by game support, not snapshot count.
    return {
        "pooled": observations,
        "buckets": {
            bucket: observations[ix]
            for bucket, ix in indices.items()
            if len(games[bucket]) >= 8
        },
        "support": {bucket: len(ids) for bucket, ids in games.items()},
    }


def _draw(mean_score, calibration, row, n, seed):
    rng = np.random.default_rng(seed)
    observed = calibration["buckets"].get(row["bucket"], calibration["pooled"])
    residual = observed[rng.integers(len(observed), size=n)]
    scores = np.maximum(0, np.rint(mean_score + residual * _scale(row))).astype(
        int
    ) + np.asarray(row["score"])
    ties = np.flatnonzero(scores[:, 0] == scores[:, 1])
    scores[ties, rng.integers(0, 2, size=len(ties))] += 1
    return scores


def _reliability(probabilities, outcomes):
    bins = [[] for _ in range(10)]
    for p, y in zip(probabilities, outcomes):
        bins[min(9, int(p * 10))].append((p, y))
    curve = [
        {
            "lo": i / 10,
            "hi": (i + 1) / 10,
            "count": len(pairs),
            "forecast": mean(p for p, _ in pairs),
            "observed": mean(y for _, y in pairs),
        }
        for i, pairs in enumerate(bins)
        if pairs
    ]
    ece = sum(b["count"] * abs(b["forecast"] - b["observed"]) for b in curve) / len(
        outcomes
    )
    return {"curve": curve, "ece": ece}


def _win_metrics(rows, probabilities):
    outcomes = [int(r["target"][0] > r["target"][1]) for r in rows]
    p = np.asarray(probabilities)
    y = np.asarray(outcomes)
    loss = (y - p) ** 2
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    # Game-level bootstrap prevents repeat snapshots from counting as independent games.
    grouped = defaultdict(list)
    for row, squared in zip(rows, loss):
        grouped[row["game_id"]].append(float(squared))
    per_game = np.asarray([mean(scores) for scores in grouped.values()])
    rng = np.random.default_rng(42)
    if len(per_game) > 1:
        means = [
            float(per_game[rng.integers(len(per_game), size=len(per_game))].mean())
            for _ in range(256)
        ]
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    else:
        interval = None
    return {
        **_reliability(probabilities, outcomes),
        "brier": float(loss.mean()),
        "log_loss": float(
            -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
        ),
        "brier_game_weighted": float(per_game.mean()),
        "games": len(grouped),
        "snapshots": len(rows),
        "brier_game_bootstrap_interval": interval,
    }


def _report(rows, means, calibration):
    probabilities, errors, covers = [], [], []
    for row, estimate in zip(rows, means):
        draws = _draw(estimate, calibration, row, 512, 42)
        probabilities.append(float(np.mean(draws[:, 0] > draws[:, 1])))
        margin = draws[:, 0] - draws[:, 1]
        totals = draws.sum(axis=1)
        h, a = row["target"]
        errors.append((abs(margin.mean() - (h - a)), abs(totals.mean() - (h + a))))
        lower, upper = np.quantile([margin, totals], [0.05, 0.95], axis=1)
        covers.append((lower[0] <= h - a <= upper[0], lower[1] <= h + a <= upper[1]))
    metrics = _win_metrics(rows, probabilities)
    metrics.update(
        zip(("margin_mae", "total_mae"), np.asarray(errors).mean(axis=0).tolist())
    )
    metrics.update(
        zip(
            ("margin_90_coverage", "total_90_coverage"),
            np.asarray(covers).mean(axis=0).tolist(),
        )
    )
    by_period = defaultdict(list)
    for i, row in enumerate(rows):
        by_period[row["bucket"]].append(i)
    metrics["by_period"] = {
        period: _win_metrics([rows[i] for i in ix], [probabilities[i] for i in ix])
        for period, ix in by_period.items()
    }
    return metrics, probabilities


def _minutes_metrics(rows):
    errors = []
    for row in rows:
        for side, rot in row.get("rotation", {}).items():
            observed = row.get("actual_minutes", {}).get(row[f"{side}_id"], {})
            for player, forecast in rot["players"].items():
                prior, actual = forecast["prior_minutes"], observed.get(player)
                if prior is not None and actual is not None:
                    errors.append(
                        (abs(forecast["minutes"] - actual), abs(prior - actual))
                    )
    if not errors:
        return None
    expected, naive = np.asarray(errors).mean(axis=0).tolist()
    return {
        "matched_player_games": len(errors),
        "expected_minutes_mae": expected,
        "last_game_minutes_mae": naive,
    }


def train_features(
    features, league, device="cpu", backend="ensemble", regime="pregame"
):
    """Train one chronological experiment; return a trusted, versioned pickle bundle."""
    if (
        league not in ("nba", "ncaa")
        or regime not in _REGIMES
        or features.get("league") != league
        or features.get("regime") != regime
        or features.get("feature_schema") != _schema(regime)
    ):
        raise ValueError("feature schema, league or regime mismatch")
    if backend not in ("ensemble", "baseline", "xgb", "catboost") or device not in (
        "auto",
        "cpu",
        "cuda",
    ):
        raise ValueError("unsupported backend or device")
    train, cal, test = date_split(features["rows"])
    state = None
    state_features = {}
    if regime in ("hmm", "continuous"):
        # Keep previously observed states even if an erroneous scoreboard makes
        # that snapshot unsuitable as a remaining-points regression target.
        histories = defaultdict(list)
        for row in features["rows"]:
            if not row["final"]:
                histories[row["game_id"]].append(row)
        if regime == "hmm":
            sequences = [
                np.asarray([r["observation"] for r in histories[gid]])
                for gid in dict.fromkeys(r["game_id"] for r in train)
            ]
            if sum(map(len, sequences)) < 12:
                raise ValueError("HMM needs at least 12 training snapshots")
            state = Regime().fit(sequences)
            # A state not exited in a sparse training fold has no fitted transition
            # row. Keep a small symmetric prior so forward filtering remains normalized.
            transitions = state.model.transmat_
            transitions += 1e-6
            transitions /= transitions.sum(axis=1, keepdims=True)
        else:
            state = Continuous()
        state_features = _state_features(histories, state)
    y, cy = _remaining_points(train), _remaining_points(cal)
    variants = {}
    benchmark = "bayesian" if regime in ("pregame", "walkforward") else "score_clock"
    metrics = {
        "splits": {
            name: {
                "first_date": rows[0]["date"],
                "last_date": rows[-1]["date"],
                "games": len({r["game_id"] for r in rows}),
                "snapshots": len(rows),
            }
            for name, rows in (("train", train), ("calibration", cal), ("test", test))
        }
    }
    calibration = _calibrate(cal, cy - _reference(cal, benchmark))
    variants[benchmark] = {"model": None, "calibration": calibration, "schema": []}
    metrics[benchmark], benchmark_probabilities = _report(
        test, _reference(test, benchmark), calibration
    )
    schema = features["feature_schema"]
    names_by_variant = {"independent": schema["independent"]}
    if any(
        any(
            r["features"][key] is not None and key != "market_book_count"
            for key in _MARKET
        )
        for r in train
    ):
        names_by_variant["informed"] = schema["informed"]
    if regime == "hmm":
        names_by_variant["no_hmm"] = [
            key for key in schema["independent"] if not key.startswith("regime_")
        ]
    matched = [
        i for i, r in enumerate(test) if r["features"]["market_home_no_vig"] is not None
    ]
    if matched:
        metrics["market_no_vig"] = _win_metrics(
            [test[i] for i in matched],
            [test[i]["features"]["market_home_no_vig"] for i in matched],
        )
        metrics[benchmark]["matched_market"] = _win_metrics(
            [test[i] for i in matched], [benchmark_probabilities[i] for i in matched]
        )
    metrics["market_snapshot_coverage"] = len(matched) / len(test)
    if benchmark == "bayesian":
        closing = [r for r in test if r.get("closing_no_vig") is not None]
        if closing:
            metrics["last_observed_pretip_no_vig"] = _win_metrics(
                closing, [r["closing_no_vig"] for r in closing]
            )
        metrics["minutes"] = _minutes_metrics(test)
    for variant, names in names_by_variant.items():
        x, cx = (
            _matrix(train, names, state_features),
            _matrix(cal, names, state_features),
        )
        model = _fit_model(x, y, cx, cy, device, backend)
        calibration = _calibrate(cal, cy - model.predict(cx))
        variants[variant] = {
            "model": model,
            "calibration": calibration,
            "schema": names,
        }
        means = model.predict(_matrix(test, names, state_features))
        report, probabilities = _report(test, means, calibration)
        if matched:
            report["matched_market"] = _win_metrics(
                [test[i] for i in matched], [probabilities[i] for i in matched]
            )
        report["devices"] = model.devices
        report["calibration_games_by_period"] = calibration["support"]
        metrics[variant] = report
    return {
        "league": league,
        "regime": regime,
        "reconstructed": features["reconstructed"],
        "feature_schema": schema,
        "metrics": metrics,
        "models": variants,
        "state": state,
        "backend": backend,
        "device": device,
    }


def predict(
    bundle,
    features,
    *,
    game_id=None,
    history=(),
    variant="independent",
    spread=0.0,
    total=220.0,
    home_total=None,
    away_total=None,
    n=10000,
    seed=42,
):
    """Price a feature row, or the latest matching row plus its causal state history in a payload."""
    if not 1 <= n <= 100000:
        raise ValueError("n must be between 1 and 100000")
    if bundle["feature_schema"]["version"] != _VERSION:
        raise ValueError(
            "feature schema retired; rebuild features and retrain the model"
        )
    if "rows" in features:
        if features["feature_schema"] != bundle["feature_schema"]:
            raise ValueError("feature schema mismatch")
        game_rows = sorted(
            (r for r in features["rows"] if game_id is None or r["game_id"] == game_id),
            key=lambda r: r["cutoff"],
        )
        if not game_rows or len({r["game_id"] for r in game_rows}) != 1:
            raise ValueError("select one game with available features")
        row, history = game_rows[-1], game_rows[:-1]
    else:
        row = features
        if game_id is not None and row["game_id"] != game_id:
            raise ValueError("feature row does not match requested game")
    if (row["league"], row["regime"], row["schema_version"], row["reconstructed"]) != (
        bundle["league"],
        bundle["regime"],
        bundle["feature_schema"]["version"],
        bundle["reconstructed"],
    ):
        raise ValueError("feature row does not match trained bundle")
    if row["final"]:
        scores = np.asarray([row["score"]])
    else:
        entry = bundle["models"].get(variant)
        if entry is None:
            raise ValueError(f"model variant not trained: {variant}")
        model = entry["model"]
        if model is None:
            estimate = _reference([row], variant)[0]
        else:
            states = None
            if any(key.startswith("regime_") for key in entry["schema"]):
                unique = {
                    r["state_steps"]: r["observation"]
                    for r in history
                    if r["game_id"] == row["game_id"]
                    and r["cutoff"] < row["cutoff"]
                    and "observation" in r
                }
                if set(unique) != set(range(1, row["state_steps"])):
                    raise ValueError(
                        "causal regime prediction requires the full earlier feature history"
                    )
                seq = [unique[k] for k in range(1, row["state_steps"])] + [
                    row["observation"]
                ]
                states = bundle["state"].filter(seq)[-1]
            estimate = model.predict(
                np.asarray([_vector(row, entry["schema"], states)], dtype=float)
            )[0]
        scores = _draw(estimate, entry["calibration"], row, n, seed)
    result = price(scores, spread, total, home_total, away_total)
    return {
        **result,
        "game_id": row["game_id"],
        "cutoff": row["cutoff"],
        "variant": variant,
        "regime": row["regime"],
        "final": row["final"],
    }
