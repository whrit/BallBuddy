"""Empirical possession model with explicit boundary approximation.
Prefer validated possession feeds; raw play types alone cannot always identify rebounds,
free-throw sequences or team control.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class Possession:
    team: int
    points: int
    seconds: float


def parse_events(events):
    out = []
    last = None
    team = 0
    points = 0
    start = None
    for e in events:
        if last is None:
            last = e
            start = e.remaining
            continue
        dh = e.home_score - last.home_score
        da = e.away_score - last.away_score
        if (
            dh < 0 or da < 0 or e.remaining > last.remaining
        ):  # corrections or OT: reset window
            last = e
            team = 0
            points = 0
            start = e.remaining
            continue
        scorer = 1 if dh > 0 else -1 if da > 0 else 0
        if team == 0:
            team = scorer or e.team
        if scorer and scorer != team:
            team = scorer
            points = 0
            start = last.remaining
        points += dh if team == 1 else da if team == -1 else 0
        kind = e.kind.casefold()
        # only explicit turnovers or made field goals; exclude free throws and generic rebounds
        end = "turnover" in kind or (
            scorer != 0
            and "free" not in kind
            and (
                "shot" in kind
                or "2pt" in kind
                or "3pt" in kind
                or "jumper" in kind
                or "layup" in kind
            )
        )
        if end and team:
            out.append(
                Possession(team, int(points), max(1, min(60, start - e.remaining)))
            )
            team = 0
            points = 0
            start = e.remaining
        last = e
    return out


class PossessionSimulator:
    def fit(self, possessions):
        self.samples = {}
        for team in (1, -1):
            sample = np.array(
                [
                    (p.points, p.seconds)
                    for p in possessions
                    if p.team == team and 0 <= p.points <= 4
                ],
                float,
            )
            if len(sample) < 5:
                raise ValueError("insufficient possessions")
            self.samples[team] = sample
        return self

    def simulate(
        self,
        seconds,
        current=(0, 0),
        first=1,
        n=10000,
        seed=42,
        pace=1.0,
        efficiency=(1.0, 1.0),
    ):
        if seconds < 0 or seconds > 3600 or n <= 0 or n > 100000 or pace <= 0:
            raise ValueError("invalid simulation")
        rng = np.random.default_rng(seed)
        score = np.tile(current, (n, 1)).astype(int)
        left = np.full(n, seconds, dtype=float)
        team = first
        for _ in range(3600):
            active = left > 0
            if not active.any():
                break
            rows = self.samples[team][rng.integers(len(self.samples[team]), size=n)]
            dur = np.maximum(1, rows[:, 1] / pace)
            # sample complete possessions; state adjustments are sensitivity parameters, not learned.
            complete = active & (left >= dur)
            i = 0 if team == 1 else 1
            pts = rows[:, 0] * efficiency[i]
            pts = np.floor(pts) + (rng.random(n) < pts % 1)
            score[complete, i] += np.clip(pts[complete], 0, 4).astype(int)
            left[active] -= dur[active]
            team = -team
        # real overtime approximation: five extra minutes, then resolve residual ties
        tied = score[:, 0] == score[:, 1]
        if tied.any() and seconds > 0:
            for t in (1, -1):
                i = 0 if t == 1 else 1
                sample = self.samples[t]
                count = max(1, int(150 / sample[:, 1].mean()))
                score[tied, i] += (
                    sample[rng.integers(len(sample), size=(tied.sum(), count)), 0]
                    .sum(1)
                    .astype(int)
                )
        ties = np.flatnonzero(score[:, 0] == score[:, 1])
        score[ties, rng.integers(0, 2, size=len(ties))] += 1
        return score
