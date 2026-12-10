"""Dynamic Gaussian paired-score team ratings; approximate sequential Bayesian filter."""

from datetime import date
import numpy as np


class BayesianRatings:
    def __init__(self):
        self.teams = {}
        self.groups = {}
        self.home = {}
        self.last_date = {}

    def _day(self, g):
        return (
            date.fromisoformat(g.start[:10]).toordinal()
            if g.start
            else self.last_date.get(g.league, 0)
        )

    def _state(self, g, team, conference):
        day = self._day(g)
        key = (g.league, team)
        prior = (
            self.groups.get((g.league, conference), (np.zeros(2), np.full(2, 36.0)))[0]
            if conference
            else np.zeros(2)
        )
        m, v, last, n = self.teams.get(key, (prior, np.full(2, 64.0), day, 0))
        dt = max(0, day - last)
        decay = np.exp(-dt / 180)
        return prior + decay * (m - prior), decay**2 * v + (1 - decay**2) * 64, n

    def features(self, g):
        h, hv, hn = self._state(g, g.home, g.home_conference)
        a, av, an = self._state(g, g.away, g.away_conference)
        home, homev = self.home.get(g.league, (3.0, 16.0))
        base = 112 if g.league == "nba" else 72
        adv = 0 if g.neutral else home
        return np.array(
            [
                h[0] - a[0] + a[1] - h[1] + adv,
                hn,
                an,
                base + h[0] + a[1] + adv,
                base + h[1] + a[0],
                base + a[0] + h[1],
                base + a[1] + h[0],
                float(g.neutral),
                *h,
                *a,
                *hv,
                *av,
                adv,
                homev,
            ],
            float,
        )

    def update(self, g):
        h, hv, hn = self._state(g, g.home, g.home_conference)
        a, av, an = self._state(g, g.away, g.away_conference)
        base = 112 if g.league == "nba" else 72
        home, homev = self.home.get(g.league, (3.0, 16.0))
        m = np.r_[h, a, home]
        v = np.r_[hv, av, homev]
        X = np.array([[1, 0, 0, 1, not g.neutral], [0, 1, 1, 0, 0]], float)
        R = np.eye(2) * (100 if g.league == "nba" else 81)
        P = np.diag(v)
        K = P @ X.T @ np.linalg.inv(X @ P @ X.T + R)
        m = m + K @ (np.array([g.home_points, g.away_points]) - base - X @ m)
        v = np.maximum(2, np.diag(P - K @ X @ P))
        day = self._day(g)
        self.last_date[g.league] = max(day, self.last_date.get(g.league, day))
        self.teams[g.league, g.home] = (m[:2], v[:2], day, hn + 1)
        self.teams[g.league, g.away] = (m[2:4], v[2:4], day, an + 1)
        self.home[g.league] = (m[4], v[4])
        for c, z in [(g.home_conference, m[:2]), (g.away_conference, m[2:4])]:
            if c:
                gm, gv = self.groups.get((g.league, c), (np.zeros(2), np.full(2, 36.0)))
                gain = gv / (gv + 64)
                self.groups[g.league, c] = (
                    gm + gain * (z - gm),
                    np.maximum(4, gv * (1 - gain)),
                )
