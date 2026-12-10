from datetime import date, timedelta
import numpy as np
from .data import Game


def demo_games(league):
    rng = np.random.default_rng(12)
    teams = [str(i) for i in range(20)]
    strength = rng.normal(0, 5, 20)
    out = []
    base = 112 if league == "nba" else 71
    for day in range(120):
        for n, (h, a) in enumerate(rng.permutation(20).reshape(-1, 2)):
            p = int(round(base + strength[h] - strength[a] + 3 + rng.normal(0, 10)))
            q = int(round(base + strength[a] - strength[h] + rng.normal(0, 10)))
            if p == q:
                p += 1
            out.append(
                Game(
                    league,
                    f"{day}-{n}",
                    str(date(2024, 1, 1) + timedelta(days=day)) + "T00:00:00Z",
                    teams[h],
                    teams[a],
                    p,
                    q,
                )
            )
    return out
