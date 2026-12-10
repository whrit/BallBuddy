"""Expanding date-fold backtests with independent fold calibration."""

import numpy as np
from .data import pregame_rows
from .research import arrays, evaluate
from .models import ScoreModel, price
from .ensemble import ScoreEnsemble


def walkforward(games, device="auto", backend="xgb", folds=4):
    if not 1 <= folds <= 10:
        raise ValueError("folds")
    rows, _ = pregame_rows(games)
    days = sorted({g.start[:10] for g, x in rows})
    if len(days) < max(30, folds * 5):
        raise ValueError("too few dates")
    edges = np.linspace(len(days) // 2, len(days), folds + 1, dtype=int)
    out = []
    for i in range(folds):
        start, end = edges[i], edges[i + 1]
        cal = max(1, int(start * 0.8))
        tr = [r for r in rows if r[0].start[:10] < days[cal]]
        ca = [r for r in rows if days[cal] <= r[0].start[:10] < days[start]]
        te = [
            r
            for r in rows
            if days[start] <= r[0].start[:10]
            and (end == len(days) or r[0].start[:10] < days[end])
        ]
        x, y = arrays(tr)
        cx, cy = arrays(ca)
        tx, ty = arrays(te)
        m = (
            ScoreEnsemble(device)
            if backend == "ensemble"
            else ScoreModel(device, backend)
        ).fit(x, y, cx, cy)
        ps = [price(m.simulate(z, n=2000))["home_win"] for z in tx]
        out.append(
            {
                "fold": i + 1,
                "test_start": days[start],
                "test_end": days[end - 1],
                **evaluate(ps, ty, m.predict(tx)),
            }
        )
    return out
