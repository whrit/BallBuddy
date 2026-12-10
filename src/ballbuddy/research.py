"""Chronological train/cal/test pipeline and held-out metrics."""

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from .data import pregame_rows, live_rows
from .models import ScoreModel, Regime, Continuous, price
from .ensemble import ScoreEnsemble


def split(rows):
    dates = sorted({r[0].start[:10] for r in rows})
    if len(dates) < 15:
        raise ValueError("need at least 15 distinct game dates")
    a, b = dates[int(0.6 * len(dates))], dates[int(0.8 * len(dates))]
    return (
        [r for r in rows if r[0].start[:10] < a],
        [r for r in rows if a <= r[0].start[:10] < b],
        [r for r in rows if r[0].start[:10] >= b],
    )


def arrays(rows):
    return np.asarray([x for g, x in rows]), np.asarray(
        [[g.home_points, g.away_points] for g, x in rows]
    )


def evaluate(probs, y, means):
    y = np.asarray(y)
    actual = (y[:, 0] > y[:, 1]).astype(int)
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    return {
        "games": len(y),
        "brier": float(brier_score_loss(actual, p)),
        "log_loss": float(log_loss(actual, p, labels=[0, 1])),
        "margin_mae": float(
            mean_absolute_error(y[:, 0] - y[:, 1], means[:, 0] - means[:, 1])
        ),
        "total_mae": float(mean_absolute_error(y.sum(1), means.sum(1))),
    }


def train(games, device="auto", backend="xgb"):
    rows, ratings = pregame_rows(games)
    tr, ca, te = split(rows)
    x, y = arrays(tr)
    cx, cy = arrays(ca)
    tx, ty = arrays(te)
    m = (
        ScoreEnsemble(device) if backend == "ensemble" else ScoreModel(device, backend)
    ).fit(x, y, cx, cy)
    probs = [price(m.simulate(x, n=3000))["home_win"] for x in tx]
    report = evaluate(probs, ty, m.predict(tx))
    report["devices"] = m.devices
    # Refit only after evaluation; preserve held-out residuals, train on tr+ca.
    return {
        "model": m,
        "ratings": ratings,
        "metrics": report,
        "league": games[0].league,
    }


def fit_live(games, events_by_game, device="auto", backend="xgb", regime="none"):
    rows, _ = pregame_rows(games)
    tr, ca, te = split(rows)

    def samples(group):
        out = []
        for g, prior in group:
            ev = events_by_game.get(g.game_id, [])
            if not ev:
                continue
            snapshots = live_rows(ev, g.league, prior)
            if any(
                e.home_score > g.home_points or e.away_score > g.away_points
                for e, f, o in snapshots
            ):
                continue
            out.append((g, snapshots))
        return out

    a, b, c = map(samples, (tr, ca, te))
    if not a or not b or not c:
        raise ValueError("events needed in every split")
    r = None
    if regime == "hmm":
        r = Regime().fit([np.asarray([o for e, f, o in s]) for g, s in a])
    elif regime == "continuous":
        r = Continuous()
    elif regime != "none":
        raise ValueError(regime)

    def expand(group):
        x = []
        y = []
        meta = []
        for g, s in group:
            states = r.filter([o for e, f, o in s]) if r else np.empty((len(s), 0))
            for i, (e, f, o) in enumerate(s):
                if e.remaining <= 0:
                    continue
                x.append(np.r_[f, states[i]])
                y.append([g.home_points - e.home_score, g.away_points - e.away_score])
                meta.append((g, e))
        return np.asarray(x), np.asarray(y), meta

    x, y, _ = expand(a)
    cx, cy, _ = expand(b)
    tx, ty, meta = expand(c)
    m = (
        ScoreEnsemble(device) if backend == "ensemble" else ScoreModel(device, backend)
    ).fit(x, y, cx, cy)
    ps = []
    pred = []
    for i, (g, e) in enumerate(meta):
        s = m.simulate(tx[i], n=1000, current=(e.home_score, e.away_score))
        ps.append(np.mean(s[:, 0] > s[:, 1]))
        pred.append(s.mean(0))
    actual = np.array([[g.home_points, g.away_points] for g, e in meta])
    report = evaluate(ps, actual, np.asarray(pred))
    report["snapshots"] = report.pop("games")
    report["unique_games"] = len({g.game_id for g, e in meta})
    report["regime"] = regime
    return {"model": m, "regime": r, "metrics": report, "league": games[0].league}
