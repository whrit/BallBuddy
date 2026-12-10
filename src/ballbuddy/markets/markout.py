"""Short-horizon markout modeling, isolated from settlement outcome modeling."""

from datetime import datetime
import numpy as np
from ..models import fit_tree
from sklearn.metrics import mean_absolute_error


def samples(quotes, horizon=30):
    # caller supplies a single contract, sorted arrival order; targets use first quote
    # at/after horizon. They must never be supplied as features.
    ts = np.array(
        [datetime.fromisoformat(q["received_at"]).timestamp() for q in quotes]
    )
    if len(ts) < 2 or np.any(np.diff(ts) <= 0):
        raise ValueError("strictly ordered quotes required")
    mids = np.array([(q["bid"] + q["ask"]) / 2 for q in quotes])
    out = []
    for i, q in enumerate(quotes):
        j = np.searchsorted(ts, ts[i] + horizon)
        if j >= len(ts) or j == i:
            continue
        bd, ad = q["bid_depth"], q["ask_depth"]
        x = [
            mids[i],
            q["ask"] - q["bid"],
            (bd - ad) / max(1, bd + ad),
            np.log1p(bd + ad),
            mids[i] - mids[max(0, i - 5)],
        ]
        out.append((ts[i], ts[j], x, mids[j] - mids[i]))
    return out


def train_markout(contracts, device="auto", backend="xgb", horizon=30):
    rows = sorted(
        (r for c in contracts for r in samples(c, horizon)), key=lambda x: x[0]
    )
    if len(rows) < 50:
        raise ValueError("more quotes required")
    cut = rows[int(len(rows) * 0.8)][0]
    tr = [r for r in rows if r[1] < cut]
    te = [r for r in rows if r[0] >= cut]
    if len(tr) < 10 or len(te) < 10:
        raise ValueError("insufficient nonoverlapping windows")
    m, d = fit_tree(
        np.array([r[2] for r in tr]),
        np.array([r[3] for r in tr]),
        device,
        backend=backend,
    )
    y = np.array([r[3] for r in te])
    pred = m.predict(np.array([r[2] for r in te]))
    return {
        "model": m,
        "device": d,
        "metrics": {
            "mae": float(mean_absolute_error(y, pred)),
            "zero_change_mae": float(np.abs(y).mean()),
            "test_rows": len(y),
        },
    }
