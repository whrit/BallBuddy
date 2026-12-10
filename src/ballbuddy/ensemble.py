"""Validation-weighted joint-score ensemble; separate holdout evaluation."""

import numpy as np
from .models import ScoreModel


class ScoreEnsemble:
    def __init__(self, device="auto"):
        self.device = device

    def fit(self, x, y, cal_x, cal_y):
        # Split chronological calibration set into residual fitting and ensemble weighting.
        cut = len(cal_y) // 2
        if cut < 5 or len(cal_y) - cut < 5:
            raise ValueError("at least 10 calibration samples")
        self.members = [
            ScoreModel(self.device, b).fit(x, y, cal_x[:cut], cal_y[:cut])
            for b in ("xgb", "catboost")
        ]
        preds = np.stack([m.predict(cal_x[cut:]) for m in self.members])
        losses = np.mean((preds - cal_y[cut:]) ** 2, axis=(1, 2))
        w = 1 / np.maximum(losses, 1e-6)
        self.weights = w / w.sum()
        self.devices = [m.devices for m in self.members]
        return self

    def predict(self, x):
        return sum(w * m.predict(x) for w, m in zip(self.weights, self.members))

    def simulate(self, x, n=10000, seed=42, current=(0, 0), remaining_fraction=1):
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(n, self.weights)
        return np.concatenate(
            [
                m.simulate(
                    x,
                    n=int(c),
                    seed=seed + i,
                    current=current,
                    remaining_fraction=remaining_fraction,
                )
                for i, (m, c) in enumerate(zip(self.members, counts))
                if c
            ]
        )
