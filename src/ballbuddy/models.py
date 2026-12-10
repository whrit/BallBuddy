"""CPU models, optional CUDA boosted trees, causal Gaussian HMM and score pricing."""

import warnings, subprocess
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression


def cuda_available():
    try:
        return (
            subprocess.run(
                ["nvidia-smi", "-L"], capture_output=True, timeout=3
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def fit_tree(x, y, device="auto", classification=False, backend="xgb"):
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(device)
    if backend == "baseline":
        m = (
            HistGradientBoostingClassifier
            if classification
            else HistGradientBoostingRegressor
        )(max_iter=120, max_leaf_nodes=15, random_state=12)
        return m.fit(x, y), "cpu-baseline"
    try:
        if backend == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor

            factory = CatBoostClassifier if classification else CatBoostRegressor

            def make(d):
                return factory(
                    iterations=150,
                    depth=5,
                    verbose=False,
                    task_type="GPU" if d == "cuda" else "CPU",
                    random_seed=12,
                    thread_count=4,
                )
        else:
            from xgboost import XGBClassifier, XGBRegressor

            factory = XGBClassifier if classification else XGBRegressor

            def make(d):
                return factory(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    tree_method="hist",
                    device=d,
                    n_jobs=4,
                    random_state=12,
                )
    except ImportError:
        warnings.warn(f"{backend} unavailable; using explicit sklearn baseline")
        return fit_tree(x, y, "cpu", classification, "baseline")
    d = "cuda" if device == "cuda" or (device == "auto" and cuda_available()) else "cpu"
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            m = make(d).fit(x, y)
        if d == "cuda" and any(
            "no visible gpu" in str(w.message).lower()
            or "not compiled with cuda" in str(w.message).lower()
            for w in ws
        ):
            d = "cpu"
            m = make(d).fit(x, y)
        return m, d
    except Exception:
        if d == "cpu":
            raise
        warnings.warn("GPU fit failed; retrying on CPU")
        return make("cpu").fit(x, y), "cpu"


class ScoreModel:
    """Predict paired scores and bootstrap paired residuals from held-out calibration."""

    def __init__(self, device="auto", backend="xgb"):
        self.device = device
        self.backend = backend

    def fit(self, x, y, cal_x, cal_y):
        self.models = []
        self.devices = []
        for target in range(2):
            m, d = fit_tree(x, y[:, target], self.device, backend=self.backend)
            self.models.append(m)
            self.devices.append(d)
        self.residuals = np.asarray(cal_y) - self.predict(cal_x)
        if len(self.residuals) < 5:
            raise ValueError("need >=5 calibration games")
        return self

    def predict(self, x):
        return np.column_stack([m.predict(x) for m in self.models])

    def simulate(self, x, n=10000, seed=42, current=(0, 0), remaining_fraction=1):
        rng = np.random.default_rng(seed)
        mean = self.predict(np.atleast_2d(x))[0]
        # For a live model targets are remaining points, and residuals calibrated separately.
        z = mean + self.residuals[rng.integers(len(self.residuals), size=n)] * np.sqrt(
            max(0.01, remaining_fraction)
        )
        scores = np.maximum(0, np.rint(z)).astype(int) + np.asarray(current)
        # Simplified overtime model: tie after modeled regulation is broken by a fair 1-point margin.
        ties = scores[:, 0] == scores[:, 1]
        scores[np.flatnonzero(ties), rng.integers(0, 2, size=ties.sum())] += 1
        return scores


def price(scores, spread=0.0, total=220.0, home_total=None, away_total=None):
    h, a = scores.T
    margin = h - a
    s = h + a

    def market(diff):
        return {
            "yes": float(np.mean(diff > 0)),
            "no": float(np.mean(diff < 0)),
            "push": float(np.mean(diff == 0)),
        }

    result = {
        "home_win": float(np.mean(margin > 0)),
        "away_win": float(np.mean(margin < 0)),
        "expected_home": float(h.mean()),
        "expected_away": float(a.mean()),
        "expected_margin": float(margin.mean()),
        "expected_total": float(s.mean()),
        "home_spread": dict(line=spread, **market(margin + spread)),
        "over_total": dict(line=total, **market(s - total)),
        "margin_quantiles": np.quantile(margin, [0.05, 0.5, 0.95]).tolist(),
        "total_quantiles": np.quantile(s, [0.05, 0.5, 0.95]).tolist(),
    }
    if home_total is not None:
        result["home_over"] = dict(line=home_total, **market(h - home_total))
    if away_total is not None:
        result["away_over"] = dict(line=away_total, **market(a - away_total))
    return result


class Regime:
    """Fit Gaussian HMM on separate sequences; implement forward-only filtering."""

    def fit(self, sequences):
        from hmmlearn.hmm import GaussianHMM

        x = np.concatenate(sequences)
        self.mean = x.mean(0)
        self.std = np.maximum(x.std(0), 1e-6)
        z = (x - self.mean) / self.std
        self.model = GaussianHMM(
            n_components=3,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
            min_covar=0.01,
        ).fit(z, [len(s) for s in sequences])
        self.order = np.argsort(self.model.means_[:, 0])
        return self

    def filter(self, obs):
        z = (np.asarray(obs) - self.mean) / self.std
        means = self.model.means_
        var = np.maximum(np.diagonal(self.model.covars_, axis1=1, axis2=2), 1e-6)
        posterior = self.model.startprob_.copy()
        out = []
        for i, row in enumerate(z):
            if i:
                posterior = posterior @ self.model.transmat_
            ll = -0.5 * np.sum(
                np.log(2 * np.pi * var) + (row - means) ** 2 / var, axis=1
            )
            weights = posterior * np.exp(ll - ll.max())
            posterior = weights / max(weights.sum(), 1e-300)
            out.append(posterior[self.order].copy())
        return np.asarray(out)


class Continuous:
    """Simple causal random-walk Kalman filter baseline on event residual proxies."""

    def __init__(self, q=0.1, r=2.0):
        self.q = q
        self.r = r

    def filter(self, obs):
        obs = np.asarray(obs)
        m = np.zeros(obs.shape[1])
        v = np.ones_like(m)
        out = []
        for x in obs:
            v += self.q
            k = v / (v + self.r)
            m += k * (x - m)
            v *= 1 - k
            out.append(m.copy())
        return np.asarray(out)
