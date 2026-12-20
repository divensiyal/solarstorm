"""Gradient-boosted tree models (LightGBM) with probability calibration.

Rare-event handling:
  * class weighting (scale_pos_weight = sqrt(neg/pos)) so the trees actually look at storms
  * early stopping on a later validation period
  * isotonic calibration on validation data afterwards, because weighting distorts the raw
    probabilities ("30%" must mean storms happen 30% of the time)
  * yes/no threshold chosen on validation to maximise TSS, never on the test set
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .evaluate import best_tss_threshold

BASE_PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    verbose=-1, seed=7, num_threads=0,
)


class Calibrator:
    """Isotonic when there are enough events, Platt (logistic) scaling otherwise."""

    def __init__(self):
        self.kind = None
        self.model = None

    def fit(self, p, y):
        p, y = np.asarray(p, float), np.asarray(y, int)
        if y.sum() >= 40:
            self.kind = "isotonic"
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        else:
            self.kind = "platt"
            z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
            self.model = LogisticRegression(C=1.0).fit(z, y)
        return self

    def transform(self, p):
        p = np.asarray(p, float)
        if self.kind == "isotonic":
            return self.model.predict(p)
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return self.model.predict_proba(z)[:, 1]


@dataclass
class BinaryGBT:
    features: list[str]
    booster_str: str = ""
    calibrator: Calibrator | None = None
    threshold: float = 0.5
    best_iteration: int = 0
    _booster: lgb.Booster | None = field(default=None, repr=False)

    @property
    def booster(self) -> lgb.Booster:
        if self._booster is None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        return self._booster

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.features], num_iteration=self.best_iteration or None)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability, kept off exact 0/1: isotonic steps can hit 0 where the validation
        years had no events, but "impossible" is never a fair space-weather forecast."""
        p = self.raw(X)
        p = self.calibrator.transform(p) if self.calibrator else p
        return np.clip(p, 0.001, 0.999)

    def importance(self) -> pd.Series:
        return pd.Series(self.booster.feature_importance("gain"), index=self.features).sort_values(ascending=False)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_booster"] = None
        return d


def fit_binary(Xtr, ytr, Xva, yva, features, params=None, num_boost_round=3000,
               fixed_rounds: int | None = None, calibrate=True) -> BinaryGBT:
    params = {**BASE_PARAMS, **(params or {})}
    pos = float(np.sum(ytr))
    neg = float(len(ytr) - pos)
    params["scale_pos_weight"] = float(np.sqrt(neg / max(pos, 1.0)))
    dtr = lgb.Dataset(Xtr[features], label=ytr, free_raw_data=False)
    if fixed_rounds:
        booster = lgb.train(params, dtr, num_boost_round=fixed_rounds)
        best = fixed_rounds
    else:
        dva = lgb.Dataset(Xva[features], label=yva, reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=num_boost_round, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        best = booster.best_iteration or num_boost_round
    model = BinaryGBT(features=features, booster_str=booster.model_to_string(num_iteration=best),
                      best_iteration=0)
    if calibrate and Xva is not None and len(Xva):
        p_va = model.raw(Xva)
        model.calibrator = Calibrator().fit(p_va, yva)
        model.threshold = best_tss_threshold(yva, model.predict_proba(Xva))[0]
    model.best_iteration = 0
    model.__dict__["n_rounds"] = best
    return model


@dataclass
class QuantileGBT:
    features: list[str]
    alpha: float
    booster_str: str = ""
    _booster: lgb.Booster | None = field(default=None, repr=False)

    @property
    def booster(self) -> lgb.Booster:
        if self._booster is None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        return self._booster

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.booster.predict(X[self.features]), 0, 9)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_booster"] = None
        return d


def fit_quantile(Xtr, ytr, Xva, yva, features, alpha: float, fixed_rounds: int | None = None) -> QuantileGBT:
    params = {**BASE_PARAMS, "objective": "quantile", "alpha": alpha, "metric": "quantile"}
    dtr = lgb.Dataset(Xtr[features], label=ytr)
    if fixed_rounds:
        booster = lgb.train(params, dtr, num_boost_round=fixed_rounds)
    else:
        dva = lgb.Dataset(Xva[features], label=yva, reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
    q = QuantileGBT(features=features, alpha=alpha, booster_str=booster.model_to_string())
    q.__dict__["n_rounds"] = booster.best_iteration or booster.current_iteration()
    return q
