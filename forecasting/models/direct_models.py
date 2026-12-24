"""
Direct multi-step XGBoost: all forecast hours at once, no recursion.

Inputs: lagged demand, calendar features and the variant's covariates. ONE model
predicts every lead time h = 1..horizon from the lags known at the forecast origin:

  training row (origin t, lead h):
      lag_1 .. lag_n   = y[t], y[t-1], ..., y[t-n+1]   (known at the origin)
      covariates, calendar features of the TARGET hour t+h
      lead             = h
      target           = y[t+h]

All (origin, lead) pairs of the training window with t-n+1 >= 0 and t+h inside the
window are used. The forecast uses the last training hour as origin and the
covariates / calendar features of the forecast hours (degraded in the degraded
scenarios, as for every model). One fit per fold, one prediction of all hours.
The model is fitted for the leads of the requested horizon, so the fit happens in
predict() (like XGBoost_TS); the runtime is in predict_time.

  XGBoostDirectForecaster              -> "XGBoost_Direct"               (+ weather covariates)
  XGBoostDirectForecaster_NoWeather    -> "XGBoost_Direct_NoWeather"     (lags + calendar only)
  XGBoostDirectForecaster_WeatherOnly  -> "XGBoost_Direct_WeatherOnly"   (+ weather, no holiday or season)

Tuned with tune_direct.py, which builds its tables with the same functions
(direct_training_table, direct_predict_table).
"""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from models.training_loss import xgb_loss_params
from models.base import BaseForecaster, WEATHERONLY_NAME_SUFFIX

LEAD_COL = "lead"

DEFAULT_XGB_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 100,
    "random_state": 42,
}


def _lag_matrix(y: np.ndarray, origins: np.ndarray, n_lags: int) -> np.ndarray:
    """Row i: y[origins[i]], y[origins[i]-1], ..., y[origins[i]-n_lags+1] (lag_1 first)."""
    return y[origins[:, None] - np.arange(n_lags)[None, :]]


def _assemble(lags: np.ndarray, X_target: Optional[pd.DataFrame], leads: np.ndarray, n_lags: int) -> pd.DataFrame:
    feats = pd.DataFrame(lags, columns=[f"lag_{i}" for i in range(1, n_lags + 1)])
    if X_target is not None and X_target.shape[1] > 0:
        feats = pd.concat([feats, X_target.reset_index(drop=True)], axis=1)
    feats[LEAD_COL] = leads
    return feats


def origin_stride() -> int:
    """Hours between the training origins of the direct models (DIRECT_ORIGIN_STRIDE; 1 = every hour).
    Default 6 (the paper): training origins at the same hours of the day (modulo 6) as the
    real forecast origin (the last hour of the training window), i.e. the training forecasts start at
    the times at which the forecasts of the evaluation start (00:00, 06:00, 12:00, 18:00). Every
    origin keeps all its lead times, so every hour of the day remains a target."""
    return max(1, int(os.environ.get("DIRECT_ORIGIN_STRIDE", "6")))


def _keep_strided(n: int, origins: np.ndarray) -> np.ndarray:
    s = origin_stride()
    return np.ones(len(origins), dtype=bool) if s == 1 else ((n - 1 - origins) % s == 0)


def direct_training_table(
    y: np.ndarray, X: Optional[pd.DataFrame], n_lags: int, horizon: int
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    (features, target, origin index, target index) of every (origin, lead) pair of the
    training window, leads 1..horizon, sorted by lead then origin.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n_lags < 1 or horizon < 1:
        raise ValueError("n_lags and horizon must be >= 1")
    origins_all, leads_all = [], []
    for h in range(1, horizon + 1):
        origins = np.arange(n_lags - 1, n - h)
        origins_all.append(origins)
        leads_all.append(np.full(len(origins), h))
    origins = np.concatenate(origins_all)
    leads = np.concatenate(leads_all)
    keep = _keep_strided(n, origins)
    origins, leads = origins[keep], leads[keep]
    if len(origins) == 0:
        raise ValueError(f"training window of {n} hours too short for n_lags={n_lags}, horizon={horizon}")
    targets = origins + leads
    X_target = None if X is None else X.reset_index(drop=True).iloc[targets]
    feats = _assemble(_lag_matrix(y, origins, n_lags), X_target, leads, n_lags)
    return feats, y[targets], origins, targets


def direct_predict_table(
    y: np.ndarray, X_future: Optional[pd.DataFrame], n_lags: int, horizon: int
) -> pd.DataFrame:
    """Features of the forecast hours 1..horizon from the origin = last hour of y."""
    y = np.asarray(y, dtype=float)
    if len(y) < n_lags:
        raise ValueError(f"{len(y)} training hours < n_lags={n_lags}")
    if X_future is not None and len(X_future) < horizon:
        raise ValueError(f"X_future has {len(X_future)} rows, horizon {horizon}")
    leads = np.arange(1, horizon + 1)
    lags = np.repeat(_lag_matrix(y, np.array([len(y) - 1]), n_lags), horizon, axis=0)
    X_target = None if X_future is None else X_future.iloc[:horizon]
    return _assemble(lags, X_target, leads, n_lags)


class XGBoostDirectForecaster(BaseForecaster):
    """Direct multi-step XGBoost (see module docstring); tuned with tune_direct.py."""

    _name = "XGBoost_Direct"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(self._name, use_covariates=True, use_time_features=True)
        self.n_lags = int(n_lags)
        self.params = self._default_params(params)
        self._y = self._X = self.model = self.feature_names = None

    @staticmethod
    def _default_params(params: dict) -> dict:
        out = {**DEFAULT_XGB_PARAMS, **xgb_loss_params()}   # TRAIN_LOSS, read when the model is built
        out.update(params)
        return out

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        y_train = np.asarray(y_train, dtype=float)
        if not np.all(np.isfinite(y_train)):
            raise ValueError("y_train contains NaN/inf")
        self._y, self._X = y_train, X_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        X_tr, y_tr, _, _ = direct_training_table(self._y, self._X, self.n_lags, horizon)
        self.feature_names = list(X_tr.columns)
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X_tr, y_tr)
        X_te = direct_predict_table(self._y, X_future, self.n_lags, horizon)[self.feature_names]
        y_pred = np.asarray(self.model.predict(X_te), dtype=float)
        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError(f"{self.name} returned non-finite values")
        return y_pred

    def reset(self) -> None:
        super().reset()
        self._y = self._X = self.model = self.feature_names = None


class XGBoostDirectForecaster_NoWeather(XGBoostDirectForecaster):
    """Lagged demand + calendar features + lead only; degraded scenarios are skipped."""

    _name = "XGBoost_Direct_NoWeather"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.use_covariates = False


class XGBoostDirectForecaster_WeatherOnly(XGBoostDirectForecaster):
    """+ weather, without holiday and season; degraded like XGBoost_Direct."""

    weather_only = True
    _name = "XGBoost_Direct" + WEATHERONLY_NAME_SUFFIX
