"""
Direct multi-step XGBoost / LightGBM (v8): all forecast hours at once, no recursion.

Same inputs as XGBoost (lagged demand + calendar features + the variant's
covariates), but instead of predicting one hour and feeding the prediction back
as a lag, ONE model predicts every lead time h = 1..horizon from the lags known
at the forecast origin:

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
  XGBoostDirectForecaster_HolSeason    -> "XGBoost_Direct_HolSeason"     (+ holiday + season)
  LightGBMDirectForecaster(...)        -> "LightGBM_Direct" ... (same, LightGBM regressor)

Tuned with tune_direct.py (procedure of tune_xgboost.py), which builds its tables
with the same functions (direct_training_table, direct_predict_table).

Expanding training window (config.train_window = 'expanding', set by build_models via
refit_every): the table grows to millions of rows at 168 h, so it is built as one
float32 matrix (direct_training_matrix; the lags are integer counts, exact in float32)
and the model is refitted only when at least refit_every new hours are available. In
between, the last fit is reused with the lags of the current origin, so every forecast
still uses the demand right before its own origin. No information after the origin is
used: the cached model was fitted on a prefix of the current training data (checked).
"""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from models.training_loss import xgb_loss_params, train_loss
from models.base import BaseForecaster, HOLSEASON_NAME_SUFFIX, WEATHERONLY_NAME_SUFFIX
from models.lightgbm_models import NumpyLGBMRegressor, NumpyLGBMRegressor32, lgb_params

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
    The revision this study uses 6: training origins at the same hours of the day (modulo 6) as the
    real forecast origin (the last hour of the training window), i.e. the training forecasts start at
    the times at which the forecasts of the evaluation start (00:00, 06:00, 12:00, 18:00). Every
    origin keeps all its lead times, so every hour of the day remains a target."""
    return max(1, int(os.environ.get("DIRECT_ORIGIN_STRIDE", "1")))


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


def direct_feature_names(X: Optional[pd.DataFrame], n_lags: int) -> list:
    cols = [] if X is None else list(X.columns)
    return [f"lag_{i}" for i in range(1, n_lags + 1)] + cols + [LEAD_COL]


def direct_training_matrix(
    y: np.ndarray, X: Optional[pd.DataFrame], n_lags: int, horizon: int, dtype=np.float32
) -> Tuple[np.ndarray, list, np.ndarray, np.ndarray, np.ndarray]:
    """
    Same rows and columns as direct_training_table, as ONE numpy matrix of dtype
    (memory: the expanding window gives millions of rows). Returns
    (matrix, feature names, target, origin index, target index).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n_lags < 1 or horizon < 1:
        raise ValueError("n_lags and horizon must be >= 1")
    origins = np.concatenate([np.arange(n_lags - 1, n - h) for h in range(1, horizon + 1)])
    leads = np.concatenate([np.full(max(n - h - n_lags + 1, 0), h) for h in range(1, horizon + 1)])
    keep = _keep_strided(n, origins)
    origins, leads = origins[keep], leads[keep]
    if len(origins) == 0:
        raise ValueError(f"training window of {n} hours too short for n_lags={n_lags}, horizon={horizon}")
    targets = origins + leads
    names = direct_feature_names(X, n_lags)
    M = np.empty((len(origins), len(names)), dtype=dtype)
    yd = y.astype(dtype)
    for i in range(n_lags):                       # lag_{i+1} = y[origin - i]
        M[:, i] = yd[origins - i]
    if X is not None and X.shape[1] > 0:
        M[:, n_lags:n_lags + X.shape[1]] = np.asarray(X, dtype=float)[targets].astype(dtype)
    M[:, -1] = leads
    return M, names, y[targets], origins, targets


def direct_predict_matrix(
    y: np.ndarray, X_future: Optional[pd.DataFrame], n_lags: int, horizon: int, dtype=np.float32
) -> np.ndarray:
    """direct_predict_table as a numpy matrix (columns as direct_training_matrix)."""
    return np.asarray(direct_predict_table(y, X_future, n_lags, horizon), dtype=float).astype(dtype)


class XGBoostDirectForecaster(BaseForecaster):
    """Direct multi-step XGBoost (see module docstring); tuned with tune_direct.py --library xgboost."""

    _name = "XGBoost_Direct"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(self._name, use_covariates=True, use_time_features=True)
        self.n_lags = int(n_lags)
        self.params = self._default_params(params)
        self._y = self._X = self.model = self.feature_names = None
        # Expanding window: refit only every refit_every new hours (None = every fold,
        # the original behaviour). Set by run_experiments.build_models.
        self.refit_every: Optional[int] = None
        self._cache = None
        self.n_refits = 0

    @staticmethod
    def _default_params(params: dict) -> dict:
        out = {**DEFAULT_XGB_PARAMS, **xgb_loss_params()}   # TRAIN_LOSS, read when the model is built
        out.update(params)
        return out

    def _new_regressor(self, float32: bool = False):
        return xgb.XGBRegressor(**self.params)

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        y_train = np.asarray(y_train, dtype=float)
        if not np.all(np.isfinite(y_train)):
            raise ValueError("y_train contains NaN/inf")
        self._y, self._X = y_train, X_train
        self._is_fitted = True

    def _cache_valid(self, horizon: int) -> bool:
        """The cached fit may be reused: same horizon and columns, fitted on a prefix of
        the current training data, fewer than refit_every hours ago."""
        c = self._cache
        if c is None or c["horizon"] != horizon:
            return False
        cols = None if self._X is None else list(self._X.columns)
        n = c["n"]
        if cols != c["cols"] or not 0 <= len(self._y) - n < self.refit_every:
            return False
        if not np.array_equal(self._y[:n], c["y"]):
            return False
        if self._X is not None and not np.array_equal(np.asarray(self._X.iloc[:n], dtype=float), c["X"], equal_nan=True):
            return False
        return True

    def _predict_refit_every(self, horizon: int, X_future: Optional[pd.DataFrame]) -> np.ndarray:
        if not self._cache_valid(horizon):
            M, names, y_tr, _, _ = direct_training_matrix(self._y, self._X, self.n_lags, horizon)
            model = self._new_regressor(float32=True)
            model.fit(M, y_tr)
            del M
            self.n_refits += 1
            self._cache = {
                "horizon": horizon, "n": len(self._y), "y": self._y.copy(),
                "cols": None if self._X is None else list(self._X.columns),
                "X": None if self._X is None else np.asarray(self._X, dtype=float).copy(),
                "model": model, "names": names,
            }
        self.model, self.feature_names = self._cache["model"], self._cache["names"]
        X_te = direct_predict_matrix(self._y, X_future, self.n_lags, horizon)
        if X_future is not None and list(X_future.columns) != self.feature_names[self.n_lags:-1]:
            raise RuntimeError(f"{self.name}: forecast columns differ from the training columns")
        return np.asarray(self.model.predict(X_te), dtype=float)

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        if self.refit_every:
            y_pred = self._predict_refit_every(horizon, X_future)
            if not np.all(np.isfinite(y_pred)):
                raise RuntimeError(f"{self.name} returned non-finite values")
            return y_pred
        X_tr, y_tr, _, _ = direct_training_table(self._y, self._X, self.n_lags, horizon)
        self.feature_names = list(X_tr.columns)
        self.model = self._new_regressor()
        self.model.fit(X_tr, y_tr)
        X_te = direct_predict_table(self._y, X_future, self.n_lags, horizon)[self.feature_names]
        y_pred = np.asarray(self.model.predict(X_te), dtype=float)
        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError(f"{self.name} returned non-finite values")
        return y_pred

    def reset(self) -> None:
        # The refit cache (refit_every) is kept across folds on purpose; it is only
        # reused for a later origin of the same series (see _cache_valid).
        super().reset()
        self._y = self._X = self.model = self.feature_names = None


class XGBoostDirectForecaster_NoWeather(XGBoostDirectForecaster):
    """Lagged demand + calendar features + lead only; degraded scenarios are skipped."""

    _name = "XGBoost_Direct_NoWeather"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.use_covariates = False


class XGBoostDirectForecaster_HolSeason(XGBoostDirectForecaster):
    """+ holiday + season, no weather; degraded scenarios are skipped."""

    holiday_season_only = True
    _name = "XGBoost_Direct" + HOLSEASON_NAME_SUFFIX


class XGBoostDirectForecaster_WeatherOnly(XGBoostDirectForecaster):
    """+ weather, without holiday and season (revision); degraded like XGBoost_Direct."""

    weather_only = True
    _name = "XGBoost_Direct" + WEATHERONLY_NAME_SUFFIX


def lead_training_table(y: np.ndarray, X: Optional[pd.DataFrame], n_lags: int, h: int):
    """Training rows of ONE lead time h (the rows of direct_training_table with lead h, without the lead
    column, in origin order): (features, target)."""
    y = np.asarray(y, dtype=float)
    origins = np.arange(n_lags - 1, len(y) - h)
    if len(origins) == 0:
        raise ValueError(f"training window of {len(y)} hours too short for n_lags={n_lags}, lead {h}")
    X_target = None if X is None else X.reset_index(drop=True).iloc[origins + h]
    feats = _assemble(_lag_matrix(y, origins, n_lags), X_target, np.full(len(origins), h), n_lags)
    return feats.drop(columns=LEAD_COL), y[origins + h]


class XGBoostPerLeadForecaster(XGBoostDirectForecaster):
    """
    Direct multi-step XGBoost with ONE MODEL PER LEAD TIME (the textbook direct strategy, Ben Taieb,
    Bontempi, Atiya & Sorjamaa 2012; revision): for each lead h = 1..H a separate XGBoost,
    fitted on the (origin, lead h) rows of the training window (lead_training_table): lagged demand
    known at the origin + the covariates and calendar features of the target hour. Nothing is fed back.
    All lead models of a horizon share the hyperparameters (tuned per horizon: tune_direct.py --per-lead).
    Expanding window (refit_every, set by run_experiments.build_models): the lead models are refitted
    only when at least refit_every new hours are available; in between, the last fit is reused with the
    lags of the current origin, as XGBoostDirectForecaster.
    The single-model variant (lead time as a feature) is XGBoostDirectForecaster.
    """

    _name = "XGBoost_PerLead"

    def _fit_lead_models(self, horizon: int):
        models, names = [], None
        for h in range(1, horizon + 1):
            X_h, y_h = lead_training_table(self._y, self._X, self.n_lags, h)
            names = list(X_h.columns)
            model = self._new_regressor()
            model.fit(X_h, y_h)
            models.append(model)
        return models, names

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        if self.refit_every:
            if not self._cache_valid(horizon):
                models, names = self._fit_lead_models(horizon)
                self.n_refits += 1
                self._cache = {
                    "horizon": horizon, "n": len(self._y), "y": self._y.copy(),
                    "cols": None if self._X is None else list(self._X.columns),
                    "X": None if self._X is None else np.asarray(self._X, dtype=float).copy(),
                    "model": models, "names": names,
                }
            models, names = self._cache["model"], self._cache["names"]
        else:
            models, names = self._fit_lead_models(horizon)
        self.feature_names = names
        X_te = direct_predict_table(self._y, X_future, self.n_lags, horizon).drop(columns=LEAD_COL)[names]
        y_pred = np.array([float(np.asarray(models[h].predict(X_te.iloc[[h]]))[0]) for h in range(horizon)])
        self.model = models[-1]                 # the last lead's model (for inspection only)
        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError(f"{self.name} returned non-finite values")
        return y_pred


class XGBoostPerLeadForecaster_NoWeather(XGBoostPerLeadForecaster):
    """Lagged demand + calendar features only; degraded scenarios are skipped."""

    _name = "XGBoost_PerLead_NoWeather"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.use_covariates = False


class XGBoostPerLeadForecaster_HolSeason(XGBoostPerLeadForecaster):
    """+ holiday + season, no weather; degraded scenarios are skipped."""

    holiday_season_only = True
    _name = "XGBoost_PerLead" + HOLSEASON_NAME_SUFFIX


class XGBoostPerLeadForecaster_WeatherOnly(XGBoostPerLeadForecaster):
    """+ weather, without holiday and season; degraded like XGBoost_PerLead."""

    weather_only = True
    _name = "XGBoost_PerLead" + WEATHERONLY_NAME_SUFFIX


class LightGBMDirectForecaster(XGBoostDirectForecaster):
    """Direct multi-step LightGBM; tuned with tune_direct.py --library lightgbm."""

    _name = "LightGBM_Direct"

    @staticmethod
    def _default_params(params: dict) -> dict:
        return lgb_params(params)

    def _new_regressor(self, float32: bool = False):
        return (NumpyLGBMRegressor32 if float32 else NumpyLGBMRegressor)(**self.params)


class LightGBMDirectForecaster_NoWeather(LightGBMDirectForecaster):
    """Lagged demand + calendar features + lead only; degraded scenarios are skipped."""

    _name = "LightGBM_Direct_NoWeather"

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.use_covariates = False


class LightGBMDirectForecaster_HolSeason(LightGBMDirectForecaster):
    """+ holiday + season, no weather; degraded scenarios are skipped."""

    holiday_season_only = True
    _name = "LightGBM_Direct" + HOLSEASON_NAME_SUFFIX
