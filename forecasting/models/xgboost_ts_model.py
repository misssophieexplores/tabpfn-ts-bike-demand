"""
XGBoost on the TabPFN-TS feature table ("XGBoost_TS_CalFix", XGBoost-TS in the paper).

The same table that TabPFN-TS gets (models/ts_features.py: running index, calendar
features with the corrected encoding of models/calendar_fix.py, automatically detected
seasonality, plus every covariate column of the variant; NO lagged demand), fitted with
XGBoost. One direct fit on the training hours, one prediction of all forecast hours (no
recursion). Hyperparameters tuned per city and horizon with tune_xgboost_ts.py.

Purpose: separates the effect of pretraining (TabPFN-TS vs XGBoost on the SAME table) from the
effect of the feature engineering (XGBoost_TS vs XGBoost_Direct with lagged demand).

  XGBoostTSForecaster_CalFix              -> "XGBoost_TS_CalFix"              (all covariates)
  XGBoostTSForecaster_CalFix_NoWeather    -> "XGBoost_TS_CalFix_NoWeather"    (temporal features only)
  XGBoostTSForecaster_CalFix_WeatherOnly  -> "XGBoost_TS_CalFix_WeatherOnly"  (+ weather, no holiday or season)

needs_datetime = True: run_experiments attaches a real DatetimeIndex to X_train/X_test.
The whole fit happens in predict() (the feature table needs the forecast timestamps);
fit() only stores the data, so the recorded runtime is in predict_time.
"""
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from models.training_loss import xgb_loss_params
from models.base import BaseForecaster, WEATHERONLY_NAME_SUFFIX
from models.ts_features import context_df, featurize, future_df


class XGBoostTSForecaster_CalFix(BaseForecaster):

    needs_datetime = True
    _with_covariates = True
    _name = "XGBoost_TS_CalFix"

    def __init__(self, **xgb_params):
        super().__init__(self._name, use_covariates=self._with_covariates)
        params = {
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 100,
            **xgb_loss_params(),
            "random_state": 42,
        }
        params.update(xgb_params)
        self.xgb_params = params
        self._y = None
        self._X = None
        self.model = None
        self.feature_names = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError(f"{self.name} requires X_train with a DatetimeIndex "
                             "(needs_datetime is handled in run_experiments)")
        y_train = np.asarray(y_train, dtype=float)
        if not np.all(np.isfinite(y_train)):
            raise ValueError("y_train contains NaN/inf")
        self._y, self._X = y_train, X_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError(f"{self.name} requires X_future with a DatetimeIndex")
        train_X, train_y, test_X = featurize(
            context_df(self._y, self._X, self._with_covariates),
            future_df(X_future, horizon, self._with_covariates),
            calfix=True,
        )
        if len(train_X) != len(self._y):
            raise RuntimeError(f"{self.name}: feature table has {len(train_X)} rows, "
                               f"training data {len(self._y)} (context cut?)")
        if len(test_X) != horizon:
            raise RuntimeError(f"{len(test_X)} future rows, expected {horizon}")
        self.feature_names = list(train_X.columns)
        self.model = self._fit_regressor(train_X, train_y)
        y_pred = np.asarray(self._predict_table(test_X[self.feature_names]), dtype=float)
        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError(f"{self.name} returned non-finite values")
        return y_pred

    def _fit_regressor(self, train_X: pd.DataFrame, train_y: np.ndarray):
        """Fitted regressor."""
        model = xgb.XGBRegressor(**self.xgb_params)
        model.fit(train_X, train_y)
        return model

    def _predict_table(self, test_X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(test_X)

    def reset(self) -> None:
        super().reset()
        self._y = self._X = self.model = self.feature_names = None


class XGBoostTSForecaster_CalFix_NoWeather(XGBoostTSForecaster_CalFix):
    """Temporal features only (no weather, holiday or season); degraded scenarios are skipped."""

    _with_covariates = False
    _name = "XGBoost_TS_CalFix_NoWeather"


class XGBoostTSForecaster_CalFix_WeatherOnly(XGBoostTSForecaster_CalFix):
    """Temporal features + weather, without holiday and season; degraded like XGBoost_TS_CalFix."""

    weather_only = True
    _name = "XGBoost_TS_CalFix" + WEATHERONLY_NAME_SUFFIX
