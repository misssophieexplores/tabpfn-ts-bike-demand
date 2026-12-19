"""
LightGBM forecasters (v8): the LightGBM counterparts of the XGBoost models, with
the SAME features, so that the two libraries differ only in the learner.

  LightGBMForecaster              -> "LightGBM"              lagged demand + calendar features + weather covariates
  LightGBMForecaster_NoWeather    -> "LightGBM_NoWeather"    lagged demand + calendar features
  LightGBMForecaster_HolSeason    -> "LightGBM_HolSeason"    lagged demand + calendar features + holiday + season
  LightGBMTSForecaster            -> "LightGBM_TS"           TabPFN-TS feature table + weather covariates
  LightGBMTSForecaster_NoWeather  -> "LightGBM_TS_NoWeather" TabPFN-TS feature table only
  LightGBMTSForecaster_HolSeason  -> "LightGBM_TS_HolSeason" TabPFN-TS feature table + holiday + season

The first three subclass XGBoostForecaster (ml_models.py): same lag features,
same recursive multi-step prediction, only the regressor differs. The _TS models
subclass XGBoostTSForecaster (xgboost_ts_model.py): same feature table, one direct
fit and prediction. Hyperparameters are tuned per city and scenario with
tune_lightgbm.py / tune_lightgbm_ts.py (same procedure as tune_xgboost.py /
tune_xgboost_ts.py).

The regressor gets numpy arrays (columns in feature_names order), not DataFrames:
LightGBM rejects some characters in feature names, and fit and predict then see
the same unnamed columns.
"""
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

from models.base import HOLSEASON_NAME_SUFFIX
from models.ml_models import XGBoostForecaster
from models.xgboost_ts_model import XGBoostTSForecaster

# Defaults of an untuned model; the tuned params files override them
DEFAULT_LGB_PARAMS = {
    "objective": "regression",
    "n_estimators": 100,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "random_state": 42,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}


def lgb_params(params: dict) -> dict:
    """DEFAULT_LGB_PARAMS updated with params."""
    out = dict(DEFAULT_LGB_PARAMS)
    out.update(params)
    if os.environ.get("MODEL_SEED"):       # seed runs (methods review R8); unset = the tuned seed (42)
        out["random_state"] = int(os.environ["MODEL_SEED"])
    return out


class LightGBMForecaster(XGBoostForecaster):
    """LightGBM with lagged demand + calendar features + weather covariates
    (the features of XGBoostForecaster); tuned with tune_lightgbm.py."""

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags)
        self.name = "LightGBM"
        self.xgb_params = None          # not used: LightGBM parameters are in lgb_params
        self.lgb_params = lgb_params(params)

    def _new_regressor(self):
        return NumpyLGBMRegressor(**self.lgb_params)


class LightGBMForecaster_NoWeather(LightGBMForecaster):
    """Lagged demand + calendar features only; degraded scenarios are skipped
    (tune_lightgbm.py --scenario no_weather)."""

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.name = "LightGBM_NoWeather"
        self.use_covariates = False


class LightGBMForecaster_HolSeason(LightGBMForecaster):
    """Lagged demand + calendar features + holiday + season, no weather
    (tune_lightgbm.py --scenario holiday_season); degraded scenarios are skipped."""

    holiday_season_only = True

    def __init__(self, n_lags: int = 24, **params):
        super().__init__(n_lags=n_lags, **params)
        self.name = "LightGBM" + HOLSEASON_NAME_SUFFIX


class LightGBMTSForecaster(XGBoostTSForecaster):
    """LightGBM on the TabPFN-TS feature table + weather covariates (the table of
    XGBoostTSForecaster); tuned with tune_lightgbm_ts.py."""

    _name = "LightGBM_TS"

    def __init__(self, **params):
        super().__init__()
        self.xgb_params = None          # not used: LightGBM parameters are in lgb_params
        self.lgb_params = lgb_params(params)

    def _fit_regressor(self, train_X: pd.DataFrame, train_y: np.ndarray):
        model = NumpyLGBMRegressor(**self.lgb_params)
        model.fit(train_X, train_y)
        return model


class LightGBMTSForecaster_NoWeather(LightGBMTSForecaster):
    """Temporal features only (no weather, holiday or season); degraded scenarios are skipped."""

    _with_covariates = False
    _name = "LightGBM_TS_NoWeather"


class LightGBMTSForecaster_HolSeason(LightGBMTSForecaster):
    """Temporal features + holiday + season, no weather (tune_lightgbm_ts.py
    --scenario holiday_season); degraded scenarios are skipped."""

    holiday_season_only = True
    _name = "LightGBM_TS" + HOLSEASON_NAME_SUFFIX


# Corrected calendar features (models/calendar_fix.py); same tuned parameters as the
# models above (params files lightgbm_ts_best_params_*), new names
class LightGBMTSForecaster_CalFix(LightGBMTSForecaster):
    _calfix = True
    _name = "LightGBM_TS_CalFix"


class LightGBMTSForecaster_CalFix_NoWeather(LightGBMTSForecaster_NoWeather):
    _calfix = True
    _name = "LightGBM_TS_CalFix_NoWeather"


class LightGBMTSForecaster_CalFix_HolSeason(LightGBMTSForecaster_HolSeason):
    _calfix = True
    _name = "LightGBM_TS_CalFix" + HOLSEASON_NAME_SUFFIX


class NumpyLGBMRegressor(lgb.LGBMRegressor):
    """LGBMRegressor that converts DataFrames to float arrays in fit and predict
    (see the module docstring). Also used by the tuning scripts."""

    def fit(self, X, y, eval_set=None, **kwargs):
        if eval_set is not None:
            eval_set = [(np.asarray(Xe, dtype=float), np.asarray(ye, dtype=float)) for Xe, ye in eval_set]
        return super().fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float), eval_set=eval_set, **kwargs)

    def predict(self, X, **kwargs):
        # LightGBM 4.6 stores placeholder feature names (Column_0, ...) even for
        # numpy input, so sklearn would warn on every (recursive) prediction
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return super().predict(np.asarray(X, dtype=float), **kwargs)


class NumpyLGBMRegressor32(NumpyLGBMRegressor):
    """NumpyLGBMRegressor on float32 matrices (expanding training window: millions of
    rows in the direct lag table). Float32 input is passed on without a copy."""

    def fit(self, X, y, eval_set=None, **kwargs):
        if eval_set is not None:
            eval_set = [(np.asarray(Xe, dtype=np.float32), np.asarray(ye, dtype=float)) for Xe, ye in eval_set]
        return lgb.LGBMRegressor.fit(self, np.asarray(X, dtype=np.float32), np.asarray(y, dtype=float),
                                     eval_set=eval_set, **kwargs)

    def predict(self, X, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return lgb.LGBMRegressor.predict(self, np.asarray(X, dtype=np.float32), **kwargs)
