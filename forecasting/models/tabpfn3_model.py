"""
TabPFN-TS of the paper: TabPFN-3.5 as a plain tabular regressor on the feature table of
models/ts_features.py (tabpfn-time-series 1.0.9: running index, calendar, up to 5 detected
periods; + covariates), the same table as XGBoost-TS. Zero-shot, no tuning.

TabPFN-3.5 needs tabpfn 10.0.0, which conflicts with the main environment, so the model runs in
its own environment (.tabpfn35_venv, built by slurm/setup_tabpfn3_env.sh) as a server process
(servers/run_tabpfn3_server.py) that is started with the first forecast.

  TabPFN35TableForecaster                      -> "TabPFN35T"             (calendar encoding as released; appendix)
  TabPFN35TableForecaster_NoWeather            -> "TabPFN35T_NoWeather"   (the same, no covariates; appendix)
  TabPFN35TableForecaster_CalFix               -> "TabPFN35T_CalFix"      (corrected encoding: the main model)
  TabPFN35TableForecaster_CalFix_NoWeather     -> "TabPFN35T_CalFix_NoWeather"
  TabPFN35TableForecaster_CalFix_WeatherOnly   -> "TabPFN35T_CalFix_WeatherOnly"
"""
from typing import Optional

import numpy as np
import pandas as pd

from models.base import BaseForecaster, WEATHERONLY_NAME_SUFFIX
from models.ext_server import ExtServer
from models.ext_settings import TABPFN35_TABLE_NAME, TABPFN35_VENV
from models.ts_features import context_df as _context_df, featurize as _featurize, future_df as _future_df

_server = ExtServer("TabPFN-3.5", TABPFN35_VENV, "run_tabpfn3_server.py", "bash slurm/setup_tabpfn3_env.sh")


def _run_tabpfn35_table(context: pd.DataFrame, future: pd.DataFrame, horizon: int, calfix: bool) -> np.ndarray:
    train_X, train_y, test_X = _featurize(context, future, calfix=calfix)
    if len(test_X) != horizon:
        raise RuntimeError(f"{len(test_X)} future rows, expected {horizon}")
    if not np.all(np.isfinite(train_y)):
        raise ValueError("y_train contains NaN/inf")
    X = pd.concat([train_X, test_X], ignore_index=True).to_numpy(dtype=float)
    y_all = np.concatenate([train_y, np.full(horizon, np.nan)])
    return _server.request({"X": X, "y": y_all}, expected_len=horizon)


class TabPFN35TableForecaster(BaseForecaster):
    """TabPFN-3.5 on the shared feature table, with the covariates the experiment passes."""

    needs_datetime = True
    calfix = False              # True: corrected calendar features (models/calendar_fix.py)
    _with_covariates = True
    _suffix = ""

    def __init__(self):
        super().__init__(TABPFN35_TABLE_NAME + ("_CalFix" if self.calfix else "") + self._suffix,
                         use_covariates=self._with_covariates)
        self._context = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError(f"{self.name} requires X_train with a DatetimeIndex")
        self._context = _context_df(y_train, X_train, with_covariates=self._with_covariates)
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError(f"{self.name} requires X_future with a DatetimeIndex")
        return _run_tabpfn35_table(self._context, _future_df(X_future, horizon, self._with_covariates), horizon,
                                   self.calfix)

    def reset(self) -> None:
        super().reset()
        self._context = None


class TabPFN35TableForecaster_NoWeather(TabPFN35TableForecaster):
    _with_covariates = False
    _suffix = "_NoWeather"


class TabPFN35TableForecaster_CalFix(TabPFN35TableForecaster):
    calfix = True


class TabPFN35TableForecaster_CalFix_NoWeather(TabPFN35TableForecaster_NoWeather):
    calfix = True


class TabPFN35TableForecaster_CalFix_WeatherOnly(TabPFN35TableForecaster_CalFix):
    """Weather covariates only (no holiday, no season), corrected calendar encoding.
    fold_runner drops holiday and season after the degradation, as for TabPFN_CalFix_WeatherOnly."""
    weather_only = True
    _suffix = WEATHERONLY_NAME_SUFFIX
