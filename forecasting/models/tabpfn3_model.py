"""
TabPFN-3 forecasters (TabPFN-TS-3: TabPFN-3 finetuned for time series).
forecasting/models/tabpfn3_model.py

The same method as the existing TabPFN wrappers (tabpfn_pipeline_model.py,
TabPFN v2.5): TabPFN-TS pipeline, local mode, point forecast = median, features
= running index + calendar + automatic seasonality (+ every covariate column in
the weather variant). The only differences are the model (TabPFN-3 checkpoint,
ext_settings.TABPFN3_CKPT) and the library (tabpfn-time-series 1.1.0, tabpfn >= 8),
which therefore runs in its own environment (.tabpfn3_venv, run_tabpfn3_server.py,
one persistent server process). Zero-shot, no tuning.

  TabPFN3Forecaster             -> "TabPFN3"            (with weather covariates)
  TabPFN3Forecaster_NoWeather   -> "TabPFN3_NoWeather"  (timestamps and target only)
  TabPFN3Forecaster_HolSeason   -> "TabPFN3_HolSeason"  (holiday + season, no weather; not part of this paper)

needs_datetime = True: run_experiments attaches a real DatetimeIndex to X_train/X_test.
"""
from typing import Optional

import numpy as np
import pandas as pd

from models.base import BaseForecaster, HOLSEASON_NAME_SUFFIX, WEATHERONLY_NAME_SUFFIX
from models.ext_server import ExtServer
from models.ext_settings import EXT_KEYS, TABPFN35_VENV

SETUP_HINT = "bash slurm/setup_tabpfn3_env.sh"
_server = ExtServer("TabPFN-3", ".tabpfn3_venv", "run_tabpfn3_server.py", SETUP_HINT)
# TabPFN-3.5 (tabpfn-time-series 1.4.0 defaults), released and corrected calendar encoding
_SETUP_35 = "bash slurm/setup_tabpfn3_env.sh 3.5"
_server35 = ExtServer("TabPFN-3.5", TABPFN35_VENV, "run_tabpfn3_server.py", _SETUP_35, args=("--version", "3.5"))
_server35_calfix = ExtServer("TabPFN-3.5-CalFix", TABPFN35_VENV, "run_tabpfn3_server.py", _SETUP_35,
                             args=("--version", "3.5", "--calfix"))


def _ns(index: pd.DatetimeIndex, what: str) -> np.ndarray:
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"{what} requires a DatetimeIndex (needs_datetime is handled in run_experiments)")
    if index.tz is not None:
        raise ValueError(f"{what}: timezone-aware index not supported (the dataset timestamps are local wall-clock time)")
    return index.values.astype("datetime64[ns]").astype(np.int64)


def _run_tabpfn3(y_train, X_train: pd.DataFrame, X_future: pd.DataFrame, horizon: int,
                 with_covariates: bool, server: ExtServer = None) -> np.ndarray:
    server = server or _server
    y_train = np.asarray(y_train, dtype=float)
    if not np.all(np.isfinite(y_train)):
        raise ValueError("y_train contains NaN/inf")
    if len(X_future) < horizon:
        raise ValueError(f"X_future has {len(X_future)} rows, horizon is {horizon}")
    X_future = X_future.iloc[:horizon]
    if with_covariates:
        cols = list(X_train.columns)
        missing = [c for c in cols if c not in X_future.columns]
        if missing:
            raise ValueError(f"covariates missing in X_future: {missing}")
        X_ctx = X_train[cols].to_numpy(dtype=float)
        X_fut = X_future[cols].to_numpy(dtype=float)
    else:
        cols = []
        X_ctx = np.empty((len(y_train), 0))
        X_fut = np.empty((horizon, 0))
    return server.request(
        {
            "ts_ctx": _ns(X_train.index, "TabPFN3"),
            "y": y_train,
            "X_ctx": X_ctx,
            "ts_fut": _ns(X_future.index, "TabPFN3"),
            "X_fut": X_fut,
            "cols": np.array(cols, dtype=str),
        },
        expected_len=horizon,
    )


class TabPFN3Forecaster(BaseForecaster):

    needs_datetime = True
    _key = "tabpfn3"
    _server = None              # None: TabPFN-3 (subclasses: TabPFN-3.5)

    def __init__(self):
        super().__init__(EXT_KEYS[self._key], use_covariates=True)
        self._y = None
        self._X = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError("TabPFN3Forecaster requires X_train with a DatetimeIndex")
        self._y, self._X = np.asarray(y_train, dtype=float), X_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError("TabPFN3Forecaster requires X_future with a DatetimeIndex")
        return _run_tabpfn3(self._y, self._X, X_future, horizon, with_covariates=True, server=self._server)

    def reset(self) -> None:
        super().reset()
        self._y = self._X = None


class TabPFN3Forecaster_HolSeason(TabPFN3Forecaster):
    """Holiday + season, no weather (model name "TabPFN3_HolSeason", not part of this paper). Same
    server and pipeline as TabPFN3; the experiment passes only the holiday and season
    columns (holiday_season_only), and the degraded scenarios are skipped."""

    holiday_season_only = True

    def __init__(self):
        super().__init__()
        self.name = EXT_KEYS[self._key] + HOLSEASON_NAME_SUFFIX


class TabPFN3Forecaster_NoWeather(BaseForecaster):

    needs_datetime = True
    _key = "tabpfn3"
    _server = None

    def __init__(self):
        super().__init__(EXT_KEYS[self._key + "_noweather"], use_covariates=False)
        self._y = None
        self._X = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        if X_train is None or not isinstance(X_train.index, pd.DatetimeIndex):
            raise ValueError("TabPFN3Forecaster_NoWeather requires X_train with a DatetimeIndex")
        self._y, self._X = np.asarray(y_train, dtype=float), X_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if X_future is None or not isinstance(X_future.index, pd.DatetimeIndex):
            raise ValueError("TabPFN3Forecaster_NoWeather requires X_future with a DatetimeIndex")
        return _run_tabpfn3(self._y, self._X, X_future, horizon, with_covariates=False, server=self._server)

    def reset(self) -> None:
        super().reset()
        self._y = self._X = None


# ---------------------------------------------------------------- TabPFN-3.5
# tabpfn-time-series 1.4.0 with its defaults (TabPFN-3.5); "TabPFN35*" = released calendar
# encoding, "TabPFN35_CalFix*" = corrected encoding (models/calendar_fix.py)
class TabPFN35Forecaster(TabPFN3Forecaster):
    _key = "tabpfn35"
    _server = _server35


class TabPFN35Forecaster_NoWeather(TabPFN3Forecaster_NoWeather):
    _key = "tabpfn35"
    _server = _server35


class TabPFN35Forecaster_HolSeason(TabPFN3Forecaster_HolSeason):
    _key = "tabpfn35"
    _server = _server35


def _calfix(cls):
    class C(cls):
        _server = _server35_calfix

        def __init__(self):
            super().__init__()
            base = EXT_KEYS["tabpfn35"]
            self.name = self.name.replace(base, base + "_CalFix", 1)
    C.__name__ = cls.__name__.replace("TabPFN35", "TabPFN35_CalFix")
    return C


TabPFN35Forecaster_CalFix = _calfix(TabPFN35Forecaster)
TabPFN35Forecaster_CalFix_NoWeather = _calfix(TabPFN35Forecaster_NoWeather)
TabPFN35Forecaster_CalFix_HolSeason = _calfix(TabPFN35Forecaster_HolSeason)


# ------------------------------------------------- TabPFN-3.5 on the shared feature table (MAIN, not part of this paper)
# "TabPFN35T*": TabPFN-3.5 as a plain tabular regressor on the feature table of models/ts_features.py
# (tabpfn-time-series 1.0.9 features: running index, calendar, up to 5 detected periods; + covariates),
# i.e. exactly the table that Kumo-TS and LGBM-TS get, built here with the same function. The model
# differs, the features do not. "TabPFN35T_CalFix*" = corrected calendar encoding (the main design).
from models.ext_settings import TABPFN35_TABLE_NAME                       # noqa: E402
from models.ts_features import (context_df as _context_df, featurize as _featurize,    # noqa: E402
                                future_df as _future_df)

_server35_table = ExtServer("TabPFN-3.5 (shared table)", TABPFN35_VENV, "run_tabpfn3_server.py", _SETUP_35,
                            args=("--version", "3.5", "--table"))


def _run_tabpfn35_table(context: pd.DataFrame, future: pd.DataFrame, horizon: int, calfix: bool,
                        max_context_length: Optional[int]) -> np.ndarray:
    train_X, train_y, test_X = _featurize(context, future, **({"calfix": True} if calfix else {}),
                                          **({"max_context_length": max_context_length} if max_context_length else {}))
    if len(test_X) != horizon:
        raise RuntimeError(f"{len(test_X)} future rows, expected {horizon}")
    if not np.all(np.isfinite(train_y)):
        raise ValueError("y_train contains NaN/inf")
    X = pd.concat([train_X, test_X], ignore_index=True).to_numpy(dtype=float)
    y_all = np.concatenate([train_y, np.full(horizon, np.nan)])
    return _server35_table.request({"X": X, "y": y_all}, expected_len=horizon)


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
                                   self.calfix, getattr(self, "max_context_length", None))

    def reset(self) -> None:
        super().reset()
        self._context = None


class TabPFN35TableForecaster_NoWeather(TabPFN35TableForecaster):
    _with_covariates = False
    _suffix = "_NoWeather"


class TabPFN35TableForecaster_HolSeason(TabPFN35TableForecaster):
    holiday_season_only = True
    _suffix = HOLSEASON_NAME_SUFFIX


class TabPFN35TableForecaster_CalFix(TabPFN35TableForecaster):
    calfix = True


class TabPFN35TableForecaster_CalFix_NoWeather(TabPFN35TableForecaster_NoWeather):
    calfix = True


class TabPFN35TableForecaster_CalFix_HolSeason(TabPFN35TableForecaster_HolSeason):
    calfix = True


class TabPFN35TableForecaster_CalFix_WeatherOnly(TabPFN35TableForecaster_CalFix):
    """Weather covariates only (no holiday, no season), corrected calendar encoding (revision, S2).
    fold_runner drops holiday and season after the degradation, as for TabPFN_CalFix_WeatherOnly."""
    weather_only = True
    _suffix = WEATHERONLY_NAME_SUFFIX
