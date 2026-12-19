"""
TimesFM 3.0 forecasters.
forecasting/models/timesfm3_model.py

TimesFM 3.0 (google/timesfm-3.0-pytorch, 0.3B parameters) zero-shot, in a persistent
server process of its own environment (.timesfm3_venv, run_timesfm3_server.py), like
TimesFM 2.5 (timesfm_model.py), which is not touched. No timestamps are used.

  TimesFM3Forecaster            -> "TimesFM3"            (covariates of context + forecast hours,
                                                          native covariate support of TimesFM 3.0)
  TimesFM3Forecaster_NoWeather  -> "TimesFM3_NoWeather"  (univariate)

In contrast to TimesFM 2.5 (in-context linear regression, then TimesFM on the
residual) TimesFM 3.0 reads the covariates itself (variate attention).
"""
from typing import Optional

import numpy as np
import pandas as pd

from models.base import BaseForecaster
from models.ext_server import ExtServer
from models.ext_settings import EXT_KEYS

SETUP_HINT = "bash slurm/setup_timesfm3_env.sh"
_server = ExtServer("TimesFM-3", ".timesfm3_venv", "run_timesfm3_server.py", SETUP_HINT)


def _run_timesfm3(y_train, horizon: int, X_train: Optional[pd.DataFrame],
                  X_test: Optional[pd.DataFrame]) -> np.ndarray:
    y_train = np.asarray(y_train, dtype=float)
    if not np.all(np.isfinite(y_train)):
        raise ValueError("y_train contains NaN/inf")
    if X_train is not None and X_test is not None:
        if len(X_train) != len(y_train) or len(X_test) < horizon:
            raise ValueError(
                f"Covariate lengths do not match: X_train={len(X_train)} "
                f"(y_train={len(y_train)}), X_test={len(X_test)} (horizon={horizon})"
            )
        cols = list(X_train.columns)
        X = np.vstack([X_train[cols].to_numpy(dtype=float),
                       X_test[cols].iloc[:horizon].to_numpy(dtype=float)])
    else:
        cols = []
        X = np.empty((len(y_train) + horizon, 0))
    return _server.request(
        {"y": y_train, "X": X, "cols": np.array(cols, dtype=str), "h": np.array(horizon)},
        expected_len=horizon,
    )


class TimesFM3Forecaster(BaseForecaster):

    needs_datetime = False

    def __init__(self):
        super().__init__(EXT_KEYS["timesfm3"], use_covariates=True)
        self._y_train = None
        self._X_train = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        self._y_train = y_train
        self._X_train = X_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        if self._X_train is None or X_future is None:
            raise ValueError("TimesFM3Forecaster requires X_train and X_future (covariates)")
        return _run_timesfm3(self._y_train, horizon, self._X_train, X_future)

    def reset(self) -> None:
        super().reset()
        self._y_train = None
        self._X_train = None


class TimesFM3Forecaster_NoWeather(BaseForecaster):

    needs_datetime = False

    def __init__(self):
        super().__init__(EXT_KEYS["timesfm3_noweather"], use_covariates=False)
        self._y_train = None

    def fit(self, y_train: np.ndarray, X_train: Optional[pd.DataFrame] = None) -> None:
        self._y_train = y_train
        self._is_fitted = True

    def predict(self, horizon: int, X_future: Optional[pd.DataFrame] = None) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict()")
        return _run_timesfm3(self._y_train, horizon, None, None)

    def reset(self) -> None:
        super().reset()
        self._y_train = None
